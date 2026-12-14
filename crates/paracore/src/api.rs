mod db;
mod deployments;
mod uploads;

use std::{
    collections::{HashMap, HashSet},
    future::Future,
    io,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path as RoutePath, Query, Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post, put},
};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use time::OffsetDateTime;
use tokio::{sync::mpsc, task::JoinSet};
use tower_http::services::{ServeDir, ServeFile};
use uuid::Uuid;

use self::db::{self as sqlx, FromRow, PgConnection, PgPool, PgPoolOptions, PgRow, Row};

use crate::{
    hardware, pipeline_status,
    worker::{self, CancellationToken, Operation, WorkerConfig},
};

const LOCK_KEY: i64 = 0x4c4f_4341_4c41_4931;
const EVENT_CAPACITY: usize = 256;
const SHUTDOWN_DATABASE_TIMEOUT: Duration = Duration::from_secs(5);
const JOB_COLUMNS: &str = "id, project_id, operation, threads, spec, state, progress, result, error, created_at, updated_at";

#[derive(Args, Clone)]
pub struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1:8020")]
    pub bind: SocketAddr,
    #[arg(long)]
    pub workspace: PathBuf,
    #[arg(long, env = "PARACORE_TOKEN_FILE")]
    pub token_file: PathBuf,
    #[arg(long, env = "PARACORE_PYTHON", default_value = "python3")]
    pub python: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub max_jobs: usize,
    #[arg(long, default_value_t = 256)]
    pub max_queued_jobs: usize,
    #[arg(long, default_value_t = 86400)]
    pub max_queue_wait_seconds: u64,
    #[arg(long, default_value_t = 512 * 1024 * 1024)]
    pub worker_memory_reservation_bytes: u64,
    #[arg(long)]
    pub scheduler_memory_budget_bytes: Option<u64>,
    #[arg(long, default_value_t = 120)]
    pub worker_startup_timeout_seconds: u64,
    #[arg(long, default_value_t = 900)]
    pub worker_idle_timeout_seconds: u64,
    #[arg(long, default_value_t = 604800)]
    pub worker_timeout_seconds: u64,
    #[arg(long, default_value_t = 300)]
    pub upload_timeout_seconds: u64,
    #[arg(long, default_value_t = 2)]
    pub max_concurrent_uploads: usize,
    #[arg(long, default_value_t = 10)]
    pub database_timeout_seconds: u64,
    #[arg(long)]
    pub max_threads_per_job: Option<usize>,
    #[arg(long)]
    pub worker_memory_limit_bytes: Option<u64>,
    #[arg(long, default_value_t = 256 * 1024 * 1024)]
    pub max_upload_bytes: usize,
    #[arg(long, env = "PARACORE_DASHBOARD")]
    pub dashboard: Option<PathBuf>,
    /// Read the latest pipeline CLI snapshot from this file for the authenticated dashboard.
    #[arg(long, env = "PARACORE_PIPELINE_STATUS_FILE")]
    pub pipeline_status_file: Option<PathBuf>,
    #[arg(long, requires_all = ["tls_cert", "tls_key"])]
    pub allow_remote: bool,
    #[arg(long, requires = "tls_key")]
    pub tls_cert: Option<PathBuf>,
    #[arg(long, requires = "tls_cert")]
    pub tls_key: Option<PathBuf>,
}

#[derive(Clone, Serialize)]
struct Settings {
    max_jobs: usize,
    max_queued_jobs: usize,
    max_queue_wait_seconds: u64,
    memory_budget_bytes: u64,
    worker_memory_reservation_bytes: u64,
    upload_timeout_seconds: u64,
    max_concurrent_uploads: usize,
    database_timeout_seconds: u64,
    max_threads_per_job: usize,
    max_upload_bytes: usize,
    remote_access: bool,
    database: &'static str,
}

struct App {
    db: PgPool,
    workspace: PathBuf,
    token_digest: [u8; 32],
    pipeline_status_file: Option<PathBuf>,
    settings: Settings,
    thread_budget: usize,
    worker: WorkerConfig,
    worker_timeouts: worker::WorkerTimeouts,
    active_uploads: Mutex<HashSet<Uuid>>,
    upload_slots: tokio::sync::Semaphore,
    resources: Arc<Mutex<ResourceUsage>>,
    shutdown: CancellationToken,
}

impl App {
    async fn database_deadline<T>(
        &self,
        operation: impl Future<Output = T>,
    ) -> std::result::Result<T, tokio::time::error::Elapsed> {
        tokio::time::timeout(
            Duration::from_secs(self.settings.database_timeout_seconds),
            operation,
        )
        .await
    }
}

#[derive(Default)]
struct ResourceUsage {
    workers: usize,
    threads: usize,
    memory: u64,
}

struct ResourcePermit {
    usage: Arc<Mutex<ResourceUsage>>,
    threads: usize,
    memory: u64,
}

impl Drop for ResourcePermit {
    fn drop(&mut self) {
        let mut usage = self.usage.lock().unwrap_or_else(|error| error.into_inner());
        usage.workers -= 1;
        usage.threads -= self.threads;
        usage.memory -= self.memory;
    }
}

fn reserve_worker(app: &App, threads: usize) -> Option<ResourcePermit> {
    let memory = app.settings.worker_memory_reservation_bytes;
    let mut usage = app
        .resources
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if usage.workers >= app.settings.max_jobs
        || threads > app.thread_budget.saturating_sub(usage.threads)
        || memory
            > app
                .settings
                .memory_budget_bytes
                .saturating_sub(usage.memory)
    {
        return None;
    }
    usage.workers += 1;
    usage.threads += threads;
    usage.memory += memory;
    Some(ResourcePermit {
        usage: app.resources.clone(),
        threads,
        memory,
    })
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

type HttpResult<T> = std::result::Result<T, ApiError>;

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    fn missing() -> Self {
        Self::new(StatusCode::NOT_FOUND, "Resource not found")
    }

    fn internal(error: impl std::fmt::Display) -> Self {
        eprintln!("API failure: {error}");
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "Internal server error")
    }

    fn conflict(message: &'static str) -> Self {
        Self::new(StatusCode::CONFLICT, message)
    }
}

impl From<sqlx::Error> for ApiError {
    fn from(error: sqlx::Error) -> Self {
        Self::internal(error)
    }
}

impl From<tokio::time::error::Elapsed> for ApiError {
    fn from(_: tokio::time::error::Elapsed) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Database operation timed out; inspect persisted state before retrying",
        )
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

#[derive(Debug, Serialize)]
struct Project {
    id: Uuid,
    name: String,
    #[serde(with = "time::serde::rfc3339")]
    created_at: OffsetDateTime,
}

impl FromRow<'_, PgRow> for Project {
    fn from_row(row: &PgRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: row.try_get("id")?,
            name: row.try_get("name")?,
            created_at: row.try_get("created_at")?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewProject {
    name: String,
}

#[derive(Debug, Serialize)]
struct Job {
    id: Uuid,
    project_id: Uuid,
    operation: String,
    threads: i32,
    spec: Value,
    state: String,
    progress: Option<Value>,
    result: Option<Value>,
    error: Option<String>,
    #[serde(with = "time::serde::rfc3339")]
    created_at: OffsetDateTime,
    #[serde(with = "time::serde::rfc3339")]
    updated_at: OffsetDateTime,
}

impl FromRow<'_, PgRow> for Job {
    fn from_row(row: &PgRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: row.try_get("id")?,
            project_id: row.try_get("project_id")?,
            operation: row.try_get("operation")?,
            threads: row.try_get("threads")?,
            spec: row.try_get("spec")?,
            state: row.try_get("state")?,
            progress: row.try_get("progress")?,
            result: row.try_get("result")?,
            error: row.try_get("error")?,
            created_at: row.try_get("created_at")?,
            updated_at: row.try_get("updated_at")?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewJob {
    operation: Operation,
    threads: i32,
    spec: Value,
}

#[derive(Debug, Serialize)]
struct JobEvent {
    id: i64,
    data: Value,
    #[serde(with = "time::serde::rfc3339")]
    created_at: OffsetDateTime,
}

impl FromRow<'_, PgRow> for JobEvent {
    fn from_row(row: &PgRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: row.try_get("id")?,
            data: row.try_get("data")?,
            created_at: row.try_get("created_at")?,
        })
    }
}

#[derive(Deserialize)]
struct EventCursor {
    #[serde(default)]
    after: i64,
}

#[derive(Debug, Serialize)]
struct Artifact {
    path: String,
    kind: &'static str,
    bytes: u64,
}

pub async fn serve(args: ServeArgs) -> Result<()> {
    ensure!(
        args.bind.ip().is_loopback()
            || (args.allow_remote && args.tls_cert.is_some() && args.tls_key.is_some()),
        "Non-loopback binding requires --allow-remote and TLS"
    );
    ensure!(
        (1..=32).contains(&args.max_jobs),
        "--max-jobs must be between 1 and 32"
    );
    ensure!(
        (1..=32).contains(&args.max_concurrent_uploads),
        "--max-concurrent-uploads must be between 1 and 32"
    );
    ensure!(
        args.max_upload_bytes > 0,
        "--max-upload-bytes must be positive"
    );
    ensure!(
        (1..=100_000).contains(&args.max_queued_jobs),
        "--max-queued-jobs must be between 1 and 100000"
    );
    ensure!(
        args.max_jobs == 1 || args.worker_memory_limit_bytes.is_some(),
        "Concurrent workers (--max-jobs > 1) require --worker-memory-limit-bytes to enforce the reserved memory bound"
    );
    ensure!(
        args.worker_memory_reservation_bytes > 0,
        "Worker memory reservation must be positive"
    );
    ensure!(
        [
            args.max_queue_wait_seconds,
            args.worker_startup_timeout_seconds,
            args.worker_idle_timeout_seconds,
            args.worker_timeout_seconds,
            args.upload_timeout_seconds,
            args.database_timeout_seconds
        ]
        .iter()
        .all(|value| *value > 0 && *value <= 31_536_000),
        "Timeouts must be between one second and one year"
    );
    let profile = hardware::profile()?;
    let memory_budget = args
        .scheduler_memory_budget_bytes
        .unwrap_or(profile.memory_available_bytes.saturating_mul(4) / 5);
    let memory_reservation = args
        .worker_memory_reservation_bytes
        .max(args.worker_memory_limit_bytes.unwrap_or(0));
    ensure!(
        memory_reservation <= memory_budget && memory_budget <= profile.memory_available_bytes,
        "Worker memory reservation must fit the scheduler budget and available host memory"
    );
    let max_threads = args
        .max_threads_per_job
        .unwrap_or(profile.effective_threads);
    ensure!(
        (1..=profile.effective_threads).contains(&max_threads),
        "--max-threads-per-job exceeds effective CPU capacity"
    );
    let token_digest = read_token_digest(&args.token_file)?;
    use std::os::unix::fs::DirBuilderExt;

    std::fs::DirBuilder::new()
        .mode(0o700)
        .recursive(true)
        .create(&args.workspace)?;
    let workspace = args.workspace.canonicalize()?;
    use std::os::unix::fs::OpenOptionsExt;

    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(workspace.join(".local-ai.lock"))?;
    lock.try_lock()
        .context("Another Paracore service owns this workspace")?;
    let workspace_path = workspace.to_str().context("Workspace path must be UTF-8")?;
    let project_root = workspace.join("projects");
    ensure_private_directory(&workspace)?;
    ensure_directory(&project_root).context("initialize project root")?;
    ensure_private_directory(&project_root)?;

    let database_url = std::env::var("DATABASE_URL").context("DATABASE_URL is required")?;
    let (db, mut owner) =
        tokio::time::timeout(Duration::from_secs(args.database_timeout_seconds), async {
            let db = PgPoolOptions::new()
                .max_connections(10)
                .acquire_timeout(Duration::from_secs(3))
                .after_connect(|connection, _| {
                    Box::pin(async move {
                        sqlx::query("SET statement_timeout = '5s'")
                            .execute(connection)
                            .await?;
                        Ok(())
                    })
                })
                .connect(&database_url)
                .await
                .context("connect to PostgreSQL")?;
            let mut owner = db.acquire().await?;
            let acquired = sqlx::query_scalar::<_, bool>("SELECT pg_try_advisory_lock($1)")
                .bind(LOCK_KEY)
                .fetch_one(&mut *owner)
                .await?;
            ensure!(acquired, "A Paracore service already owns this database");
            sqlx::migrations().run(&mut *owner).await?;
            sqlx::query("INSERT INTO instance_workspace (path) VALUES ($1) ON CONFLICT DO NOTHING")
                .bind(workspace_path)
                .execute(&mut *owner)
                .await?;
            let bound_workspace =
                sqlx::query_scalar::<_, String>("SELECT path FROM instance_workspace")
                    .fetch_one(&mut *owner)
                    .await?;
            ensure!(
                bound_workspace == workspace_path,
                "Database is bound to a different workspace"
            );
            Ok::<_, anyhow::Error>((db, owner))
        })
        .await
        .context("Database initialization exceeded the application deadline")??;
    let stop = CancellationToken::new();
    let app = Arc::new(App {
        db,
        workspace: project_root,
        token_digest,
        pipeline_status_file: args.pipeline_status_file,
        settings: Settings {
            max_jobs: args.max_jobs,
            max_queued_jobs: args.max_queued_jobs,
            max_queue_wait_seconds: args.max_queue_wait_seconds,
            memory_budget_bytes: memory_budget,
            worker_memory_reservation_bytes: memory_reservation,
            upload_timeout_seconds: args.upload_timeout_seconds,
            max_concurrent_uploads: args.max_concurrent_uploads,
            database_timeout_seconds: args.database_timeout_seconds,
            max_threads_per_job: max_threads,
            max_upload_bytes: args.max_upload_bytes,
            remote_access: args.allow_remote,
            database: "postgresql",
        },
        thread_budget: profile.effective_threads,
        worker: WorkerConfig {
            python: args.python,
            memory_limit_bytes: args.worker_memory_limit_bytes,
        },
        worker_timeouts: worker::WorkerTimeouts {
            startup: Duration::from_secs(args.worker_startup_timeout_seconds),
            idle: Duration::from_secs(args.worker_idle_timeout_seconds),
            total: Duration::from_secs(args.worker_timeout_seconds),
        },
        active_uploads: Mutex::new(HashSet::new()),
        upload_slots: tokio::sync::Semaphore::new(args.max_concurrent_uploads),
        resources: Arc::new(Mutex::new(ResourceUsage::default())),
        shutdown: stop.clone(),
    });
    uploads::recover(&app, true)
        .await
        .context("reconcile source uploads")?;
    for project in app
        .database_deadline(
            sqlx::query_scalar::<_, Uuid>("SELECT id FROM projects").fetch_all(&app.db),
        )
        .await
        .context("Database spool recovery lookup exceeded the application deadline")??
    {
        let root = app.workspace.join(project.to_string());
        ensure_private_directory(&root).context("Project directory is unavailable or unsafe")?;
        match worker::cleanup_dataset_spools(&app.worker, &root).await {
            Ok(report) => {
                app.database_deadline(sqlx::query("INSERT INTO audit_log(action,project_id,details) VALUES('dataset.spool.cleanup',$1,$2)")
                    .bind(project).bind(report).execute(&app.db)).await
                    .context("Database spool cleanup audit exceeded the application deadline")??;
            }
            Err(error) => {
                eprintln!("Dataset spool recovery failed for project {project}: {error}");
                app.database_deadline(sqlx::query("INSERT INTO audit_log(action,project_id) VALUES('dataset.spool.cleanup_failed',$1)")
                    .bind(project).execute(&app.db)).await
                    .context("Database spool cleanup audit exceeded the application deadline")??;
            }
        }
    }

    let router = router(app.clone(), args.dashboard);
    let handle = axum_server::Handle::new();
    let lease_stop = stop.clone();
    let mut scheduler = tokio::spawn(async move { schedule(app, &mut owner, lease_stop).await });
    let server_handle = handle.clone();
    let server = async move {
        match (args.tls_cert, args.tls_key) {
            (Some(cert), Some(key)) => {
                let _ = rustls::crypto::ring::default_provider().install_default();
                let config = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key)
                    .await
                    .context("load TLS certificate and key")?;
                axum_server::bind_rustls(args.bind, config)
                    .handle(server_handle)
                    .serve(router.into_make_service())
                    .await?;
            }
            (None, None) => {
                axum_server::bind(args.bind)
                    .handle(server_handle)
                    .serve(router.into_make_service())
                    .await?;
            }
            _ => anyhow::bail!("TLS requires both certificate and key"),
        }
        Ok::<_, anyhow::Error>(())
    };
    tokio::pin!(server);
    let (exit, scheduler_done, shutting_down) = tokio::select! {
        response = &mut server => (response, false, false),
        response = &mut scheduler => (response.context("scheduler task failed")?, true, true),
        response = shutdown_signal() => (response, false, true),
    };
    if shutting_down {
        handle.graceful_shutdown(Some(Duration::from_secs(3)));
    }
    stop.cancel();
    if !scheduler_done {
        let (result, http) = tokio::join!(&mut scheduler, async {
            if shutting_down {
                let _ = tokio::time::timeout(Duration::from_secs(4), &mut server).await;
            }
        });
        let () = http;
        result.context("scheduler task failed")??;
    }

    exit
}

async fn shutdown_signal() -> Result<()> {
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        value = tokio::signal::ctrl_c() => value?,
        _ = terminate.recv() => {}
    }
    Ok(())
}

fn read_token_digest(path: &Path) -> Result<[u8; 32]> {
    use std::{
        io::Read,
        os::unix::fs::{MetadataExt, OpenOptionsExt},
    };

    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .context("open API token file")?;
    let metadata = file.metadata().context("read API token metadata")?;
    ensure!(
        metadata.is_file() && metadata.mode() & 0o077 == 0,
        "The API token must be a regular file with owner-only permissions"
    );
    let mut token = String::new();
    file.take(259)
        .read_to_string(&mut token)
        .context("read API token")?;
    ensure!(token.len() <= 258, "The API token file is too large");
    let token = token.trim_end_matches(['\n', '\r']);
    ensure!(
        (32..=256).contains(&token.len()) && token.bytes().all(|byte| byte.is_ascii_graphic()),
        "The API token must contain 32 to 256 printable non-whitespace ASCII characters"
    );
    Ok(Sha256::digest(token.as_bytes()).into())
}

fn router(app: Arc<App>, dashboard: Option<PathBuf>) -> Router {
    let api = Router::new()
        .route("/hardware", get(get_hardware))
        .route("/pipeline", get(get_pipeline))
        .route("/settings", get(get_settings))
        .route("/queue", get(get_queue))
        .route("/projects", get(list_projects).post(create_project))
        .route("/projects/{id}/artifacts", get(list_artifacts))
        .route("/projects/{id}/uploads", get(uploads::list))
        .route("/projects/{id}/jobs", get(list_jobs).post(create_job))
        .route("/projects/{id}/artifacts/{*path}", get(download_artifact))
        .route(
            "/projects/{id}/deployments",
            get(deployments::list).post(deployments::create),
        )
        .route(
            "/deployments/{id}",
            axum::routing::patch(deployments::update),
        )
        .route("/deployments/{id}/generate", post(deployments::generate))
        .route("/jobs/{id}", get(get_job))
        .route("/jobs/{id}/events", get(list_events))
        .route("/jobs/{id}/cancel", post(cancel_job))
        .route("/jobs/{id}/resume", post(resume_job))
        .fallback(|| async { ApiError::missing() })
        .layer(DefaultBodyLimit::max(64 * 1024))
        .layer(middleware::from_fn_with_state(
            app.clone(),
            request_deadline,
        ))
        // Upload streaming and numerical validation retain their independent
        // 300-second policy. Only their database phases use the DB deadline.
        .merge(Router::new().route("/projects/{id}/sources/{filename}", put(uploads::upload)))
        .layer(middleware::from_fn_with_state(app.clone(), authenticate));
    let router = Router::new()
        .route("/healthz", get(health))
        .nest("/api/v1", api)
        .with_state(app);
    if let Some(directory) = dashboard {
        let index = directory.join("index.html");
        router.fallback_service(ServeDir::new(directory).not_found_service(ServeFile::new(index)))
    } else {
        router
    }
}

async fn request_deadline(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    match app.database_deadline(next.run(request)).await {
        Ok(response) => response,
        Err(_) => ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "API request timed out; inspect persisted state and database availability before retrying",
        ).into_response(),
    }
}

async fn authenticate(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let token = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|header| header.to_str().ok())
        .and_then(|header| header.strip_prefix("Bearer "));
    let valid = token.is_some_and(|token| {
        token.len() <= 256
            && Sha256::digest(token.as_bytes())
                .ct_eq(&app.token_digest)
                .into()
    });
    if !valid {
        // Deliberately persist only the fixed action, never headers, tokens,
        // query strings, request bodies or credential-derived fingerprints.
        if !matches!(
            app.database_deadline(
                sqlx::query("INSERT INTO audit_log (action) VALUES ('auth.failure')")
                    .execute(&app.db)
            )
            .await,
            Ok(Ok(_))
        ) {
            eprintln!("Security audit persistence unavailable: auth.failure");
        }
        let mut response =
            ApiError::new(StatusCode::UNAUTHORIZED, "A valid bearer token is required")
                .into_response();
        response.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            "Bearer".parse().expect("valid header"),
        );
        return response;
    }
    let mut response = next.run(request).await;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        "no-store".parse().expect("valid header"),
    );
    response
}

async fn get_hardware() -> HttpResult<Json<hardware::HardwareProfile>> {
    let profile = tokio::task::spawn_blocking(hardware::profile)
        .await
        .map_err(ApiError::internal)?
        .map_err(ApiError::internal)?;
    Ok(Json(profile))
}

async fn get_pipeline(
    State(app): State<Arc<App>>,
) -> HttpResult<Json<Option<pipeline_status::Snapshot>>> {
    let Some(path) = app.pipeline_status_file.clone() else {
        return Ok(Json(None));
    };
    // Do not echo malformed file contents, paths or serde errors to clients or logs.
    let snapshot = tokio::task::spawn_blocking(move || pipeline_status::read(&path))
        .await
        .map_err(ApiError::internal)?
        .map_err(|_| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "Pipeline status unavailable",
            )
        })?;
    Ok(Json(snapshot))
}

async fn get_settings(State(app): State<Arc<App>>) -> Json<Settings> {
    Json(app.settings.clone())
}

async fn health(State(app): State<Arc<App>>) -> Response {
    match tokio::time::timeout(
        Duration::from_secs(2),
        sqlx::query("SELECT 1").execute(&app.db),
    )
    .await
    {
        Ok(Ok(_)) => Json(json!({"status":"ok", "database":"ok"})).into_response(),
        _ => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"unavailable", "database":"unavailable"})),
        )
            .into_response(),
    }
}

async fn get_queue(State(app): State<Arc<App>>) -> HttpResult<Json<Value>> {
    let (queued, running) = sqlx::query_as::<_, (i64, i64)>(
        "SELECT count(*) FILTER (WHERE state='queued'), count(*) FILTER (WHERE state='running') FROM jobs"
    ).fetch_one(&app.db).await?;
    Ok(Json(json!({
        "queued": queued, "running": running,
        "max_queued_jobs": app.settings.max_queued_jobs,
        "thread_budget": app.thread_budget,
        "memory_budget_bytes": app.settings.memory_budget_bytes,
        "worker_memory_reservation_bytes": app.settings.worker_memory_reservation_bytes
    })))
}

async fn reserve_queue(app: &App, db: &mut PgConnection) -> HttpResult<()> {
    sqlx::query("SELECT pg_advisory_xact_lock($1)")
        .bind(LOCK_KEY + 1)
        .execute(&mut *db)
        .await?;
    let queued = sqlx::query_scalar::<_, i64>("SELECT count(*) FROM jobs WHERE state = 'queued'")
        .fetch_one(db)
        .await?;
    if queued >= app.settings.max_queued_jobs as i64 {
        return Err(ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Job queue is full; retry after queued work completes",
        ));
    }
    Ok(())
}

fn ensure_directory(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;

    match std::fs::DirBuilder::new().mode(0o700).create(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            if std::fs::symlink_metadata(path)?.is_dir() {
                Ok(())
            } else {
                Err(io::Error::other("Expected a real directory"))
            }
        }
        Err(error) => Err(error),
    }
}

fn ensure_private_directory(path: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;

    let metadata = std::fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_dir() && metadata.mode() & 0o022 == 0,
        "Managed workspace directories must deny group and other write access"
    );
    Ok(())
}

async fn project_dir(app: &App, id: Uuid) -> HttpResult<PathBuf> {
    let exists = app
        .database_deadline(
            sqlx::query_scalar::<_, bool>("SELECT EXISTS (SELECT 1 FROM projects WHERE id = $1)")
                .bind(id)
                .fetch_one(&app.db),
        )
        .await??;
    if !exists {
        return Err(ApiError::missing());
    }
    let path = app.workspace.join(id.to_string());
    let metadata = tokio::fs::symlink_metadata(&path)
        .await
        .map_err(ApiError::internal)?;
    if !metadata.is_dir() {
        return Err(ApiError::internal("Project directory is unavailable"));
    }
    Ok(path)
}

async fn list_projects(State(app): State<Arc<App>>) -> HttpResult<Json<Vec<Project>>> {
    Ok(Json(
        sqlx::query_as::<_, Project>(
            "SELECT id, name, created_at FROM projects ORDER BY created_at DESC, id",
        )
        .fetch_all(&app.db)
        .await?,
    ))
}

async fn create_project(
    State(app): State<Arc<App>>,
    payload: std::result::Result<Json<NewProject>, axum::extract::rejection::JsonRejection>,
) -> HttpResult<(StatusCode, Json<Project>)> {
    let Json(payload) = payload.map_err(|error| ApiError::invalid(error.body_text()))?;
    let name = payload.name.trim();
    if name.is_empty() || name.chars().count() > 120 || name.chars().any(char::is_control) {
        return Err(ApiError::invalid(
            "Project name must have 1 to 120 printable characters",
        ));
    }
    let id = Uuid::new_v4();
    let mut tx = app.db.begin().await?;
    let project = sqlx::query_as::<_, Project>(
        "INSERT INTO projects (id, name) VALUES ($1, $2) RETURNING id, name, created_at",
    )
    .bind(id)
    .bind(name)
    .fetch_one(&mut *tx)
    .await?;
    audit(&mut tx, "project.create", Some(id), None).await?;
    let path = app.workspace.join(id.to_string());
    let directory = tokio::task::spawn_blocking(move || {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new().mode(0o700).create(&path)?;
        let parent = path.parent().expect("project directory has a parent");
        std::fs::File::open(parent)?.sync_all()
    });
    directory
        .await
        .map_err(ApiError::internal)?
        .map_err(ApiError::internal)?;
    // A connection failure during COMMIT can leave its outcome unknown. Keep the
    // empty directory so a committed project remains usable.
    tx.commit().await?;
    Ok((StatusCode::CREATED, Json(project)))
}

fn scan_artifacts(
    root: &Path,
    current: &Path,
    depth: u8,
    output: &mut Vec<Artifact>,
) -> io::Result<()> {
    if depth == 0 || output.len() >= 5000 {
        return Ok(());
    }
    let mut entries = std::fs::read_dir(current)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_unstable_by_key(|entry| entry.file_name());
    for entry in entries {
        if output.len() >= 5000 {
            break;
        }
        let path = entry.path();
        if entry.file_name().as_encoded_bytes().starts_with(b".") {
            continue;
        }
        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        let kind = if metadata.is_dir() {
            "directory"
        } else if metadata.is_file() {
            "file"
        } else {
            continue;
        };
        let relative = path
            .strip_prefix(root)
            .expect("entry is below project root");
        let Some(relative) = relative.to_str() else {
            continue;
        };
        output.push(Artifact {
            path: relative.to_owned(),
            kind,
            bytes: if metadata.is_file() {
                metadata.len()
            } else {
                0
            },
        });
        if metadata.is_dir() {
            match scan_artifacts(root, &path, depth - 1, output) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(())
}

async fn list_artifacts(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<Uuid>,
) -> HttpResult<Json<Vec<Artifact>>> {
    let path = project_dir(&app, id).await?;
    let artifacts = tokio::task::spawn_blocking(move || {
        let mut artifacts = Vec::new();
        scan_artifacts(&path, &path, 8, &mut artifacts)?;
        Ok::<_, io::Error>(artifacts)
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::internal)?;
    let mut visible = Vec::with_capacity(artifacts.len());
    for artifact in artifacts {
        if uploads::visible(&app, id, &artifact.path).await? {
            visible.push(artifact);
        }
    }
    Ok(Json(visible))
}

async fn artifact_path(root: &Path, relative: &str) -> HttpResult<PathBuf> {
    if relative.len() > 1024 || relative.chars().any(char::is_control) {
        return Err(ApiError::invalid("Invalid project-relative artifact path"));
    }
    let mut path = root.to_path_buf();
    for part in relative.split('/') {
        if part.is_empty() || part.starts_with('.') || part.contains('\\') {
            return Err(ApiError::invalid("Invalid project-relative artifact path"));
        }
        path.push(part);
        let metadata = tokio::fs::symlink_metadata(&path).await.map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                ApiError::missing()
            } else {
                ApiError::internal(error)
            }
        })?;
        if metadata.is_symlink() || (!metadata.is_dir() && !metadata.is_file()) {
            return Err(ApiError::missing());
        }
    }
    Ok(path)
}

async fn download_artifact(
    State(app): State<Arc<App>>,
    RoutePath((id, relative)): RoutePath<(Uuid, String)>,
) -> HttpResult<Response> {
    let root = project_dir(&app, id).await?;
    if !uploads::visible(&app, id, &relative).await? {
        return Err(ApiError::missing());
    }
    uploads::verify_contents(&app, id, &relative).await?;
    let path = artifact_path(&root, &relative).await?;
    let file = tokio::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .await
        .map_err(ApiError::internal)?;
    let metadata = file.metadata().await.map_err(ApiError::internal)?;
    if !metadata.is_file() {
        return Err(ApiError::missing());
    }
    let stream = tokio_util::io::ReaderStream::new(file);
    Ok(Response::builder()
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CONTENT_DISPOSITION, "attachment")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .header(header::CONTENT_LENGTH, metadata.len())
        .body(Body::from_stream(stream))
        .expect("valid download headers"))
}

fn valid_source_name(name: &str) -> bool {
    !name.starts_with('.')
        && (1..=128).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
        && matches!(
            Path::new(name)
                .extension()
                .and_then(|extension| extension.to_str()),
            Some("jsonl" | "csv" | "txt" | "parquet")
        )
}

async fn audit(
    db: &mut PgConnection,
    action: &str,
    project: Option<Uuid>,
    job: Option<Uuid>,
) -> Result<(), sqlx::Error> {
    sqlx::query("INSERT INTO audit_log (action, project_id, job_id) VALUES ($1, $2, $3)")
        .bind(action)
        .bind(project)
        .bind(job)
        .execute(db)
        .await?;
    Ok(())
}

async fn list_jobs(
    State(app): State<Arc<App>>,
    RoutePath(project): RoutePath<Uuid>,
) -> HttpResult<Json<Vec<Job>>> {
    project_dir(&app, project).await?;
    Ok(Json(
        sqlx::query_as::<_, Job>(&format!(
            "SELECT {JOB_COLUMNS} FROM jobs WHERE project_id = $1 ORDER BY created_at DESC, id"
        ))
        .bind(project)
        .fetch_all(&app.db)
        .await?,
    ))
}

async fn create_job(
    State(app): State<Arc<App>>,
    RoutePath(project): RoutePath<Uuid>,
    payload: std::result::Result<Json<NewJob>, axum::extract::rejection::JsonRejection>,
) -> HttpResult<(StatusCode, Json<Job>)> {
    let Json(payload) = payload.map_err(|error| ApiError::invalid(error.body_text()))?;
    validate_job_threads(&app, payload.threads)?;
    if matches!(
        payload.operation,
        Operation::TrainDistributedRank
            | Operation::ValidateSource
            | Operation::CleanupDatasetSpools
    ) {
        return Err(ApiError::invalid(
            "Internal worker operations require their managed runtime workflow",
        ));
    }
    if !payload.spec.is_object() {
        return Err(ApiError::invalid("Job spec must be an object"));
    }
    project_dir(&app, project).await?;
    if payload.operation == Operation::PrepareDataset {
        validate_managed_sources(&app, project, &payload.spec).await?;
    }
    let mut tx = app.db.begin().await?;
    reserve_queue(&app, &mut tx).await?;
    let job = insert_job(
        &mut tx,
        project,
        payload.operation,
        payload.threads,
        payload.spec,
    )
    .await?;
    audit(&mut tx, "job.queue", Some(project), Some(job.id)).await?;
    tx.commit().await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn validate_managed_sources(app: &App, project: Uuid, spec: &Value) -> HttpResult<()> {
    if let Some(sources) = spec.get("sources").and_then(Value::as_array) {
        for source in sources {
            let Some(source) = source.as_str() else {
                return Err(ApiError::invalid("Source paths must be strings"));
            };
            if source.starts_with("sources/") {
                if !uploads::visible(app, project, source).await? {
                    return Err(ApiError::invalid(
                        "Source upload is not ready; retry or inspect upload recovery",
                    ));
                }
                uploads::verify_contents(app, project, source).await?;
            }
        }
    }
    Ok(())
}

fn validate_job_threads(app: &App, threads: i32) -> HttpResult<()> {
    if threads < 1 || threads as usize > app.settings.max_threads_per_job {
        return Err(ApiError::invalid("Requested threads exceed the job limit"));
    }
    Ok(())
}

async fn insert_job(
    db: &mut PgConnection,
    project: Uuid,
    operation: Operation,
    threads: i32,
    spec: Value,
) -> Result<Job, sqlx::Error> {
    sqlx::query_as::<_, Job>(&format!(
        "INSERT INTO jobs (id, project_id, operation, threads, spec)
         VALUES ($1, $2, $3, $4, $5) RETURNING {JOB_COLUMNS}"
    ))
    .bind(Uuid::new_v4())
    .bind(project)
    .bind(operation.as_str())
    .bind(threads)
    .bind(spec)
    .fetch_one(db)
    .await
}

async fn load_job(app: &App, id: Uuid) -> HttpResult<Job> {
    sqlx::query_as::<_, Job>(&format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = $1"))
        .bind(id)
        .fetch_optional(&app.db)
        .await?
        .ok_or_else(ApiError::missing)
}

async fn get_job(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<Uuid>,
) -> HttpResult<Json<Job>> {
    Ok(Json(load_job(&app, id).await?))
}

async fn list_events(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<Uuid>,
    Query(cursor): Query<EventCursor>,
) -> HttpResult<Json<Vec<JobEvent>>> {
    if cursor.after < 0 {
        return Err(ApiError::invalid("Event cursor must be nonnegative"));
    }
    load_job(&app, id).await?;
    Ok(Json(
        sqlx::query_as::<_, JobEvent>(
            "SELECT id, data, created_at FROM job_events
             WHERE job_id = $1 AND id > $2 ORDER BY id LIMIT 200",
        )
        .bind(id)
        .bind(cursor.after)
        .fetch_all(&app.db)
        .await?,
    ))
}

async fn cancel_job(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<Uuid>,
) -> HttpResult<Json<Job>> {
    let mut tx = app.db.begin().await?;
    let job = sqlx::query_as::<_, Job>(&format!(
        "UPDATE jobs SET cancel_requested = true, updated_at = now(),
         state = CASE WHEN state = 'queued' THEN 'canceled' ELSE state END
         WHERE id = $1 AND state IN ('queued', 'running') RETURNING {JOB_COLUMNS}"
    ))
    .bind(id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(job) = job else {
        load_job(&app, id).await?;
        return Err(ApiError::conflict(
            "Only queued or running jobs can be canceled",
        ));
    };
    audit(&mut tx, "job.cancel", Some(job.project_id), Some(id)).await?;
    tx.commit().await?;
    Ok(Json(job))
}

async fn resume_job(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<Uuid>,
) -> HttpResult<Json<Job>> {
    let mut tx = app.db.begin().await?;
    // Admission lock precedes the row lock in every queue-writing path.
    sqlx::query("SELECT pg_advisory_xact_lock($1)")
        .bind(LOCK_KEY + 1)
        .execute(&mut *tx)
        .await?;
    let current = sqlx::query_as::<_, Job>(&format!(
        "SELECT {JOB_COLUMNS} FROM jobs WHERE id = $1 FOR UPDATE"
    ))
    .bind(id)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(ApiError::missing)?;
    validate_job_threads(&app, current.threads)?;
    if current.operation == "train"
        && matches!(current.state.as_str(), "queued" | "running")
        && current.spec.get("resume").and_then(Value::as_bool) == Some(true)
    {
        tx.commit().await?;
        return Ok(Json(current));
    }
    if current.operation != "train"
        || !matches!(
            current.state.as_str(),
            "failed" | "canceled" | "interrupted"
        )
    {
        return Err(ApiError::conflict(
            "Only failed, canceled, or interrupted training can be resumed",
        ));
    }
    reserve_queue(&app, &mut tx).await?;
    if !recoverable_run_exists(
        &app.workspace.join(current.project_id.to_string()),
        &current.spec,
    ) {
        return Err(ApiError::invalid(
            "Resume requires published run metadata and a checkpoint; inspect the run before retrying",
        ));
    }
    let job = sqlx::query_as::<_, Job>(&format!(
        "UPDATE jobs SET state = 'queued', cancel_requested = false, progress = NULL, result = NULL,
         error = NULL, updated_at = now(), spec = spec || jsonb_build_object('resume', true)
         WHERE id = $1 AND operation = 'train' AND state IN ('failed', 'canceled', 'interrupted')
         RETURNING {JOB_COLUMNS}"
    ))
    .bind(id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(job) = job else {
        load_job(&app, id).await?;
        return Err(ApiError::conflict(
            "Only failed, canceled, or interrupted training can be resumed",
        ));
    };
    audit(&mut tx, "job.resume", Some(job.project_id), Some(id)).await?;
    tx.commit().await?;
    Ok(Json(job))
}

struct Running {
    threads: usize,
    stop: CancellationToken,
    _permit: ResourcePermit,
}

struct Finished {
    id: Uuid,
    result: Result<Value>,
}

async fn recover_jobs(app: &App) -> Result<()> {
    let mut tx = app.db.begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock($1)")
        .bind(LOCK_KEY + 1)
        .execute(&mut *tx)
        .await?;
    let mut queue_space = app.settings.max_queued_jobs.saturating_sub(
        sqlx::query_scalar::<_, i64>("SELECT count(*) FROM jobs WHERE state='queued'")
            .fetch_one(&mut *tx)
            .await? as usize,
    );
    let stale = sqlx::query_as::<_, (Uuid, Uuid, String, bool, i32, i32, Value)>(
        "SELECT id, project_id, operation, cancel_requested, attempts, threads, spec
         FROM jobs WHERE state = 'running' FOR UPDATE",
    )
    .fetch_all(&mut *tx)
    .await?;
    for (id, project, operation, canceled, attempts, threads, mut spec) in stale {
        let (state, action, error) = if canceled {
            ("canceled", "job.canceled", None)
        } else if operation == "train"
            && attempts < 3
            && queue_space > 0
            && threads as usize <= app.settings.max_threads_per_job
            && recoverable_run_exists(&app.workspace.join(project.to_string()), &spec)
        {
            spec["resume"] = Value::Bool(true);
            queue_space -= 1;
            ("queued", "job.recover", None)
        } else {
            (
                "interrupted",
                "job.interrupted",
                Some(
                    "Previous service stopped; recovery requires a valid checkpoint, compatible resource limits and available queue capacity (automatic retry limit: 3)",
                ),
            )
        };
        sqlx::query(
            "UPDATE jobs SET state = $2, error = $3, spec = $4, updated_at = now() WHERE id = $1",
        )
        .bind(id)
        .bind(state)
        .bind(error)
        .bind(spec)
        .execute(&mut *tx)
        .await?;
        audit(&mut tx, action, Some(project), Some(id)).await?;
    }
    tx.commit().await?;
    reconcile_queued(app).await?;
    Ok(())
}

async fn schedule(app: Arc<App>, lease: &mut PgConnection, stop: CancellationToken) -> Result<()> {
    tokio::select! {
        biased;
        _ = stop.cancelled() => return Ok(()),
        result = app.database_deadline(recover_jobs(&app)) => {
            result.context("Database job recovery exceeded the application deadline")??;
        }
    }

    let (send, mut events) = mpsc::channel::<(Uuid, Value)>(EVENT_CAPACITY);
    let mut running: HashMap<Uuid, Running> = HashMap::new();
    let mut children = JoinSet::new();
    let mut finished_jobs = Vec::with_capacity(app.settings.max_jobs);
    let mut tick = tokio::time::interval(Duration::from_millis(300));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut upload_recovery = tokio::time::Instant::now();
    // Observe shutdown even while an awaited database call is blocked. A
    // server-side statement_timeout cannot run inside a stopped PG backend.
    let outcome: Result<()> = tokio::select! {
    biased;
    _ = stop.cancelled() => Ok(()),
    result = async {
    loop {
        tokio::select! {
            biased;
            _ = stop.cancelled() => break Ok(()),
            _ = tick.tick() => {
                app.database_deadline(sqlx::query("SELECT 1").execute(&mut *lease))
                    .await.context("scheduler database lease check timed out")?.context("lost scheduler database lease")?;
                app.database_deadline(reconcile_queued(&app)).await
                    .context("Database queue reconciliation exceeded the application deadline")??;
                if upload_recovery.elapsed() >= Duration::from_secs(5) {
                    uploads::recover(&app, false).await?;
                    upload_recovery = tokio::time::Instant::now();
                }
                let cancellations = app.database_deadline(sqlx::query_scalar::<_, Uuid>(
                    "SELECT id FROM jobs WHERE state = 'running' AND cancel_requested",
                ).fetch_all(&app.db)).await
                    .context("Database cancellation lookup exceeded the application deadline")??;
                for id in cancellations {
                    if let Some(active) = running.get(&id) {
                        active.stop.cancel();
                    }
                }
                let used_threads = running.values().map(|job| job.threads).sum::<usize>();
                let mut capacity = app.thread_budget.saturating_sub(used_threads);
                let memory_slots = app.settings.memory_budget_bytes / app.settings.worker_memory_reservation_bytes;
                while running.len() < app.settings.max_jobs && (running.len() as u64) < memory_slots && capacity > 0 {
                    // Reservations cap simultaneous jobs. Recheck actual host
                    // headroom too, since other processes can consume RAM.
                    if hardware::profile()?.memory_available_bytes < app.settings.worker_memory_reservation_bytes {
                        break;
                    }
                    let Some((job, permit)) = app.database_deadline(claim_job(&app, capacity, app.settings.max_threads_per_job))
                        .await.context("Database job admission exceeded the application deadline")?? else {
                        break;
                    };
                    let id = job.id;
                    let threads = job.threads as usize;
                    let cancellation = CancellationToken::new();
                    let child_cancel = cancellation.clone();
                    let app = app.clone();
                    let sender = send.clone();
                    children.spawn(async move {
                        Finished {
                            id,
                            result: run_job(&app, job, child_cancel, sender).await,
                        }
                    });
                    running.insert(id, Running { threads, stop: cancellation, _permit:permit });
                    capacity -= threads;
                }
            }
            Some((id, progress)) = events.recv() => {
                app.database_deadline(record_progress(&app.db, id, &progress)).await
                    .context("Database progress persistence exceeded the application deadline")??;
            }
            Some(value) = children.join_next(), if !children.is_empty() => {
                let finished = value.context("worker supervisor failed")?;
                let id = finished.id;
                // Keep a completed publication outside the cancelable loop
                // future until its final-state transaction is acknowledged.
                finished_jobs.push(finished);
                while let Ok((id, progress)) = events.try_recv() {
                    app.database_deadline(record_progress(&app.db, id, &progress)).await
                        .context("Database progress persistence exceeded the application deadline")??;
                }
                running.remove(&id);
                app.database_deadline(finish_job(&app.db, finished_jobs.last().expect("finished job retained"), false)).await
                    .context("Database job completion exceeded the application deadline")??;
                finished_jobs.pop();
            }
        }
    }
    } => result,
    };

    // Losing the DB lease is fail-stop: terminate and reap every managed worker
    // before releasing the workspace lock. A restart reconciles persisted
    // running rows, including an uncertain final database write.
    stop.cancel();
    for active in running.values() {
        active.stop.cancel();
    }
    while let Some(value) = children.join_next().await {
        let finished = match value {
            Ok(finished) => finished,
            Err(error) => {
                eprintln!("Worker supervisor failed during shutdown: {error}");
                continue;
            }
        };
        finished_jobs.push(finished);
    }
    // Reap every worker before attempting further database I/O, then give the
    // whole final-state flush one budget rather than a timeout per buffered
    // frame. Uncertain commits are reconciled from durable state at restart.
    let flush = async {
        while let Ok((id, progress)) = events.try_recv() {
            record_progress(&app.db, id, &progress).await?;
        }
        for finished in &finished_jobs {
            finish_job(&app.db, finished, true).await?;
        }
        Ok::<_, anyhow::Error>(())
    };
    let budget =
        SHUTDOWN_DATABASE_TIMEOUT.min(Duration::from_secs(app.settings.database_timeout_seconds));
    match tokio::time::timeout(budget, flush).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => eprintln!("Final job persistence deferred until recovery: {error}"),
        Err(_) => eprintln!(
            "Final job persistence deadline exceeded; restart will reconcile durable state"
        ),
    }
    outcome
}

async fn reconcile_queued(app: &App) -> Result<()> {
    let mut tx = app.db.begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock($1)")
        .bind(LOCK_KEY + 1)
        .execute(&mut *tx)
        .await?;
    let invalid=sqlx::query_as::<_, (Uuid,Uuid)>(
        "UPDATE jobs SET state='failed',error=CASE WHEN threads>$1
          THEN 'Requested threads exceed the current runtime job limit; reduce the request or restore capacity before resuming'
          ELSE 'Queue wait deadline exceeded; inspect resource availability and resubmit or resume' END,updated_at=now()
         WHERE state='queued' AND (threads>$1 OR updated_at < now()-make_interval(secs=>$2)) RETURNING id,project_id"
    ).bind(app.settings.max_threads_per_job.min(app.thread_budget) as i32)
        .bind(app.settings.max_queue_wait_seconds as f64).fetch_all(&mut *tx).await?;
    for (id, project) in invalid {
        audit(&mut tx, "job.admission_failed", Some(project), Some(id)).await?;
    }
    // Old releases had no queue bound. Preserve the records and make overflow
    // actionable instead of loading an unbounded historical queue.
    let overflow=sqlx::query_as::<_,(Uuid,Uuid)>(
        "UPDATE jobs SET state='failed',error='Historical queue exceeds configured capacity; resubmit after capacity becomes available',updated_at=now()
         WHERE id IN(SELECT id FROM jobs WHERE state='queued' ORDER BY created_at,id OFFSET $1) RETURNING id,project_id"
    ).bind(app.settings.max_queued_jobs as i64).fetch_all(&mut *tx).await?;
    for (id, project) in overflow {
        audit(&mut tx, "job.admission_failed", Some(project), Some(id)).await?;
    }
    tx.commit().await?;
    Ok(())
}

fn recoverable_run_exists(project: &Path, spec: &Value) -> bool {
    let Some(output) = spec.get("output").and_then(Value::as_str) else {
        return false;
    };
    let mut path = project.to_owned();
    if !std::fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.is_dir()) {
        return false;
    }
    for component in Path::new(output).components() {
        let std::path::Component::Normal(component) = component else {
            return false;
        };
        path.push(component);
        if !std::fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.is_dir()) {
            return false;
        }
    }
    path != project
        && std::fs::symlink_metadata(path.join("run.json")).is_ok_and(|metadata| metadata.is_file())
        && std::fs::symlink_metadata(path.join("checkpoints"))
            .is_ok_and(|metadata| metadata.is_dir())
        && std::fs::read_dir(path.join("checkpoints")).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.len() == 13
                    && name.starts_with("step-")
                    && name[5..].bytes().all(|byte| byte.is_ascii_digit())
                    && entry.file_type().is_ok_and(|kind| kind.is_dir())
                    && std::fs::symlink_metadata(entry.path().join("manifest.json"))
                        .is_ok_and(|metadata| metadata.is_file())
            })
        })
}

async fn claim_job(
    app: &App,
    threads: usize,
    maximum: usize,
) -> Result<Option<(Job, ResourcePermit)>> {
    let mut tx = app.db.begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock($1)")
        .bind(LOCK_KEY + 1)
        .execute(&mut *tx)
        .await?;
    let job = sqlx::query_as::<_, Job>(&format!(
        "UPDATE jobs SET state = 'running', updated_at = now(), attempts = attempts + 1
         WHERE id = (
             SELECT queued.id FROM jobs AS queued
             WHERE queued.state = 'queued' AND queued.threads <= $1
               AND NOT EXISTS (SELECT 1 FROM jobs AS active
                               WHERE active.project_id = queued.project_id AND active.state = 'running')
             ORDER BY queued.created_at, queued.id LIMIT 1 FOR UPDATE SKIP LOCKED
         )
         RETURNING {JOB_COLUMNS}"
    ))
    .bind(threads.min(maximum).min(i32::MAX as usize) as i32)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(job) = job else {
        return Ok(None);
    };
    let Some(permit) = reserve_worker(app, job.threads as usize) else {
        return Ok(None);
    };
    audit(&mut tx, "job.start", Some(job.project_id), Some(job.id)).await?;
    tx.commit().await?;
    Ok(Some((job, permit)))
}

async fn run_job(
    app: &App,
    job: Job,
    cancellation: CancellationToken,
    send: mpsc::Sender<(Uuid, Value)>,
) -> Result<Value> {
    let operation: Operation = serde_json::from_value(Value::String(job.operation))
        .context("Stored job operation is invalid")?;
    if operation == Operation::PrepareDataset {
        tokio::select! {
        biased;
        _ = cancellation.cancelled() => anyhow::bail!("Canceled before worker dispatch"),
        result = validate_managed_sources(app, job.project_id, &job.spec) => result
            .map_err(|error| anyhow::anyhow!(error.message))?,
        }
    }
    let workspace = app.workspace.join(job.project_id.to_string());
    ensure!(
        tokio::fs::symlink_metadata(&workspace).await?.is_dir(),
        "Project directory is unavailable"
    );
    worker::run_with_timeouts(
        &app.worker,
        worker::Request {
            operation,
            workspace,
            threads: job.threads as usize,
            spec: job.spec,
        },
        cancellation,
        app.worker_timeouts,
        |data| {
            let _ = send.try_send((job.id, data));
        },
    )
    .await
}

async fn record_progress(db: &PgPool, id: Uuid, data: &Value) -> Result<()> {
    let mut tx = db.begin().await?;
    let changed = sqlx::query(
        "UPDATE jobs SET progress = $2, updated_at = now() WHERE id = $1 AND state = 'running'",
    )
    .bind(id)
    .bind(data)
    .execute(&mut *tx)
    .await?;
    if changed.rows_affected() > 0 {
        sqlx::query("INSERT INTO job_events (job_id, data) VALUES ($1, $2)")
            .bind(id)
            .bind(data)
            .execute(&mut *tx)
            .await?;
    }
    tx.commit().await?;
    Ok(())
}

async fn finish_job(db: &PgPool, finished: &Finished, stopping: bool) -> Result<()> {
    let (state, result, error) = match &finished.result {
        Ok(result) => ("succeeded", Some(result.clone()), None),
        Err(_error) if stopping => ("interrupted", None, Some("Service stopped".to_owned())),
        Err(error) => (
            "failed",
            None,
            Some(error.to_string().chars().take(4096).collect()),
        ),
    };
    let mut tx = db.begin().await?;
    let changed = sqlx::query_as::<_, (Uuid, String)>(
        "UPDATE jobs SET
         state = CASE WHEN cancel_requested AND $2 <> 'succeeded' THEN 'canceled' ELSE $2 END,
         result = $3,
         error = CASE WHEN cancel_requested THEN NULL ELSE $4 END,
         updated_at = now() WHERE id = $1 AND state = 'running' RETURNING project_id, state",
    )
    .bind(finished.id)
    .bind(state)
    .bind(result)
    .bind(error)
    .fetch_optional(&mut *tx)
    .await?;
    let Some((project, state)) = changed else {
        // A deadline can hide a successful COMMIT acknowledgement. A retry
        // must not overwrite the durable terminal state or duplicate its audit.
        return Ok(());
    };
    audit(
        &mut tx,
        &format!("job.{state}"),
        Some(project),
        Some(finished.id),
    )
    .await?;
    tx.commit().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_safe_source_names_are_accepted() {
        for name in [
            "corpus.jsonl",
            "wiki-1.csv",
            "notes.txt",
            "_sentences.parquet",
        ] {
            assert!(valid_source_name(name), "{name}");
        }
        for name in [
            "../file.txt",
            "x/y.txt",
            "x\\y.txt",
            ".hidden.txt",
            "x.exe",
            "a b.txt",
        ] {
            assert!(!valid_source_name(name), "{name}");
        }
    }

    #[test]
    fn artifact_scan_ignores_symlinks_and_private_staging_files() -> Result<()> {
        let root = tempfile::tempdir()?;
        let outside = tempfile::tempdir()?;
        std::fs::write(outside.path().join("secret"), "classified")?;
        std::os::unix::fs::symlink(outside.path(), root.path().join("external"))?;
        std::fs::write(root.path().join(".upload-temp"), "draft")?;
        std::fs::create_dir(root.path().join("models"))?;
        std::fs::write(root.path().join("models/config.json"), "{}")?;
        let mut artifacts = Vec::new();
        scan_artifacts(root.path(), root.path(), 8, &mut artifacts)?;
        assert_eq!(
            artifacts
                .into_iter()
                .map(|entry| entry.path)
                .collect::<Vec<_>>(),
            ["models", "models/config.json"]
        );
        Ok(())
    }

    #[test]
    fn token_file_rejects_permissive_mode_and_symlink() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let token = dir.path().join("token");
        let link = dir.path().join("link");
        std::fs::write(&token, "abcdefghijklmnopqrstuvwxyz012345\n")?;
        std::fs::set_permissions(&token, std::fs::Permissions::from_mode(0o644))?;
        assert!(read_token_digest(&token).is_err());
        std::fs::set_permissions(&token, std::fs::Permissions::from_mode(0o600))?;
        assert!(read_token_digest(&token).is_ok());
        std::os::unix::fs::symlink(&token, &link)?;
        assert!(read_token_digest(&link).is_err());
        Ok(())
    }
}
