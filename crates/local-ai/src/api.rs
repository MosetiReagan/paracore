mod db;
mod deployments;

use std::{
    collections::HashMap,
    io,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path as RoutePath, Query, Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post, put},
};
use clap::Args;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use time::OffsetDateTime;
use tokio::{io::AsyncWriteExt, sync::mpsc, task::JoinSet};
use tower_http::services::{ServeDir, ServeFile};
use uuid::Uuid;

use self::db::{self as sqlx, FromRow, PgConnection, PgPool, PgPoolOptions, PgRow, Row};

use crate::{
    hardware,
    worker::{self, CancellationToken, Operation, WorkerConfig},
};

const LOCK_KEY: i64 = 0x4c4f_4341_4c41_4931;
const EVENT_CAPACITY: usize = 256;
const JOB_COLUMNS: &str = "id, project_id, operation, threads, spec, state, progress, result, error, created_at, updated_at";

#[derive(Args, Clone)]
pub struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1:8020")]
    pub bind: SocketAddr,
    #[arg(long)]
    pub workspace: PathBuf,
    #[arg(long, env = "LOCAL_AI_TOKEN_FILE")]
    pub token_file: PathBuf,
    #[arg(long, env = "LOCAL_AI_PYTHON", default_value = "python3")]
    pub python: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub max_jobs: usize,
    #[arg(long)]
    pub max_threads_per_job: Option<usize>,
    #[arg(long)]
    pub worker_memory_limit_bytes: Option<u64>,
    #[arg(long, default_value_t = 256 * 1024 * 1024)]
    pub max_upload_bytes: usize,
    #[arg(long, env = "LOCAL_AI_DASHBOARD")]
    pub dashboard: Option<PathBuf>,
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
    max_threads_per_job: usize,
    max_upload_bytes: usize,
    remote_access: bool,
    database: &'static str,
}

struct App {
    db: PgPool,
    workspace: PathBuf,
    token_digest: [u8; 32],
    settings: Settings,
    thread_budget: usize,
    worker: WorkerConfig,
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
        args.max_upload_bytes > 0,
        "--max-upload-bytes must be positive"
    );
    let profile = hardware::profile()?;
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
        .context("Another Local AI service owns this workspace")?;
    let workspace_path = workspace.to_str().context("Workspace path must be UTF-8")?;
    let project_root = workspace.join("projects");
    ensure_private_directory(&workspace)?;
    ensure_directory(&project_root).context("initialize project root")?;
    ensure_private_directory(&project_root)?;

    let database_url = std::env::var("DATABASE_URL").context("DATABASE_URL is required")?;
    let db = PgPoolOptions::new()
        .max_connections(10)
        .connect(&database_url)
        .await
        .context("connect to PostgreSQL")?;
    let mut owner = db.acquire().await?;
    let acquired = sqlx::query_scalar::<_, bool>("SELECT pg_try_advisory_lock($1)")
        .bind(LOCK_KEY)
        .fetch_one(&mut *owner)
        .await?;
    ensure!(acquired, "A Local AI service already owns this database");
    sqlx::migrations().run(&mut *owner).await?;
    sqlx::query("INSERT INTO instance_workspace (path) VALUES ($1) ON CONFLICT DO NOTHING")
        .bind(workspace_path)
        .execute(&mut *owner)
        .await?;
    let bound_workspace = sqlx::query_scalar::<_, String>("SELECT path FROM instance_workspace")
        .fetch_one(&mut *owner)
        .await?;
    ensure!(
        bound_workspace == workspace_path,
        "Database is bound to a different workspace"
    );
    let app = Arc::new(App {
        db,
        workspace: project_root,
        token_digest,
        settings: Settings {
            max_jobs: args.max_jobs,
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
    });

    let stop = CancellationToken::new();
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
        .route("/settings", get(get_settings))
        .route("/projects", get(list_projects).post(create_project))
        .route("/projects/{id}/artifacts", get(list_artifacts))
        .route("/projects/{id}/sources/{filename}", put(upload_source))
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
        .layer(middleware::from_fn_with_state(app.clone(), authenticate));
    let router = Router::new()
        .route(
            "/healthz",
            get(|| async { Json(json!({ "status": "ok" })) }),
        )
        .nest("/api/v1", api)
        .with_state(app);
    if let Some(directory) = dashboard {
        let index = directory.join("index.html");
        router.fallback_service(ServeDir::new(directory).not_found_service(ServeFile::new(index)))
    } else {
        router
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

async fn get_settings(State(app): State<Arc<App>>) -> Json<Settings> {
    Json(app.settings.clone())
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
    let exists =
        sqlx::query_scalar::<_, bool>("SELECT EXISTS (SELECT 1 FROM projects WHERE id = $1)")
            .bind(id)
            .fetch_one(&app.db)
            .await?;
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
    Ok(Json(artifacts))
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

async fn upload_source(
    State(app): State<Arc<App>>,
    RoutePath((id, filename)): RoutePath<(Uuid, String)>,
    body: Body,
) -> HttpResult<(StatusCode, Json<Artifact>)> {
    if !valid_source_name(&filename) {
        return Err(ApiError::invalid(
            "Use a plain .jsonl, .csv, .txt, or .parquet filename",
        ));
    }
    let sources = project_dir(&app, id).await?.join("sources");
    ensure_directory(&sources).map_err(ApiError::internal)?;
    let temporary = tempfile::Builder::new()
        .prefix(".upload-")
        .tempfile_in(&sources)
        .map_err(ApiError::internal)?;
    let mut file = tokio::fs::File::from_std(temporary.reopen().map_err(ApiError::internal)?);
    let mut body = body.into_data_stream();
    let mut size = 0usize;
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|_| ApiError::invalid("Upload was interrupted"))?;
        size = size.saturating_add(chunk.len());
        if size > app.settings.max_upload_bytes {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Upload limit exceeded",
            ));
        }
        file.write_all(&chunk).await.map_err(ApiError::internal)?;
    }
    file.sync_all().await.map_err(ApiError::internal)?;
    drop(file);
    temporary
        .persist_noclobber(sources.join(&filename))
        .map_err(|error| {
            if error.error.kind() == io::ErrorKind::AlreadyExists {
                ApiError::conflict("A source with that filename already exists")
            } else {
                ApiError::internal(error.error)
            }
        })?;
    std::fs::File::open(&sources)
        .and_then(|file| file.sync_all())
        .map_err(ApiError::internal)?;
    let mut tx = app.db.begin().await?;
    audit(&mut tx, "source.upload", Some(id), None).await?;
    tx.commit().await?;
    Ok((
        StatusCode::CREATED,
        Json(Artifact {
            path: format!("sources/{filename}"),
            kind: "file",
            bytes: size as u64,
        }),
    ))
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
    if payload.operation.as_str() == "train_distributed_rank" {
        return Err(ApiError::invalid(
            "Distributed ranks require the local coordinator",
        ));
    }
    if !payload.spec.is_object() {
        return Err(ApiError::invalid("Job spec must be an object"));
    }
    project_dir(&app, project).await?;
    let mut tx = app.db.begin().await?;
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
}

struct Finished {
    id: Uuid,
    result: Result<Value>,
}

async fn schedule(app: Arc<App>, lease: &mut PgConnection, stop: CancellationToken) -> Result<()> {
    let mut tx = app.db.begin().await?;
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
            && threads as usize <= app.settings.max_threads_per_job
            && recoverable_run_exists(&app.workspace.join(project.to_string()), &spec)
        {
            spec["resume"] = Value::Bool(true);
            ("queued", "job.recover", None)
        } else {
            (
                "interrupted",
                "job.interrupted",
                Some("Previous service stopped"),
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

    let (send, mut events) = mpsc::channel::<(Uuid, Value)>(EVENT_CAPACITY);
    let mut running: HashMap<Uuid, Running> = HashMap::new();
    let mut children = JoinSet::new();
    let mut tick = tokio::time::interval(Duration::from_millis(300));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            _ = stop.cancelled() => break,
            _ = tick.tick() => {
                sqlx::query("SELECT 1").execute(&mut *lease).await.context("lost scheduler database lease")?;
                let cancellations = sqlx::query_scalar::<_, Uuid>(
                    "SELECT id FROM jobs WHERE state = 'running' AND cancel_requested",
                ).fetch_all(&app.db).await?;
                for id in cancellations {
                    if let Some(active) = running.get(&id) {
                        active.stop.cancel();
                    }
                }
                let used_threads = running.values().map(|job| job.threads).sum::<usize>();
                let mut capacity = app.thread_budget.saturating_sub(used_threads);
                while running.len() < app.settings.max_jobs && capacity > 0 {
                    let Some(job) = claim_job(&app.db, capacity, app.settings.max_threads_per_job).await? else {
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
                    running.insert(id, Running { threads, stop: cancellation });
                    capacity -= threads;
                }
            }
            Some((id, progress)) = events.recv() => {
                record_progress(&app.db, id, &progress).await?;
            }
            Some(value) = children.join_next(), if !children.is_empty() => {
                let finished = value.context("worker supervisor failed")?;
                while let Ok((id, progress)) = events.try_recv() {
                    record_progress(&app.db, id, &progress).await?;
                }
                running.remove(&finished.id);
                finish_job(&app.db, finished, false).await?;
            }
        }
    }

    for active in running.values() {
        active.stop.cancel();
    }
    while let Some(value) = children.join_next().await {
        let finished = value.context("worker supervisor failed during shutdown")?;
        while let Ok((id, progress)) = events.try_recv() {
            record_progress(&app.db, id, &progress).await?;
        }
        finish_job(&app.db, finished, true).await?;
    }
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
}

async fn claim_job(db: &PgPool, threads: usize, maximum: usize) -> Result<Option<Job>> {
    let mut tx = db.begin().await?;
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
    if let Some(job) = &job {
        audit(&mut tx, "job.start", Some(job.project_id), Some(job.id)).await?;
    }
    tx.commit().await?;
    Ok(job)
}

async fn run_job(
    app: &App,
    job: Job,
    cancellation: CancellationToken,
    send: mpsc::Sender<(Uuid, Value)>,
) -> Result<Value> {
    let operation: Operation = serde_json::from_value(Value::String(job.operation))
        .context("Stored job operation is invalid")?;
    let workspace = app.workspace.join(job.project_id.to_string());
    ensure!(
        tokio::fs::symlink_metadata(&workspace).await?.is_dir(),
        "Project directory is unavailable"
    );
    worker::run(
        &app.worker,
        worker::Request {
            operation,
            workspace,
            threads: job.threads as usize,
            spec: job.spec,
        },
        cancellation,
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

async fn finish_job(db: &PgPool, finished: Finished, stopping: bool) -> Result<()> {
    let (state, result, error) = match finished.result {
        Ok(result) => ("succeeded", Some(result), None),
        Err(_error) if stopping => ("interrupted", None, Some("Service stopped".to_owned())),
        Err(error) => (
            "failed",
            None,
            Some(error.to_string().chars().take(4096).collect()),
        ),
    };
    let mut tx = db.begin().await?;
    let (project, state) = sqlx::query_as::<_, (Uuid, String)>(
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
    .fetch_one(&mut *tx)
    .await?;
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
