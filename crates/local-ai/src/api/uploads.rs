//! Recoverable uploads. PostgreSQL `ready` is the publication boundary; a
//! filesystem name alone never constitutes a registered source.
use super::*;
use futures_util::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const COLUMNS: &str =
    "id, project_id, filename, staging_name, state, bytes, sha256, idempotency_digest";

#[derive(Debug)]
struct Upload {
    id: Uuid,
    project: Uuid,
    filename: String,
    staging: String,
    state: String,
    bytes: Option<i64>,
    sha256: Option<String>,
    idempotency: Option<String>,
}

impl FromRow<'_, PgRow> for Upload {
    fn from_row(row: &PgRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: row.try_get("id")?,
            project: row.try_get("project_id")?,
            filename: row.try_get("filename")?,
            staging: row.try_get("staging_name")?,
            state: row.try_get("state")?,
            bytes: row.try_get("bytes")?,
            sha256: row.try_get("sha256")?,
            idempotency: row.try_get("idempotency_digest")?,
        })
    }
}

async fn audit_upload(
    db: &mut PgConnection,
    action: &str,
    upload: &Upload,
    state: &str,
    bytes: Option<i64>,
    sha256: Option<&str>,
) -> Result<(), sqlx::Error> {
    sqlx::query("INSERT INTO audit_log(action,project_id,details) VALUES($1,$2,$3)")
        .bind(action)
        .bind(upload.project)
        .bind(json!({"upload_id":upload.id,"filename":upload.filename,
            "state":state,"bytes":bytes,"sha256":sha256}))
        .execute(db)
        .await?;
    Ok(())
}

struct ActiveUpload {
    app: Arc<App>,
    id: Uuid,
}

impl ActiveUpload {
    fn new(app: Arc<App>, id: Uuid) -> Self {
        app.active_uploads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(id);
        Self { app, id }
    }
}

impl Drop for ActiveUpload {
    fn drop(&mut self) {
        self.app
            .active_uploads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(&self.id);
    }
}

pub(super) async fn list(
    State(app): State<Arc<App>>,
    RoutePath(project): RoutePath<Uuid>,
) -> HttpResult<Json<Vec<Value>>> {
    project_dir(&app, project).await?;
    let rows=sqlx::query("SELECT id,filename,state,bytes,sha256,error FROM source_uploads WHERE project_id=$1 ORDER BY created_at,id")
        .bind(project).fetch_all(&app.db).await?;
    let mut result = Vec::with_capacity(rows.len());
    for row in rows {
        result.push(json!({"id":row.try_get::<Uuid,_>("id")?,"filename":row.try_get::<String,_>("filename")?,
            "state":row.try_get::<String,_>("state")?,"bytes":row.try_get::<Option<i64>,_>("bytes")?,
            "sha256":row.try_get::<Option<String>,_>("sha256")?,"error":row.try_get::<Option<String>,_>("error")?}));
    }
    Ok(Json(result))
}

pub(super) async fn visible(app: &App, project: Uuid, relative: &str) -> HttpResult<bool> {
    let Some(filename) = relative.strip_prefix("sources/") else {
        return Ok(true);
    };
    if !valid_source_name(filename) {
        return Ok(false);
    }
    let expected = app.database_deadline(sqlx::query_scalar::<_, i64>(
        "SELECT bytes FROM source_uploads WHERE project_id=$1 AND filename=$2 AND state='ready'",
    )
    .bind(project)
    .bind(filename)
    .fetch_optional(&app.db))
    .await??;
    let Some(bytes) = expected else {
        return Ok(false);
    };
    let path = app
        .workspace
        .join(project.to_string())
        .join("sources")
        .join(filename);
    Ok(tokio::fs::symlink_metadata(path)
        .await
        .is_ok_and(|metadata| metadata.is_file() && metadata.len() == bytes as u64))
}

pub(super) async fn verify_contents(app: &App, project: Uuid, relative: &str) -> HttpResult<()> {
    let Some(filename) = relative.strip_prefix("sources/") else {
        return Ok(());
    };
    if !valid_source_name(filename) {
        return Err(ApiError::missing());
    }
    let expected=app.database_deadline(sqlx::query_as::<_,(i64,String)>(
        "SELECT bytes,sha256 FROM source_uploads WHERE project_id=$1 AND filename=$2 AND state='ready'"
    ).bind(project).bind(filename).fetch_optional(&app.db)).await??.ok_or_else(ApiError::missing)?;
    let path = app
        .workspace
        .join(project.to_string())
        .join("sources")
        .join(filename);
    if digest(&path).await.map_err(ApiError::internal)? != expected {
        return Err(ApiError::conflict(
            "Source integrity verification failed; restore the original source bytes before use",
        ));
    }
    Ok(())
}

pub(super) async fn upload(
    State(app): State<Arc<App>>,
    RoutePath((project, filename)): RoutePath<(Uuid, String)>,
    headers: HeaderMap,
    body: Body,
) -> HttpResult<(StatusCode, Json<Artifact>)> {
    let _upload_slot = app.upload_slots.try_acquire().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Concurrent upload limit reached; retry after another upload finishes",
        )
    })?;
    if !valid_source_name(&filename) {
        return Err(ApiError::invalid(
            "Use a plain .jsonl, .csv, .txt, or .parquet filename",
        ));
    }
    let idempotency = match headers.get("idempotency-key") {
        None => None,
        Some(value) => {
            let value = value
                .to_str()
                .map_err(|_| ApiError::invalid("Invalid Idempotency-Key"))?;
            if !(1..=128).contains(&value.len())
                || !value.bytes().all(|byte| byte.is_ascii_graphic())
            {
                return Err(ApiError::invalid(
                    "Idempotency-Key must contain 1 to 128 printable ASCII characters",
                ));
            }
            Some(format!("{:x}", Sha256::digest(value.as_bytes())))
        }
    };
    let root = project_dir(&app, project).await?;
    let sources = root.join("sources");
    ensure_directory(&sources).map_err(ApiError::internal)?;
    ensure_private_directory(&sources).map_err(ApiError::internal)?;
    sync_directory(&root).map_err(ApiError::internal)?;
    let temporary = tempfile::Builder::new()
        .prefix(".upload-")
        .tempfile_in(&sources)
        .map_err(ApiError::internal)?;
    let staging = temporary
        .path()
        .file_name()
        .expect("stage name")
        .to_str()
        .expect("ASCII stage")
        .to_owned();
    let id = Uuid::new_v4();
    let active = ActiveUpload::new(app.clone(), id);
    let (upload, fresh, original_active) = app.database_deadline(async {
    let mut tx = app.db.begin().await?;
    let upload = sqlx::query_as::<_, Upload>(&format!(
        "INSERT INTO source_uploads (id,project_id,filename,staging_name,state,idempotency_digest)
         VALUES ($1,$2,$3,$4,'receiving',$5)
         ON CONFLICT (project_id,filename) DO UPDATE SET id=EXCLUDED.id, staging_name=EXCLUDED.staging_name,
             state='receiving', bytes=NULL, sha256=NULL, error=NULL,
             idempotency_digest=EXCLUDED.idempotency_digest, updated_at=now()
         WHERE source_uploads.state='failed'
         RETURNING {COLUMNS}"
    )).bind(id).bind(project).bind(&filename).bind(&staging).bind(&idempotency)
        .fetch_optional(&mut *tx).await?;
    let (upload, fresh) = match upload {
        Some(upload) => {
            audit_upload(
                &mut tx,
                "source.upload.begin",
                &upload,
                "receiving",
                None,
                None,
            )
            .await?;
            (upload, true)
        }
        None => {
            let upload = sqlx::query_as::<_, Upload>(&format!(
                "SELECT {COLUMNS} FROM source_uploads WHERE project_id=$1 AND filename=$2 FOR UPDATE"
            )).bind(project).bind(&filename).fetch_one(&mut *tx).await?;
            if upload.state == "receiving" {
                return Err(ApiError::conflict(
                    "An upload for that filename is still receiving; retry after recovery",
                ));
            }
            if upload.state == "ready"
                && (idempotency.is_none() || idempotency != upload.idempotency)
            {
                return Err(ApiError::conflict(
                    "A source with that filename already exists",
                ));
            }
            (upload, false)
        }
    };
    // Protect the original staged row as well while a retry is streamed.
    let original_active = ActiveUpload::new(app.clone(), upload.id);
    tx.commit().await?;
    Ok::<_, ApiError>((upload, fresh, original_active))
    }).await??;
    let mut file = tokio::fs::File::from_std(temporary.reopen().map_err(ApiError::internal)?);
    let receive = async {
        let mut stream = body.into_data_stream();
        let mut size = 0u64;
        let mut digest = Sha256::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| ApiError::invalid("Upload was interrupted"))?;
            size = size.saturating_add(chunk.len() as u64);
            if size > app.settings.max_upload_bytes as u64 {
                return Err(ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Upload limit exceeded",
                ));
            }
            digest.update(&chunk);
            file.write_all(&chunk).await.map_err(ApiError::internal)?;
        }
        if size == 0 {
            return Err(ApiError::invalid("Source must not be empty"));
        }
        file.sync_all().await.map_err(ApiError::internal)?;
        Ok((size, format!("{:x}", digest.finalize())))
    };
    let received = tokio::select! {
        _ = app.shutdown.cancelled()=> Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE,"Service is shutting down; retry upload")),
        value=tokio::time::timeout(Duration::from_secs(app.settings.upload_timeout_seconds),receive)=>value.unwrap_or_else(|_| {
            Err(ApiError::new(StatusCode::REQUEST_TIMEOUT,"Upload deadline exceeded"))
        })
    };
    drop(file);
    let (size, sha256) = match received {
        Ok(value) => value,
        Err(error) => {
            if fresh {
                let _ = fail(
                    &app,
                    &upload,
                    "Upload interrupted, invalid, over limit or timed out",
                )
                .await;
            }
            return Err(error);
        }
    };
    let already_ready = upload.state == "ready";
    if !fresh {
        if upload.bytes != Some(size as i64) || upload.sha256.as_deref() != Some(&sha256) {
            return Err(ApiError::conflict(
                "Retry contents differ from the original upload",
            ));
        }
        if !already_ready {
            finalize(&app, &upload).await?;
        } else {
            verify_contents(&app, project, &format!("sources/{filename}")).await?;
        }
    } else {
        let Some(_worker_permit) = reserve_worker(&app, 1) else {
            fail(
                &app,
                &upload,
                "Source validation capacity unavailable; retry upload",
            )
            .await?;
            return Err(ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "Worker capacity is busy; retry source upload after current work completes",
            ));
        };
        let validation_timeouts = worker::WorkerTimeouts {
            total: app
                .worker_timeouts
                .total
                .min(Duration::from_secs(app.settings.upload_timeout_seconds)),
            ..app.worker_timeouts
        };
        let validated = worker::run_with_timeouts(
            &app.worker,
            worker::Request {
                operation: Operation::ValidateSource,
                workspace: root,
                threads: 1,
                spec: json!({"source": format!("sources/{staging}"),
                    "format": Path::new(&filename).extension().and_then(|value| value.to_str()).unwrap()}),
            }, app.shutdown.child_token(), validation_timeouts, |_| {},
        ).await;
        let validation_error = match validated {
            Err(error) => Some(format!("Source validation failed: {error}")),
            Ok(metadata)
                if metadata.get("sha256").and_then(Value::as_str) != Some(&sha256)
                    || metadata.get("bytes").and_then(Value::as_u64) != Some(size) =>
            {
                Some("Source changed during validation".to_owned())
            }
            Ok(_) => None,
        };
        if let Some(error) = validation_error {
            fail(&app, &upload, "Source validation failed").await?;
            return Err(ApiError::invalid(error));
        }
        // Keep the staged bytes after this point even if commit outcome is
        // unknown. Recovery verifies their identity before exposing anything.
        let staged_path = temporary.into_temp_path();
        staged_path.keep().map_err(ApiError::internal)?;
        sync_directory(&sources).map_err(ApiError::internal)?;
        app.database_deadline(async {
        let mut tx = app.db.begin().await?;
        sqlx::query("UPDATE source_uploads SET state='staged',bytes=$2,sha256=$3,updated_at=now() WHERE id=$1 AND state='receiving'")
            .bind(upload.id).bind(size as i64).bind(&sha256).execute(&mut *tx).await?;
        audit_upload(
            &mut tx,
            "source.upload.staged",
            &upload,
            "staged",
            Some(size as i64),
            Some(&sha256),
        )
        .await?;
        tx.commit().await?;
        Ok::<_, ApiError>(())
        }).await??;
        let staged = Upload {
            bytes: Some(size as i64),
            sha256: Some(sha256),
            state: "staged".to_owned(),
            ..upload
        };
        finalize(&app, &staged).await?;
        drop(original_active);
        drop(active);
        return Ok((
            StatusCode::CREATED,
            Json(Artifact {
                path: format!("sources/{filename}"),
                kind: "file",
                bytes: size,
            }),
        ));
    }
    Ok((
        if already_ready {
            StatusCode::OK
        } else {
            StatusCode::CREATED
        },
        Json(Artifact {
            path: format!("sources/{filename}"),
            kind: "file",
            bytes: size,
        }),
    ))
}

async fn digest(path: &Path) -> Result<(i64, String)> {
    let mut file = tokio::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .await?;
    ensure!(
        file.metadata().await?.is_file(),
        "Upload is not a regular file"
    );
    let mut hash = Sha256::new();
    let mut size = 0i64;
    let mut buffer = [0u8; 65536];
    loop {
        let length = file.read(&mut buffer).await?;
        if length == 0 {
            return Ok((size, format!("{:x}", hash.finalize())));
        }
        size += length as i64;
        hash.update(&buffer[..length]);
    }
}

fn sync_directory(path: &Path) -> Result<()> {
    std::fs::File::open(path)?.sync_all()?;
    Ok(())
}

async fn finalize(app: &App, upload: &Upload) -> HttpResult<()> {
    let sources = app
        .workspace
        .join(upload.project.to_string())
        .join("sources");
    ensure_private_directory(&sources).map_err(ApiError::internal)?;
    let staged = sources.join(&upload.staging);
    let destination = sources.join(&upload.filename);
    let expected = (upload.bytes, upload.sha256.as_deref());
    let present = if tokio::fs::symlink_metadata(&destination).await.is_ok() {
        &destination
    } else {
        &staged
    };
    let (bytes, sha256) = digest(present).await.map_err(ApiError::internal)?;
    if expected != (Some(bytes), Some(sha256.as_str())) {
        return Err(ApiError::conflict(
            "Upload integrity check failed; source remains unregistered",
        ));
    }
    if present == &staged {
        match tokio::fs::hard_link(&staged, &destination).await {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let (size, hash) = digest(&destination).await.map_err(ApiError::internal)?;
                if (size, hash) != (bytes, sha256.clone()) {
                    return Err(ApiError::conflict(
                        "A different source occupies that filename",
                    ));
                }
            }
            Err(error) => return Err(ApiError::internal(error)),
        }
    }
    sync_directory(&sources).map_err(ApiError::internal)?;
    app.database_deadline(async {
        let mut tx = app.db.begin().await?;
        let state = sqlx::query_scalar::<_, String>(
            "SELECT state FROM source_uploads WHERE id=$1 FOR UPDATE",
        )
        .bind(upload.id)
        .fetch_one(&mut *tx)
        .await?;
        if state != "ready" {
            if state != "staged" {
                return Err(ApiError::conflict("Upload state changed; retry the upload"));
            }
            audit_upload(
                &mut tx,
                "source.upload",
                upload,
                "ready",
                upload.bytes,
                upload.sha256.as_deref(),
            )
            .await?;
            sqlx::query(
                "UPDATE source_uploads SET state='ready',error=NULL,updated_at=now() WHERE id=$1",
            )
            .bind(upload.id)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok::<_, ApiError>(())
    })
    .await??;
    match tokio::fs::remove_file(&staged).await {
        Ok(()) => {
            sync_directory(&sources).map_err(ApiError::internal)?;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => eprintln!("Upload stage cleanup deferred for {}: {error}", upload.id),
    }
    Ok(())
}

async fn fail(app: &App, upload: &Upload, reason: &str) -> HttpResult<()> {
    app.database_deadline(async {
    let mut tx = app.db.begin().await?;
    let changed = sqlx::query("UPDATE source_uploads SET state='failed',error=$2,updated_at=now() WHERE id=$1 AND state='receiving'")
        .bind(upload.id).bind(reason).execute(&mut *tx).await?;
    if changed.rows_affected() > 0 {
        audit_upload(
            &mut tx,
            "source.upload.failed",
            upload,
            "failed",
            upload.bytes,
            upload.sha256.as_deref(),
        )
        .await?;
    }
    tx.commit().await?;
    Ok(())
    }).await?
}

pub(super) async fn recover(app: &App, import_legacy: bool) -> Result<()> {
    let uploads = app
        .database_deadline(
            sqlx::query_as::<_, Upload>(&format!(
                "SELECT {COLUMNS} FROM source_uploads {} ORDER BY created_at",
                if import_legacy {
                    ""
                } else {
                    "WHERE state IN ('receiving','staged')"
                }
            ))
            .fetch_all(&app.db),
        )
        .await
        .context("Database upload recovery lookup exceeded the application deadline")??;
    let active = app
        .active_uploads
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone();
    for upload in &uploads {
        if active.contains(&upload.id) {
            continue;
        }
        let sources = app
            .workspace
            .join(upload.project.to_string())
            .join("sources");
        if !valid_source_name(&upload.filename)
            || !upload.staging.starts_with(".upload-")
            || upload.staging.contains('/')
            || upload.staging.contains('\\')
        {
            anyhow::bail!("Invalid persisted source upload path");
        }
        if upload.state == "staged" {
            if let Err(error) = finalize(app, upload).await {
                app.database_deadline(sqlx::query("UPDATE source_uploads SET error=$2 WHERE id=$1 AND state='staged'")
                    .bind(upload.id).bind("Finalization is pending; restore database/storage availability or original bytes, then retry")
                    .execute(&app.db)).await.context("Database upload recovery exceeded the application deadline")??;
                eprintln!(
                    "Upload {} awaits reconciliation: {}",
                    upload.id, error.message
                );
            }
        } else if upload.state == "receiving" {
            fail(app, upload, "Upload interrupted before durable staging")
                .await
                .map_err(|error| anyhow::anyhow!(error.message))?;
            match tokio::fs::remove_file(sources.join(&upload.staging)).await {
                Ok(()) => {
                    sync_directory(&sources)?;
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        } else if upload.state == "ready" || upload.state == "failed" {
            // A ready upload has a durable public name, so redundant staging
            // links can be removed after process death without touching input.
            if tokio::fs::remove_file(sources.join(&upload.staging))
                .await
                .is_ok()
            {
                sync_directory(&sources)?;
            }
        }
    }
    if !import_legacy {
        return Ok(());
    }
    let projects = app
        .database_deadline(
            sqlx::query_scalar::<_, Uuid>("SELECT id FROM projects").fetch_all(&app.db),
        )
        .await
        .context("Database source import lookup exceeded the application deadline")??;
    for project in projects {
        let sources = app.workspace.join(project.to_string()).join("sources");
        if !sources.exists() {
            continue;
        }
        ensure_private_directory(&sources)?;
        for entry in std::fs::read_dir(&sources)? {
            let entry = entry?;
            let filename = entry.file_name().to_string_lossy().into_owned();
            if !entry.file_type()?.is_file() {
                continue;
            }
            if filename.starts_with(".upload-") {
                if !uploads
                    .iter()
                    .any(|upload| upload.project == project && upload.staging == filename)
                {
                    tokio::fs::remove_file(entry.path()).await?;
                    app.database_deadline(sqlx::query("INSERT INTO audit_log(action,project_id) VALUES('source.upload.orphan_cleanup',$1)")
                        .bind(project).execute(&app.db)).await.context("Database orphan cleanup audit exceeded the application deadline")??;
                }
                continue;
            }
            if !valid_source_name(&filename) {
                continue;
            }
            let registered = app.database_deadline(sqlx::query_scalar::<_, bool>(
                "SELECT EXISTS(SELECT 1 FROM source_uploads WHERE project_id=$1 AND filename=$2)",
            )
            .bind(project)
            .bind(&filename)
            .fetch_one(&app.db))
            .await.context("Database source import lookup exceeded the application deadline")??;
            if registered {
                continue;
            }
            let (bytes, sha256) = digest(&entry.path()).await?;
            if bytes == 0 {
                continue;
            }
            let validation=worker::run_with_timeouts(&app.worker,worker::Request {
                operation:Operation::ValidateSource,workspace:app.workspace.join(project.to_string()),threads:1,
                spec:json!({"source":format!("sources/{filename}"),"format":Path::new(&filename).extension().and_then(|value|value.to_str()).unwrap()})
            },CancellationToken::new(),app.worker_timeouts,|_|{}).await;
            if !validation.as_ref().is_ok_and(|metadata| {
                metadata.get("bytes").and_then(Value::as_u64) == Some(bytes as u64)
                    && metadata.get("sha256").and_then(Value::as_str) == Some(&sha256)
            }) {
                eprintln!(
                    "Legacy source requires repair before registration: project {project}, file {filename}"
                );
                continue;
            }
            app.database_deadline(async {
            let mut tx = app.db.begin().await?;
            sqlx::query("INSERT INTO source_uploads(id,project_id,filename,staging_name,state,bytes,sha256) VALUES($1,$2,$3,$4,'ready',$5,$6)")
                .bind(Uuid::new_v4()).bind(project).bind(&filename).bind(format!(".upload-legacy-{}",Uuid::new_v4()))
                .bind(bytes).bind(sha256).execute(&mut *tx).await?;
            audit(&mut tx, "source.import", Some(project), None).await?;
            tx.commit().await?;
            Ok::<_, sqlx::Error>(())
            }).await.context("Database source import exceeded the application deadline")??;
        }
    }
    Ok(())
}
