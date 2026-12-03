use super::*;

const COLUMNS: &str = "id, project_id, name, model, dataset, enabled, created_at";

#[derive(Serialize)]
pub(super) struct Deployment {
    id: Uuid,
    project_id: Uuid,
    name: String,
    model: String,
    dataset: Option<String>,
    enabled: bool,
    #[serde(with = "time::serde::rfc3339")]
    created_at: OffsetDateTime,
}

impl FromRow<'_, PgRow> for Deployment {
    fn from_row(row: &PgRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: row.try_get("id")?,
            project_id: row.try_get("project_id")?,
            name: row.try_get("name")?,
            model: row.try_get("model")?,
            dataset: row.try_get("dataset")?,
            enabled: row.try_get("enabled")?,
            created_at: row.try_get("created_at")?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CreateDeployment {
    name: String,
    model: String,
    dataset: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct UpdateDeployment {
    enabled: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Generation {
    prompt: String,
    max_new_tokens: Option<u32>,
    temperature: Option<f64>,
    seed: Option<u64>,
    threads: i32,
}

pub(super) async fn list(
    State(app): State<Arc<App>>,
    RoutePath(project): RoutePath<Uuid>,
) -> HttpResult<Json<Vec<Deployment>>> {
    project_dir(&app, project).await?;
    Ok(Json(
        sqlx::query_as::<_, Deployment>(&format!(
            "SELECT {COLUMNS} FROM deployments WHERE project_id = $1 ORDER BY created_at DESC, id"
        ))
        .bind(project)
        .fetch_all(&app.db)
        .await?,
    ))
}

pub(super) async fn create(
    State(app): State<Arc<App>>,
    RoutePath(project): RoutePath<Uuid>,
    payload: std::result::Result<Json<CreateDeployment>, axum::extract::rejection::JsonRejection>,
) -> HttpResult<(StatusCode, Json<Deployment>)> {
    let Json(payload) = payload.map_err(|error| ApiError::invalid(error.body_text()))?;
    let name = payload.name.trim();
    if name.is_empty() || name.chars().count() > 120 || name.chars().any(char::is_control) {
        return Err(ApiError::invalid(
            "Deployment name must have 1 to 120 printable characters",
        ));
    }
    let root = project_dir(&app, project).await?;
    let model = artifact_path(&root, &payload.model).await?;
    if !is_regular(&model.join("artifact.json")).await
        && !is_regular(&model.join("quantization.json")).await
    {
        return Err(ApiError::invalid(
            "Deployment requires a managed model artifact",
        ));
    }
    if let Some(dataset) = &payload.dataset {
        let dataset = artifact_path(&root, dataset).await?;
        if !is_regular(&dataset.join("manifest.json")).await {
            return Err(ApiError::invalid(
                "Dataset tokenizer requires a prepared dataset",
            ));
        }
    }
    let mut tx = app.db.begin().await?;
    let deployment = sqlx::query_as::<_, Deployment>(&format!(
        "INSERT INTO deployments (id, project_id, name, model, dataset)
         VALUES ($1, $2, $3, $4, $5) ON CONFLICT (project_id, name) DO NOTHING
         RETURNING {COLUMNS}"
    ))
    .bind(Uuid::new_v4())
    .bind(project)
    .bind(name)
    .bind(payload.model)
    .bind(payload.dataset)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| ApiError::conflict("A deployment with that name already exists"))?;
    audit(&mut tx, "deployment.create", Some(project), None).await?;
    tx.commit().await?;
    Ok((StatusCode::CREATED, Json(deployment)))
}

pub(super) async fn update(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<Uuid>,
    payload: std::result::Result<Json<UpdateDeployment>, axum::extract::rejection::JsonRejection>,
) -> HttpResult<Json<Deployment>> {
    let Json(payload) = payload.map_err(|error| ApiError::invalid(error.body_text()))?;
    let mut tx = app.db.begin().await?;
    let deployment = sqlx::query_as::<_, Deployment>(&format!(
        "UPDATE deployments SET enabled = $2 WHERE id = $1 RETURNING {COLUMNS}"
    ))
    .bind(id)
    .bind(payload.enabled)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(ApiError::missing)?;
    let action = if payload.enabled {
        "deployment.enable"
    } else {
        "deployment.disable"
    };
    audit(&mut tx, action, Some(deployment.project_id), None).await?;
    tx.commit().await?;
    Ok(Json(deployment))
}

pub(super) async fn generate(
    State(app): State<Arc<App>>,
    RoutePath(id): RoutePath<Uuid>,
    payload: std::result::Result<Json<Generation>, axum::extract::rejection::JsonRejection>,
) -> HttpResult<(StatusCode, Json<Job>)> {
    let Json(payload) = payload.map_err(|error| ApiError::invalid(error.body_text()))?;
    if payload.prompt.is_empty() || payload.prompt.chars().count() > 16384 {
        return Err(ApiError::invalid(
            "Prompt must contain 1 to 16384 characters",
        ));
    }
    if payload
        .max_new_tokens
        .is_some_and(|value| !(1..=2048).contains(&value))
        || payload
            .temperature
            .is_some_and(|value| !(0.0..=10.0).contains(&value))
        || payload.seed.is_some_and(|value| value > i64::MAX as u64)
    {
        return Err(ApiError::invalid(
            "Generation settings are outside the supported range",
        ));
    }
    validate_job_threads(&app, payload.threads)?;
    let mut tx = app.db.begin().await?;
    let deployment = sqlx::query_as::<_, Deployment>(&format!(
        "SELECT {COLUMNS} FROM deployments WHERE id = $1 FOR SHARE"
    ))
    .bind(id)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(ApiError::missing)?;
    if !deployment.enabled {
        return Err(ApiError::conflict("Deployment is disabled"));
    }
    let mut spec = json!({
        "model": deployment.model,
        "prompt": payload.prompt,
        "max_new_tokens": payload.max_new_tokens.unwrap_or(32),
        "seed": payload.seed.unwrap_or(0),
        "temperature": payload.temperature.unwrap_or(0.0),
    });
    if let Some(dataset) = deployment.dataset {
        spec["dataset"] = Value::String(dataset);
    }
    let job = insert_job(
        &mut tx,
        deployment.project_id,
        Operation::Infer,
        payload.threads,
        spec,
    )
    .await?;
    audit(
        &mut tx,
        "deployment.generate",
        Some(deployment.project_id),
        Some(job.id),
    )
    .await?;
    tx.commit().await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn is_regular(path: &Path) -> bool {
    tokio::fs::symlink_metadata(path)
        .await
        .is_ok_and(|metadata| metadata.is_file())
}
