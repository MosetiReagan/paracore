use std::borrow::Cow;

use sqlx_core::migrate::{Migration, MigrationType, Migrator};

pub(super) use sqlx_core::{
    error::Error, from_row::FromRow, query::query, query_as::query_as, query_scalar::query_scalar,
    row::Row,
};
pub(super) use sqlx_postgres::{PgConnection, PgPool, PgPoolOptions, PgRow};

pub(super) fn migrations() -> Migrator {
    let migrations = [
        (
            1,
            "registry",
            include_str!("../../migrations/0001_registry.sql"),
        ),
        (
            2,
            "workspace",
            include_str!("../../migrations/0002_workspace.sql"),
        ),
        (
            3,
            "deployments",
            include_str!("../../migrations/0003_deployments.sql"),
        ),
        (
            4,
            "runtime hardening",
            include_str!("../../migrations/0004_runtime_hardening.sql"),
        ),
    ];
    Migrator {
        migrations: Cow::Owned(
            migrations
                .into_iter()
                .map(|(version, description, sql)| {
                    Migration::new(
                        version,
                        Cow::Borrowed(description),
                        MigrationType::Simple,
                        Cow::Borrowed(sql),
                        sql.starts_with("-- no-transaction"),
                    )
                })
                .collect(),
        ),
        ..Migrator::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn embedded_migrations_match_sqlx_directory_resolution() {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("migrations");
        let original = Migrator::new(directory.as_path()).await.unwrap();
        let embedded = migrations();

        assert_eq!(original.migrations.len(), embedded.migrations.len());
        for (original, embedded) in original.iter().zip(embedded.iter()) {
            assert_eq!(original.version, embedded.version);
            assert_eq!(original.description, embedded.description);
            assert_eq!(original.migration_type, embedded.migration_type);
            assert_eq!(original.checksum, embedded.checksum);
            assert_eq!(original.no_tx, embedded.no_tx);
        }
    }
}
