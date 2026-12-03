-- Upload registration is the visibility boundary across filesystem/DB crashes.
CREATE TABLE source_uploads (
    id UUID PRIMARY KEY,
    project_id UUID NOT NULL REFERENCES projects(id),
    filename TEXT NOT NULL,
    staging_name TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('receiving', 'staged', 'ready', 'failed')),
    bytes BIGINT CHECK (bytes >= 0),
    sha256 TEXT,
    idempotency_digest TEXT,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (project_id, filename),
    CHECK (state NOT IN ('staged', 'ready') OR (bytes > 0 AND length(sha256) = 64))
);
CREATE INDEX source_uploads_pending ON source_uploads(updated_at) WHERE state IN ('receiving', 'staged');

ALTER TABLE audit_log ADD COLUMN details JSONB NOT NULL DEFAULT '{}'::jsonb
    CHECK (jsonb_typeof(details) = 'object');
