CREATE TABLE projects (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 120),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE jobs (
    id UUID PRIMARY KEY,
    project_id UUID NOT NULL REFERENCES projects(id),
    operation TEXT NOT NULL,
    threads INTEGER NOT NULL CHECK (threads > 0),
    spec JSONB NOT NULL CHECK (jsonb_typeof(spec) = 'object'),
    state TEXT NOT NULL DEFAULT 'queued' CHECK (
        state IN ('queued', 'running', 'succeeded', 'failed', 'canceled', 'interrupted')
    ),
    cancel_requested BOOLEAN NOT NULL DEFAULT false,
    progress JSONB,
    result JSONB,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX jobs_one_running_per_project ON jobs(project_id) WHERE state = 'running';
CREATE INDEX jobs_queued ON jobs(created_at, id) WHERE state = 'queued';
CREATE INDEX jobs_project ON jobs(project_id, created_at DESC);
CREATE TABLE job_events (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES jobs(id),
    data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX job_events_cursor ON job_events(job_id, id);

CREATE TABLE audit_log (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    action TEXT NOT NULL,
    project_id UUID REFERENCES projects(id),
    job_id UUID REFERENCES jobs(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
