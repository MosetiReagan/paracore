CREATE TABLE instance_workspace (
    singleton BOOLEAN PRIMARY KEY DEFAULT true CHECK (singleton),
    path TEXT NOT NULL
);
