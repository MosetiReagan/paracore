//! Read-only CLI telemetry shared with the authenticated dashboard.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::OpenOptions,
    io::{ErrorKind, Read},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

const MAX_BYTES: u64 = 64 * 1024;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub version: u32,
    pub updated_at: u64,
    pub state: String,
    pub step: usize,
    pub steps: usize,
    pub loss: Option<f64>,
    pub workers: Vec<Worker>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    pub rank: usize,
    pub host: String,
    pub transport: String,
    pub threads: usize,
    pub effective_threads: usize,
    pub memory_total_bytes: u64,
    pub memory_available_bytes: u64,
    pub estimated_bytes: u64,
    pub start: usize,
    pub end: usize,
    pub parameters: u64,
    pub rss_bytes: Option<u64>,
    pub cpu_percent: Option<f64>,
}

impl Snapshot {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1
                && (1..=8_640_000_000_000).contains(&self.updated_at)
                && matches!(
                    self.state.as_str(),
                    "planned" | "running" | "completed" | "failed"
                )
                && self.steps > 0
                && self.step <= self.steps
                && (self.state != "planned" || self.step == 0)
                && (self.state != "completed" || self.step == self.steps)
                && (2..=64).contains(&self.workers.len()),
            "invalid pipeline status"
        );
        let mut start = 0;
        for (rank, worker) in self.workers.iter().enumerate() {
            // Accept only coordinator-generated aliases, never inventory addresses.
            let host = worker
                .host
                .strip_prefix("host-")
                .and_then(|id| id.parse::<usize>().ok());
            ensure!(
                host.is_some_and(|id| (1..=64).contains(&id) && worker.host == format!("host-{id}"))
                    && matches!(worker.transport.as_str(), "local" | "ssh")
                    && worker.rank == rank
                    && worker.start == start
                    && worker.end > start
                    && (1..=worker.effective_threads).contains(&worker.threads)
                    && worker.parameters > 0
                    && (1..=worker.memory_available_bytes).contains(&worker.estimated_bytes)
                    && worker.memory_available_bytes <= worker.memory_total_bytes
                    && worker.cpu_percent.is_none_or(|usage| usage >= 0.0),
                "invalid pipeline worker status"
            );
            start = worker.end;
        }
        Ok(())
    }
}

pub(crate) fn read(path: &Path) -> Result<Option<Snapshot>> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_BYTES,
        "invalid pipeline status file"
    );
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_BYTES, "pipeline status too large");
    let snapshot: Snapshot = serde_json::from_slice(&bytes)?;
    snapshot.validate()?;
    Ok(Some(snapshot))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{fs, os::unix::fs::symlink};

    fn sample() -> serde_json::Value {
        let worker = |rank: usize| {
            json!({
                "rank": rank, "host": "host-1", "transport": "local", "threads": 1,
                "effective_threads": 2, "memory_total_bytes": 4096, "memory_available_bytes": 3072,
                "estimated_bytes": 1024, "start": rank, "end": rank+1, "parameters": 100,
                "rss_bytes": null, "cpu_percent": null
            })
        };
        json!({
            "version": 1, "updated_at": 100, "state": "planned", "step": 0, "steps": 5,
            "loss": null, "workers": [worker(0), worker(1)]
        })
    }

    #[test]
    fn reads_only_bounded_regular_snapshots() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("status.json");
        assert!(read(&path)?.is_none());
        assert!(read(directory.path()).is_err());
        fs::write(&path, sample().to_string())?;
        assert_eq!(serde_json::to_value(read(&path)?)?, sample());
        let link = directory.path().join("link");
        symlink(&path, &link)?;
        assert!(read(&link).is_err());
        fs::write(
            &path,
            format!("{}{}", sample(), " ".repeat(MAX_BYTES as usize)),
        )?;
        assert!(read(&path).is_err());
        Ok(())
    }

    #[test]
    fn rejects_inventory_fields_and_inconsistent_snapshots() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("status.json");
        for (field, value) in [
            ("/version", json!(2)),
            ("/state", json!("completed")),
            ("/step", json!(7)),
            ("/workers/0/host", json!("user@server")),
            ("/workers/1/rank", json!(0)),
            ("/workers/1/start", json!(0)),
            ("/workers/1/threads", json!(3)),
        ] {
            let mut status = sample();
            *status.pointer_mut(field).unwrap() = value;
            fs::write(&path, status.to_string())?;
            assert!(read(&path).is_err(), "accepted invalid {field}");
        }
        let mut status = sample();
        status["workers"][0]["workspace"] = json!("/private");
        fs::write(&path, status.to_string())?;
        assert!(read(&path).is_err());
        Ok(())
    }
}
