//! Bind one run to a dataset, a set of partitions and a training contract.
use super::{
    plan::{self, Partition},
    transport::Worker,
};
use crate::{
    pipeline_status::{self, Snapshot},
    worker::MAX_MESSAGE_BYTES,
};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Read},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    version: u32,
    pub workers: Vec<Worker>,
    pub spec: Value,
    status_file: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Placement {
    #[serde(default)]
    checkpoint: usize,
    fingerprint: String,
    partitions: Vec<Partition>,
}

pub(super) struct Job {
    pub config: Config,
    pub snapshot: Snapshot,
    pub digest: String,
    pub block_size: usize,
    pub partitions: Vec<Partition>,
    pub fingerprint: String,
    pub checkpoint: usize,
    record_path: PathBuf,
    _run_lock: Option<File>,
    _status_lock: Option<File>,
}

fn read(path: &Path) -> Result<Vec<u8>> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .with_context(|| format!("open {}", path.display()))?;
    ensure!(file.metadata()?.is_file(), "expected a regular file");
    let mut bytes = Vec::new();
    file.take(MAX_MESSAGE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= MAX_MESSAGE_BYTES,
        "pipeline document too large"
    );
    Ok(bytes)
}

fn publish(path: &Path, data: &impl Serialize, replace: bool) -> Result<()> {
    let parent = path.parent().context("missing parent directory")?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer(file.as_file_mut(), data)?;
    file.as_file().sync_all()?;
    if replace {
        file.persist(path)?;
    } else {
        file.persist_noclobber(path)?;
    }
    File::open(parent)?.sync_all()?;
    Ok(())
}

// Path components are validated before this walk. Reject links even when their
// targets happen to be in the same workspace, as the Python workers do.
fn directory(root: &Path, relative: &str, create: bool) -> Result<PathBuf> {
    let mut path = root.to_owned();
    for part in relative.split('/') {
        path.push(part);
        match path.symlink_metadata() {
            Ok(metadata) => ensure!(
                metadata.is_dir(),
                "expected real directory {}",
                path.display()
            ),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if create {
                    fs::DirBuilder::new().mode(0o700).create(&path)?;
                    File::open(path.parent().unwrap())?.sync_all()?;
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(path)
}

fn lock_status(path: &Path) -> Result<File> {
    ensure!(path.is_absolute(), "status_file must be absolute");
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(name)?;
    ensure!(lock.metadata()?.is_file(), "invalid status lock");
    lock.try_lock().context("pipeline status file is in use")?;
    if path.try_exists()? || path.is_symlink() {
        pipeline_status::read(path)?.context("refusing to replace unrelated status file")?;
    }
    Ok(lock)
}

impl Job {
    pub async fn prepare(path: &Path, train: bool) -> Result<Self> {
        let mut config: Config =
            serde_json::from_slice(&read(path)?).context("decode pipeline inventory")?;
        let workers = &config.workers;
        ensure!(
            config.version == 1 && (2..=64).contains(&workers.len()),
            "expected version 1 and 2 to 64 workers"
        );
        ensure!(workers[0].kind() == "local", "rank zero must be local");
        for worker in workers {
            worker.validate()?;
        }
        let spec = &mut config.spec;
        plan::validate_training(spec)?;
        let dataset = spec["dataset"].as_str().unwrap();
        let output = spec["output"].as_str().unwrap().to_owned();
        ensure!(
            !Path::new(dataset).starts_with(&output) && !Path::new(&output).starts_with(dataset),
            "output and dataset must be disjoint"
        );
        let root = workers[0].workspace.canonicalize()?;
        let raw = read(&directory(&root, dataset, false)?.join("manifest.json"))?;
        let manifest: Value = serde_json::from_slice(&raw)?;
        ensure!(
            manifest.get("pretrained").is_none(),
            "pretrained datasets require qlora training mode"
        );
        let digest = format!("{:x}", Sha256::digest(&raw));
        let vocab = manifest["vocab_size"]
            .as_u64()
            .context("missing dataset vocabulary")?;
        let block = manifest["block_size"]
            .as_u64()
            .context("missing dataset block size")?;
        ensure!(
            manifest["version"] == 1 && (1..=32768).contains(&block),
            "invalid dataset manifest"
        );
        let model = spec
            .as_object_mut()
            .unwrap()
            .entry("config")
            .or_insert(json!({}))
            .as_object_mut()
            .context("invalid pipeline model")?;
        ensure!(
            model.entry("vocab_size").or_insert(json!(vocab)).as_u64() == Some(vocab)
                && model
                    .entry("block_size")
                    .or_insert(json!(block))
                    .as_u64()
                    .is_some_and(|n| n >= block),
            "model incompatible with dataset"
        );
        // Validate dimensional bounds before computing the relay reservation.
        plan::plan(spec, &vec![(1, u64::MAX); workers.len()])?;
        let mut hosts: Vec<usize> = vec![];
        let mut mapping = vec![];
        for (i, w) in workers.iter().enumerate() {
            let host = hosts
                .iter()
                .position(|&first| workers[first].host_key() == w.host_key())
                .unwrap_or_else(|| {
                    hosts.push(i);
                    hosts.len() - 1
                });
            mapping.push(host);
        }
        let profiles = try_join_all(hosts.iter().map(|&i| workers[i].profile())).await?;
        let mut budgets = vec![0; hosts.len()];
        let batch = spec["batch_size"].as_u64().unwrap_or(1);
        let width = spec["config"]["d_model"].as_u64().unwrap_or(128);
        let in_flight = spec["grad_accum"]
            .as_u64()
            .unwrap_or(1)
            .min(workers.len() as u64);
        let relay = 2 * in_flight * batch * block * width * 4;
        for (host, profile) in profiles.iter().enumerate() {
            let ranks = workers.iter().zip(&mapping).filter(|(_, h)| **h == host);
            let threads = ranks
                .clone()
                .try_fold(0usize, |n, (w, _)| n.checked_add(w.threads))
                .context("thread count overflow")?;
            ensure!(
                threads <= profile.effective_threads,
                "host-{} has insufficient CPU capacity",
                host + 1
            );
            let reserve = if host == 0 { relay.max(512 << 20) } else { 0 };
            budgets[host] =
                profile.memory_available_bytes.saturating_sub(reserve) / ranks.count() as u64;
        }
        let capacities = workers
            .iter()
            .zip(&mapping)
            .map(|(w, &h)| (w.threads, budgets[h]))
            .collect::<Vec<_>>();
        let resume = spec["resume"] == true;
        let mut contract = spec.clone();
        contract.as_object_mut().unwrap().remove("resume");
        let threads: Vec<_> = workers.iter().map(|w| w.threads).collect();
        let run = directory(&root, &output, false)?;
        let saved = run.join("pipeline.json");
        let partitions = if resume {
            let record: Placement = serde_json::from_slice(&read(&saved)?)?;
            plan::revalidate(spec, &capacities, &record.partitions)?;
            record.partitions
        } else {
            plan::plan(spec, &capacities)?
        };
        let fingerprint = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&(
                1,
                &contract,
                &digest,
                threads,
                &partitions
            ))?)
        );
        let _status_lock = config.status_file.as_deref().map(lock_status).transpose()?;
        let _run_lock = if train {
            if !resume {
                ensure!(!run.try_exists()?, "pipeline output already exists");
            }
            let lock = File::open(directory(&root, &output, true)?)?;
            lock.try_lock().context("pipeline run already in use")?;
            Some(lock)
        } else {
            None
        };
        let mut checkpoint = 0;
        if resume {
            let record: Placement = serde_json::from_slice(&read(&saved)?)?;
            ensure!(
                record.fingerprint == fingerprint && record.partitions == partitions,
                "pipeline contract differs from original run"
            );
            checkpoint = record.checkpoint;
        } else if train {
            publish(
                &saved,
                &Placement {
                    checkpoint: 0,
                    fingerprint: fingerprint.clone(),
                    partitions: partitions.clone(),
                },
                false,
            )?;
        }
        let snapshot = Snapshot {
            version: 1,
            updated_at: 0,
            state: String::new(),
            step: 0,
            steps: spec["steps"].as_u64().unwrap() as usize,
            loss: None,
            workers: workers
                .iter()
                .enumerate()
                .map(|(rank, w)| {
                    let host = mapping[rank];
                    let p = &profiles[host];
                    let part = &partitions[rank];
                    pipeline_status::Worker {
                        rank,
                        host: format!("host-{}", host + 1),
                        transport: w.kind().into(),
                        threads: w.threads,
                        effective_threads: p.effective_threads,
                        memory_total_bytes: p.memory_total_bytes,
                        memory_available_bytes: p.memory_available_bytes,
                        start: part.start,
                        end: part.end,
                        estimated_bytes: part.estimated_bytes,
                        parameters: part.parameters,
                        rss_bytes: None,
                        cpu_percent: None,
                    }
                })
                .collect(),
        };
        Ok(Self {
            config,
            snapshot,
            digest,
            block_size: block as usize,
            partitions,
            fingerprint,
            checkpoint,
            record_path: saved,
            _run_lock,
            _status_lock,
        })
    }

    /// Record collective success before permitting any peer to prune an older step.
    pub fn record_save(&self, step: usize) -> Result<()> {
        publish(
            &self.record_path,
            &Placement {
                checkpoint: step,
                fingerprint: self.fingerprint.clone(),
                partitions: self.partitions.clone(),
            },
            true,
        )
    }

    pub fn report(&mut self, state: &str) -> Result<()> {
        self.snapshot.state = state.to_owned();
        self.snapshot.updated_at = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        if let Some(path) = &self.config.status_file {
            publish(path, &self.snapshot, true)?;
        }
        Ok(())
    }
}
