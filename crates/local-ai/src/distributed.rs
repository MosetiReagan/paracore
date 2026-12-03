use crate::{
    hardware,
    worker::{self, CancellationToken, Cancelled, Operation, Request, WorkerConfig},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufRead, Read, Write},
    net::IpAddr,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    task::JoinSet,
    time::timeout,
};
use tokio_util::task::AbortOnDropHandle;

const MAX_WORKERS: usize = 64;
const PROFILE_TIMEOUT: Duration = Duration::from_secs(30);
const LEASE_CLOSE_TIMEOUT: Duration = Duration::from_secs(10);
const RANK_FIELDS: [&str; 6] = [
    "rank",
    "world_size",
    "master_addr",
    "master_port",
    "timeout_seconds",
    "interface",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    version: u32,
    master_addr: String,
    master_port: u16,
    #[serde(default = "default_timeout")]
    timeout_seconds: u16,
    spec: Value,
    workers: Vec<Worker>,
}

#[derive(Clone, Debug, Deserialize)]
struct Worker {
    workspace: PathBuf,
    #[serde(default)]
    python: Option<PathBuf>,
    threads: usize,
    #[serde(default)]
    memory_limit_bytes: Option<u64>,
    #[serde(default)]
    interface: Option<String>,
    #[serde(flatten)]
    transport: Transport,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Transport {
    Local {},
    Ssh {
        user: String,
        host: String,
        #[serde(default = "ssh_port")]
        port: u16,
        identity_file: PathBuf,
        known_hosts: PathBuf,
        #[serde(default)]
        executable: Option<PathBuf>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct Capacity {
    architecture: String,
    effective_threads: usize,
    memory_available_bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Lease {
    version: u32,
    workspace: PathBuf,
    python: PathBuf,
    threads: usize,
    memory_limit_bytes: Option<u64>,
    spec: Value,
}

fn default_timeout() -> u16 {
    60
}

fn ssh_port() -> u16 {
    22
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let mut raw = Vec::new();
        File::open(path)
            .with_context(|| format!("open distributed configuration {}", path.display()))?
            .take((worker::MAX_MESSAGE_BYTES + 1) as u64)
            .read_to_end(&mut raw)?;
        ensure!(
            raw.len() <= worker::MAX_MESSAGE_BYTES,
            "distributed configuration is too large"
        );
        let config: Self =
            serde_json::from_slice(&raw).context("decode distributed configuration")?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == worker::VERSION,
            "unsupported distributed configuration version"
        );
        ensure!(
            (2..=MAX_WORKERS).contains(&self.workers.len()),
            "distributed training requires 2 through {MAX_WORKERS} workers"
        );
        validate_host(&self.master_addr).context("invalid Gloo master_addr")?;
        ensure!(
            self.master_port >= 1024,
            "master_port must be at least 1024"
        );
        ensure!(
            (10..=600).contains(&self.timeout_seconds),
            "timeout_seconds must be between 10 and 600"
        );
        let spec = self
            .spec
            .as_object()
            .context("distributed training spec must be an object")?;
        for field in RANK_FIELDS {
            ensure!(
                !spec.contains_key(field),
                "distributed training spec must omit coordinator field {field}"
            );
        }

        for (rank, worker) in self.workers.iter().enumerate() {
            worker
                .validate()
                .with_context(|| format!("invalid worker {rank}"))?;
        }
        let rank0_host = self.workers[0].node_key();
        let spans_hosts = self
            .workers
            .iter()
            .any(|worker| worker.node_key() != rank0_host);
        ensure!(
            !spans_hosts || !is_loopback(&self.master_addr),
            "workers on different hosts need a reachable master_addr on rank 0"
        );
        Ok(())
    }

    fn lease(&self, rank: usize) -> Lease {
        let worker = &self.workers[rank];
        let mut spec = self.spec.clone();
        spec["rank"] = json!(rank);
        spec["world_size"] = json!(self.workers.len());
        spec["master_addr"] = json!(self.master_addr);
        spec["master_port"] = json!(self.master_port);
        spec["timeout_seconds"] = json!(self.timeout_seconds);
        if let Some(interface) = &worker.interface {
            spec["interface"] = json!(interface);
        }
        let python = worker.python.clone().unwrap_or_else(|| {
            std::env::var_os("LOCAL_AI_PYTHON")
                .map_or_else(|| PathBuf::from("python3"), PathBuf::from)
        });
        Lease {
            version: worker::VERSION,
            workspace: worker.workspace.clone(),
            python,
            threads: worker.threads,
            memory_limit_bytes: worker.memory_limit_bytes,
            spec,
        }
    }
}

impl Worker {
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.workspace.as_os_str().is_empty(),
            "workspace must not be empty"
        );
        ensure!(self.threads > 0, "threads must be positive");
        ensure!(
            self.memory_limit_bytes != Some(0),
            "memory_limit_bytes must be positive"
        );
        if let Some(interface) = &self.interface {
            ensure!(
                (1..=15).contains(&interface.len())
                    && interface
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"_.:-".contains(&byte)),
                "invalid Gloo interface name"
            );
        }
        if let Transport::Ssh {
            user,
            host,
            port,
            identity_file,
            known_hosts,
            executable,
        } = &self.transport
        {
            validate_host(host)?;
            ensure!(
                (1..=64).contains(&user.len())
                    && !user.starts_with('-')
                    && user
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte)),
                "invalid SSH user"
            );
            ensure!(*port > 0, "invalid SSH port");
            ensure!(
                self.workspace.is_absolute(),
                "remote workspace must be absolute"
            );
            ensure!(
                self.python.as_ref().is_some_and(|path| path.is_absolute()),
                "remote python executable must be absolute"
            );
            verify_ssh_file(identity_file, "identity_file")?;
            verify_ssh_file(known_hosts, "known_hosts")?;
            if let Some(path) = executable {
                ensure!(
                    path.is_absolute()
                        && path
                            .to_str()
                            .is_some_and(|name| !name.chars().any(char::is_control)),
                    "SSH executable must be an absolute remote path"
                );
            }
        }
        Ok(())
    }

    fn node_key(&self) -> String {
        match &self.transport {
            Transport::Local {} => "local".to_owned(),
            Transport::Ssh { host, .. } if is_loopback(host) => "local".to_owned(),
            Transport::Ssh { host, .. } => match host.parse::<IpAddr>() {
                Ok(address) => format!("ip:{address}"),
                Err(_) => format!("dns:{}", host.trim_end_matches('.').to_ascii_lowercase()),
            },
        }
    }
}

fn validate_host(host: &str) -> Result<()> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        ensure!(
            !ip.is_unspecified() && !ip.is_multicast(),
            "host must identify a unicast address"
        );
        return Ok(());
    }
    ensure!(
        (1..=253).contains(&host.len())
            && host.trim_end_matches('.').split('.').all(|label| {
                (1..=63).contains(&label.len())
                    && !label.starts_with('-')
                    && !label.ends_with('-')
                    && label
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            }),
        "invalid IP address or DNS hostname"
    );
    Ok(())
}

fn is_loopback(host: &str) -> bool {
    host.trim_end_matches('.').eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn verify_ssh_file(path: &Path, field: &str) -> Result<()> {
    ensure!(
        path.is_absolute()
            && path.to_str().is_some_and(|name| {
                !name
                    .chars()
                    .any(|char| char.is_control() || "{}\"'\\%$".contains(char))
            })
            && path.is_file(),
        "{field} must be an existing absolute file without SSH expansion characters"
    );
    Ok(())
}

impl Transport {
    fn ssh_command(&self, subcommand: &str) -> Option<Command> {
        let Self::Ssh {
            user,
            host,
            port,
            identity_file,
            known_hosts,
            executable,
        } = self
        else {
            return None;
        };
        let program = executable
            .as_ref()
            .map(|path| format!("'{}'", path.to_string_lossy().replace('\'', "'\\''")))
            .unwrap_or_else(|| "local-ai".to_owned());
        let mut command = Command::new("ssh");
        command
            .args([
                "-F",
                "/dev/null",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "PreferredAuthentications=publickey",
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "KbdInteractiveAuthentication=no",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "UpdateHostKeys=no",
                "-o",
                "GlobalKnownHostsFile=/dev/null",
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "IdentityAgent=none",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "ForwardAgent=no",
                "-o",
                "ForwardX11=no",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=5",
                "-o",
                "ServerAliveCountMax=2",
            ])
            .arg("-o")
            .arg(format!("UserKnownHostsFile=\"{}\"", known_hosts.display()))
            .arg("-i")
            .arg(identity_file)
            .arg("-p")
            .arg(port.to_string())
            .arg("-l")
            .arg(user)
            .arg("--")
            .arg(host)
            .arg(format!("{program} {subcommand}"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        Some(command)
    }
}

impl Lease {
    async fn execute(
        self,
        cancellation: CancellationToken,
        on_progress: impl FnMut(Value),
    ) -> Result<Value> {
        worker::run(
            &WorkerConfig {
                python: self.python,
                memory_limit_bytes: self.memory_limit_bytes,
            },
            Request {
                operation: Operation::TrainDistributedRank,
                workspace: self.workspace,
                threads: self.threads,
                spec: self.spec,
            },
            cancellation,
            on_progress,
        )
        .await
    }
}

async fn discover(worker: &Worker, cancellation: &CancellationToken) -> Result<Capacity> {
    if let Some(mut command) = worker.transport.ssh_command("hardware") {
        let mut child = command
            .stdin(Stdio::null())
            .spawn()
            .context("launch SSH registration")?;
        let stderr = child.stderr.take().context("SSH stderr unavailable")?;
        let mut diagnostics =
            AbortOnDropHandle::new(tokio::spawn(worker::drain_diagnostics(stderr)));
        let result = tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err(Cancelled.into()),
            result = timeout(PROFILE_TIMEOUT, async {
                let mut raw = Vec::new();
                child.stdout.take().context("SSH stdout unavailable")?
                    .take((worker::MAX_MESSAGE_BYTES + 1) as u64).read_to_end(&mut raw).await?;
                ensure!(raw.len() <= worker::MAX_MESSAGE_BYTES, "SSH registration output is too large");
                ensure!(child.wait().await?.success(), "SSH registration failed");
                serde_json::from_slice(&raw).context("decode remote hardware profile")
            }) => result.context("SSH registration timed out").and_then(|result| result),
        };
        if result.is_err() && child.id().is_some() {
            let _ = child.kill().await;
        }
        add_diagnostics(result, &mut diagnostics).await
    } else {
        let profile = hardware::profile()?;
        Ok(Capacity {
            architecture: profile.architecture.to_owned(),
            effective_threads: profile.effective_threads,
            memory_available_bytes: profile.memory_available_bytes,
        })
    }
}

async fn add_diagnostics<T>(
    result: Result<T>,
    diagnostics: &mut AbortOnDropHandle<String>,
) -> Result<T> {
    let Err(error) = result else {
        return result;
    };
    let raw = timeout(Duration::from_secs(1), diagnostics)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    if raw.trim().is_empty() {
        Err(error)
    } else {
        Err(error.context(format!("remote diagnostics: {}", raw.trim())))
    }
}

fn admission(workers: &[Worker], capacities: &[Capacity]) -> Result<()> {
    #[derive(Default)]
    struct HostBudget {
        requested_threads: usize,
        requested_bytes: u64,
        available_threads: Option<usize>,
        available_bytes: Option<u64>,
    }

    let mut groups = HashMap::<String, HostBudget>::new();
    for (rank, (worker, capacity)) in workers.iter().zip(capacities).enumerate() {
        let budget = groups.entry(worker.node_key()).or_default();
        budget.requested_threads = budget
            .requested_threads
            .checked_add(worker.threads)
            .context("aggregate thread budget overflow")?;
        budget.requested_bytes = budget
            .requested_bytes
            .checked_add(worker.memory_limit_bytes.unwrap_or(0))
            .context("aggregate memory budget overflow")?;
        let threads = budget
            .available_threads
            .unwrap_or(usize::MAX)
            .min(capacity.effective_threads);
        let bytes = budget
            .available_bytes
            .unwrap_or(u64::MAX)
            .min(capacity.memory_available_bytes);
        budget.available_threads = Some(threads);
        budget.available_bytes = Some(bytes);
        ensure!(
            budget.requested_threads <= threads,
            "workers through rank {rank} request {} threads on one host; {threads} are available",
            budget.requested_threads
        );
        ensure!(
            budget.requested_bytes <= bytes,
            "workers through rank {rank} reserve {} bytes on one host; {bytes} are available",
            budget.requested_bytes
        );
    }
    Ok(())
}

async fn launch_ssh(
    mut command: Command,
    lease: &Lease,
    cancellation: CancellationToken,
    mut on_progress: impl FnMut(Value),
) -> Result<Value> {
    let mut request = serde_json::to_vec(lease)?;
    ensure!(
        request.len() < worker::MAX_MESSAGE_BYTES,
        "SSH lease request is too large"
    );
    request.push(b'\n');
    let mut child = command
        .stdin(Stdio::piped())
        .spawn()
        .context("launch SSH worker")?;
    let stderr = child.stderr.take().context("SSH stderr unavailable")?;
    let mut diagnostics = AbortOnDropHandle::new(tokio::spawn(worker::drain_diagnostics(stderr)));
    let result = tokio::select! {
        biased;
        _ = cancellation.cancelled() => Err(Cancelled.into()),
        result = async {
            let mut stdin = child.stdin.take().context("SSH lease unavailable")?;
            stdin.write_all(&request).await.context("send SSH lease request")?;
            worker::receive(&mut child, Some(stdin), &mut on_progress).await
        } => result,
    };
    if result.is_err() {
        // Cancellation may win before the protocol future takes its stdin.
        drop(child.stdin.take());
        close_ssh(&mut child).await;
    }
    add_diagnostics(result, &mut diagnostics).await
}

async fn close_ssh(child: &mut Child) {
    if child.id().is_some() && timeout(LEASE_CLOSE_TIMEOUT, child.wait()).await.is_err() {
        let _ = child.kill().await;
    }
}

pub async fn run(
    config: Config,
    cancellation: CancellationToken,
    progress: impl Fn(usize, Value) + Clone + Send + 'static,
) -> Result<Value> {
    let world_size = config.workers.len();
    let mut registrations = JoinSet::new();
    for (rank, worker) in config.workers.iter().cloned().enumerate() {
        let cancellation = cancellation.clone();
        registrations.spawn(async move {
            let capacity = discover(&worker, &cancellation)
                .await
                .with_context(|| format!("register distributed worker {rank}"))?;
            Ok::<_, anyhow::Error>((rank, capacity))
        });
    }
    let mut capacities = Vec::from_iter((0..world_size).map(|_| None));
    while let Some(registration) = registrations.join_next().await {
        let (rank, capacity) = registration.context("join distributed registration")??;
        capacities[rank] = Some(capacity);
    }
    let capacities: Vec<_> = capacities
        .into_iter()
        .collect::<Option<_>>()
        .context("missing distributed worker registration")?;
    admission(&config.workers, &capacities)?;
    if cancellation.is_cancelled() {
        return Err(Cancelled.into());
    }

    let mut jobs = JoinSet::new();
    for (rank, node) in config.workers.iter().enumerate() {
        let lease = config.lease(rank);
        let transport = node.transport.ssh_command("distributed-worker");
        let cancellation = cancellation.clone();
        let progress = progress.clone();
        jobs.spawn(async move {
            let on_progress = move |event| progress(rank, event);
            let output = match transport {
                Some(command) => launch_ssh(command, &lease, cancellation, on_progress).await,
                None => lease.execute(cancellation, on_progress).await,
            }
            .with_context(|| format!("distributed rank {rank}"))?;
            ensure!(
                output["rank"] == json!(rank) && output["world_size"] == json!(world_size),
                "distributed rank {rank} returned a mismatched identity"
            );
            Ok::<_, anyhow::Error>((rank, output))
        });
    }

    let mut output = vec![Value::Null; world_size];
    let mut failure = None;
    while let Some(result) = jobs.join_next().await {
        match result
            .context("join distributed worker")
            .and_then(|result| result)
        {
            Ok((rank, result)) => output[rank] = result,
            Err(error) if failure.is_none() => {
                cancellation.cancel();
                failure = Some(error);
            }
            Err(_) => {}
        }
    }
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(json!({"world_size": world_size, "ranks": output, "registrations": capacities}))
}

fn read_lease(input: &mut impl BufRead) -> Result<Lease> {
    let mut raw = Vec::new();
    input
        .take((worker::MAX_MESSAGE_BYTES + 1) as u64)
        .read_until(b'\n', &mut raw)?;
    ensure!(
        raw.len() <= worker::MAX_MESSAGE_BYTES && raw.last() == Some(&b'\n'),
        "invalid SSH lease framing"
    );
    let lease: Lease = serde_json::from_slice(&raw).context("decode SSH lease")?;
    ensure!(
        lease.version == worker::VERSION,
        "unsupported SSH lease version"
    );
    ensure!(
        lease.workspace.is_absolute() && lease.python.is_absolute(),
        "SSH worker needs absolute workspace and Python paths"
    );
    Ok(lease)
}

fn emit(kind: &str, data: Value) -> Result<()> {
    let mut lock = io::stdout().lock();
    serde_json::to_writer(
        &mut lock,
        &json!({"version": worker::VERSION, "type": kind, "data": data}),
    )?;
    writeln!(lock)?;
    lock.flush().context("send SSH worker event")
}

pub async fn serve_lease(cancellation: CancellationToken) -> Result<()> {
    let (send_lease, lease) = tokio::sync::oneshot::channel();
    let monitor = cancellation.clone();
    // A detached reader waits for SSH stdin without holding the Tokio runtime open.
    std::thread::Builder::new()
        .name("ssh-lease".to_owned())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            let lease = read_lease(&mut stdin);
            let valid = lease.is_ok();
            if send_lease.send(lease).is_ok() && valid {
                // EOF or an unexpected extra control byte revokes the lease.
                let _ = stdin.read(&mut [0_u8]);
                monitor.cancel();
            }
        })?;

    let lease = tokio::select! {
        biased;
        _ = cancellation.cancelled() => return Err(Cancelled.into()),
        result = lease => result.context("SSH lease reader exited")?,
    };
    let result = match lease {
        Ok(lease) => {
            lease
                .execute(cancellation.clone(), |event| {
                    if emit("progress", event).is_err() {
                        cancellation.cancel();
                    }
                })
                .await
        }
        Err(error) => Err(error),
    };
    match result {
        Ok(result) => emit("result", result),
        Err(error) => {
            let message: String = format!("{error:#}").chars().take(4096).collect();
            let _ = emit("error", json!({"message": message}));
            bail!("{message}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local() -> Value {
        json!({"kind": "local", "workspace": "/project", "threads": 2, "interface": "lo"})
    }

    fn sample() -> Value {
        json!({
            "version": 1,
            "master_addr": "127.0.0.1",
            "master_port": 29501,
            "spec": {"dataset": "data/prepared", "output": "models/distributed"},
            "workers": [local(), local()],
        })
    }

    #[test]
    fn injects_rank_fields_from_inventory_only() -> Result<()> {
        let mut raw = sample();
        let config: Config = serde_json::from_value(raw.clone())?;
        config.validate()?;
        let lease = config.lease(1);
        assert_eq!(lease.spec["rank"], 1);
        assert_eq!(lease.spec["world_size"], 2);
        assert_eq!(lease.spec["timeout_seconds"], 60);
        assert_eq!(lease.spec["interface"], "lo");
        assert_eq!(lease.spec["dataset"], "data/prepared");
        raw["spec"]["world_size"] = json!(10);
        let config: Config = serde_json::from_value(raw)?;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("world_size")
        );
        Ok(())
    }

    #[test]
    fn rejects_unrecognized_worker_fields() {
        let mut raw = sample();
        raw["workers"][0]["extra_command"] = json!("other-command");
        assert!(serde_json::from_value::<Config>(raw).is_err());
    }

    #[test]
    fn enforces_aggregate_host_budgets() -> Result<()> {
        let mut raw = sample();
        raw["workers"][0]["memory_limit_bytes"] = json!(725);
        raw["workers"][1]["memory_limit_bytes"] = json!(600);
        let config: Config = serde_json::from_value(raw)?;
        let capacity = |threads, bytes| Capacity {
            architecture: "x86_64".to_owned(),
            effective_threads: threads,
            memory_available_bytes: bytes,
        };
        assert!(admission(&config.workers, &[capacity(3, 2000), capacity(4, 2000)]).is_err());
        assert!(admission(&config.workers, &[capacity(4, 2000), capacity(4, 1300)]).is_err());
        admission(&config.workers, &[capacity(4, 2000), capacity(4, 1500)])?;
        Ok(())
    }

    #[test]
    fn checks_remote_transport_host_and_workspace() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let key = temp.path().join("id key");
        let hosts = temp.path().join("known hosts");
        File::create(&key)?;
        File::create(&hosts)?;
        let mut raw = sample();
        raw["master_addr"] = json!("rank0.cluster.example");
        raw["workers"][1] = json!({
            "kind": "ssh",
            "host": "rank1.cluster.example",
            "user": "operator",
            "identity_file": key,
            "known_hosts": hosts,
            "executable": "/path/to/a'quoted worker",
            "python": "/path/to/python",
            "threads": 1,
            "workspace": "/remote/project",
        });
        let config: Config = serde_json::from_value(raw.clone())?;
        config.validate()?;
        let command = config.workers[1]
            .transport
            .ssh_command("distributed-worker")
            .unwrap();
        assert_eq!(
            command.as_std().get_args().last().unwrap(),
            "'/path/to/a'\\''quoted worker' distributed-worker"
        );
        raw["workers"][1]["host"] = json!("-oProxyCommand=wrong");
        let config: Config = serde_json::from_value(raw)?;
        assert!(config.validate().is_err());
        Ok(())
    }

    #[test]
    fn rejects_unterminated_and_malformed_remote_leases() {
        for payload in [
            "".to_owned(),
            "{}".to_owned(),
            "{}\n".to_owned(),
            "x".repeat(worker::MAX_MESSAGE_BYTES + 1) + "\n",
        ] {
            assert!(read_lease(&mut payload.as_bytes()).is_err());
        }
    }
}
