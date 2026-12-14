use crate::hardware;
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fmt, io,
    path::{Path, PathBuf},
    process::{ExitStatus, Stdio},
    time::Duration,
};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, Command},
    time::timeout,
};
pub use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;

pub const VERSION: u32 = 1;
pub const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
const MAX_DIAGNOSTIC_BYTES: usize = 16 * 1024;
const TERMINAL_TIMEOUT: Duration = Duration::from_secs(30);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "snake_case")]
pub enum Operation {
    PrepareDataset,
    VerifyDataset,
    CreateModel,
    Train,
    Evaluate,
    MergeAdapter,
    ExportModel,
    Infer,
    CleanupDatasetSpools,
    ValidateSource,
    #[value(skip)]
    TrainDistributedRank,
}

impl Operation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrepareDataset => "prepare_dataset",
            Self::VerifyDataset => "verify_dataset",
            Self::CreateModel => "create_model",
            Self::Train => "train",
            Self::Evaluate => "evaluate",
            Self::MergeAdapter => "merge_adapter",
            Self::ExportModel => "export_model",
            Self::Infer => "infer",
            Self::CleanupDatasetSpools => "cleanup_dataset_spools",
            Self::ValidateSource => "validate_source",
            Self::TrainDistributedRank => "train_distributed_rank",
        }
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug)]
pub struct Request {
    pub operation: Operation,
    pub workspace: PathBuf,
    pub threads: usize,
    pub spec: Value,
}

#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub python: PathBuf,
    pub memory_limit_bytes: Option<u64>,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            python: PathBuf::from("python3"),
            memory_limit_bytes: None,
        }
    }
}

/// Deadlines apply to complete protocol frames, so a partial line cannot renew a lease.
#[derive(Clone, Copy, Debug)]
pub struct WorkerTimeouts {
    pub startup: Duration,
    pub idle: Duration,
    pub total: Duration,
}

impl Default for WorkerTimeouts {
    fn default() -> Self {
        Self {
            startup: Duration::from_secs(120),
            idle: Duration::from_secs(900),
            total: Duration::from_secs(7 * 24 * 60 * 60),
        }
    }
}

#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("worker operation cancelled")
    }
}

impl std::error::Error for Cancelled {}

#[derive(Serialize)]
struct WireRequest<'a> {
    version: u32,
    operation: Operation,
    workspace: &'a Path,
    threads: usize,
    spec: &'a Value,
}

#[derive(Debug, Deserialize)]
struct WireEvent {
    version: u32,
    #[serde(flatten)]
    event: Event,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
enum Event {
    Progress(Value),
    Result(Value),
    Error { message: String },
}

struct ManagedChild(Child);

impl Drop for ManagedChild {
    fn drop(&mut self) {
        signal_group(&self.0);
    }
}

/// Run one worker request. The progress callback is synchronous and should return promptly.
pub async fn run(
    config: &WorkerConfig,
    request: Request,
    cancellation: CancellationToken,
    on_progress: impl FnMut(Value),
) -> Result<Value> {
    run_with_timeouts(
        config,
        request,
        cancellation,
        WorkerTimeouts::default(),
        on_progress,
    )
    .await
}

pub async fn run_with_timeouts(
    config: &WorkerConfig,
    request: Request,
    cancellation: CancellationToken,
    timeouts: WorkerTimeouts,
    mut on_progress: impl FnMut(Value),
) -> Result<Value> {
    ensure!(
        !timeouts.startup.is_zero() && !timeouts.idle.is_zero() && !timeouts.total.is_zero(),
        "worker deadlines must be positive"
    );
    if cancellation.is_cancelled() {
        return Err(Cancelled.into());
    }
    hardware::profile()?.admit(request.threads, config.memory_limit_bytes)?;
    ensure!(
        request.spec.is_object(),
        "worker spec must be a JSON object"
    );
    let workspace = request
        .workspace
        .canonicalize()
        .context("resolve worker workspace")?;
    ensure!(workspace.is_dir(), "worker workspace must be a directory");
    let mut input = serde_json::to_vec(&WireRequest {
        version: VERSION,
        operation: request.operation,
        workspace: &workspace,
        threads: request.threads,
        spec: &request.spec,
    })?;
    ensure!(
        input.len() < MAX_MESSAGE_BYTES,
        "worker request is too large"
    );
    input.push(b'\n');

    let mut child = ManagedChild(spawn_worker(config, &workspace, request.threads)?);
    let stderr = child.0.stderr.take().context("worker stderr unavailable")?;
    let mut diagnostics = AbortOnDropHandle::new(tokio::spawn(drain_diagnostics(stderr)));
    let outcome = tokio::select! {
        biased;
        _ = cancellation.cancelled() => {
            terminate(&mut child.0).await;
            Err(Cancelled.into())
        }
        result = timeout(timeouts.total, exchange(&mut child.0, &input, timeouts, &mut on_progress)) => {
            result.context("worker exceeded its total operation deadline").and_then(|outcome| outcome)
        },
    };

    if outcome.is_err() {
        terminate(&mut child.0).await;
    }
    let diagnostics = timeout(SHUTDOWN_TIMEOUT, &mut diagnostics)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    let outcome = outcome.map_err(|error| {
        let diagnostic = diagnostics.trim();
        if diagnostic.is_empty() {
            error
        } else {
            error.context(format!("worker stderr: {diagnostic}"))
        }
    });
    if request.operation == Operation::PrepareDataset && may_have_dataset_spools(&workspace) {
        // The input worker has exited or been reaped. Cleanup takes its own spool
        // locks, leaving other active preparations untouched.
        match cleanup_dataset_spools(config, &workspace).await {
            Ok(report) => {
                on_progress(serde_json::json!({"stage": "spool_cleanup", "cleanup": report}))
            }
            Err(error) => {
                let message = format!(
                    "dataset spool cleanup failed: {error:#}; run cleanup_dataset_spools to retry"
                );
                on_progress(serde_json::json!({"stage": "spool_cleanup", "error": message}));
                // A committed result remains successful; cleanup failures must remain
                // observable without encouraging a conflicting preparation retry.
                eprintln!("{message}");
            }
        }
    }
    outcome
}

fn may_have_dataset_spools(workspace: &Path) -> bool {
    let mut pending = vec![workspace.to_path_buf()];
    let mut visited = 0;
    while let Some(directory) = pending.pop() {
        visited += 1;
        if visited > 10_000 {
            // Let the authoritative cleanup operation enforce its scan policy.
            return true;
        }
        let Ok(entries) = std::fs::read_dir(directory) else {
            return true;
        };
        for entry in entries {
            let Ok(entry) = entry else { return true };
            if entry.file_name() == ".prepare-owner.json" {
                return true;
            }
            let Ok(kind) = entry.file_type() else {
                return true;
            };
            if kind.is_dir() {
                pending.push(entry.path());
            }
        }
    }
    false
}

/// Also used during API startup to reconcile preparations killed with the service.
pub async fn cleanup_dataset_spools(config: &WorkerConfig, workspace: &Path) -> Result<Value> {
    let request = serde_json::to_vec(&WireRequest {
        version: VERSION,
        operation: Operation::CleanupDatasetSpools,
        workspace,
        threads: 1,
        spec: &serde_json::json!({}),
    })?;
    let mut input = request;
    input.push(b'\n');
    let mut child = ManagedChild(spawn_worker(config, workspace, 1)?);
    let stderr = child
        .0
        .stderr
        .take()
        .context("cleanup stderr unavailable")?;
    let mut diagnostics = AbortOnDropHandle::new(tokio::spawn(drain_diagnostics(stderr)));
    let outcome = timeout(
        Duration::from_secs(30),
        exchange(&mut child.0, &input, WorkerTimeouts::default(), &mut |_| {}),
    )
    .await
    .context("dataset spool cleanup timed out")
    .and_then(|result| result);
    if outcome.is_err() {
        terminate(&mut child.0).await;
    }
    let diagnostic = timeout(SHUTDOWN_TIMEOUT, &mut diagnostics)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    outcome.with_context(|| format!("reconcile dataset spool: {}", diagnostic.trim()))
}

pub(crate) const THREAD_VARIABLES: [&str; 7] = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
];

fn spawn_worker(config: &WorkerConfig, workspace: &Path, threads: usize) -> Result<Child> {
    python_command(config, workspace, threads, "local_ai_worker")?
        .spawn()
        .with_context(|| format!("launch worker with {}", config.python.display()))
}

pub(crate) fn python_command(
    config: &WorkerConfig,
    workspace: &Path,
    threads: usize,
    module: &str,
) -> Result<Command> {
    let interpreter = if config.python.file_name() != Some(config.python.as_os_str()) {
        // Keep the virtual environment symlink spelling used to locate pyvenv.cfg.
        std::path::absolute(&config.python).context("resolve Python executable path")?
    } else {
        config.python.clone()
    };
    let mut command = Command::new(&interpreter);
    command
        .args(["-I", "-u", "-m", module])
        .current_dir(workspace)
        .env_clear()
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("TOKENIZERS_PARALLELISM", "false")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for var in ["LANG", "LC_ALL", "LC_CTYPE"] {
        if let Some(value) = std::env::var_os(var) {
            command.env(var, value);
        }
    }
    let search_path: Vec<_> = std::env::var_os("PATH")
        .iter()
        .flat_map(std::env::split_paths)
        .filter(|path| path.is_absolute())
        .collect();
    if search_path.is_empty() {
        command.env("PATH", "/usr/local/bin:/usr/bin:/bin");
    } else {
        command.env("PATH", std::env::join_paths(search_path)?);
    }
    let thread_count = threads.to_string();
    for var in THREAD_VARIABLES {
        command.env(var, &thread_count);
    }

    let parent_pid = std::process::id() as libc::pid_t;
    let memory_limit = config.memory_limit_bytes;
    command.process_group(0);
    // SAFETY: This closure uses only async-signal-safe Linux syscalls and
    // converts errno directly. It does not allocate or access inherited locks.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) == -1 {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent_pid {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == -1 {
                return Err(io::Error::last_os_error());
            }
            if let Some(limit) = memory_limit {
                let limit = libc::rlimit {
                    rlim_cur: limit,
                    rlim_max: limit,
                };
                if libc::setrlimit(libc::RLIMIT_AS, &limit) == -1 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    Ok(command)
}

async fn exchange(
    child: &mut Child,
    input: &[u8],
    timeouts: WorkerTimeouts,
    on_progress: &mut impl FnMut(Value),
) -> Result<Value> {
    let mut stdin = child.stdin.take().context("worker stdin unavailable")?;
    timeout(timeouts.startup, stdin.write_all(input))
        .await
        .context("send worker request timed out during startup")?
        .context("send worker request")?;
    drop(stdin);
    receive_with_timeouts(child, || {}, timeouts, on_progress).await
}

/// A remote worker keeps the lease open until it supplies a terminal event.
pub(crate) async fn receive(
    child: &mut Child,
    release_lease: impl FnOnce(),
    on_progress: &mut impl FnMut(Value),
) -> Result<Value> {
    receive_with_timeouts(child, release_lease, WorkerTimeouts::default(), on_progress).await
}

async fn receive_with_timeouts(
    child: &mut Child,
    release_lease: impl FnOnce(),
    timeouts: WorkerTimeouts,
    on_progress: &mut impl FnMut(Value),
) -> Result<Value> {
    let mut stdout = BufReader::new(child.stdout.take().context("worker stdout unavailable")?);
    let mut buffer = Vec::new();
    let mut first = true;
    let terminal = loop {
        let deadline = if first {
            timeouts.startup
        } else {
            timeouts.idle
        };
        let event = timeout(deadline, next_event(&mut stdout, &mut buffer))
            .await
            .context(if first {
                "worker startup timed out before its first event"
            } else {
                "worker timed out waiting for progress or completion"
            })??
            .context("worker closed stdout before sending a terminal event")?;
        first = false;
        match event {
            Event::Progress(data) => {
                ensure!(
                    data.is_object(),
                    "worker progress data must be a JSON object"
                );
                on_progress(data);
            }
            terminal => break terminal,
        }
    };

    release_lease();
    let status = timeout(TERMINAL_TIMEOUT, async {
        ensure!(
            next_event(&mut stdout, &mut buffer).await?.is_none(),
            "worker sent an event after its terminal event"
        );
        child.wait().await.context("wait for worker")
    })
    .await
    .context("worker timed out after its terminal event")??;

    match terminal {
        Event::Result(data) => {
            ensure!(
                status.success(),
                "worker reported success but process ended with {status}"
            );
            ensure!(data.is_object(), "worker result data must be a JSON object");
            Ok(data)
        }
        Event::Error { message } => worker_error(status, &message),
        Event::Progress(_) => unreachable!("the event loop stops only on terminal events"),
    }
}

fn worker_error(status: ExitStatus, message: &str) -> Result<Value> {
    ensure!(
        !message.trim().is_empty(),
        "worker returned an empty error message"
    );
    ensure!(
        !status.success(),
        "worker returned an error and exited successfully: {message}"
    );
    bail!("worker failed ({status}): {message}")
}

async fn next_event(
    input: &mut (impl AsyncBufRead + Unpin),
    buffer: &mut Vec<u8>,
) -> Result<Option<Event>> {
    buffer.clear();
    let count = input
        .take((MAX_MESSAGE_BYTES + 1) as u64)
        .read_until(b'\n', buffer)
        .await
        .context("read worker event")?;
    if count == 0 {
        return Ok(None);
    }
    ensure!(
        count <= MAX_MESSAGE_BYTES,
        "worker event exceeds protocol size limit"
    );
    ensure!(
        buffer.last() == Some(&b'\n'),
        "worker event must end with a newline"
    );
    let event: WireEvent = serde_json::from_slice(buffer).context("decode worker event")?;
    ensure!(
        event.version == VERSION,
        "worker protocol version mismatch: expected {VERSION}, received {}",
        event.version
    );
    Ok(Some(event.event))
}

async fn terminate(child: &mut Child) {
    signal_group(child);
    let _ = child.kill().await;
}

fn signal_group(child: &Child) {
    if let Some(pid) = child.id() {
        // The child led a new process group. Signal it before wait releases its PID.
        // A worker that disowns its subprocesses breaches the worker contract.
        unsafe {
            libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
        }
    }
}

pub(crate) async fn drain_diagnostics(mut input: impl AsyncRead + Unpin) -> String {
    let mut tail = Vec::with_capacity(MAX_DIAGNOSTIC_BYTES);
    let mut buffer = [0_u8; 4096];
    while let Ok(size) = input.read(&mut buffer).await {
        if size == 0 {
            break;
        }
        let excess = (tail.len() + size).saturating_sub(MAX_DIAGNOSTIC_BYTES);
        tail.drain(..excess);
        tail.extend_from_slice(&buffer[..size]);
    }
    String::from_utf8_lossy(&tail).into_owned()
}
