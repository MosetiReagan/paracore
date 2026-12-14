use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use local_ai::{
    api, distributed, hardware, pipeline,
    worker::{self, CancellationToken, Operation, Request, WorkerConfig},
};
use serde_json::json;
use std::{
    ffi::OsString,
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Report Linux CPU, available memory, cgroup limits, and NUMA topology.
    Hardware,
    /// Start the authenticated PostgreSQL-backed API and optional dashboard.
    Serve(Box<api::ServeArgs>),
    /// Run a CPU training job across registered local and SSH workers.
    Distributed {
        #[command(subcommand)]
        command: DistributedCommand,
    },
    /// Partition a CPU model across local and SSH workers.
    Pipeline {
        #[command(subcommand)]
        command: PipelineCommand,
    },
    #[command(hide = true)]
    DistributedWorker,
    /// Execute one CPU worker operation in a local workspace.
    Run {
        /// Worker operation to run.
        operation: Operation,
        #[arg(long)]
        workspace: PathBuf,
        /// JSON specification file. Use "-" to read the specification from stdin.
        #[arg(long)]
        spec: PathBuf,
        #[arg(long, env = "PARACORE_PYTHON", default_value = "python3")]
        python: PathBuf,
        #[arg(long, default_value_t = 1)]
        threads: usize,
        /// Tune local training within the requested thread and memory limits.
        #[arg(long)]
        optimize_cpu: bool,
        /// Maximum worker virtual memory in bytes.
        #[arg(long)]
        memory_limit_bytes: Option<u64>,
    },
}

#[derive(Subcommand)]
enum PipelineCommand {
    /// Discover capacity and check placement without creating a training run.
    Plan {
        #[arg(long)]
        config: PathBuf,
    },
    /// Train a partitioned model and publish a standard inference artifact.
    Run {
        #[arg(long)]
        config: PathBuf,
    },
}

#[derive(Subcommand)]
enum DistributedCommand {
    /// Start a Gloo training job using a versioned static inventory.
    Run {
        #[arg(long)]
        config: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = parse_cli_with_legacy_environment()?;
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(run(cli))
}

fn parse_cli_with_legacy_environment() -> Result<Cli> {
    let mut args = std::env::args_os().collect::<Vec<_>>();
    match args.get(1).and_then(|value| value.to_str()) {
        Some("run") => {
            append_legacy_option(&mut args, "--python", "PARACORE_PYTHON", "LOCAL_AI_PYTHON")
        }
        Some("serve") => {
            append_legacy_option(&mut args, "--python", "PARACORE_PYTHON", "LOCAL_AI_PYTHON");
            append_legacy_option(
                &mut args,
                "--token-file",
                "PARACORE_TOKEN_FILE",
                "LOCAL_AI_TOKEN_FILE",
            );
            append_legacy_option(
                &mut args,
                "--dashboard",
                "PARACORE_DASHBOARD",
                "LOCAL_AI_DASHBOARD",
            );
        }
        _ => {}
    }
    match Cli::try_parse_from(args) {
        Ok(cli) => Ok(cli),
        Err(error) => {
            let exit_code = error.exit_code();
            error.print()?;
            std::process::exit(exit_code);
        }
    }
}

fn append_legacy_option(args: &mut Vec<OsString>, option: &str, current: &str, legacy: &str) {
    let explicitly_set = args.iter().any(|argument| {
        argument == option
            || argument
                .to_string_lossy()
                .starts_with(&format!("{option}="))
    });
    if std::env::var_os(current).is_none()
        && !explicitly_set
        && let Some(value) = std::env::var_os(legacy)
    {
        args.push(OsString::from(option));
        args.push(value);
    }
}

async fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Serve(args) => api::serve(*args).await?,
        Command::Hardware => {
            println!("{}", serde_json::to_string_pretty(&hardware::profile()?)?);
        }
        Command::Distributed {
            command: DistributedCommand::Run { config },
        } => {
            let config = distributed::Config::load(&config)?;
            let cancellation = CancellationToken::new();
            let signal_task = listen_for_signals(cancellation.clone())?;
            let result = distributed::run(config, cancellation, |rank, progress| {
                eprintln!(
                    "{}",
                    json!({"version": worker::VERSION, "type": "progress", "rank": rank, "data": progress})
                );
            })
            .await;
            signal_task.abort();
            println!("{}", serde_json::to_string(&result?)?);
        }
        Command::Pipeline { command } => {
            let (config, train) = match command {
                PipelineCommand::Plan { config } => (config, false),
                PipelineCommand::Run { config } => (config, true),
            };
            let cancellation = CancellationToken::new();
            let signal_task = listen_for_signals(cancellation.clone())?;
            let result = pipeline::run(&config, train, cancellation).await;
            signal_task.abort();
            println!("{}", serde_json::to_string(&result?)?);
        }
        Command::DistributedWorker => {
            let cancellation = CancellationToken::new();
            let signal_task = listen_for_signals(cancellation.clone())?;
            let result = distributed::serve_lease(cancellation).await;
            signal_task.abort();
            result?;
        }
        Command::Run {
            operation,
            workspace,
            spec,
            python,
            threads,
            optimize_cpu,
            memory_limit_bytes,
        } => {
            let mut spec = read_specification(&spec)?;
            if optimize_cpu {
                ensure!(
                    operation == Operation::Train,
                    "--optimize-cpu requires train"
                );
                let object = spec.as_object_mut().context("expected a training object")?;
                ensure!(
                    object.get("optimize_cpu").is_none_or(|v| v == true),
                    "--optimize-cpu conflicts with optimize_cpu in the specification"
                );
                object.insert("optimize_cpu".into(), json!(true));
            }
            let cancellation = CancellationToken::new();
            let signal_task = listen_for_signals(cancellation.clone())?;
            let output = worker::run(
                &WorkerConfig {
                    python,
                    memory_limit_bytes,
                },
                Request {
                    operation,
                    workspace,
                    threads,
                    spec,
                },
                cancellation,
                |progress| {
                    eprintln!(
                        "{}",
                        json!({"version": worker::VERSION, "type": "progress", "data": progress})
                    )
                },
            )
            .await;
            signal_task.abort();
            println!("{}", serde_json::to_string(&output?)?);
        }
    }
    Ok(())
}

fn read_specification(path: &Path) -> Result<serde_json::Value> {
    let mut input = Vec::new();
    let limit = (worker::MAX_MESSAGE_BYTES + 1) as u64;
    if path == Path::new("-") {
        io::stdin().lock().take(limit).read_to_end(&mut input)?;
    } else {
        File::open(path)
            .with_context(|| format!("open specification {}", path.display()))?
            .take(limit)
            .read_to_end(&mut input)?;
    }
    ensure!(
        input.len() <= worker::MAX_MESSAGE_BYTES,
        "specification is too large"
    );
    serde_json::from_slice(&input).context("decode JSON specification")
}

fn listen_for_signals(cancellation: CancellationToken) -> Result<tokio::task::JoinHandle<()>> {
    use tokio::signal::unix::{SignalKind, signal};

    let mut interrupt = signal(SignalKind::interrupt()).context("register SIGINT handler")?;
    let mut terminate = signal(SignalKind::terminate()).context("register SIGTERM handler")?;
    Ok(tokio::spawn(async move {
        tokio::select! {
            _ = interrupt.recv() => {},
            _ = terminate.recv() => {},
        }
        cancellation.cancel();
    }))
}
