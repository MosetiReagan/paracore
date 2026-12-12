use anyhow::{Context, Result};
use local_ai::worker::{self, CancellationToken, Operation, Request, WorkerConfig};
use serde_json::{Value, json};
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Stdio, time::Duration};
use tempfile::TempDir;
use tokio::io::AsyncWriteExt;

struct Fixture {
    workspace: TempDir,
    config: WorkerConfig,
}

impl Fixture {
    fn new(script: &str) -> Result<Self> {
        let workspace = tempfile::tempdir()?;
        let interpreter = workspace.path().join("fixture-worker");
        fs::write(&interpreter, format!("#!/bin/sh\nset -eu\n{script}"))?;
        fs::set_permissions(&interpreter, fs::Permissions::from_mode(0o700))?;
        Ok(Self {
            workspace,
            config: WorkerConfig {
                python: interpreter,
                memory_limit_bytes: None,
            },
        })
    }

    fn request(&self) -> Request {
        Request {
            operation: Operation::PrepareDataset,
            workspace: self.workspace.path().to_owned(),
            threads: 1,
            spec: json!({"input": "uploads/data.txt"}),
        }
    }

    async fn run(&self) -> Result<Value> {
        worker::run(
            &self.config,
            self.request(),
            CancellationToken::new(),
            |_| {},
        )
        .await
    }
}

#[tokio::test]
async fn passes_a_versioned_request_and_collects_progress_and_result() -> Result<()> {
    let fixture = Fixture::new(
        r#"
test "$1" = "-I" && test "$2" = "-u" && test "$3" = "-m" && test "$4" = "local_ai_worker"
test -z "${DATABASE_URL:-}" && test -z "${LOCAL_AI_API_TOKEN:-}" && test -z "${PYTHONPATH:-}"
test "$CUDA_VISIBLE_DEVICES" = "" && test "$OMP_NUM_THREADS" = "1"
cat > request.json
printf '%s\n' '{"version":1,"type":"progress","data":{"step":3}}'
printf '%s\n' '{"version":1,"type":"result","data":{"dataset":"datasets/demo"}}'
"#,
    )?;
    let mut updates = Vec::new();
    let result = worker::run(
        &fixture.config,
        fixture.request(),
        CancellationToken::new(),
        |event| updates.push(event),
    )
    .await?;
    let request: Value =
        serde_json::from_slice(&fs::read(fixture.workspace.path().join("request.json"))?)?;
    assert_eq!(
        request,
        json!({
            "version": 1,
            "operation": "prepare_dataset",
            "workspace": fixture.workspace.path().canonicalize()?,
            "threads": 1,
            "spec": {"input": "uploads/data.txt"}
        })
    );
    assert_eq!(updates, [json!({"step": 3})]);
    assert_eq!(result, json!({"dataset": "datasets/demo"}));
    Ok(())
}

#[tokio::test]
async fn rejects_invalid_framing_and_wrong_exit_status() -> Result<()> {
    for (script, diagnostic) in [
        (
            "cat >/dev/null\nprintf '%s\\n' '{\"version\":2,\"type\":\"result\",\"data\":{}}'",
            "version mismatch",
        ),
        (
            "cat >/dev/null\nprintf '%s' '{\"version\":1,\"type\":\"result\",\"data\":{}}'",
            "must end with a newline",
        ),
        (
            "cat >/dev/null\nprintf '%s\\n' '{\"version\":1,\"type\":\"result\",\"data\":{}}' '{\"version\":1,\"type\":\"progress\",\"data\":{}}'",
            "after its terminal event",
        ),
        (
            "cat >/dev/null\nprintf '%s\\n' '{\"version\":1,\"type\":\"result\",\"data\":{}}'\nexit 3",
            "reported success but process ended",
        ),
        (
            "cat >/dev/null\nprintf '%s\\n' '{\"version\":1,\"type\":\"error\",\"data\":{\"message\":\"bad spec\"}}'\nexit 2",
            "bad spec",
        ),
    ] {
        let error = Fixture::new(script)?.run().await.unwrap_err();
        assert!(format!("{error:#}").contains(diagnostic), "{error:#}");
    }
    Ok(())
}

#[tokio::test]
async fn caps_protocol_lines_and_stderr_without_deadlock() -> Result<()> {
    let fixture = Fixture::new(
        r#"
cat >/dev/null
head -c 524288 /dev/zero | tr '\000' x >&2
printf '%s\n' retained-diagnostic >&2
head -c 1048577 /dev/zero | tr '\000' x
"#,
    )?;
    let error = tokio::time::timeout(Duration::from_secs(10), fixture.run())
        .await?
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("protocol size limit"));
    assert!(message.contains("retained-diagnostic"));
    assert!(message.len() < 17 * 1024);
    Ok(())
}

#[tokio::test]
async fn cancellation_kills_the_worker_before_returning() -> Result<()> {
    let fixture = Fixture::new(
        r#"
cat >/dev/null
printf '%s\n' "$$" > pid
sleep 60
"#,
    )?;
    let cancellation = CancellationToken::new();
    let request = fixture.request();
    let config = fixture.config.clone();
    let task = tokio::spawn({
        let cancellation = cancellation.clone();
        async move { worker::run(&config, request, cancellation, |_| {}).await }
    });
    let pid = wait_for_worker_pid(fixture.workspace.path()).await?;

    cancellation.cancel();
    let result = tokio::time::timeout(Duration::from_secs(5), task).await??;
    assert!(result.unwrap_err().is::<worker::Cancelled>());
    assert!(!Path::new(&format!("/proc/{pid}")).exists());
    Ok(())
}

async fn wait_for_worker_pid(workspace: &Path) -> Result<u32> {
    let pid_file = workspace.join("pid");
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(contents) = fs::read_to_string(&pid_file)
                && let Ok(pid) = contents.trim().parse::<u32>()
            {
                break pid;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("worker never started")
}

#[tokio::test]
async fn explicit_memory_limit_reaches_the_worker() -> Result<()> {
    let mut fixture = Fixture::new(
        r#"
cat >/dev/null
test "$(ulimit -v)" = 65536
printf '%s\n' '{"version":1,"type":"result","data":{}}'
"#,
    )?;
    fixture.config.memory_limit_bytes = Some(64 * 1024 * 1024);
    assert_eq!(fixture.run().await?, json!({}));
    Ok(())
}

#[tokio::test]
async fn deadlines_reap_silent_stalled_and_chatty_workers() -> Result<()> {
    use worker::WorkerTimeouts;

    for (script, startup, idle, total, diagnostic) in [
        (
            "cat >/dev/null\nprintf '%s\\n' \"$$\" > pid\nexec sleep 60",
            150,
            1000,
            3000,
            "startup timed out",
        ),
        (
            "cat >/dev/null\nprintf '%s\\n' \"$$\" > pid\nprintf '%s\\n' '{\"version\":1,\"type\":\"progress\",\"data\":{}}'\nexec sleep 60",
            1000,
            150,
            3000,
            "waiting for progress or completion",
        ),
        (
            "cat >/dev/null\nprintf '%s\\n' \"$$\" > pid\nprintf '%s' '{\"version\":1'\nexec sleep 60",
            150,
            1000,
            3000,
            "startup timed out",
        ),
        (
            "cat >/dev/null\nprintf '%s\\n' \"$$\" > pid\nwhile true; do printf '%s\\n' '{\"version\":1,\"type\":\"progress\",\"data\":{}}'; sleep 0.02; done",
            1000,
            1000,
            250,
            "total operation deadline",
        ),
    ] {
        let fixture = Fixture::new(script)?;
        let error = tokio::time::timeout(
            Duration::from_secs(4),
            worker::run_with_timeouts(
                &fixture.config,
                fixture.request(),
                CancellationToken::new(),
                WorkerTimeouts {
                    startup: Duration::from_millis(startup),
                    idle: Duration::from_millis(idle),
                    total: Duration::from_millis(total),
                },
                |_| {},
            ),
        )
        .await?
        .unwrap_err();
        assert!(format!("{error:#}").contains(diagnostic), "{error:#}");
        let pid = fs::read_to_string(fixture.workspace.path().join("pid"))?;
        assert!(!Path::new(&format!("/proc/{}", pid.trim())).exists());
    }
    Ok(())
}

#[tokio::test]
async fn worker_crash_after_registration_is_observable() -> Result<()> {
    let fixture = Fixture::new(
        "cat >/dev/null\nprintf '%s\\n' '{\"version\":1,\"type\":\"progress\",\"data\":{\"stage\":\"registered\"}}'\nkill -KILL $$",
    )?;
    let mut progress = Vec::new();
    let error = worker::run(
        &fixture.config,
        fixture.request(),
        CancellationToken::new(),
        |event| progress.push(event),
    )
    .await
    .unwrap_err();
    assert_eq!(progress, [json!({"stage": "registered"})]);
    assert!(format!("{error:#}").contains("closed stdout before sending a terminal event"));
    Ok(())
}

#[tokio::test]
async fn startup_deadline_also_bounds_blocked_request_delivery() -> Result<()> {
    let fixture = Fixture::new("printf '%s\\n' \"$$\" > pid\nexec sleep 60")?;
    let mut request = fixture.request();
    request.spec = json!({"payload": "x".repeat(256 * 1024)});
    let error = tokio::time::timeout(
        Duration::from_secs(4),
        worker::run_with_timeouts(
            &fixture.config,
            request,
            CancellationToken::new(),
            worker::WorkerTimeouts {
                startup: Duration::from_millis(150),
                idle: Duration::from_secs(1),
                total: Duration::from_secs(3),
            },
            |_| {},
        ),
    )
    .await?
    .unwrap_err();
    assert!(
        format!("{error:#}").contains("send worker request timed out"),
        "{error:#}"
    );
    let pid = fs::read_to_string(fixture.workspace.path().join("pid"))?;
    assert!(!Path::new(&format!("/proc/{}", pid.trim())).exists());
    Ok(())
}

#[tokio::test]
async fn abrupt_cli_exit_signals_the_worker() -> Result<()> {
    let fixture = Fixture::new(
        r#"
cat >/dev/null
test -z "${DATABASE_URL:-}" && test -z "${LOCAL_AI_API_TOKEN:-}" && test -z "${PYTHONPATH:-}"
printf '%s\n' "$$" > pid
exec sleep 60
"#,
    )?;
    let spec = fixture.workspace.path().join("spec.json");
    fs::write(&spec, "{}")?;
    let mut cli = tokio::process::Command::new(env!("CARGO_BIN_EXE_paracore"))
        .args(["run", "train", "--workspace"])
        .arg(fixture.workspace.path())
        .arg("--spec")
        .arg(spec)
        .env("PARACORE_PYTHON", &fixture.config.python)
        .env("LOCAL_AI_API_TOKEN", "fixture-value")
        .env("DATABASE_URL", "fixture-value")
        .env("PYTHONPATH", "/tmp")
        .stdout(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    let pid = wait_for_worker_pid(fixture.workspace.path()).await?;

    cli.kill().await?;
    let stat = format!("/proc/{pid}/stat");
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match fs::read_to_string(&stat) {
                // The worker can be a zombie until the namespace reaper collects it.
                Ok(stat)
                    if stat
                        .rsplit_once(") ")
                        .is_some_and(|(_, fields)| fields.starts_with('Z')) =>
                {
                    break Ok(());
                }
                // procfs can return ESRCH if the task disappears after opening stat.
                Err(error)
                    if error.kind() == std::io::ErrorKind::NotFound
                        || error.raw_os_error() == Some(libc::ESRCH) =>
                {
                    break Ok(());
                }
                Err(error) => break Err(error),
                _ => tokio::time::sleep(Duration::from_millis(10)).await,
            }
        }
    })
    .await
    .context("worker stayed alive after its parent was killed")??;
    Ok(())
}

#[tokio::test]
async fn ssh_lease_eof_revokes_and_reaps_a_worker() -> Result<()> {
    verify_lease_revocation(None, "SSH worker lease closed").await
}

#[tokio::test]
async fn ssh_lease_rejects_malformed_heartbeat_and_reaps_a_worker() -> Result<()> {
    verify_lease_revocation(
        Some(b"{\"version\":2,\"type\":\"heartbeat\"}\n{\"version\":1,\"type\":\"heartbeat\"}\n"),
        "unsupported SSH lease heartbeat version",
    )
    .await
}

async fn verify_lease_revocation(frames: Option<&[u8]>, reason: &str) -> Result<()> {
    let fixture = Fixture::new(
        r#"
cat >/dev/null
printf '%s\n' "$$" > pid
exec sleep 60
"#,
    )?;
    let lease = json!({
        "version": 2,
        "workspace": fixture.workspace.path(),
        "python": fixture.config.python,
        "threads": 1,
        "memory_limit_bytes": null,
        "spec": {}
    });
    let mut remote = tokio::process::Command::new(env!("CARGO_BIN_EXE_paracore"))
        .arg("distributed-worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let mut lease_channel = remote.stdin.take().context("lease pipe not opened")?;
    lease_channel
        .write_all(format!("{lease}\n").as_bytes())
        .await?;
    let pid = wait_for_worker_pid(fixture.workspace.path()).await?;
    let _open_lease = if let Some(frames) = frames {
        lease_channel.write_all(frames).await?;
        Some(lease_channel)
    } else {
        drop(lease_channel);
        None
    };

    let output = tokio::time::timeout(Duration::from_secs(5), remote.wait_with_output()).await??;
    assert!(!output.status.success());
    let terminal: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(terminal["type"], "error");
    assert_eq!(terminal["data"]["message"], reason);
    assert!(!Path::new(&format!("/proc/{pid}")).exists());
    Ok(())
}
