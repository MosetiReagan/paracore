"""Run the existing real dashboard checks on native Linux CI runners.

Requires the built Rust binary/dashboard, an installed CPU worker, PostgreSQL
tools, agent-browser 0.34.0 and a native Chromium binary. Each suite gets its own
temporary PostgreSQL cluster, API/workspace, token and browser profile. Chromium
is headless by default, or visible with --headed on an existing display. The
existing agent-browser assertions attach through loopback CDP. No database, job
result or numerical worker is mocked.

Output contains logs, screenshots and source/environment identities. Temporary
credentials, raw datasets, model weights and browser profiles are always removed.
Use an output directory outside the source checkout for hosted artifact upload.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

from verify_api import Service
from verify_runtime_hardening import Database


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(command: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(command, cwd=cwd, text=True, timeout=45).strip()


def stop_process(process: subprocess.Popen | None, seconds: int = 10) -> None:
    if process is None:
        return
    # Every process passed here was started with start_new_session=True. Kill
    # only its private group, including Chromium renderers or an interrupted CLI.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def browser_endpoint(process: subprocess.Popen, profile: Path) -> str:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError("Chromium exited before CDP became ready; see chromium.log")
        active = profile / "DevToolsActivePort"
        if active.exists():
            lines = active.read_text().splitlines()
            if lines and lines[0].isdigit():
                endpoint = f"http://127.0.0.1:{int(lines[0])}"
                try:
                    with urllib.request.urlopen(endpoint + "/json/version", timeout=1) as response:
                        if json.load(response).get("webSocketDebuggerUrl"):
                            return endpoint
                except (OSError, ValueError):
                    pass
        time.sleep(0.1)
    raise TimeoutError("Chromium did not expose loopback CDP within 45 seconds")


def start_service(service: Service, env: dict[str, str]) -> None:
    # Service.start normally inherits DATABASE_URL. Supplying an explicit child
    # environment avoids changing the invoking process's database connection.
    with service.log.open("wb") as log:
        service.process = subprocess.Popen(
            service.command, stdout=log, stderr=log, env=env, start_new_session=True
        )
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if service.process.poll() is not None:
            raise AssertionError("Rust API exited before readiness; see service.log")
        try:
            service.request("/healthz", token="")
            return
        except urllib.error.URLError:
            time.sleep(0.1)
    raise TimeoutError("Rust API did not become healthy within 45 seconds")


def run_suite(args, name: str, script: str, env: dict[str, str]) -> dict:
    evidence = args.output / name
    evidence.mkdir()
    # Namespace and session both appear in Unix socket paths (103-byte limit).
    session = "hui-" + uuid4().hex[:12]
    result = {"suite": name, "status": "FAIL", "cleanup_errors": []}
    with tempfile.TemporaryDirectory(prefix="la-hosted-ui-") as temporary:
        root = Path(temporary)
        database = service = browser = driver = None
        endpoint = None
        try:
            database = Database(root, args.postgres_bin)
            service = Service(args.binary, args.python, root)
            service.command += [
                "--dashboard",
                str(args.source / "dashboard/dist"),
                "--max-jobs",
                "1",
                "--max-threads-per-job",
                "1",
            ]
            child_env = {
                **env,
                "DATABASE_URL": database.url,
                "AGENT_BROWSER_NAMESPACE": session,
                "PATH": str(args.postgres_bin) + os.pathsep + env["PATH"],
            }
            start_service(service, child_env)
            profile = root / "chromium-profile"
            command = [
                str(args.browser),
                "--remote-debugging-address=127.0.0.1",
                "--remote-debugging-port=0",
                "--user-data-dir=" + str(profile),
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-dev-shm-usage",
                "--password-store=basic",
                "about:blank",
            ]
            if not args.headed:
                command.insert(1, "--headless=new")
            if args.browser_no_sandbox:
                command.insert(1, "--no-sandbox")
            with (evidence / "chromium.log").open("w") as log:
                browser = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
            endpoint = browser_endpoint(browser, profile)
            child_env["LOCAL_AI_BROWSER_CDP"] = endpoint
            command = [
                str(args.python),
                str(args.source / "tests/e2e" / script),
                "--url",
                f"http://127.0.0.1:{service.port}",
                "--token-file",
                str(service.token_file),
                "--evidence",
                str(evidence),
                "--session",
                session,
            ]
            if name == "workflows":
                corpus = root / "corpus.txt"
                corpus.write_text(
                    "".join(
                        f"Document {index}: Emma Woodhouse learns from friends and family. "
                        "The village reads stories about patient learning, kind conversation, "
                        "repeated practice and reliable CPU model training.\n"
                        for index in range(128)
                    ),
                    encoding="utf-8",
                )
                command += ["--corpus", str(corpus)]
                result["corpus_sha256"] = sha256(corpus)
            started = time.monotonic()
            with (evidence / "assertions.log").open("w") as log:
                driver = subprocess.Popen(
                    command,
                    cwd=args.source,
                    env=child_env,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
                code = driver.wait(timeout=args.timeout_seconds)
            result["exit_code"] = code
            result["elapsed_seconds"] = time.monotonic() - started
            if code:
                raise AssertionError(
                    f"{name} assertions failed with exit {code}; see assertions.log"
                )
            service.stop()
            result["status"] = "PASS"
            print(f"PASS hosted {name} assertions with real PostgreSQL/API/CPU worker", flush=True)
        finally:
            cleanup = result["cleanup_errors"]
            for label, process in (
                ("assertion driver", driver),
                ("API", service and service.process),
            ):
                try:
                    if label == "API" and service is not None:
                        service.stop()
                    stop_process(process)
                except (AssertionError, OSError, subprocess.SubprocessError) as error:
                    cleanup.append(f"{label}: {type(error).__name__}: {error}")
                    try:
                        stop_process(process, seconds=1)
                    except (OSError, subprocess.SubprocessError) as fallback_error:
                        cleanup.append(
                            f"{label} fallback: {type(fallback_error).__name__}: {fallback_error}"
                        )
            if endpoint is not None:
                try:
                    with (evidence / "agent-browser-cleanup.log").open("w") as log:
                        subprocess.run(
                            [
                                "agent-browser",
                                "--namespace",
                                session,
                                "--session",
                                session,
                                "--cdp",
                                endpoint,
                                "close",
                            ],
                            env=env,
                            stdout=log,
                            stderr=log,
                            timeout=15,
                            check=True,
                        )
                except (OSError, subprocess.SubprocessError) as error:
                    cleanup.append(f"agent-browser: {type(error).__name__}: {error}")
            try:
                stop_process(browser)
            except (OSError, subprocess.SubprocessError) as error:
                cleanup.append(f"Chromium: {type(error).__name__}: {error}")
            try:
                # Also clean up a cluster whose constructor failed after pg_ctl
                # started it, before Database could be assigned above.
                if (root / "db/postmaster.pid").exists():
                    with (evidence / "postgres-stop.log").open("w") as log:
                        subprocess.run(
                            [
                                str(args.postgres_bin / "pg_ctl"),
                                "-D",
                                str(root / "db"),
                                "-m",
                                "immediate",
                                "-w",
                                "stop",
                            ],
                            stdout=log,
                            stderr=log,
                            check=True,
                            timeout=20,
                        )
            except (OSError, subprocess.SubprocessError) as error:
                cleanup.append(f"PostgreSQL: {type(error).__name__}: {error}")
            for filename in ("postgres.log", "service.log"):
                source = root / filename
                if source.exists():
                    shutil.copyfile(source, evidence / filename)
            for filename in ("browser-export.gguf", "browser-runtime.json"):
                (evidence / filename).unlink(missing_ok=True)
            if service is not None:
                for path in evidence.rglob("*"):
                    if path.is_file() and path.suffix in (".log", ".json"):
                        text = path.read_text()
                        if service.token in text:
                            path.write_text(
                                text.replace(service.token, "<redacted ephemeral token>")
                            )
                            cleanup.append("Ephemeral credential unexpectedly appeared in output")
                cleanup[:] = [
                    message.replace(service.token, "<redacted ephemeral token>")
                    for message in cleanup
                ]
            if cleanup:
                result["status"] = "FAIL"
            (evidence / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        if result["cleanup_errors"]:
            raise AssertionError(result["cleanup_errors"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--postgres-bin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--browser", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    parser.add_argument(
        "--headed", action="store_true", help="Show Chromium on the existing DISPLAY."
    )
    parser.add_argument(
        "--browser-no-sandbox",
        action="store_true",
        help="Disable only the disposable Chromium sandbox when the CI host requires it.",
    )
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.binary = args.binary.resolve()
    # Keep the venv path: resolving its interpreter symlink would bypass venv.
    args.python = args.python.absolute()
    args.browser = args.browser.resolve()
    args.postgres_bin = args.postgres_bin.resolve()
    args.output = args.output.resolve()
    if os.geteuid() == 0:
        parser.error("Run as an unprivileged user; PostgreSQL initdb refuses root")
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")
    if args.headed and not os.environ.get("DISPLAY"):
        parser.error("--headed requires an existing DISPLAY")
    for path in (
        args.binary,
        args.python,
        args.browser,
        args.source / "dashboard/dist/index.html",
        args.postgres_bin / "initdb",
    ):
        if not path.is_file():
            parser.error(f"Required built or installed file is absent: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use an empty --output directory to preserve separate executions")
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    record = {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "source_revision": capture(["git", "rev-parse", "HEAD"], cwd=args.source),
        "source_changes": capture(["git", "status", "--porcelain=v1"], cwd=args.source),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "browser_version": capture([str(args.browser), "--version"]),
        "browser_file": capture(["file", "-b", str(args.browser)]),
        "browser_sha256": sha256(args.browser),
        "browser_sandbox_disabled": args.browser_no_sandbox,
        "browser_headed": args.headed,
        "agent_browser": capture(["agent-browser", "--version"]),
        "postgresql": capture([str(args.postgres_bin / "postgres"), "--version"]),
        "node": capture(["node", "--version"]),
        "binary_sha256": sha256(args.binary),
        "source_sha256": {},
        "dashboard_asset_sha256": {},
        "suites": [],
        "status": "FAIL",
    }
    for pattern in ("crates/**/*.rs", "crates/**/*.sql", "python/**/*.py", "dashboard/src/*"):
        for path in sorted(args.source.glob(pattern)):
            if path.is_file():
                record["source_sha256"][str(path.relative_to(args.source))] = sha256(path)
    for filename in (
        "Cargo.lock",
        "uv.lock",
        "dashboard/package-lock.json",
        "tests/e2e/verify_hosted_dashboard.py",
        "tests/e2e/verify_dashboard_remediation.py",
        "tests/e2e/verify_dashboard_timestamps.py",
    ):
        record["source_sha256"][filename] = sha256(args.source / filename)
    for path in sorted((args.source / "dashboard/dist").rglob("*")):
        if path.is_file():
            record["dashboard_asset_sha256"][str(path.relative_to(args.source))] = sha256(path)
    (args.output / "environment.json").write_text(json.dumps(record, indent=2) + "\n")
    try:
        with (args.output / "worker-environment.log").open("w") as log:
            subprocess.run(
                [
                    str(args.python),
                    "-c",
                    (
                        "import platform,torch; "
                        "assert torch.version.cuda is None and torch.version.hip is None; "
                        "print(platform.machine(),platform.python_version(),torch.__version__); "
                        "print(torch.__config__.show())"
                    ),
                ],
                env=env,
                stdout=log,
                stderr=log,
                check=True,
                timeout=60,
            )
        for name, script in (
            ("workflows", "verify_dashboard_remediation.py"),
            ("timestamps", "verify_dashboard_timestamps.py"),
        ):
            record["suites"].append(run_suite(args, name, script, env))
        record["status"] = "PASS"
    finally:
        record["completed_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        (args.output / "environment.json").write_text(json.dumps(record, indent=2) + "\n")
    print("PASS hosted dashboard workflow and timestamp suites; retained evidence:", args.output)


if __name__ == "__main__":

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    main()
