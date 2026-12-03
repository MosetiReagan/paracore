"""Defensive checks on a disposable API, database and non-sensitive artifact fixtures."""
import argparse
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import ssl
import subprocess
import tempfile
import time


def shell(args, **kwargs):
    return subprocess.run([str(part) for part in args], text=True, capture_output=True, **kwargs)


def free_port():
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        return candidate.getsockname()[1]


def expect(flag, description):
    if not flag:
        raise AssertionError(description)
    print(f"PASS {description}", flush=True)


def find_python_child(root):
    """Locate only a process descended from this disposable supervisor."""
    todo = [root]
    seen = set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        path = Path(f"/proc/{pid}")
        try:
            if pid != root and "python" in (path / "comm").read_text():
                return pid
            for task in (path / "task").iterdir():
                todo.extend(int(child) for child in (task / "children").read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--postgres-bin", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="la-security-") as temp:
        path = Path(temp)
        path.chmod(0o700)
        db_dir = path / "pg"
        db_port = 55483
        db_user = os.environ.get("USER", "boxd")
        pg_ctl = args.postgres_bin / "pg_ctl"
        init = shell([args.postgres_bin / "initdb", "-D", db_dir, "-A", "trust", "-U", db_user])
        if init.returncode:
            raise RuntimeError(init.stderr)
        boot = shell([
            pg_ctl, "-D", db_dir, "-l", path / "postgres.log",
            "-o", f"-h '' -k {path} -p {db_port}", "-w", "start",
        ])
        if boot.returncode:
            raise RuntimeError(boot.stderr + (path / "postgres.log").read_text())
        try:
            execute(args, path, db_user, db_port)
        finally:
            stop = shell([pg_ctl, "-D", db_dir, "-m", "fast", "-w", "stop"])
            if stop.returncode:
                raise RuntimeError(stop.stderr)


def execute(args, path, db_user, db_port):
    token_file = path / "token"
    link_file = path / "token-link"
    workspace = path / "workspace"
    token = secrets.token_hex(32)
    token_file.write_text(token + "\n")
    link_file.symlink_to(token_file)
    port = free_port()
    environ = os.environ.copy()
    environ.update({
        "DATABASE_URL": f"postgresql://{db_user}@localhost/postgres?host={path}&port={db_port}",
        "LOCAL_AI_AUDIT_SECRET_MARKER": secrets.token_hex(32),
    })
    base = [args.binary, "serve", "--workspace", workspace, "--python", args.python]
    loopback = [*base, "--bind", f"127.0.0.1:{port}"]
    token_file.chmod(0o644)
    mode = shell([*loopback, "--token-file", token_file], env=environ, timeout=5)
    expect(mode.returncode != 0 and "owner-only" in mode.stderr, "world-readable token refuses startup")
    token_file.chmod(0o600)
    link = shell([*loopback, "--token-file", link_file], env=environ, timeout=5)
    expect(link.returncode != 0 and "open API token" in link.stderr, "symbolic-link token refuses startup")
    remote = shell([*base, "--bind", "0.0.0.0:0", "--token-file", token_file], env=environ, timeout=5)
    expect(remote.returncode != 0 and "requires --allow-remote and TLS" in remote.stderr,
           "non-loopback plaintext refused before socket bind")
    no_cert = shell([*base, "--bind", "0.0.0.0:0", "--allow-remote",
                     "--token-file", token_file], env=environ, timeout=5)
    expect(no_cert.returncode != 0 and "--tls-cert" in no_cert.stderr and "--tls-key" in no_cert.stderr,
           "non-loopback opt-in requires both TLS files")

    cert, key = path / "cert.pem", path / "key.pem"
    shell(["openssl", "req", "-new", "-newkey", "rsa:2048", "-nodes", "-x509",
           "-keyout", key, "-out", cert, "-days", "1", "-subj", "/CN=127.0.0.1",
           "-addext", "subjectAltName=IP:127.0.0.1"], check=True)
    context = ssl.create_default_context(cafile=cert)

    def request(method, target, bearer=token, data=None):
        headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=10)
        try:
            conn.request(method, target, data, headers)
            result = conn.getresponse()
            return result.status, dict(result.getheaders()), result.read()
        finally:
            conn.close()

    def sql(statement):
        result = shell([args.postgres_bin / "psql", "-XAt", "-U", db_user,
                        "-h", path, "-p", db_port, "-d", "postgres", "-c", statement], check=True)
        return result.stdout.strip()

    @contextmanager
    def live():
        with tempfile.TemporaryFile() as logfile:
            proc = subprocess.Popen([str(part) for part in [
                *loopback, "--token-file", token_file, "--tls-cert", cert, "--tls-key", key,
                "--max-upload-bytes", "32768"]], env=environ, stdout=logfile, stderr=logfile)
            try:
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        logfile.seek(0)
                        raise RuntimeError(logfile.read().decode())
                    try:
                        if request("GET", "/healthz", bearer=None)[0] == 200:
                            break
                    except (OSError, http.client.HTTPException):
                        time.sleep(.05)
                else:
                    raise TimeoutError("HTTPS startup")
                yield proc
            finally:
                proc.terminate()
                proc.wait(timeout=10)
                expect(proc.returncode == 0, "SIGTERM drains and exits cleanly")

    with live() as supervisor:
        for method, target in [
            ("GET", "/api/v1/hardware"), ("GET", "/api/v1/settings"),
            ("GET", "/api/v1/projects"), ("POST", "/api/v1/projects"),
            ("GET", "/api/v1/unknown")
        ]:
            status, headers, _ = request(method, target, None)
            expect(status == 401 and headers.get("www-authenticate") == "Bearer",
                   f"{method} {target} requires a bearer token")
        expect(request("GET", "/api/v1/projects", "invalid")[0] == 401, "invalid bearer rejected")
        status, headers, body = request("GET", "/api/v1/projects")
        expect(status == 200 and headers.get("cache-control") == "no-store" and json.loads(body) == [],
               "validated HTTPS, valid bearer and no-store")
        try:
            wrong = http.client.HTTPSConnection("127.0.0.1", port, timeout=3)
            wrong.request("GET", "/healthz")
        except ssl.SSLCertVerificationError:
            print("PASS HTTPS rejects certificate with an untrusted CA", flush=True)
        else:
            raise AssertionError("expected an untrusted certificate error")
        finally:
            wrong.close()

        projects = []
        for name in ("Audit Project A", "Audit Project B"):
            status, _, body = request("POST", "/api/v1/projects", data={"name": name})
            expect(status == 201, f"create {name}")
            projects.append(json.loads(body)["id"])
        expect({item["id"] for item in json.loads(request("GET", "/api/v1/projects")[2])} == set(projects),
               "both project IDs visible to the single operator token")
        project, other = projects
        base_route = f"/api/v1/projects/{project}"
        other_route = f"/api/v1/projects/{other}"
        plain = b"ordinary source text for defensive audit\n"
        upload = f"{base_route}/sources/example.txt"
        download = f"{base_route}/artifacts/sources/example.txt"

        expect(request("PUT", upload, bearer=None, data=plain)[0] == 401, "unauthenticated upload denied")
        expect(request("PUT", f"{base_route}/sources/example.exe", data=plain)[0] == 400,
               "unsupported upload extension denied")
        expect(request("PUT", f"{base_route}/sources/large.txt", data=b"A" * 32769)[0] == 413,
               "configured 32768-byte upload limit enforced")
        expect(request("PUT", upload, data=plain)[0] == 201, "ordinary TXT upload published")
        expect(request("PUT", upload, data=plain)[0] == 409, "same-name upload cannot overwrite")
        expect(request("GET", download, bearer=None)[0] == 401, "unauthenticated download denied")
        status, headers, body = request("GET", download)
        expect(status == 200 and body == plain
               and headers.get("content-disposition") == "attachment"
               and headers.get("x-content-type-options") == "nosniff",
               "auth download preserves bytes and forces browser attachment")
        expect(request("GET", f"{other_route}/artifacts/sources/example.txt")[0] == 404,
               "other project namespace cannot resolve the first project's file")

        outside = path / "outside.txt"
        outside.write_text("Non-sensitive synthetic fixture outside the project.")
        (workspace / "projects" / project / "outside-link.txt").symlink_to(outside)
        expect(request("GET", f"{base_route}/artifacts/outside-link.txt")[0] == 404,
               "locally planted artifact symlink is rejected")
        listing = json.loads(request("GET", f"{base_route}/artifacts")[2])
        expect(all(artifact["path"] != "outside-link.txt" for artifact in listing),
               "locally planted symlink omitted from listing")
        expect(sql("SELECT count(*) FROM audit_log WHERE action='project.create'") == "2",
               "project mutations recorded in real application audit log")
        expect(sql("SELECT count(*) FROM audit_log WHERE action='source.upload'") == "1",
               "successful source upload recorded once, rejected uploads add no success records")
        expect(sql("SELECT count(*) FROM audit_log WHERE action IN ('auth.fail','auth.failure')") == "0",
               "authentication denials have no corresponding event type in audit_log")

        job_route = f"{base_route}/jobs"
        status, _, body = request("POST", job_route, data={
            "operation": "create_model", "threads": 1, "spec": {"output": "bounded", "seed": 1,
            "config": {"d_model": 32, "n_heads": 4, "n_layers": 2, "d_ff": 64, "block_size": 32,
                       "vocab_size": 128}}
        })
        expect(status == 202, "real model factory job accepted")
        job_id = json.loads(body)["id"]
        environment = None
        observed_pid = None
        terminal = None
        for _ in range(120):
            if environment is None:
                observed_pid = find_python_child(supervisor.pid)
                if observed_pid:
                    try:
                        contents = Path(f"/proc/{observed_pid}/environ").read_bytes()
                        environment = {item.split(b"=", 1)[0] for item in contents.split(b"\x00")}
                    except (FileNotFoundError, ProcessLookupError):
                        pass
            status, _, body = request("GET", f"/api/v1/jobs/{job_id}")
            result = json.loads(body)
            if result["state"] in {"succeeded", "failed", "canceled", "interrupted"}:
                terminal = result
                break
            time.sleep(.05)
        expect(terminal and terminal["state"] == "succeeded", "real model factory job succeeds")
        expect(environment is not None and b"OMP_NUM_THREADS" in environment
               and b"LOCAL_AI_AUDIT_SECRET_MARKER" not in environment
               and b"DATABASE_URL" not in environment,
               "actual Python process has CPU thread settings and omits server secret variables")
        expect(not Path(f"/proc/{observed_pid}").exists(), "completed Python worker was reaped")
        expect(sql(f"SELECT count(*) FROM audit_log WHERE job_id='{job_id}' "
                   "AND action IN ('job.queue','job.start','job.succeeded')") == "3",
               "queue, start and successful termination recorded in audit_log")

        sql("ALTER TABLE audit_log ADD CONSTRAINT fixture_reject_upload "
            "CHECK (action <> 'source.upload') NOT VALID")
        fault_upload = f"{base_route}/sources/audit-fault.txt"
        before = sql("SELECT count(*) FROM audit_log WHERE action='source.upload'")
        first = request("PUT", fault_upload, data=plain)[0]
        stored = request("GET", f"{base_route}/artifacts/sources/audit-fault.txt")[0]
        retry = request("PUT", fault_upload, data=plain)[0]
        after = sql("SELECT count(*) FROM audit_log WHERE action='source.upload'")
        print(f"OBSERVED database audit-write fault: upload={first} artifact_get={stored} "
              f"retry={retry} new_audit_rows={int(after) - int(before)}", flush=True)
        if (first, stored, retry, before == after) != (500, 200, 409, True):
            raise AssertionError("upload audit-fault behavior changed; inspect recorded statuses")
        sql("ALTER TABLE audit_log DROP CONSTRAINT fixture_reject_upload")

    rotated = secrets.token_hex(32)
    token_file.write_text(rotated + "\n")
    with live():
        expect(request("GET", "/api/v1/projects")[0] == 401, "prior token invalid after restart and rotation")
        expect(request("GET", "/api/v1/projects", bearer=rotated)[0] == 200,
               "rotated token authenticated and PostgreSQL persisted projects")


if __name__ == "__main__":
    main()
