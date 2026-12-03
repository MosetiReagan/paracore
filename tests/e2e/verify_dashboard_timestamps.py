"""Probe native timestamp serialization and the dashboard using a disposable API/DB.

Start a fresh Rust API/database with the installed worker and built dashboard.
The probe creates a genuine model job and changes only that completed job's test
timestamp through PostgreSQL. Never point DATABASE_URL at a production database.
No worker result or job state is fabricated. Credentials are not printed.
"""

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from uuid import UUID

from verify_dashboard_remediation import Browser

INSTANTS = (
    "2026-12-03T16:01:00+00:00",
    "2026-12-03T16:01:00.000001+00:00",
    "2026-12-03T16:01:00.1+00:00",
    "2026-12-03T16:01:00.100001+00:00",
    "2026-12-03T17:01:00.100002+01:00",
    "2026-12-03T08:01:00.100003-08:00",
    "2026-12-03T16:01:01+00:00",
    "2026-12-03T16:01:01.000001+00:00",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--session", default="frontend-timestamp-probe")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    token = args.token_file.read_text().strip()

    def api(path: str, body: dict | None = None):
        request = urllib.request.Request(
            args.url.rstrip("/") + "/api/v1" + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    project = api("/projects", {"name": "Native timestamp ordering verification"})
    job = api(
        f"/projects/{project['id']}/jobs",
        {
            "operation": "create_model",
            "threads": 1,
            "spec": {
                "output": "models/timestamp-probe",
                "seed": 17,
                "config": {
                    "vocab_size": 32,
                    "block_size": 8,
                    "d_model": 8,
                    "n_heads": 2,
                    "n_layers": 1,
                    "d_ff": 16,
                    "dropout": 0,
                },
            },
        },
    )
    job_id = str(UUID(job["id"]))
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = api("/jobs/" + job_id)
        if job["state"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    assert job["state"] == "succeeded", job
    print("PASS genuine CPU model job completed", job_id, flush=True)

    def set_timestamp(instant: str):
        assert instant in INSTANTS
        sql = (
            f"UPDATE jobs SET updated_at='{instant}'::timestamptz "
            f"WHERE id='{job_id}'::uuid RETURNING updated_at::text, "
            "extract(epoch FROM updated_at)::text;"
        )
        changed = subprocess.run(
            ["psql", "--dbname", os.environ["DATABASE_URL"], "-XAt", "-v", "ON_ERROR_STOP=1"],
            input=sql,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if changed.returncode:
            raise AssertionError("Could not update disposable test timestamp")
        detail = api("/jobs/" + job_id)
        listed = next(row for row in api(f"/projects/{project['id']}/jobs") if row["id"] == job_id)
        assert detail["state"] == "succeeded" and detail["result"] == job["result"]
        assert listed["updated_at"] == detail["updated_at"]
        record = {
            "input_instant": instant,
            "postgres": changed.stdout.strip(),
            "api_list": listed["updated_at"],
            "api_detail": detail["updated_at"],
        }
        print("NATIVE", json.dumps(record), flush=True)
        return record

    records = [set_timestamp(instant) for instant in INSTANTS]
    pairs = [[records[a]["api_detail"], records[b]["api_detail"]] for a, b in ((0, 1), (2, 3))]
    comparison = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            (
                "import fs from 'node:fs'; const pairs=JSON.parse(fs.readFileSync(0,'utf8'));"
                "console.log(JSON.stringify(pairs.map(([older,newer])=>({older,newer,"
                "legacy_newer_wins:newer>older,date_parse_equal:Date.parse(older)===Date.parse(newer)}))));"
            ),
        ],
        input=json.dumps(pairs),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    counterexamples = json.loads(comparison.stdout)
    assert all(
        not pair["legacy_newer_wins"] and pair["date_parse_equal"] for pair in counterexamples
    )
    (args.evidence / "native-serialization.json").write_text(
        json.dumps({"records": records, "javascript_counterexamples": counterexamples}, indent=2)
        + "\n"
    )
    print(
        "PASS actual PostgreSQL/Rust variable-precision counterexamples",
        counterexamples,
        flush=True,
    )
    if args.native_only:
        return

    initial = set_timestamp(INSTANTS[0])["api_detail"]
    browser = Browser(args.session)
    try:
        browser.command("--headed", "open", args.url)
        browser.command("set", "viewport", "1440", "1000")
        browser.text("Connect to Local AI")
        browser.js(
            "(() => { const input=document.querySelector('input[name=token]');"
            "Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(input,"
            + json.dumps(token)
            + "); input.form.requestSubmit(); })()"
        )
        browser.wait(
            "authenticated workbench", "document.querySelector('main h1')?.textContent==='Overview'"
        )
        browser.navigate("Experiments")

        def observe(expected: str):
            expression = """(() => {
              const row=document.querySelector('tr.selected-row time')?.getAttribute('datetime');
              const detail=document.querySelector('.job-actions')?.closest('section')
                ?.querySelectorAll('time')[1]?.getAttribute('datetime');
              return row===EXPECTED && detail===EXPECTED ? {row,detail} : null;
            })()""".replace("EXPECTED", json.dumps(expected))
            return browser.wait("chronological UI update " + expected, expression, timeout=10)

        observed = [observe(initial)]
        for instant in INSTANTS[1:]:
            observed.append(observe(set_timestamp(instant)["api_detail"]))
        (args.evidence / "browser-timestamps.json").write_text(
            json.dumps(observed, indent=2) + "\n"
        )
        browser.command("screenshot", str(args.evidence / "timestamp-state.png"))
        errors = browser.command("errors")
        assert not errors.get("errors"), errors
        print("BROWSER ERRORS", errors, flush=True)
        print("BROWSER CONSOLE", browser.command("console"), flush=True)
        print("PASS focused native API/browser microsecond ordering", flush=True)
    finally:
        browser.command("close")


if __name__ == "__main__":
    main()
