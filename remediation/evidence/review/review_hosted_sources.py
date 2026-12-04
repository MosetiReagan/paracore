"""Record independent hosted-workflow static and product-boundary checks."""

import argparse
import datetime
import hashlib
import json
import re
import subprocess

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--browser-source", required=True)
    args = parser.parse_args()
    from pathlib import Path

    source, browser_source = Path(args.source), Path(args.browser_source)
    baseline = "6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d"
    paths = subprocess.check_output(
        [
            "git",
            "ls-files",
            "crates",
            "python",
            "dashboard/src",
            "scripts",
            "Cargo.toml",
            "Cargo.lock",
            "pyproject.toml",
            "uv.lock",
            "rust-toolchain.toml",
            "dashboard/package.json",
            "dashboard/package-lock.json",
        ],
        cwd=source,
        text=True,
    ).splitlines()
    for name in paths:
        expected = subprocess.check_output(["git", "show", baseline + ":" + name], cwd=source)
        assert (source / name).read_bytes() == expected, name

    checked = {}
    for name in ("ci.yml", "install.yml"):
        relative = ".github/workflows/" + name
        path = source / relative
        checked[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        definition = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        assert definition["permissions"] == {"contents": "read"}
        assert "pull_request_target" not in definition["on"]
        for job in definition["jobs"].values():
            for step in job["steps"]:
                if "uses" in step:
                    assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"]), step["uses"]
                    if step["uses"].startswith("actions/checkout@"):
                        assert step["with"]["persist-credentials"] == "false"
    ci = yaml.load((source / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    install = yaml.load(
        (source / ".github/workflows/install.yml").read_text(), Loader=yaml.BaseLoader
    )
    native = ["ubuntu-24.04", "ubuntu-24.04-arm"]
    assert ci["defaults"]["run"]["shell"] == "bash"
    for key in ("runtime", "worker", "browser"):
        job = ci["jobs"][key]
        assert job["strategy"]["matrix"]["runner"] == native
        uploads = [
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("actions/upload-artifact@")
        ]
        assert uploads and all(step.get("if") == "always()" for step in uploads)
    assert install["jobs"]["install"]["strategy"]["matrix"]["runner"] == native
    assert install["jobs"]["install"]["defaults"]["run"]["shell"] == "bash"
    assert "procps" in install["jobs"]["install"]["steps"][0]["run"]
    for name in (
        "verify_hosted_dashboard.py",
        "verify_dashboard_remediation.py",
        "verify_dashboard_timestamps.py",
    ):
        path = browser_source / "tests/e2e" / name
        checked["browser-checkout/tests/e2e/" + name] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    executions = []
    commands = [
        [
            "go",
            "run",
            "github.com/rhysd/actionlint/cmd/actionlint@v1.7.7",
            ".github/workflows/ci.yml",
            ".github/workflows/install.yml",
        ],
        [
            str(source / ".venv/bin/ruff"),
            "check",
            str(browser_source / "tests/e2e/verify_hosted_dashboard.py"),
            str(browser_source / "tests/e2e/verify_dashboard_remediation.py"),
        ],
        [
            str(source / ".venv/bin/ruff"),
            "format",
            "--check",
            str(browser_source / "tests/e2e/verify_hosted_dashboard.py"),
            str(browser_source / "tests/e2e/verify_dashboard_remediation.py"),
        ],
    ]
    for command in commands:
        result = subprocess.run(
            command, cwd=source, capture_output=True, text=True, timeout=120, check=False
        )
        executions.append(
            {
                "command": command,
                "exit": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        )
        assert result.returncode == 0, executions[-1]
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-e",
            "-o",
            "pipefail",
            "-c",
            "python3 -c 'raise SystemExit(23)' | tee /dev/null",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 23
    print(
        json.dumps(
            {
                "utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "source_head": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=source, text=True
                ).strip(),
                "product_baseline": baseline,
                "unchanged_product_source_and_lock_count": len(paths),
                "native_matrices_and_read_only_permissions": "PASS",
                "always_retained_regression_artifacts": "PASS",
                "genuine_logged_upstream_failure_exit": result.returncode,
                "source_sha256": checked,
                "executed_checks": executions,
                "hosted_or_native_ARM_execution": "UNVERIFIED; static checks do not establish execution",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
