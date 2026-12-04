"""Prove the measured archive's product bytes match reviewed and later lead source."""

import argparse
import datetime
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

REVISION = "6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d"
ARCHIVE_SHA256 = "29cb5b97809961fc04609f6fe0fe3aa46cb6b5ff5debb99d8c6b8003d419db73"


def verify(repository, archive):
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA256

    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(repository), *arguments], text=True)

    with tarfile.open(archive) as bundle:
        source = {
            member.name.split("/", 1)[1]: bundle.extractfile(member).read()
            for member in bundle.getmembers()
            if member.isfile()
            and member.name.split("/", 1)[1] not in {"RELEASE", "SOURCE_MANIFEST.sha256"}
        }
    comparisons = []
    commits = list(dict.fromkeys(git("rev-parse", head).strip() for head in ["e83526d", "HEAD"]))
    for commit in commits:
        changes = git("diff", "--name-only", REVISION, commit).splitlines()
        outside_docs_evidence_ci = [
            name
            for name in changes
            if not (name.endswith(".md") or name.startswith(("remediation/", ".github/")))
        ]
        assert not outside_docs_evidence_ci, outside_docs_evidence_ci
        matches, differences = [], []
        for name, content in source.items():
            value = subprocess.check_output(
                ["git", "-C", str(repository), "show", f"{commit}:{name}"]
            )
            if value == content:
                matches.append(name)
            else:
                differences.append(name)
        product_differences = [
            name
            for name in differences
            if not (name.endswith(".md") or name.startswith(".github/"))
        ]
        assert not product_differences, product_differences
        comparisons.append(
            {
                "compared_lead_commit": commit,
                "archive_git_source_files": len(source),
                "matched_source_files": len(matches),
                "docs_or_ci_differences": differences,
                "product_worker_test_package_lock_differences": product_differences,
                "all_other_changed_paths_are_docs_evidence_or_ci": not outside_docs_evidence_ci,
                "all_changed_paths": changes,
            }
        )
    return {
        "recorded_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "archive_source_revision": REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "comparisons": comparisons,
        "worker_sha256": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in source.items()
            if name.startswith("python/local_ai_worker/")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path("/home/boxd/local_ai"))
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("/home/boxd/local-ai-release") / f"local-ai-{REVISION}.tar.gz",
    )
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.repository, arguments.archive), indent=2))
