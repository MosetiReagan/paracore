"""Independently calculate acceptance from retained raw benchmark evidence.

This uses only the standard library, does not import the release analyzer and
does not rerun the application or claim native ARM/hosted execution.
"""

import argparse
import datetime
import hashlib
import json
import math
import statistics
from pathlib import Path


def objects(path):
    remaining = path.read_text()
    result = []
    while remaining.strip():
        value, consumed = json.JSONDecoder().raw_decode(remaining.lstrip())
        result.append(value)
        remaining = remaining.lstrip()[consumed:]
    return result


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-12), (actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-evidence", type=Path, required=True)
    args = parser.parse_args()
    root = args.release_evidence
    summary = json.loads((root / "sixcpu-summary.json").read_text())
    reference = None
    findings = []
    for setting in ("normal", "contended"):
        scope, raw = objects(root / f"sixcpu-{setting}.log")
        assert scope["affinity"] == list(range(6))
        for key, expected in (
            ("cpu.max", "600000 100000"),
            ("memory.max", "34359738368"),
            ("memory.swap.max", "0"),
        ):
            assert scope["controls"][key] == expected
        assert raw["source_revision"] == "6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d"
        assert raw["hardware"]["architecture"] == "x86_64"
        assert raw["hardware"]["logical_cpus"] == 8
        assert raw["hardware"]["effective_threads"] == 6
        assert raw["hardware"]["affinity_threads"] == 6
        assert raw["hardware"]["cpu_quota"] == 6
        assert raw["hardware"]["memory_total_bytes"] == 33679323136
        assert raw["hardware"]["cgroup_swap_limit_bytes"] == 0
        samples = raw["samples"]
        assert len(samples) == 3
        assert sorted(sample["repetition"] for sample in samples) == [1, 2, 3]
        for sample in samples:
            assert sample["threads"] == 6
            assert sample["dataset"]["documents"] == 4096
            assert sample["training"]["steps"] == 40
            assert sample["training"]["tokens"] == 10240
            assert sample["evaluation"]["tokens"] == 16445
            assert sample["inference"]["tokens"] == 32
            assert len(sample["inference"]["token_ids"]) == 32
            assert sample["inference"]["stop_reason"] == "limit"
            identity = (
                sample["dataset"]["dataset_fingerprint"],
                sample["dataset"]["tokenizer_sha256"],
                sample["evaluation"]["loss"],
                sample["inference"]["token_ids"],
            )
            if reference is None:
                reference = identity
            assert identity == reference
            for operation in ("training", "evaluation", "inference"):
                value = sample[operation]
                close(value["tokens_per_second"], value["tokens"] / value["wall_seconds"])
                close(
                    value["cpu_percent_one_logical_cpu"],
                    value["cpu_seconds"] / value["wall_seconds"] * 100,
                )
        metrics = {
            "train_targets_per_second_median": statistics.median(
                sample["training"]["tokens"] / sample["training"]["wall_seconds"]
                for sample in samples
            ),
            "train_average_sampled_rss_mib_median": statistics.median(
                sample["training"]["average_sampled_rss_bytes"] / 2**20 for sample in samples
            ),
            "train_peak_sampled_rss_mib_max": max(
                sample["training"]["peak_sampled_rss_bytes"] / 2**20 for sample in samples
            ),
            "train_cpu_percent_one_logical_cpu_median": statistics.median(
                sample["training"]["cpu_seconds"] / sample["training"]["wall_seconds"] * 100
                for sample in samples
            ),
            "checkpoint_milliseconds_median": statistics.median(
                duration * 1000
                for sample in samples
                for duration in sample["training"]["checkpoint_seconds"]
            ),
        }
        expected = next(item for item in summary["settings"] if item["setting"] == setting)
        for key, value in metrics.items():
            close(value, expected[key])
        rates = [sample["training"]["tokens_per_second"] for sample in samples]
        assert [min(rates), max(rates)] == expected["train_targets_per_second_range"]
        findings.append({"setting": setting, "samples": 3, "computed_metrics": metrics})

    started, stopped = objects(root / "sixcpu-contention-load.log")
    started = started["start"]
    assert len(started["worker_pids"]) == 6
    assert len(set(started["worker_pids"])) == 6
    assert stopped["worker_exitcodes"] == [0] * 6
    assert stopped["stop_reason"] == "requested"
    assert stopped["wall_seconds"] < started["maximum_lifetime_seconds"] == 300
    assert started["affinity"] == list(range(6))
    for controls in (started["controls_before"], stopped["controls_after"]):
        assert controls["cpu.max"] == "600000 100000"
        assert controls["memory.max"] == "134217728"
        assert controls["memory.swap.max"] == "0"

    def usec(controls):
        return int(dict(line.split() for line in controls["cpu.stat"].splitlines())["usage_usec"])

    cpu_seconds = (usec(stopped["controls_after"]) - usec(started["controls_before"])) / 1e6
    close(cpu_seconds, summary["contention"]["cpu_seconds"])
    close(
        cpu_seconds / stopped["wall_seconds"] * 100,
        summary["contention"]["cpu_percent_one_logical_cpu"],
    )
    assert cpu_seconds > stopped["wall_seconds"]
    old_review = json.loads((Path(__file__).parent / "sixcpu-independent-review.json").read_text())
    for name, expected in old_review["raw_evidence_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    cleanup = (root / "sixcpu-vm-cleanup.log").read_text()
    assert '"unexpected_test_processes": []' in cleanup
    assert '"name": "local-ai-sixcpu-bench",\n  "status": "destroyed"' in cleanup
    print(
        json.dumps(
            {
                "utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "verification": "Independent offline arithmetic, raw controls and retained cleanup evidence",
                "prior_review_hashes_match": True,
                "settings": findings,
                "contention_cpu_seconds": cpu_seconds,
                "all_six_load_children_exited_zero": True,
                "same_dataset_tokenizer_loss_and_32_greedy_tokens": True,
                "revised_six_core_scope": "PASS within constrained eight-vCPU/nominal-32GiB scope",
                "sixteen_core_or_ARM_or_hosted_execution_claimed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
