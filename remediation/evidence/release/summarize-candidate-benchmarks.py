"""Validate pinned benchmark scopes and summarize every repeated sample."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def json_sequence(path):
    remaining = path.read_text().strip()
    decoder = json.JSONDecoder()
    objects = []
    while remaining:
        item, end = decoder.raw_decode(remaining)
        objects.append(item)
        remaining = remaining[end:].lstrip()
    assert len(objects) == 2, path
    return objects


def scope_report(path, tier, candidate):
    scope, report = json_sequence(path)
    assert scope["affinity"] == list(range(tier))
    quota, period = map(int, scope["controls"]["cpu.max"].split())
    assert quota == tier * period
    assert int(scope["controls"]["memory.max"]) == (8 if tier == 4 else 16) * 2**30
    assert scope["controls"]["memory.swap.max"] == "0"
    assert report["source_revision"] == candidate
    assert report["configuration"]["repetitions"] == 3
    assert len(report["samples"]) == (3 if tier == 4 else 6)
    return report


def group_summary(samples):
    assert len(samples) == 3
    assert {s["repetition"] for s in samples} == {1, 2, 3}
    for sample in samples:
        for stage in ("dataset", "training", "evaluation", "inference"):
            assert sample[stage]["wall_seconds"] > 0
        assert sample["training"]["steps"] == 40
        assert sample["training"]["tokens"] == 10240
        assert sample["inference"]["tokens"] == len(sample["inference"]["token_ids"])
        assert 0 < sample["inference"]["tokens"] <= 32

    def middle(stage, key):
        values = [s[stage][key] for s in samples]
        assert all(math.isfinite(value) and value >= 0 for value in values)
        return median(values)

    checkpoint_times = [t for s in samples for t in s["training"]["checkpoint_seconds"]]
    assert len(checkpoint_times) == 12
    return {
        "threads": samples[0]["threads"],
        "repeats": len(samples),
        "dataset_documents_per_second_median": middle("dataset", "documents_per_second"),
        "train_tokens_per_second_median": middle("training", "tokens_per_second"),
        "train_tokens_per_second_range": [
            min(s["training"]["tokens_per_second"] for s in samples),
            max(s["training"]["tokens_per_second"] for s in samples),
        ],
        "train_steps_per_second_median": middle("training", "steps_per_second"),
        "train_average_sampled_rss_mib_median": middle("training", "average_sampled_rss_bytes")
        / 2**20,
        "train_peak_sampled_rss_mib_max": max(
            s["training"]["peak_sampled_rss_bytes"] for s in samples
        )
        / 2**20,
        "train_cpu_percent_one_logical_cpu_median": middle(
            "training", "cpu_percent_one_logical_cpu"
        ),
        "checkpoint_milliseconds_median": median(checkpoint_times) * 1000,
        "evaluation_tokens_per_second_median": middle("evaluation", "tokens_per_second"),
        "inference_end_to_end_tokens_per_second_median": middle("inference", "tokens_per_second"),
        "inference_generation_loop_tokens_per_second_median": middle(
            "inference", "generation_tokens_per_second"
        ),
        "evaluation_loss_values": sorted({s["evaluation"]["loss"] for s in samples}),
        "generated_token_counts": sorted({s["inference"]["tokens"] for s in samples}),
    }


def load_counters(path):
    start, end = json_sequence(path)
    start = start["start"]
    assert start["affinity"] == [0, 1, 2, 3]
    assert len(set(start["worker_pids"])) == 4
    assert end["stop_reason"] == "requested"
    assert end["worker_exitcodes"] == [0, 0, 0, 0]
    before, after = start["controls_before"], end["controls_after"]
    for controls in (before, after):
        assert controls["cpu.max"] == "400000 100000"
        assert int(controls["memory.max"]) == 128 * 2**20
        assert controls["memory.swap.max"] == "0"
    assert int(after["memory.peak"]) <= 128 * 2**20

    def usage(controls):
        return int(dict(line.split() for line in controls["cpu.stat"].splitlines())["usage_usec"])

    cpu_seconds = (usage(after) - usage(before)) / 1_000_000
    utilization = 100 * cpu_seconds / end["wall_seconds"]
    assert utilization >= 100, "Measured competing CPU use must exceed one logical CPU"
    return {
        "cpu_seconds": cpu_seconds,
        "wall_seconds": end["wall_seconds"],
        "cpu_percent_one_logical_cpu": utilization,
        "peak_memory_mib": int(after["memory.peak"]) / 2**20,
        "four_load_children_exited_cleanly": True,
    }


def summarize(args):
    settings = [(4, "4cpu"), (8, "8cpu")]
    if args.with_contention:
        settings.append((4, "4cpu-contended"))
    summaries, configurations, identities, completions = [], [], set(), set()
    for tier, name in settings:
        report = scope_report(
            args.directory / f"benchmark-{name}-{args.prefix}.log", tier, args.candidate
        )
        configurations.append(report["configuration"])
        for sample in report["samples"]:
            identities.add(
                (sample["dataset"]["dataset_fingerprint"], sample["dataset"]["tokenizer_sha256"])
            )
            completions.add(tuple(sample["inference"]["token_ids"]))
        for threads in sorted({s["threads"] for s in report["samples"]}):
            samples = [s for s in report["samples"] if s["threads"] == threads]
            row = group_summary(samples)
            row.update(
                {"setting": name, "effective_vcpu": tier, "memory_gib": 8 if tier == 4 else 16}
            )
            summaries.append(row)
    assert all(configuration == configurations[0] for configuration in configurations)
    assert len(identities) == 1
    result = {
        "candidate": args.candidate,
        "scope": "Kernel-enforced resource envelopes on one native x86-64 eight-vCPU/32-GiB guest",
        "configuration": configurations[0],
        "identical_dataset_and_tokenizer_across_samples": True,
        "distinct_greedy_completions": len(completions),
        "summaries": summaries,
    }
    if args.with_contention:
        result["contention_load"] = load_counters(
            args.directory / f"benchmark-contention-load-{args.prefix}.log"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--with-contention", action="store_true")
    print(json.dumps(summarize(parser.parse_args()), indent=2))
