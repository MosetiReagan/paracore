"""Validate the revised six-core workload, live limits and real competing CPU use."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

REVISION = "6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d"
MEMORY_MAX = 32 * 2**30


def objects(path):
    remaining = path.read_text().strip()
    decoder = json.JSONDecoder()
    decoded = []
    while remaining:
        value, end = decoder.raw_decode(remaining)
        decoded.append(value)
        remaining = remaining[end:].lstrip()
    assert len(decoded) == 2, path
    return decoded


def check_controls(controls, memory):
    quota, period = map(int, controls["cpu.max"].split())
    assert quota == 6 * period
    assert int(controls["memory.max"]) == memory
    assert controls["memory.swap.max"] == "0"


def summarize(directory):
    settings, configurations, identities, completions = [], [], set(), set()
    for name in ["normal", "contended"]:
        scope, report = objects(directory / f"sixcpu-{name}.log")
        assert scope["affinity"] == list(range(6))
        check_controls(scope["controls"], MEMORY_MAX)
        assert report["source_revision"] == REVISION
        assert report["hardware"]["logical_cpus"] == 8
        assert report["hardware"]["effective_threads"] == 6
        assert report["hardware"]["affinity_threads"] == 6
        assert report["hardware"]["cpu_quota"] == 6
        config = report["configuration"]
        assert config["repetitions"] == 3
        assert config["documents"] == 4096
        assert config["steps"] == 40
        assert config["batch_size"] == 4
        assert config["model_width"] == 96
        assert config["model_layers"] == 2
        assert config["context"] == 64
        assert config["checkpoint_every"] == 10
        assert config["corpus_sha256"] == (
            "a3af8dbfed2562d1e8099e506bff68a4338eda8e76ea7647ac3f1da348196a22"
        )
        configurations.append(config)
        samples = report["samples"]
        assert len(samples) == 3
        assert {sample["repetition"] for sample in samples} == {1, 2, 3}
        checkpoints = []
        for sample in samples:
            assert sample["threads"] == 6
            for stage in ["dataset", "training", "evaluation", "inference"]:
                assert sample[stage]["wall_seconds"] > 0
            assert sample["dataset"]["documents"] == 4096
            assert sample["dataset"]["input_bytes"] == 716707
            assert sample["training"]["steps"] == 40
            assert sample["training"]["tokens"] == 10240
            assert sample["evaluation"]["tokens"] == 16445
            assert sample["inference"]["tokens"] == 32
            assert len(sample["inference"]["token_ids"]) == 32
            checkpoints.extend(sample["training"]["checkpoint_seconds"])
            identities.add(
                (sample["dataset"]["dataset_fingerprint"], sample["dataset"]["tokenizer_sha256"])
            )
            completions.add(tuple(sample["inference"]["token_ids"]))
        assert len(checkpoints) == 12

        def values(stage, key, sample_rows=samples):
            measured = [sample[stage][key] for sample in sample_rows]
            assert all(math.isfinite(value) and value >= 0 for value in measured)
            return measured

        def middle(stage, key):
            return median(values(stage, key))

        rates = values("training", "tokens_per_second")
        settings.append(
            {
                "setting": name,
                "repetitions": 3,
                "worker_threads": 6,
                "effective_vcpu": 6,
                "memory_max_bytes": MEMORY_MAX,
                "documents_per_second_median": middle("dataset", "documents_per_second"),
                "train_targets_per_second_median": median(rates),
                "train_targets_per_second_range": [min(rates), max(rates)],
                "train_steps_per_second_median": middle("training", "steps_per_second"),
                "train_average_sampled_rss_mib_median": middle(
                    "training", "average_sampled_rss_bytes"
                )
                / 2**20,
                "train_peak_sampled_rss_mib_max": max(values("training", "peak_sampled_rss_bytes"))
                / 2**20,
                "train_cpu_percent_one_logical_cpu_median": middle(
                    "training", "cpu_percent_one_logical_cpu"
                ),
                "checkpoint_milliseconds_median": median(checkpoints) * 1000,
                "eval_targets_per_second_median": middle("evaluation", "tokens_per_second"),
                "inference_end_to_end_targets_per_second_median": middle(
                    "inference", "tokens_per_second"
                ),
                "inference_generation_loop_targets_per_second_median": middle(
                    "inference", "generation_tokens_per_second"
                ),
                "evaluation_loss_values": sorted(
                    {sample["evaluation"]["loss"] for sample in samples}
                ),
            }
        )
    assert configurations[0] == configurations[1]
    assert len(identities) == 1
    assert len(completions) == 1
    start, end = objects(directory / "sixcpu-contention-load.log")
    start = start["start"]
    assert start["affinity"] == list(range(6))
    assert len(set(start["worker_pids"])) == 6
    assert start["maximum_lifetime_seconds"] == 300
    assert end["stop_reason"] == "requested"
    assert end["worker_exitcodes"] == [0] * 6
    assert 0 < end["wall_seconds"] < 300
    before, after = start["controls_before"], end["controls_after"]
    for controls in [before, after]:
        check_controls(controls, 128 * 2**20)
    assert int(after["memory.peak"]) <= 128 * 2**20

    def used(controls):
        stats = dict(line.split() for line in controls["cpu.stat"].splitlines())
        return int(stats["usage_usec"])

    cpu_seconds = (used(after) - used(before)) / 1_000_000
    cpu_percent = 100 * cpu_seconds / end["wall_seconds"]
    assert cpu_percent >= 100, "Competing CPU use must exceed one logical CPU"
    return {
        "source_revision": REVISION,
        "scope": "User-revised six-core requirement; six constrained vCPUs on an eight-vCPU guest",
        "configuration": configurations[0],
        "total_samples": 6,
        "identical_dataset_and_tokenizer_across_all_samples": True,
        "identical_greedy_32_token_completion_across_all_samples": True,
        "settings": settings,
        "contention": {
            "processes": 6,
            "cpu_seconds": cpu_seconds,
            "wall_seconds": end["wall_seconds"],
            "cpu_percent_one_logical_cpu": cpu_percent,
            "peak_cgroup_memory_mib": int(after["memory.peak"]) / 2**20,
            "maximum_lifetime_seconds": 300,
            "all_six_children_exited_zero": True,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2, allow_nan=False))
