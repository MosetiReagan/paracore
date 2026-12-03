"""Validate and summarize the captured candidate benchmark reports."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANDIDATE = "b9e0b48b1175a52443ddc6f268ded7e5db1068ec"


def read_report(tier):
    text = (ROOT / f"benchmark-{tier}cpu-b9e0b48.log").read_text().strip()
    decoder = json.JSONDecoder()
    objects = []
    while text:
        item, end = decoder.raw_decode(text)
        objects.append(item)
        text = text[end:].lstrip()
    assert len(objects) == 2
    scope, report = objects
    assert len(scope["affinity"]) == tier
    assert scope["controls"]["cpu.max"] == f"{tier * 100000} 100000"
    assert int(scope["controls"]["memory.max"]) == (8 if tier == 4 else 16) * 2**30
    assert scope["controls"]["memory.swap.max"] == "0"
    assert report["source_revision"] == CANDIDATE
    assert report["configuration"]["repetitions"] == 3
    assert len(report["samples"]) == (3 if tier == 4 else 6)
    return scope, report


def summarize():
    summaries = []
    identities = set()
    generated = set()
    configurations = []
    for tier in (4, 8):
        _, report = read_report(tier)
        configurations.append(report["configuration"])
        for threads in sorted({sample["threads"] for sample in report["samples"]}):
            samples = [s for s in report["samples"] if s["threads"] == threads]
            assert {s["repetition"] for s in samples} == {1, 2, 3}
            assert all(s["training"]["steps"] == 40 for s in samples)
            assert all(s["training"]["tokens"] == 10240 for s in samples)
            assert all(s["evaluation"]["tokens"] == 16445 for s in samples)
            assert all(s["inference"]["tokens"] == 32 for s in samples)
            assert all(s["inference"]["stop_reason"] == "limit" for s in samples)
            for sample in samples:
                identities.add(
                    (
                        sample["dataset"]["dataset_fingerprint"],
                        sample["dataset"]["tokenizer_sha256"],
                    )
                )
                generated.add(tuple(sample["inference"]["token_ids"]))
            checkpoints = [t for s in samples for t in s["training"]["checkpoint_seconds"]]
            assert len(checkpoints) == 12

            def median(stage, metric, values=samples):
                return statistics.median(s[stage][metric] for s in values)

            summaries.append(
                {
                    "effective_vcpu": tier,
                    "memory_gib": 8 if tier == 4 else 16,
                    "worker_threads": threads,
                    "repeats": 3,
                    "dataset_documents_per_second_median": median(
                        "dataset", "documents_per_second"
                    ),
                    "train_tokens_per_second_median": median("training", "tokens_per_second"),
                    "train_steps_per_second_median": median("training", "steps_per_second"),
                    "train_average_sampled_rss_mib_median": median(
                        "training", "average_sampled_rss_bytes"
                    )
                    / 2**20,
                    "train_peak_sampled_rss_mib_max": max(
                        s["training"]["peak_sampled_rss_bytes"] for s in samples
                    )
                    / 2**20,
                    "train_cpu_percent_one_logical_cpu_median": median(
                        "training", "cpu_percent_one_logical_cpu"
                    ),
                    "checkpoint_milliseconds_median": statistics.median(checkpoints) * 1000,
                    "evaluation_tokens_per_second_median": median(
                        "evaluation", "tokens_per_second"
                    ),
                    "inference_end_to_end_tokens_per_second_median": median(
                        "inference", "tokens_per_second"
                    ),
                    "inference_generation_loop_tokens_per_second_median": median(
                        "inference", "generation_tokens_per_second"
                    ),
                    "evaluation_loss_values": sorted({s["evaluation"]["loss"] for s in samples}),
                }
            )
    assert configurations[0] == configurations[1]
    assert len(identities) == 1
    assert len(generated) == 1
    return {
        "candidate": CANDIDATE,
        "scope": "One dedicated native x86-64 eight-vCPU/32-GiB guest; kernel-enforced four/eight-vCPU and 8/16-GiB envelopes; not independent physical machines",
        "configuration": configurations[0],
        "identical_dataset_and_tokenizer_across_samples": True,
        "identical_32_generated_tokens_across_samples": True,
        "summaries": summaries,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
