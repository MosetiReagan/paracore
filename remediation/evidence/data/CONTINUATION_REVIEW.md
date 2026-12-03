# Data remediation continuation

2026-12-03. The worktree reconciles integrated candidate `5ffe400` with the later
data corrections `fc5497f` and `2a1cec3` (merge `50aa6f3`). The original audit is
unchanged. Before additional edits, all 57 data regressions passed in 3.33 seconds.

## Aggregate spool capacity race

Five real preparation processes were synchronized after their initial empty
inventory. With `max_spool_bytes=1048576`, all five completed while their active
stages occupied 1,352,395 bytes. The one-time inventory could not account for
another writer's subsequent SQLite growth. The command and fixture used five
240-record text preparations, each record containing its unique ordinal and
760 repeated ASCII characters. See `concurrent-spool-budget-before.log`.

The correction admits one mutable raw-spool writer per project, then refreshes
the raw-spool inventory while that writer lock is held. The lock covers ingestion
and validation-split assignment; concurrent tokenizer training, packing and
published-dataset reads remain available. Existing concurrent publication tests
are unchanged. SQLite still limits dirty-page allocation conservatively as well
as checking actual journals and logical page counts.

The coordination file is created owner-only, rejects links and nonregular files,
and remains as a zero-byte inode to avoid unlink/reopen races. An ingestion waits
at most 30 seconds and reports an actionable timeout. Process death releases its
lock. Capacity failures during schema creation, commits or split assignment also
report the configured budget and publish no dataset.

Cleanup's existing `bytes` remains the complete stage size; additive `spool_bytes`
measures raw scratch files and controls the raw-text budget. Encoded tokenizer and
Parquet output is not raw-text retention. Cleanup still preserves active owners
and markerless historical stages. The quiescent legacy-upgrade and secure-erasure
limitations in the dataset contract remain applicable.

## Verification

`uv run --locked pytest -q tests/test_data.py tests/test_data_remediation.py`
passed all **62** tests in 4.30 seconds. Five added cases cover simultaneous stale
inventories and aggregate physical usage, bounded writer waiting and SIGKILL
release, symlink/directory coordination-file refusal, and nearly exhausted
retained-spool capacity. The 57 previous assertions remain intact. The independent
five-process test holds successful read-only packers open, checks actual scratch
file sizes against the budget, requires explicit overload rejection, then lets
accepted preparations finish and verifies their full document counts.

`uv run --locked ruff check python/local_ai_worker/data.py tests/test_data_remediation.py`
and the matching format check passed. The initial compatibility failure (an
unnecessary self-inventory progress event) is retained in
`spool-admission-focused-initial.log`; the corrected code suppresses only that
self-observation and passes the original progress-phase assertion unchanged.

The lead's independent reviewer will retest the new race after integration.
No native platform or complete-release certification is inferred from these
subsystem results.

## Exact original CLI retest

After source commit `891dc6c8e04c485daa4f9f0b5b9c7a347548735d`, the unchanged
`verify_original_data.py` harness passed using the lead's integrated Rust binary
(`b9e0b48`, SHA-256
`511d22f8963f0d21d6794d03a3756fef8271bf46da51d5d8ad33b400c099faaa`)
and this data worktree's installed Python worker:

```sh
uv run --locked python remediation/evidence/data/verify_original_data.py \
  --binary /home/boxd/local_ai/target/debug/local-ai \
  --python /home/boxd/local_ai-remediation-data/.venv/bin/python \
  --scratch /home/boxd/.cache/local-ai-data-continuation
```

`continuation-original-cli.log` records the original 95-token truncation rejection
and untruncated control, refreshed forged-count rejection, four ingestion formats,
byte reproducibility, same-output publication race and the original SIGINT after
10,000 records. Rust automatically removed the abandoned SQLite spool and journal.
The 82,000-record, 16,154,000-byte path finished in 8.47 seconds; this is a single
fixture execution, not a certified performance benchmark.

Independent reviewer feedback clarified heterogeneous request limits: the writer
enforces its explicitly selected `max_spool_bytes` against current aggregate raw
usage. A later explicit increase is allowed; earlier read-only packers do not
establish an immutable project cap. The dataset contract now states this and
recommends consistent request limits when maintaining one shared ceiling. All
post-admission SQLite mutations, including split assignment and its commit, finish
before writer release; subsequent sampling and document iteration are SELECTs.
