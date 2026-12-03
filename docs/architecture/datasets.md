# Prepared datasets

The worker operations `prepare_dataset` and `verify_dataset` use project-relative paths. Preparation requires a new output directory and publishes it atomically on the same filesystem. An existing artifact is left intact.

```json
{
  "sources": ["inputs/training.jsonl", "inputs/notes.txt"],
  "output": "datasets/domain",
  "vocab_size": 1024,
  "block_size": 128,
  "validation_fraction": 0.1,
  "seed": 11,
  "text_column": "text",
  "min_chars": 1
}
```

Only `sources` and `output` are required. The defaults are a vocabulary target of 4096, 128 input positions, a 0.1 validation fraction, seed 0, column `text`, and minimum document length of one Unicode code point. The optional `tokenizer` path reuses a tokenizer from a prepared dataset or model. It preserves the supplied tokenizer bytes and uses its vocabulary size. The tokenizer must have contiguous IDs and distinct `<pad>`, `<bos>`, `<eos>`, and `<unk>` tokens; its model-level unknown token/ID must agree with the reserved `<unk>`. `vocab_size` remains a target for training a new tokenizer; it does not assert the size of an external vocabulary. The actual reused vocabulary is recorded. Supply `tokenizer_sha256` to pin an expected external tokenizer identity, including its vocabulary, special IDs, normalizer, pre-tokenizer, decoder and options. Training and evaluation additionally require the dataset tokenizer to match the model tokenizer digest.

External tokenizers with embedded truncation or padding, nonzero BPE dropout, or encodings that leave source content uncovered are rejected. Preparation never truncates documents. Long documents cross as many packed windows as needed, within their original split. Reserved token spellings in source text are encoded as ordinary text or rejected if a tokenizer emits a boundary ID. Unknown token counts are recorded per document and split; using a small vocabulary can still lose lexical distinctions, so review those counts before training.

To deliberately migrate an external tokenizer, load it with `tokenizers.Tokenizer`, call `no_truncation()` and `no_padding()`, save a new file, and pin its new SHA-256. Its identity changes explicitly. No dataset artifact is published when compatibility checks fail.

## Ingestion and tokenizer

- `.jsonl` uses one object per nonblank line, with a string in the selected field.
- `.csv` uses a header and supports quoted multiline records and LF or CRLF line endings.
- `.txt` uses one document per line.
- `.parquet` reads the selected string column in Arrow batches.

Text inputs are UTF-8. Preparation normalizes line endings and Unicode NFC, removes NUL characters and trims outer whitespace. It filters short documents and keeps the first copy of each cleaned document, identified by SHA-256. A temporary disk-backed database stores the cleaned text and deduplication index. The worker removes it before publication. The first retained source index and parser-record ordinal survive in the provenance artifact; source files retain their own byte digests. Duplicate and filtered records are counted rather than silently omitted.

The seed and cleaned text digest determine the validation rank. The lowest ranks become validation documents. A nonzero fraction uses the nearest whole document count, bounded to leave at least one document in each split. Zero creates an empty validation file. The original stream order within each split is preserved.

A new byte-level BPE tokenizer learns from the first 10,000 training documents or 8 MiB of training text, whichever limit is reached first. Tokenizer vocabulary targets range from 16 to 100,000. Starting at 260, the vocabulary reserves all 256 byte values and the four reserved tokens. Smaller vocabularies can emit unknown IDs for bytes outside the training alphabet. The manifest records the actual vocabulary size.

Sources must be regular files under the project directory. A request may contain up to 256 sources, with a 768 KiB aggregate JSON filename budget. Text records may be up to 1 MiB. Parquet row groups may declare up to 256 MiB of uncompressed data. Tokenizer files may be up to 128 MiB. Some linked SQLite VFS builds impose a shorter absolute filename limit than Linux PATH_MAX. If a legal deep workspace/output path cannot host the spool, preparation rejects it with storage/path guidance and removes its stage; use a shorter project/output path.

## Artifact layout and integrity

Each output contains `tokenizer.json`, `manifest.json`, `train.parquet`, `validation.parquet`, and `provenance.parquet`. Each Parquet file has one non-null `input_ids` column of fixed-size lists of 32-bit token IDs.

Within each split, a BOS and EOS delimit each document. Packed rows have `block_size + 1` IDs with a stride of `block_size`. Use the first `block_size` IDs for input and the last `block_size` IDs for next-token targets. Only the final row can have right padding. Exclude padding IDs from the loss. Blocks never span the training and validation splits. Private preparation stages cannot be loaded as datasets for training or verification while their lifecycle owner can still reap them.

Manifest version 1 records source filenames, byte counts and SHA-256 checksums, settings, cleaning counts, per-split document, row and target counts, reserved token IDs, and every artifact's byte count and checksum. New preparations add `tokenizer_identity`, `preprocessing` and `tokenization` extensions. The identity records the exact file, canonical configuration and vocabulary digests, vocabulary size and special-token map; `tokenizer.json` contains the complete hash-bound configuration. The preprocessing record names the cleaning, deduplication, split and packing algorithms, rejection of truncation, dependency versions, and spool policy. Tokenization counts include content and unknown tokens plus zero discarded tokens and truncated documents under this policy.

`provenance.parquet` stores one row per retained document, in training-split order followed by validation-split order. Each row contains its original retained ordinal, zero-based source index, one-based parser-record number, cleaned-text SHA-256, split, full content/unknown token counts, and SHA-256 of the content token IDs encoded as little-endian unsigned 32-bit integers. It contains no raw text. These hashes are integrity/provenance metadata, not anonymization. The file is itself hash-bound by the manifest. Existing three-file manifests remain loadable and receive stricter derivable count and boundary verification; they do not acquire provenance retroactively. Its ID is the SHA-256 of the sorted, compact JSON manifest without the ID itself. Deterministic artifacts are expected with the same configuration, ordered inputs and dependency versions.

`verify_dataset` takes `{"dataset":"datasets/domain"}`. It checks the manifest fingerprint and file hashes, then checks the tokenizer identity and streams both splits to check schema, row counts, token ranges, padding, overlap and complete BOS/EOS framing. It reconstructs document/content/unknown counts and token digests independently from the physical packed rows, compares them with provenance and manifest metadata, and rejects duplicate provenance identities. Cleaning-count algebra, source-record totals, split totals and the configured validation fraction must agree. This catches forged derivable counts even after a manifest fingerprint is recomputed.

Artifact verification does not authenticate a maliciously replaced set of all source files, tokenizer, packed rows, provenance and manifest. Confirming original source bytes and cleaning decisions requires retaining the source files and reprocessing them with the recorded dependencies/configuration; recomputed identical artifact hashes provide that additional evidence. Both worker operations return the project-relative dataset path and the complete manifest.

## Raw-text spool lifecycle

Every new preparation stage has an owner-only `.prepare-owner.json` containing a versioned type, project root, intended output and retention. Its process acquires an exclusive Linux file lock before writing/fsyncing the marker and before creating the raw spool, and holds the lock through directory publication or cleanup. Sweepers use a nonblocking lock and exact marker/path validation; they skip active work, published datasets and symbolic links. There is no PID-reuse or heartbeat guess.

`spool_retention_seconds` defaults to zero and may be explicitly set from 0 to 604800 seconds for failed-stage investigation. Successful preparation always removes raw text before publication. Cancellation/crash cleanup runs after worker reaping, on API restart, and before subsequent preparation. Retention expires relative to stage creation. The cleanup operation `cleanup_dataset_spools` accepts `{}` to honor each marker's policy or `{"retention_seconds":0}` for explicit immediate cleanup of unlocked managed stages. Each outcome reports path, bytes, and removed/active/retained/unowned status without recording content.

`max_spool_bytes` defaults to 4294967296 (4 GiB), configurable between 1 MiB and 1 TiB. A project-scoped writer lock serializes mutable SQLite ingestion and split assignment. After admission, preparation refreshes the inventory of other active, retained and historical unowned raw spools before allocating its remaining budget. Tokenizer training and packing may run concurrently against read-only spools; published dataset readers remain independent. Admission waits at most 30 seconds, reports `spool_admission` while waiting, and fails with explicit retry guidance if another ingestion still owns the writer. The owner-only, zero-byte `.prepare-writer.lock` stays in the project as coordination metadata; deleting an active coordination inode would invalidate its exclusion guarantee. Process death automatically releases its lock.

The byte limit is selected explicitly per preparation and recorded in its manifest. Each writer enforces its selected limit against the current aggregate raw-spool usage; it is not an immutable project setting. A later request that explicitly supplies a larger limit can admit a larger aggregate while earlier preparations pack. Submit the same limit for every preparation when enforcing a common ceiling.

Preparation checks logical SQLite allocation (including dirty cached pages) plus journal usage every 64 KiB of incoming text or 256 records and at each source boundary. A storage-engine page limit independently caps the main database conservatively, reserving the rest of the budget for its journal and overhead; an insertion may be rejected before all budget bytes are used. Individual records remain limited to 1 MiB. A capacity failure publishes no dataset and removes its own stage. Cleanup reports aggregate counts, complete-stage `bytes`, raw-scratch `spool_bytes`, and `over_limit` against raw-scratch bytes; encoded tokenizer/Parquet output is not charged as raw text. `cleanup_dataset_spools` also accepts `max_bytes` for monitoring/admission policy. No active input is deleted to free capacity.

Pre-remediation stages have no ownership marker. Cleanup inventories hidden directories with `.scratch/documents.sqlite3` as `unowned` and preserves them. During a quiescent upgrade, stop the old runtime and all old CLI workers, inspect the exact reported paths against the expected abandoned outputs, retain a backup if required, then remove only reviewed abandoned staging directories. Do not remove uploaded sources, published datasets, or an entire project. Markerless stages cannot safely be classified as inactive automatically.

Cleanup unlinks files. The documented single-operator host boundary does not promise physical secure erasure from SSDs, copy-on-write filesystems, VM snapshots or backups. Use encrypted storage and an explicit snapshot/backup retention policy if those copies are in the threat model. Staging directories are owner-only; active datasets stay intact.

## Source validation before publication

The internal `validate_source` operation accepts `source`, `format` (`txt`, `csv`, `jsonl`, or `parquet`) and an optional `text_column`. It streams the complete staged file, verifies UTF-8/record limits and format structure, reads Parquet data pages as well as metadata, rejects empty text, and returns its SHA-256, bytes and record count. Without a selected column it accepts custom text-field names; preparation later validates the chosen column. The upload lifecycle uses this evidence before registering a ready source.

## Local measurement

On one Ubuntu 24.04 x86-64 VM with four CPUs available to the process, Python 3.12.3, PyArrow 24.0.0 and Tokenizers 0.23.3, the fixture below prepared 50,000 documents and 4,759,850 source bytes in 1.82 seconds. Process CPU time was 99.6% of elapsed time and peak process RSS was 98.7 MiB. Verifying the result took 0.036 seconds. This is one run on a synthetic corpus.

```bash
RAYON_NUM_THREADS=4 uv run --locked python - <<'PY'
import resource
import tempfile
import time
from pathlib import Path

from local_ai_worker.data import prepare, verify

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    source = root / "corpus.txt"
    with source.open("w", encoding="utf-8") as output:
        for index in range(50_000):
            output.write(
                f"Document {index:06} covers local CPU model training, café and Arabic مرحبا. "
                f"Sample group {index % 137}.\n"
            )
    options = {
        "sources": ["corpus.txt"], "output": "dataset", "vocab_size": 1024,
        "block_size": 128, "validation_fraction": 0.1, "seed": 11,
    }
    start, cpu = time.perf_counter(), time.process_time()
    prepared = prepare(root, options, lambda _: None)
    elapsed = time.perf_counter() - start
    print("prepare_seconds", elapsed)
    print("mib_per_second", source.stat().st_size / 2**20 / elapsed)
    print("process_cpu_fraction", (time.process_time() - cpu) / elapsed)
    print("peak_rss_mib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    start = time.perf_counter()
    checked = verify(root, {"dataset": "dataset"}, lambda _: None)
    print("verify_seconds", time.perf_counter() - start)
    assert prepared == checked
PY
```
