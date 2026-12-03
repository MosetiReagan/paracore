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

Only `sources` and `output` are required. The defaults are a vocabulary target of 4096, 128 input positions, a 0.1 validation fraction, seed 0, column `text`, and minimum document length of one Unicode code point. The optional `tokenizer` path reuses a tokenizer from a prepared dataset or model. It preserves the supplied tokenizer bytes and uses its vocabulary size. The tokenizer must have contiguous IDs and distinct `<pad>`, `<bos>`, `<eos>`, and `<unk>` tokens.

## Ingestion and tokenizer

- `.jsonl` uses one object per nonblank line, with a string in the selected field.
- `.csv` uses a header and supports quoted multiline records and LF or CRLF line endings.
- `.txt` uses one document per line.
- `.parquet` reads the selected string column in Arrow batches.

Text inputs are UTF-8. Preparation normalizes line endings and Unicode NFC, removes NUL characters and trims outer whitespace. It filters short documents and keeps the first copy of each cleaned document, identified by SHA-256. A temporary disk-backed database stores the cleaned text and deduplication index. The worker removes it before publication.

The seed and cleaned text digest determine the validation rank. The lowest ranks become validation documents. A nonzero fraction uses the nearest whole document count, bounded to leave at least one document in each split. Zero creates an empty validation file. The original stream order within each split is preserved.

A new byte-level BPE tokenizer learns from the first 10,000 training documents or 8 MiB of training text, whichever limit is reached first. Tokenizer vocabulary targets range from 16 to 100,000. Starting at 260, the vocabulary reserves all 256 byte values and the four reserved tokens. Smaller vocabularies can emit unknown IDs for bytes outside the training alphabet. The manifest records the actual vocabulary size.

Sources must be regular files under the project directory. A request may contain up to 256 sources, with a 768 KiB aggregate JSON filename budget. Text records may be up to 1 MiB. Parquet row groups may declare up to 256 MiB of uncompressed data. Tokenizer files may be up to 128 MiB.

## Artifact layout and integrity

Each output contains `tokenizer.json`, `manifest.json`, `train.parquet`, and `validation.parquet`. Each Parquet file has one non-null `input_ids` column of fixed-size lists of 32-bit token IDs.

Within each split, a BOS and EOS delimit each document. Packed rows have `block_size + 1` IDs with a stride of `block_size`. Use the first `block_size` IDs for input and the last `block_size` IDs for next-token targets. Only the final row can have right padding. Exclude padding IDs from the loss. Blocks never span the training and validation splits.

Manifest version 1 records source filenames, byte counts and SHA-256 checksums, settings, cleaning counts, per-split document, row and target counts, reserved token IDs, and every artifact's byte count and checksum. Its ID is the SHA-256 of the sorted, compact JSON manifest without the ID itself. Deterministic artifacts are expected with the same configuration, ordered inputs and dependency versions.

`verify_dataset` takes `{"dataset":"datasets/domain"}`. It checks the manifest fingerprint and file hashes, then checks the tokenizer vocabulary and streams both splits to check schema, row counts, token ranges, padding and overlap. Both worker operations return the project-relative dataset path and the complete manifest.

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
