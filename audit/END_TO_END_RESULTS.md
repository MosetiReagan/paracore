# End-to-end results

The application was built in an independent checkout and launched against a new PostgreSQL cluster. The input was Jane Austen's *Emma* from the NLTK Gutenberg corpus. The original Gutenberg HTTP request returned 503; the NLTK archive downloaded successfully and the actual `austen-emma.txt` entry was used. The audit captured the source bytes and SHA-256 in the transcript. The checks describe behavior on a small model. [Corpus provenance](evidence/integration/corpus-extract.log) · [PostgreSQL runner](evidence/integration/run_postgres_v2.sh) · [Independent assertions](evidence/integration/verify_real_v2.py)

| Stage | Status | Direct observation |
| --- | --- | --- |
| Launch, project setup, hardware | PASS | Fresh service exposed live x86-64 hardware; project created through the authenticated API. |
| Corpus upload, prepare and verify | PASS | 887,071 source bytes matched SHA-256. 16,823 lines were seen; 14,174 remained after cleaning, filtering and deduplication. Independent hashes matched tokenizer and both Parquet splits. Validation contained 1,134 documents. |
| Transformer factory | PASS | The Rust job published a 20,856-parameter initialized decoder. Safetensors element counts matched the returned count. |
| Train and interrupt | PASS | Real parameter updates observed. Cancellation after a durable checkpoint reached the database's canceled state. |
| Resume and retention | PASS | Training reached step 160 and 15,360 targets, updating all 17 tensors. The resumed and uninterrupted weights matched SHA-256. The separate ML audit checked RNG, optimizer, cursor, retention and corruption fallback. |
| Evaluate | PASS | Eight held-out batches produced loss 5.168044726 and perplexity 175.571211836 over 192 targets. A separate ML harness verified the token-weighted loss numerically. |
| Safetensors and INT8 export and load | PASS | FP32 re-exported tensors matched exactly. INT8 export contained actual signed-int8 tensors and generated tokens on reload. |
| GGUF export and default CPU inference | FAIL | Writer succeeded on the valid width-24/head-4 model. Pinned llama.cpp default/auto flash attention aborted on Q stride alignment. Explicit context length and a shorter prompt still aborted. A second width-24/head-4 artifact generated with flash attention off. Aligned fixtures passed CPU generation and parity separately. |
| Registry/deployment and concurrent clients | PASS | Two concurrent generation requests received different job IDs and both completed. The model used exported INT8 weights. |
| Browser smoke | PASS on the main workflows | Real Chromium upload, prepare/verify, model factory and registry, training, loss chart, cancellation/recovery to step 1,500, evaluation, three exports, deployment enable/disable and six generated token IDs. The ancillary checks have their own ledger rows. |

The successful standard API and TLS suite, real-corpus stage output, task IDs and the database's migration and audit-table results are in the execution transcript. Its runner was updated after the first GGUF abort to capture stderr and continue the remaining product checks. [API and corpus transcript](evidence/integration/postgresql-and-corpus-v2.log) · [GGUF flag comparison](evidence/integration/gguf-context-matrix.log) · [Independent ML results](evidence/ml/FINDINGS.md) · [Browser transcript](evidence/browser/browser-workflow-v2.log)
