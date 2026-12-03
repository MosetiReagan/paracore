# Independent QA and security review

Reviewer: `/root/review`, independent of data, ML, runtime, frontend, release and lead implementation agents. This record preserves reviewed scope and actual evidence; implementation completion is separate from release certification.

## Baseline defects reproduced

- `baseline-data-probe.log`: original audit CLI probe reproduced 95-to-three-token truncation, acceptance of forged counts after fingerprint refresh, and 3,391,488-byte raw spool plus journal after real cancellation.
- `baseline-independent-gate.log`: the new independent test first proved the exact 95-token reference and full-content control, then failed against the baseline precisely because an embedded truncation tokenizer was accepted. This is an expected failing baseline result, not a passing release test.
- `baseline-gguf-probe.log`: the original cached GGUF SHA-256 `4424cda2600e426064ce7cb1f2376109f98595cb94f83206dafd644127b53b42` aborted in pinned external llama.cpp auto/on modes and generated with off. Core dumps were disabled.
- `baseline-security-probe.log`: a real disposable PostgreSQL audit-write fault reproduced HTTP500/upload, HTTP200/read, HTTP409/retry, zero success events. Authentication, TLS trust, rotation, namespace, symlink and process-environment controls passed within the original probe's scope.
- `baseline-queue-probe.log`: actual two-thread checkpointed training, cancellation and restart at one-thread maximum reproduced accepted resume remaining queued with null error after eligible work completed.

## Advisory scans

Fresh scans on 2026-12-03 found no known affected packages: Rust OSV querybatch229 registry entries, uv36 packages, npm302 resolved entries. Raw outputs are `rust-osv-scan.log`, `python-audit.log` and `npm-audit.json`. Advisory cleanliness is distinct from application security certification.

## Independent release tests

`tests/e2e/verify_remediation.py` imports no implementation functions. It exercises the supplied binary and installed worker through CLI/HTTP and independently reconstructs packed token streams. It creates a disposable PostgreSQL cluster with TCP disabled, uses harmless generated text and deletes fixtures. Planned final execution covers original tokenizer95, padding rejection, count forgery, reproduction fingerprints, real cancel/workerkill/supervisorkill cleanup with an active-spool preservation control, upload audit fault/restart, concurrent/invalid/interrupted uploads, durable credential-free denials, queue overflow, duplicate resume, lowered capacity, historical queued work and database-loss reaping/recovery.

Final integrated execution and closure judgments are pending. No native ARM64, 16-core tier or hosted CI execution is claimed by this reviewer.
