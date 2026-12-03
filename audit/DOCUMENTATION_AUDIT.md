# Documentation accuracy

The documented Rust, Python, React and PostgreSQL boundaries matched the observed implementation. The install documentation correctly distinguishes source compilation and tells operators to back up the database for incompatible migrations. The existing benchmark reports distinguish capped resources from native hardware and identify older contended workloads. [Architecture and scope](ARCHITECTURE_AUDIT.md) · [Upgrade and rollback](evidence/packaging/revision-upgrade.log) · [Benchmark audit](PERFORMANCE_AUDIT.md)

| Claim and source | Status | Evidence and needed clarification |
| --- | --- | --- |
| Local CLI quickstart, `README.md` | PASS after direct re-execution | The unmodified quickstart commands were extracted and run from the clean checkout. [Transcript](evidence/repository/readme-quickstart.log) |
| Reproducible packages from identical commits, `docs/deployment/README.md:32` | FAIL as unconditional wording | Shell umask affected output modes and SHA-256. Document the condition until package output is normalized. [Umask comparison](evidence/packaging/umask-package.log) |
| General llama.cpp export instructions, `docs/implementation/gguf.md` | PARTIAL | The standard aligned fixture worked. A legal exported model with head dimension 6 aborted in default CPU mode; disabling flash attention worked. Document the tested runtime and configuration bounds. [CPU runtime evidence](evidence/integration/gguf-context-matrix.log) |
| Reuse tokenizer and verify dataset, `docs/architecture/datasets.md` | PARTIAL | Preserving tokenizer bytes preserves unrelated embedded options. The docs omit silent truncation and overstate what can be determined about individual document counts from artifact verification. [Data evidence](evidence/data/data-cli.log) |
| Scheduler budgets, `docs/architecture/http-api.md` | PARTIAL | Submission obeys the configured budget. On restart with a smaller budget, a resumed historical job can stay queued indefinitely with no error. Explain the limitation until fixed. [Live fault](evidence/rust/10-live-worker-and-queue-probe.log) |
| Platform targets, `ROADMAP.md` and installer guide | PARTIAL | Independent audit now passed Ubuntu 22.04/24.04 and Debian 12/13 on x86-64. ARM64 Rust ELF was linked. Native ARM64 runtime and performance remain open. |
| Quantization and scaling claims, operations and benchmark docs | PASS within described scope | INT8 is smaller on disk, loaded to float32. The docs do not establish an INT8 kernel or generalized scaling speed. Audit measurements preserve separate timing boundaries. |

No unsupported general model-size capacity claim was needed for the workflows tested. No screenshot accuracy claim was used as verification. Status totals are taken from the canonical ledger; this page cross-references underlying findings. [Ledger](FEATURE_VERIFICATION.md)
