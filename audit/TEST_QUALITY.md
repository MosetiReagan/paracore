# Test quality

| Layer | Actual command and result | Assessment |
| --- | --- | --- |
| Rust | `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace`; 24 passed | Hardware fixtures and live profile, PostgreSQL migration checksum parity, protocol/resource boundaries and cancellation/lease lifecycle. Controlled workers isolate edge cases. Separate real worker/PG and two-VM tests cover full execution. |
| Python | `uv lock --check`, `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, locked pytest with live `LOCAL_AI_LLAMA_SERVER`; 39 passed | Meaningful data integrity, numerical changes, checkpoint persistence, LoRA, real Gloo failure paths and actual llama-server parity. Known GGUF fixtures do not test all accepted decoder layouts. |
| Frontend | `npm ci`, `npm run lint`, `npm test`, `npm run build`; five tests | Vitest validates UI behavior with controlled API responses. Actual browser and PostgreSQL execution provide separate integration evidence. |
| Full workflows | CLI and distributed E2E, PostgreSQL E2E with TLS, standalone published-corpus audit, headed Chromium | Direct evidence includes real migrations, job queues, tensor changes, file integrity, process death, recovery and generation. |
| Installer | Four x86-64 distro containers and cross-revision Ubuntu PostgreSQL exercise | Real source install, CPU worker model creation, dashboard activation, failed upgrade recovery, rollback and data preservation. Corrupt install and migration tests exercise failure paths. |

The passing suites missed seven functional defects in the canonical ledger. Priority coverage gaps include tokenizer truncation, unaligned GGUF defaults, source-spool cleanup, queue revalidation, upload/persistence faults, umask-independent packaging and comparative regression evaluation. No measured line or branch coverage artifact was present for the audited commit. Defined hosted workflows and native hardware execution remain separate certification checks.

[Rust commands](evidence/repository/rust-quality.log) · [Python commands](evidence/repository/python-quality.log) · [Dashboard commands](evidence/repository/build-dashboard.log) · [Test inventory](evidence/security/test-inventory.log) · [Fresh CLI](evidence/integration/fresh-cli.log) · [Browser](evidence/browser/browser-workflow-v2.log) · [Feature ledger](FEATURE_VERIFICATION.md)
