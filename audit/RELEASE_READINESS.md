# Release readiness

**FUNCTIONALLY COMPLETE WITH DEFECTS**

The x86-64 application builds and the principal end-to-end workflows function. Independent execution found integrity, compatibility and reliability failures in valid scenarios, and comparative regression evaluation is absent. Native ARM64 and the largest requested performance tier remain open. Production readiness and release certification have not been established. [Canonical ledger](FEATURE_VERIFICATION.md) · [Execution evidence](END_TO_END_RESULTS.md)

## Prioritized defects

| Severity | Finding and impact | Evidence needed to close |
| --- | --- | --- |
| Critical | No critical defect demonstrated. | Retain the security and failure-mode checks on the release candidate. |
| High | **D06 · Reused tokenizer silently drops training content.** A valid tokenizer with embedded truncation reduced a 95-token document to three content tokens; the resulting dataset verified successfully. | A fixed candidate must preserve full token sequences across splits or explicitly reject the tokenizer configuration before writing artifacts. Verify the long-document case and an unaffected control. |
| High | **E04 · Valid GGUF export aborts under default llama.cpp CPU settings.** An accepted, successfully exported decoder with head dimension 6 triggers a stride assertion. Flash attention off is a confirmed workaround for this layout. | Publish a supported shape/runtime matrix. Demonstrate default CPU inference for each accepted shape or reject unsupported configurations before success. Re-run the width-24, four-head case and aligned controls. |
| Medium | **R07 · Resume accepts a permanently unschedulable job.** A two-thread job was accepted after lowering the configured maximum to one. Eligible work completed while the original job stayed queued. | A real PostgreSQL restart test must prove reduced-limit submissions and resumes are rejected with a clear reason or moved to an actionable blocked state. Check already queued historical jobs as well. |
| Medium | **S04 · Upload failure leaves an unaudited published artifact.** The client receives 500, read returns 200, retry returns 409, and no audit event records the publication. | Demonstrate recoverable or atomic state across forced database and I/O failures. Verify retries, reconciliation and audit records. |
| Medium | **D07 · Canceled ingestion leaves a raw-text spool.** SQLite storage and its journal persist as hidden project artifacts after the work is canceled. | Cancel and hard-stop real workers at multiple stages; check orphan removal and concurrent active-spool preservation. |
| Medium | **ML-08 · Comparative regression evaluation is absent.** Separate validation works, but the requested baseline and delta check is unsupported. | Show both a passing and a failing comparison against a pinned model and dataset/tokenizer, with the decision and metrics recorded. |
| Medium | **P06 · Archive reproducibility depends on umask.** The same commit yielded different permissions and archive bytes. | Byte-for-byte package equality and checksum parity across normal and restrictive umasks, using the released scripts. |
| Low | **D05 · Manifest verifier accepts inconsistent document counts after fingerprint refresh.** Count assertions can survive verification without matching original records. | Reject every provably inconsistent count and document which values require the original source files to confirm. |
| Low | **S03 · Authentication denials lack durable audit events.** The audit trail records success events but does not support later review of denial counts. | Decide and document the intended security-event policy, and verify required denial logging without retaining bearer credentials. |

## Exact remaining certification gates

1. Close both High and the release-blocking Medium findings, and record disposition for Low findings. Rerun the corresponding original probes and the full regression suites without weakening assertions.
2. Obtain native Linux ARM64 runners for the Ubuntu and Debian target matrix. Run locked install, CPU hardware/NUMA profiling, initial training and genuine updates, checkpoint interruption and replay, evaluated exports, API and browser smoke, rollback and data-preserving uninstall. Record CPU backend capabilities. Existing ARM64 cross-link and cgroup v1 fixtures only establish build and parser coverage; run a legacy cgroup v1 host if that compatibility is certified.
3. Benchmark the 16-core/32 GiB tier and native ARM64 with the same locked revision and published settings. Preserve raw dataset throughput, train/eval rates, RSS, CPU, checkpoint times and scaling efficiency. Repeat multi-rank timing under controlled network and host conditions for broader claims.
4. Run the configured hosted CI and installation workflows on the final release commit, capture dependency and static analysis outputs and generate repeatable archives. Re-run supported GGUF, real-corpus, browser, data integrity, and post-fault recovery workflows against the final package.

All four x86-64 distributions passed the installation suite in Linux containers. A separate native Ubuntu run proved the `8dd268a → 37e31c3` schema upgrade and data preservation. Binary rollback across the schema change requires restoring the database backup, as documented. [Installer suite](evidence/packaging/install-ubuntu-24.04-v3.log) · [Upgrade/restore](evidence/packaging/revision-upgrade.log) · [ARM64 link](evidence/repository/aarch64-link.log) · [Benchmarks](PERFORMANCE_AUDIT.md)
