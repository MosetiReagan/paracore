# Local AI independent audit

**Verdict · FUNCTIONALLY COMPLETE WITH DEFECTS**

Audited `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d` with a clean build, real databases and workers, headed Chromium, independent numerical probes, four x86-64 installation environments and two separate VMs. All application source, Git refs and index state were preserved. [Baseline and preservation evidence](evidence/repository/preservation.log)

| PASS | PARTIAL | FAIL | NOT VERIFIED | NOT APPLICABLE |
| ---: | ---: | ---: | ---: | ---: |
| 46 | 6 | 7 | 4 | 0 |

The canonical ledger counts each finding once. Some features have a verified path and a separate demonstrated failure for a valid configuration. [Feature-by-feature ledger](FEATURE_VERIFICATION.md)

| Question | Determination |
| --- | --- |
| Built | Yes. Locked Rust, Python worker and React builds completed from a clean checkout. |
| Functionally tested | Yes, with defects. Jane Austen's *Emma* passed real upload, preparation, 160 training steps, byte-identical recovery, evaluation, FP32 and INT8 reload, and inference. |
| Independently verified | Yes within the logged scope. 24 Rust, 39 Python and five frontend tests passed. Headed browser workflows, Ubuntu 22.04/24.04 and Debian 12/13 x86-64 installation, and two-VM rank failure/recovery passed. |
| Production-ready | Unestablished. Silent data truncation, default GGUF abort on a valid model, stuck resumed jobs and inconsistent upload state remain open. |
| Release-certified | No. Native ARM64, 16-core/32 GiB performance and hosted CI execution on the release commit remain unverified. |

Two High findings block certification. A reused tokenizer silently reduced a 95-token document to three content tokens. An accepted GGUF export aborted in the pinned default llama.cpp CPU configuration. Disabling flash attention worked for that model shape. Medium findings cover queue capacity, upload/audit consistency, retained raw-text spool, comparative regression evaluation and archive reproducibility. [Prioritized defects and closure criteria](RELEASE_READINESS.md)

The independent work used six specialist assignments. The final evidence combines direct Rust and ML reviews with observed data, packaging, browser and security probes. Several agent turns encountered service rate limits; the recorded results were reviewed or completed directly. The audit contains no product implementation changes. [Evidence and commands](evidence/) · [End-to-end results](END_TO_END_RESULTS.md) · [Security](SECURITY_AUDIT.md) · [Performance](PERFORMANCE_AUDIT.md)
