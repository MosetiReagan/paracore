# Production remediation plan

Baseline: `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d`. Original reports in `audit/` are immutable historical evidence, preserved in commit 7964a82. Starting state and SHA-256 inventory are in `evidence/baseline/`. Work is on `remediation/production-hardening-20261203`; the following original assignments were established before implementation. The final source boundary, continuation assignments and actual closure are recorded in [the release report](RELEASE_CANDIDATE_REPORT.md).

Lead owns architecture, integration, worker timeouts/cleanup hooks, consolidated evidence and verdict. Six independent worktrees isolate specialist edits.

| Agent | Ownership | Acceptance/dependencies |
|---|---|---|
| Data Engineering | data.py, dataset tests/contract | D06 exact 95-token case; D05 counts; D07 crash/cancel spool vs active. Lead integrates cleanup operation. |
| ML Systems | GGUF exporter/runtime, operations.py, ML tests/contracts | E04 exact head dimension 6 with safe CPU default and parity; ML-08 pinned baseline/delta gates. UI consumes additive evaluate fields. |
| Rust Systems | API, persistence/migrations, serve configuration | R07 resume/restart admission; S04 upload state/reconciliation; S03 denial logs; bounded queue. Lead supplies worker timeout policy. |
| Frontend | dashboard, browser checks | Backend truth, comparative gate, actionable errors; actual integrated PG/browser workflows. |
| Release Engineer | package/install scripts, CI, platform evidence | P06 umask parity, four distro installation/upgrade/rollback; native infrastructure feasibility and scans. |
| Independent QA/Security Reviewer | independent regression harness and review evidence | Reproduce original scenarios, challenge implementations, actual fault tests; no implementation authorship. |

Order: preserve baseline → independently reproduce → implement isolated changes → focused checks → integrate → full checks, fault tests, review and fixes → repeatable package → installation/compatibility/performance evidence → truthful release verdict. No finding closes on a unit test alone. No platform result is inferred from cross compilation or container userspace.

All six agents have exclusive worktree branches remediation/{data,ml,runtime,frontend,release,review}-20261203. Evidence directories match agent names. Raw datasets, model weights and credentials stay outside Git.
