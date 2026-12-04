# Release candidate report

**PRODUCTION HARDENED, CERTIFICATION INCOMPLETE**

Local AI's original demonstrated functional failures have been corrected and retested within the recorded Linux x86-64 scope. The final continuation also integrates and independently verifies the stopped-PostgreSQL shutdown correction R11 and the dashboard timestamp correction B08. The actual unit, numerical, CLI, API/TLS, process-fault and browser runs pass. Native ARM64 execution, the sixteen-core performance tier and successful hosted CI on the release source remain unverified. This report does not authorize a production-ready label or assert compatibility beyond the executed matrix.

## Source and artifact identity

| Item | Exact identity |
|---|---|
| Original independent audit | `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d` |
| Historical audit preservation | All 141 files match the recorded starting SHA-256 inventory and preserved `7964a82` audit tree |
| Remediation branch | `remediation/production-hardening-20261203` |
| Integrated runtime/worker/dashboard/CI boundary | `f13295a18539f1519af0e46c0cfb590515bc757c` |
| Authoritative archive source | `6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d` |
| Archive SHA-256 | `29cb5b97809961fc04609f6fe0fe3aa46cb6b5ff5debb99d8c6b8003d419db73` |
| Retained archive | `/home/boxd/local-ai-release/local-ai-6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d.tar.gz`, with adjacent `.tar.gz.sha256` |
| Lead final debug runtime SHA-256 | `dc49e3e97fdb3c86b26111e360491f13b5fc7dac595abc6f49f08c6d162acfc1` |
| Pinned external CPU llama.cpp | `f727eab9afb29fbf6a8a0f1aed30c369a1949bbc` |

Only `ROADMAP.md` and `TASKS.md` changed between the product boundary and archive source. Every runtime, numerical-worker, dashboard, dependency, installer, test and CI source blob is identical across those two commits. Separate builds may have different binary hashes because build paths and metadata differ; their source hashes and exact executable identities are retained in the evidence. Later commits complete excluded remediation reports and evidence, preserving this archive boundary rather than pretending every earlier execution tested a later commit. [Lead identities](evidence/lead/final-source-identities.json), [independent identities](evidence/review/final-source-identities.json), [audit preservation](evidence/lead/final-audit-preservation.json), [archive/platform provenance](PLATFORM_CERTIFICATION.md).

## Implemented behavior and architecture

Rust retains ownership of admission, persistence, process lifecycle, CLI and authenticated HTTP. Python runs versioned allowlisted CPU numerical operations in supervised processes. React obtains authoritative state through that API. No microservice rewrite, model-dimension substitution or change to the single-operator trust model was introduced.

- Dataset preparation rejects embedded tokenizer truncation/padding and incompatible identities before publication, preserves full token sequences across packed windows, records exact provenance and validates derivable semantic counts. Owned spool stages are cleaned after real cancellation/process death; active stages are protected. Aggregate mutable ingestion is serialized under a bounded writer lock to prevent concurrent raw-spool budget overruns.
- GGUF exports preserve learned tensors and model dimensions, include an integrity-bound runtime sidecar and use a documented CPU launcher that selects safe attention for the original head-dimension-six shape. Nonfinite tensors and explicitly unsupported attention requests reject before presenting usable output. The local server enforces same-origin HTTP policy.
- Durable upload states hide incomplete or merely staged content. Validated bytes, publication, audit finalization, retry and restart reconciliation are tested under storage, database and process faults. Queue capacity and shared resource admission apply to new work and resumes; incompatible historical work receives an actionable failure.
- Worker startup, idle and total deadlines are bounded. R11 adds application database deadlines, cancellation-aware scheduler waits and child reaping before a single capped final-state flush. A retained completed publication survives an interrupted acknowledgement, and terminal retries preserve audit uniqueness. A timeout can still hide a committed write, so callers must inspect persisted state before retrying.
- Comparative evaluation identifies models, dataset, tokenizer and configuration, then records baseline/candidate metrics and a real passing or failing threshold decision. The dashboard exposes this result and shares the freshest backend job resources, comparing exact fractional timestamps without millisecond rounding.
- Packages normalize archive metadata and validate the full committed inventory, checksums, executable modes and unsafe inputs. CI pipelines propagate failing upstream exits and retain real runtime/DB fault evidence; workflow definitions are independently statically checked.

Exact findings, changed components, original reproductions, tests and dispositions are in the [defect register](DEFECT_REGISTER.md). Contracts are in [datasets](../docs/architecture/datasets.md), [job lifecycle](../docs/implementation/job-lifecycle.md), [HTTP API](../docs/architecture/http-api.md), [GGUF](../docs/implementation/gguf.md) and [installation](../docs/deployment/README.md).

## Executed verification

| Gate | Executed result and practical limit |
|---|---|
| Rust | Formatting, strict Clippy, all 27 tests and locked build pass |
| Numerical worker | Locked environment, Ruff lint/format, CPU-only assertion and all 112 tests pass with the real pinned llama-server; no failures/skips or diagnostic interceptor |
| Dashboard | TypeScript/lint, all 33 tests and production build pass |
| CLI/distributed | All eight CLI stages pass, including real llama.cpp loading/generation; real rank loss, equivalent gradients, bit-exact recovery and incompatible fingerprint rejection pass |
| API/TLS/published corpus | Actual PostgreSQL, authenticated API, TLS/rotation and the pinned Emma workflow pass: 160 updates, all 17 changed tensors, identical uninterrupted/recovered weights, evaluation, three exports and concurrent inference |
| Independent original-fault gate | All 57 data/API/security assertions pass, including original tokenizer95, process-death cleanup, upload/audit faults, queue/resume/capacity and database-loss recovery |
| R11 independent regression | Unchanged stopped-backend probe reaps/exits in 5.081 seconds, versus the preserved baseline exceeding twelve seconds; all ten real deadline/control cases and a separate completed-publication/uncertain-acknowledgement control pass |
| B08 independent browser | Eight native PostgreSQL timestamp instants pass through the actual API and headed dashboard; no browser errors |
| Packaging/install/platform | Source archive reproducibility, manifest/inventory and tamper checks pass. All four x86-64 container installer/upgrade/rollback/data-preserving-uninstall suites pass: Ubuntu 22.04 and Debian 12 on byte-identical product source `f13295a`; Ubuntu 24.04 and Debian 13 on exact archive `6dcb3a0`. ARM64 cross-link passes as build-only evidence. [Exact platform scope](PLATFORM_CERTIFICATION.md) |
| Dependencies/static gates | Fresh 2026-12-04 OSV scan of 229 Rust versions, uv scan of 36 dependencies and npm's 302-entry resolved scope report zero known advisories; shell/workflow checks pass |
| Performance | Twelve final-source samples pass: three repetitions each for four CPUs/four threads, eight CPUs/four threads, eight CPUs/eight threads and four CPUs/four threads under measured competing CPU load. All finish forty updates and identical 32-token greedy output; no outliers are discarded. The guest was removed after worker/load absence checks. [Rates, variability, controls and raw evidence](PERFORMANCE_RESULTS.md); smaller hosts do not establish sixteen-core or native ARM64 behavior |

The [regression record](REGRESSION_RESULTS.md) links exact commands, source/binary identities, JUnit and original negative probes. Earlier measurements keep their original revisions. The [independent review](evidence/review/INDEPENDENT_REVIEW.md) distinguishes independent closure from author checks and records the final platform/performance/artifact/document disposition. The [retained evidence inventory](evidence/MANIFEST.sha256) binds the actual evidence files. This report does not invent a line/branch coverage percentage, native execution from cross-compilation, or language quality from a tiny model's loss.

## Agents and integration

The original remediation assigned actual separate data, ML, Rust, frontend, release and independent QA/security specialists in isolated worktrees. Their ownership and integration history remain in [the plan](REMEDIATION_PLAN.md), [tasks](../TASKS.md) and [implementation log](IMPLEMENTATION_LOG.md).

For this final continuation, the lead inspected and integrated the completed R11/CI commits, reran consolidated validation and owns the release verdict. Fresh independent reviewer `/root/review` owns adversarial source review, original R11/B08 retests, real data/API/security gates and review evidence; that agent authored no product fix. Release engineer `/root/release` owns package/platform/installer evidence, dependency/static checks and controlled performance measurements. Both use the existing isolated worktrees with exclusive file ownership. Agent completion messages are supported by inspected diffs, actual retained outputs and lead verification.

## Security and remaining certification requirements

No unresolved critical or high application finding is demonstrated in the tested scope. Authentication, namespace/file handling, upload integrity, denial logging and the local GGUF HTTP origin boundary have actual fault/negative tests; advisory scans are additional evidence. The complete threat model and reliability limits are in [security closure](SECURITY_CLOSURE.md).

Three external requirements prevent certification:

1. **Native ARM64:** obtain actual ARM hardware/native virtual machines and execute Ubuntu/Debian installation, worker numerics, recovery, API/browser, exports/inference and removal. The recorded aarch64 link establishes build compatibility only. Native legacy cgroup v1 operation is also unverified.
2. **Sixteen cores / 32 GiB:** obtain a real sixteen-core allocation with verified CPU/memory/no-swap controls and run the same pinned workload. The available account's verified maximum is eight vCPUs; four/eight-core results cannot be extrapolated.
3. **Hosted CI:** the existing GitHub CLI can read the private repository and reports push access, but its OAuth grant lacks the separate `workflow` scope; the connected App route remains unavailable. The remote has no published workflows/runs. Obtain suitable workflow authorization, publish the reviewed source/workflow branch and retain successful CI plus installation matrix executions for its exact source. No source was pushed and no workflow was dispatched during these checks.

Distribution userspaces in x86-64 containers share the host kernel; they do not establish every distribution's stock-kernel behavior. The service remains a single-operator application with workers sharing its UID, trusted local GGUF clients and a trusted private Gloo network. Audit/disk retention is operator-managed. Spool unlinking does not securely erase snapshots or backups. Database and project artifacts require coordinated backup; schema rollback requires the matching PostgreSQL backup. Physical power loss and exhaustive dependency/reachability proofs are not established. The historical intermittent native Gloo abort has no captured failing C++ stack; the deterministic retained-group defect is fixed and actual clean-lifetime/stress/recovery evidence passes, with that historical causal limit retained.

## Run or install

With the documented Rustup, uv 0.13.7, Python 3.12 support, Node.js and Linux build dependencies available:

```bash
cd /home/boxd/local-ai-release
sha256sum --check local-ai-6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d.tar.gz.sha256
tar -xzf local-ai-6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d.tar.gz
cd local-ai-6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d
sha256sum --check --strict SOURCE_MANIFEST.sha256
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
local-ai hardware
local-ai-manage doctor
```

The [deployment guide](../docs/deployment/README.md) gives PostgreSQL provisioning, a private token file, loopback serving, upgrade, database backup/restore and data-preserving uninstall. Source packages intentionally omit audit/remediation evidence; retain this Git branch and its reports alongside the artifact. Completing the three external requirements and reviewing their actual results is required before changing the release classification.
