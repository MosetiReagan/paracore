# Release candidate report

**PRODUCTION RELEASE APPROVED — SCOPED SINGLE-OPERATOR LINUX CPU DEPLOYMENT**

Production disposition (2026-12-04): the user accepted the remaining platform verification gaps as non-blocking for this scoped release. Local AI is approved for production deployment as a single-operator Linux CPU service on the documented Ubuntu/Debian and x86-64/ARM64 target matrix, with the limitations below disclosed to operators. This is a scoped release decision, not a claim that every OS/kernel combination has full application certification. The user also replaced the sixteen-core benchmark requirement with six cores. **The revised six-core benchmark is COMPLETE within its measured scope:** three normal and three genuinely contended runs, six constrained vCPUs on an eight-vCPU guest, a nominal 32-GiB guest with about 31.37 GiB usable RAM, an asserted 32-GiB ceiling and no swap. Independent verification confirms all six forty-update runs and matching numerical outputs. This small workload does not establish full-memory capacity. CI and the installation matrix pass on corrected source `7b5df37`, including native ARM64 runner jobs. Focused native profile checks pass on all four target distribution stock kernels; a real Ubuntu 22.04 cgroup v1 scope also exercised the Rust CPU/memory profiler and Python memory observation. Full application suites on stock kernels and full worker admission/recovery under v1 remain unverified and are accepted outside this release scope. The original sixteen-core requirement is superseded by the user and has no passing execution result. [Performance evidence and limits](PERFORMANCE_RESULTS.md) · [Native kernel evidence](evidence/lead/platform-kernel-probes-2026-12-04.md).

Local AI's original demonstrated functional failures have been corrected and retested within the recorded Linux x86-64 scope. The final continuation also integrates and independently verifies the stopped-PostgreSQL shutdown correction R11 and the dashboard timestamp correction B08. The actual unit, numerical, CLI, API/TLS, process-fault and browser runs pass. Both hosted workflows passed for source `7b5df37`; ARM64 runtime, worker, browser and installer runner jobs also passed. The release approval is limited to the deployment scope above; focused native stock-kernel and cgroup v1 probes are recorded separately, while full application coverage on those environments remains open.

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

The reviewed hosted-CI/browser-test continuation is frozen separately at
`aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a`. Its retained archive is
`/home/boxd/local-ai-release/local-ai-aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a.tar.gz`,
SHA-256 `47770a8d13555e2ff2a5c30b0803551e13d39f445e0c49e30918ba322449f63e`,
with an adjacent `.sha256` file. All 124 source blobs match that commit; the
internal manifest digest is `ba44be5cf9ec672c7bda295cb9b7011efb144795e49674a1626d88242065c48c`.
The full package reproducibility/inventory/mode/tamper/unsafe-input suite passes.
This newer archive includes the reviewed CI/test/docs changes and preserves the
tested runtime/worker/dashboard/installer/lock bytes. No hosted/native ARM result
was attributed to this archive itself; subsequent source `7b5df37` passed both
hosted workflows, including native ARM64 jobs. [Exact package checks](evidence/lead/hosted-ci-final-package.json),
[executed package suite](evidence/lead/hosted-ci-package-aedb9a3.log).

Only `ROADMAP.md` and `TASKS.md` changed between the product boundary and archive source. Every runtime, numerical-worker, dashboard, dependency, installer, test and CI source blob is identical across those two commits. Separate builds may have different binary hashes because build paths and metadata differ; their source hashes and exact executable identities are retained in the evidence. The current continuation adds CI/browser-test/documentation changes with a separate source identity while preserving the tested runtime, worker, dashboard, installer and dependency blobs. The retained archive remains pinned; earlier executions are not silently attributed to a newer CI/test tree. [Original lead identities](evidence/lead/final-source-identities.json), [independent identities](evidence/review/final-source-identities.json), [audit preservation](evidence/lead/final-audit-preservation.json), [continuation source checks](evidence/lead/hosted-ci-continuation-static.json), [archive/platform provenance](PLATFORM_CERTIFICATION.md).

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
| Hosted browser harness, local verification | Sandbox-enabled Chromium passes the real dashboard workflow and all eight native PostgreSQL timestamp cases in headed and default headless modes. Independent execution of the final harness also passes the full workflow (35.154 s) and all eight timestamps (9.540 s). Assertion exit 23 during actual training and independent SIGTERM at actual step 40 retain failure, reap the observed worker and remove fixtures; final signal cleanup takes 0.715 s. The later hosted run on `7b5df37` passed both x86-64 and ARM64 browser jobs. [Browser evidence and commands](evidence/frontend/hosted-ci-local-20261204/REPORT.md), [independent final-source review](evidence/review/HOSTED_SCOPE_REVIEW.md), [hosted run](https://github.com/MosetiReagan/local_ai/actions/runs/47341864867) |
| Packaging/install/platform | Source archive reproducibility, manifest/inventory and tamper checks pass. All four x86-64 container installer/upgrade/rollback/data-preserving-uninstall suites pass: Ubuntu 22.04 and Debian 12 on byte-identical product source `f13295a`; Ubuntu 24.04 and Debian 13 on exact archive `6dcb3a0`. ARM64 cross-link passes as build-only evidence. [Exact platform scope](PLATFORM_CERTIFICATION.md) |
| Dependencies/static gates | Fresh 2026-12-04 OSV scan of 229 Rust versions, uv scan of 36 dependencies and npm's 302-entry resolved scope report zero known advisories; shell/workflow checks pass |
| Performance | Eighteen samples on archive `6dcb3a0` pass: the earlier twelve four/eight-CPU samples plus three normal and three contended six-CPU/six-thread runs. Every sample completes forty updates and identical 32-token greedy output. Six-core median training throughput is 2,898.895 targets/s normally and 163.415 under contention. No outliers are discarded; both disposable guests were removed after cleanup checks. The user-revised six-core requirement is complete within the stated limits. [Rates, variability, controls and raw evidence](PERFORMANCE_RESULTS.md) |

The [regression record](REGRESSION_RESULTS.md) links exact commands, source/binary identities, JUnit and original negative probes. Earlier measurements keep their original revisions. The [independent review](evidence/review/INDEPENDENT_REVIEW.md) distinguishes independent closure from author checks and records the final platform/performance/artifact/document disposition. The [retained evidence inventory](evidence/MANIFEST.sha256) binds the actual evidence files. This report does not invent a line/branch coverage percentage, native execution from cross-compilation, or language quality from a tiny model's loss.

The [current consolidated validation](evidence/lead/hosted-ci-final-validation.json)
verifies the frozen included source, final independent browser suites and real
training failure controls, the new archive digest, all 141 original audit files
and edited-document links. The inventory now includes 473 retained evidence
files. Full Rust/worker/dashboard product-suite results above retain their
original executed source identities; unchanged product bytes are verified
explicitly instead of claiming those suites were rerun for CI/docs-only changes.

## Agents and integration

The original remediation assigned actual separate data, ML, Rust, frontend, release and independent QA/security specialists in isolated worktrees. Their ownership and integration history remain in [the plan](REMEDIATION_PLAN.md), [tasks](../TASKS.md) and [implementation log](IMPLEMENTATION_LOG.md).

For this final continuation, the lead inspected and integrated the completed R11/CI commits, reran consolidated validation and owns the release verdict. Fresh independent reviewer `/root/review` owns adversarial source review, original R11/B08 retests, real data/API/security gates and review evidence; that agent authored no product fix. Release engineer `/root/release` owns package/platform/installer evidence, dependency/static checks and controlled performance measurements. Both use the existing isolated worktrees with exclusive file ownership. Agent completion messages are supported by inspected diffs, actual retained outputs and lead verification.

The recovered hosted-CI continuation uses three actual specialists in the existing worktrees: release rechecks six-core measurements/provenance/guest cleanup, browser engineering owns the native hosted runner and assertion adapter, and independent QA/security reviews the exact workflow/harness/measurement/report changes and exercises interruption cleanup. Lead integrates their commits, fixes the reproduced Debian CI dependency omission, validates the combined source and owns authorization/publication. The product architecture, numerical dependencies and installer behavior remain unchanged.

Independent hosted-scope review is integrated as `a5e4828`, following initial scope record `b162c59`. It verifies the final harness and archive, accepts the completed revised six-core scope, records the corrected Debian setup defect and finds no remaining demonstrated critical/high issue or integration blocker in these changes. [Review, exact commands, artifacts and limits](evidence/review/HOSTED_SCOPE_REVIEW.md).

## Security and accepted verification limits

No unresolved critical or high application finding is demonstrated in the tested scope. Authentication, namespace/file handling, upload integrity, denial logging and the local GGUF HTTP origin boundary have actual fault/negative tests; advisory scans are additional evidence. The complete threat model and reliability limits are in [security closure](SECURITY_CLOSURE.md).

Certification evidence and remaining platform limits are:

1. **Hosted ARM64 and Linux matrix — PASS within recorded scope:** on source `7b5df37`, `ubuntu-24.04-arm` passed runtime, worker, browser and timestamp jobs; the worker artifact records `aarch64` and 113 passing tests. The installation matrix passed all eight runner/userspace combinations. Focused native `local-ai hardware` probes pass on Ubuntu 22.04/24.04 and Debian 12/13 stock kernels. On Ubuntu 22.04, real cgroup v1 memory and CPU limits were observed by Rust, and the Python resource helper read the v1 memory cap. Full installation/application suites on those stock kernels and complete numerical-worker admission/recovery under v1 remain unverified and are accepted limits of this release.
2. **Performance scope, user revised — COMPLETE:** the previous requirement was sixteen cores / 32 GiB. On 2026-12-04 the user replaced it with six-core verification. Three normal and three contended runs completed with verified affinity/quota/memory/no-swap, numerical agreement, six clean load-child exits and independent review. The report discloses constrained vCPUs and usable memory; no full-capacity memory or sixteen-core execution is claimed.
3. **Hosted CI — PASS:** [CI run 47341864867](https://github.com/MosetiReagan/local_ai/actions/runs/47341864867) and [installation matrix 47341864954](https://github.com/MosetiReagan/local_ai/actions/runs/47341864954) both passed all jobs for `7b5df376d41a83fd5b33a51d0ea5984f04a00bb5`. This resolves the earlier failures in [run 47330081663](https://github.com/MosetiReagan/local_ai/actions/runs/47330081663), where the x86 browser download raced artifact rendering and both worker jobs sampled asynchronous Gloo/TCPStore shutdown too early. The focused fixes and checks are recorded below and in [engineering tasks](../TASKS.md).

The corrected branch was published and both workflows were inspected for the
exact pushed revision:

```bash
gh run list --repo MosetiReagan/local_ai \
  --branch remediation/production-hardening-20261203 --commit 7b5df376d41a83fd5b33a51d0ea5984f04a00bb5
```

Both runs passed all jobs and retained native environment transcripts and
artifacts. This closes the hosted CI gate for this revision; a successful push
alone would not have been sufficient.

## Hosted CI blocker follow-up

The corrected dashboard test waits for the exact GGUF and runtime-manifest
download controls after export. The distributed-worker regression continues to
require immediate process-group release, then allows up to five seconds for
named Gloo/TCPStore threads to exit; it fails if they remain. This is bounded
test polling, not a runtime cleanup change.

The exact local hosted-dashboard harness passed its workflow and timestamp
suites on x86-64 (37.21 s and 9.55 s) with no cleanup errors. The focused
teardown test passed ten consecutive runs, all five distributed tests passed,
and the full local worker suite passed 105 tests with eight expected skips
because the host lacks `LOCAL_AI_LLAMA_SERVER`. Ruff, formatting and whitespace
checks passed; independent review approved both changes. The hosted runs above
then passed on both architectures, with all 113 worker tests passing on ARM64.
The earlier failed run is not counted as a pass. The user's release decision
accepts the separately listed platform limits within the scoped deployment
boundary; no unexecuted check is represented as passing.

Distribution userspaces in x86-64 containers share the host kernel; they do not establish every distribution's stock-kernel behavior. Focused native kernel probes are recorded separately and do not replace full installer/application runs there. The service remains a single-operator application with workers sharing its UID, trusted local GGUF clients and a trusted private Gloo network. Audit/disk retention is operator-managed. Spool unlinking does not securely erase snapshots or backups. Database and project artifacts require coordinated backup; schema rollback requires the matching PostgreSQL backup. Physical power loss and exhaustive dependency/reachability proofs are not established. The historical intermittent native Gloo abort has no captured failing C++ stack; the deterministic retained-group defect is fixed and actual clean-lifetime/stress/recovery evidence passes, with that historical causal limit retained.

## Run or install

With the documented Rustup, uv 0.13.7, Python 3.12 support, Node.js and Linux build dependencies available:

```bash
cd /home/boxd/local-ai-release
sha256sum --check local-ai-aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a.tar.gz.sha256
tar -xzf local-ai-aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a.tar.gz
cd local-ai-aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a
sha256sum --check --strict SOURCE_MANIFEST.sha256
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
local-ai hardware
local-ai-manage doctor
```

The [deployment guide](../docs/deployment/README.md) gives PostgreSQL provisioning, a private token file, loopback serving, upgrade, database backup/restore and data-preserving uninstall. Source packages intentionally omit audit/remediation evidence; retain this Git branch and its reports alongside the artifact. Hosted CI and the recorded native ARM64 workflows pass for the cited revision. This release is approved for the documented single-operator Linux CPU scope; full stock-kernel application suites and cgroup v1 worker admission/recovery remain outside that approval.
