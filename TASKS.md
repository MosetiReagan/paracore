# Engineering tasks and evidence

The working repository began clean at `31f8a99` with only a README. Work proceeded in separate worktrees, with artifact formats and the process protocol agreed before integration.

| Specialist | Ownership and completed work |
| --- | --- |
| Principal Architect | Pinned toolchains, CI, source packaging, installation and Rust dependency review |
| Rust Systems Engineer | Linux host profile, resource admission, worker supervision, GGUF interoperability and SSH coordination |
| ML Systems Engineer | Transformer, CPU training, deterministic checkpoints, fine-tuning and Gloo rank execution |
| Data Engineering Specialist | Streaming source processing, tokenizer, packed Parquet, integrity and independent Debian workflow |
| Frontend Engineer | React dashboard, authenticated API integration, deployment controls and headed browser checks |
| QA and Security Engineer | Independent CLI, recovery and distributed tests, fixed-workload benchmarks and security boundaries |
| Independent Reviewer | Integration and security review of scheduling, filesystem handling, input validation, numerical and deployment boundaries |
| Lead | Interface contracts, API, scheduling/persistence, integration, verification and documentation |

## Verified workflows

- Rust tests cover Linux resource fixtures, process isolation, protocol limits and rank admission.
- Worker tests cover deterministic data and models, CPU gradient updates, corruption detection, adapters and two-rank recovery.
- The independent [CLI and API suites](docs/testing/README.md) check mathematical loss, checkpoint replay and live PostgreSQL scheduling. The headed dashboard test exercised login, upload, training, recovery, evaluation, deployment controls, inference and artifact downloads.
- A pinned CPU llama.cpp build loaded GGUF artifacts and matched greedy tokens and next-token log probabilities on eight prompts. [GGUF checks](docs/implementation/gguf.md)
- The first hosted [installation matrix](https://github.com/MosetiReagan/local_ai/actions/runs/47316008862) passed the packaged worker, upgrade, failed upgrade, rollback and data-preserving uninstall for Ubuntu 22.04/24.04 and Debian 12/13 container userspaces on both native architectures. [Installation guide](docs/deployment/README.md)
- The initial hosted [CI run](https://github.com/MosetiReagan/local_ai/actions/runs/47316008430) exercised hardware detection, CPU training, export, inference, checkpoint and rank recovery, and PostgreSQL/API/TLS faults on native ARM64. Both browser jobs exposed a Chromium startup failure under the hosted AppArmor policy.

- Gloo trained across two x86-64 VMs with different network addresses. The remote worker was killed after checkpoint step 2. Recovery matched the uninterrupted weights byte for byte after 32 updates. An isolated SSH lease test also exercised heartbeat expiry and reaping. [Distributed measurements](docs/benchmarking/two-vm-gloo.md)
- Rust, Python and dashboard lock scans found zero known issues after dependency remediation. [Audit evidence](docs/security/dependency-audit.md)

## Release gates

- The revised six-core workload completed three normal and three contended samples under verified CPU and memory limits. Earlier x86-64 runs covered four-vCPU/8 GiB and eight-vCPU/16 GiB scopes. Hosted native ARM64 measurements cover the published short CPU workload. [Measured results and limits](remediation/PERFORMANCE_RESULTS.md)
- Track exact release-source compatibility, performance, recovery and dependency evidence in the [release candidate report](remediation/RELEASE_CANDIDATE_REPORT.md).

## Production remediation assignments (2026-12-03)

See [remediation plan](remediation/REMEDIATION_PLAN.md) for exclusive worktree/file ownership, dependencies and acceptance. Data, ML, Rust runtime/API, frontend, release, and independent QA/security agents are active; lead owns worker supervision and integration. Original audit preserved. Closure requires original fault scenarios and independent evidence.

The continuation recovered the interrupted session and integrated its remaining data, runtime, ML, packaging and independent-review commits into `b9e0b48`. The same six isolated workstreams now verify the combined candidate. Data owns the newly reproduced concurrent spool-budget race; ML owns native Gloo shutdown; frontend owns selected-job/history consistency; Rust owns extended upload/queue/database fault tests; release owns packaging, installer matrix, scans and controlled benchmarks; the independent reviewer owns adversarial verification and closure judgments. Lead owns integration, the adapted published-corpus audit probe, consolidated checks and the release verdict. A passing intermediate candidate is not final certification.

Continuation evidence now records all 112 combined worker tests, the full CLI, real coordinated rank-loss recovery and the original published-corpus/API/TLS workflow. The precise timestamp correction passes 33 frontend tests and a focused real PostgreSQL/browser retest; runtime owns the separately reproduced stopped-database-session deadline correction. Release additionally owns `remediation/PLATFORM_CERTIFICATION.md` and `remediation/PERFORMANCE_RESULTS.md` exclusively while completing the final package's matrix and measurements. Lead owns the other consolidated reports. Final product/evidence boundaries and blocked native/hosted gates are recorded in the release report.

## Final continuation assignments (2026-12-04)

The lead recovered both interrupted chats and preserved all existing work. The R11 database-deadline correction and its CI gate are integrated into frozen product source `f13295a18539f1519af0e46c0cfb590515bc757c`. Lead owns integration, final consolidated checks, the defect/security/regression records and the release verdict. Independent QA/security reviewer `/root/review` owns only its review harnesses and `remediation/evidence/review/`, using the existing review worktree to challenge R11, B08 and the combined fault/security gate. Release engineer `/root/release` owns `remediation/PLATFORM_CERTIFICATION.md`, `remediation/PERFORMANCE_RESULTS.md` and `remediation/evidence/release/`, using the existing release worktree for the exact source archive, four x86-64 container installers, ARM64 build-only check and controlled normal/contended measurements. Product fixes discovered during verification return to the lead before changing the frozen boundary. These are actual delegated agents; native ARM64, sixteen-core execution and hosted CI remain separate evidence requirements.

## User-revised certification scope (2026-12-04)

The user explicitly replaced the sixteen-core benchmark with an actually executed six-core benchmark and requested GitHub device authorization with workflow access to add hosted CI. The original audit and earlier release verdict remain historical records. Lead owns GitHub authorization/publication, workflow corrections, native ARM/CI evidence, roadmap/tasks and the consolidated release/platform reports. Release engineer `/root/release` owns `remediation/PERFORMANCE_RESULTS.md` and new six-core measurement evidence, using the existing release worktree and a disposable eight-vCPU guest constrained to affinity 0–5, 600% CPU, nominal 32 GiB and no swap. Three normal and three genuine contended samples must complete before the revised six-core requirement is marked complete. Independent reviewer `/root/review` owns read-only source/workflow/measurement review and its review evidence. No sixteen-core execution is inferred. EC2 Graviton and the configured native ARM64 hosted runners are candidate ways to obtain actual ARM execution; neither is a passing result until run.

## Recovered hosted-CI continuation (2026-12-04)

The lead recovered the prior chat, preserved all unfinished workflow/report edits and integrated the completed six-core evidence as `04e827c`. Three normal and three genuine contended samples completed; the revised six-core benchmark is complete within its measured scope. Fresh actual agents use the existing worktrees: `/root/release` rechecks retained measurement arithmetic, source equivalence and VM cleanup and owns only performance/new release evidence; `/root/ci_browser` owns `tests/e2e/verify_hosted_dashboard.py`, its required browser attachment adapter in `verify_dashboard_remediation.py`, and new browser evidence; `/root/review` independently reviews the workflows, browser harness, measurements and final disposition and owns only review evidence. Lead owns workflow integration, authorization/publication and consolidated documentation. The GitHub CLI still lacks `workflow` scope, and the App integration fails because the metadata home service is unreachable. Device authorization has been restarted at the user's prior request; no approval or hosted/native execution is inferred while it is pending.

Integrated release provenance verification as `0775e9f` and browser source/evidence as `b277cb1`. Sandbox-enabled headed and headless dashboard workflows and eight timestamp cases pass locally; a deliberate assertion exit 23 during actual training and an independent SIGTERM control verify failure status, child cleanup and fixture removal. All 81 maintained Python files pass Ruff lint/format. Independent fresh Debian 12/13 containers reproduce missing `free`; adding `procps` fixes the CI environment step. Actionlint, shell checks, source equivalence, summary reproduction and real upstream-failure propagation pass. The original 141 audit files remain byte-identical. At that point, hosted and native ARM conclusions awaited authorized publication; the hosted run results below supersede that status.

## Hosted verification after publication (2026-12-04)

The user authorized GitHub workflow access and `80d7b87` triggered both hosted workflows. `/root/ci_browser` owns the Chromium sandbox setup in the browser matrix, `/root/release_evidence` owns the installer transcript upload fix and hosted artifact verification, and `/root/qa_review` owns independent CI/security and browser verification. The lead owns integration, the retained original hardware comparison on both architectures, and the release verdict. The [platform report](remediation/PLATFORM_CERTIFICATION.md) records the exact run conclusions and artifacts.

## Hosted CI blocker correction (2026-12-04)

Run [47330081663](https://github.com/MosetiReagan/local_ai/actions/runs/47330081663) tested source `76bdd29`. The installation workflow passed. CI passed both runtime jobs and ARM browser, while x86 browser and both worker jobs failed. The x86 dashboard had completed GGUF export but queried the download control before its artifact row rendered. The worker regressions sampled named Gloo/TCPStore threads immediately after process-group destruction; the WORLD weak reference was already gone, while native thread shutdown was still completing.

The lead integrated two focused test corrections. `tests/e2e/verify_dashboard_remediation.py` now waits for the exact GGUF and runtime-manifest download controls before invoking the existing download and integrity checks. `tests/test_distributed.py` preserves the immediate uninitialized-group and dead-WORLD-reference assertions, then polls only named Gloo/TCPStore threads every 10 ms for at most five seconds; threads that persist still fail before the worker reports success.

Local verification on x86-64: the headed hosted-dashboard workflow and all eight timestamp cases passed (37.21 s and 9.55 s) with no cleanup errors; both new download waits and GGUF integrity checks passed. The focused native-teardown test passed 10/10 repetitions, all five distributed tests passed, and the full worker suite passed 105 tests with eight expected skips because this host has no `LOCAL_AI_LLAMA_SERVER`. Ruff lint/format and `git diff --check` passed. Independent review found no issue with either change.

## Hosted rerun after blocker correction (2026-12-04)

Commit `7b5df376d41a83fd5b33a51d0ea5984f04a00bb5` passed [CI run 47341864867](https://github.com/MosetiReagan/local_ai/actions/runs/47341864867) and [installation matrix 47341864954](https://github.com/MosetiReagan/local_ai/actions/runs/47341864954). Every job in both workflows passed. In particular, both browser jobs and both worker jobs now pass. The ARM worker artifact records `aarch64` on the hosted ARM64 runner and all 113 worker tests passed; the browser workflow and all eight timestamps also passed there. All eight installer runner/userspace combinations passed.

The lead integrated the fixes after separate browser and worker investigations; an independent read-only review found both changes preserve their failure assertions. These runs close the two hosted CI blockers for this source. Focused native stock-kernel profile probes and a real Ubuntu 22.04 cgroup v1 CPU/memory observation probe are recorded in [platform evidence](remediation/evidence/lead/platform-kernel-probes-2026-12-04.md); full application suites on those kernels and full worker admission/recovery under v1 remain separate open certification scope.
