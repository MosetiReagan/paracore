# Platform certification

Recorded on 2026-12-04. The corrected x86-64 product has the executed checks below. The user subsequently replaced the sixteen-core benchmark requirement with six-core verification and requested GitHub device authorization with workflow access. **The revised six-core benchmark is complete within its recorded scope**, with three normal and three contended runs, independently verified controls/numerical results and removed disposable guest. The nominal 32-GiB guest exposed about 31.37 GiB usable RAM; the sub-500-MiB workload does not prove full-memory capacity. Hosted CI and installation pass on corrected source `7b5df37`, including the native ARM64 runner matrix. Focused stock-kernel profiler probes now pass on Ubuntu 22.04/24.04 and Debian 12/13, and Ubuntu 22.04 exercised real cgroup v1 CPU/memory profile and Python resource observation. Full application suites on stock kernels and full worker admission/recovery under cgroup v1 remain unverified. Sixteen-core execution remains unverified historical scope, superseded by the user rather than claimed as passing. [Performance report](PERFORMANCE_RESULTS.md) · [Kernel probe evidence](evidence/lead/platform-kernel-probes-2026-12-04.md).

The verified product source archive is pinned to `6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d`, after the R11 database-deadline and B08 timestamp corrections. Its runtime, worker, dashboard, packaging, CI and test blobs are identical to product boundary `f13295a18539f1519af0e46c0cfb590515bc757c`; only `ROADMAP.md` and `TASKS.md` changed between those commits. The current hosted-CI continuation adds workflow/test/documentation changes with a separate identity; it preserves those tested product components. The source/blob comparison is retained rather than pretending that an earlier command executed a later archive. [Original source identities](evidence/release/final-source-identities.log), [continuation source and workflow checks](evidence/lead/hosted-ci-continuation-static.json).

## Actual platform executions

| Environment | Actual source and result |
|---|---|
| Ubuntu 22.04.5 x86-64 userspace container | Complete extracted `f13295a` archive installer and installed-worker numerical/recovery suite passed; product and test source match final `6dcb3a0` byte for byte |
| Debian 12 x86-64 userspace container | The same complete `f13295a` installer and installed-worker suite passed, with the same source-identity boundary |
| Ubuntu 24.04.5 x86-64 userspace container | Complete exact final `6dcb3a0` archive installer and installed-worker numerical/recovery suite passed |
| Debian 13 x86-64 userspace container | Complete exact final `6dcb3a0` archive installer and installed-worker numerical/recovery suite passed |
| Native x86-64 numerical execution | Exact `6dcb3a0` archive completed controlled preparation, training, evaluation and inference on dedicated eight-vCPU KVM guests; the revised six-vCPU scope completed three normal and three contended samples |
| Final-source ARM64 cross-link | Passed; Linux AArch64 ELF was linked on x86-64, inspected with `file`/`readelf` and hashed. That cross-link itself did not execute on ARM |
| Native ARM64 runtime/install/numerics | Hosted native ARM64 scope passes for source `7b5df37`: runtime, all 113 worker tests, ML/GGUF checks, browser/timestamps, and all four installer userspaces on `ubuntu-24.04-arm`. The full eight-combination installer matrix passed across both runner architectures. The focused stock-kernel and cgroup v1 probes are recorded separately; full application coverage there remains open |
| Stock distribution kernel profile smoke | `local-ai hardware` emitted valid JSON on native-booted Ubuntu 22.04 `5.15.0-203-generic`, Ubuntu 24.04 `6.8.0-147-generic`, Debian 12 `6.1.0-57-amd64`, and Debian 13 `6.12.118+deb13-amd64`; exact image hashes and executable identity are retained in [kernel probe evidence](evidence/lead/platform-kernel-probes-2026-12-04.md). Full installer/numerical/recovery/API/browser suites on each stock kernel remain unverified |
| Native legacy cgroup v1 profile/resource smoke | On Ubuntu 22.04's stock kernel booted with v1 enabled, the profiler observed a real 0.5 CPU quota and 512 MiB memory controller cap; the exact Python resource helper reported available memory below that cap. Full worker allocation/admission and recovery tests in a v1 group remain unverified. [Evidence](evidence/lead/platform-kernel-probes-2026-12-04.md) |
| Container-only distribution matrix | Earlier Ubuntu 22.04/24.04 and Debian 12/13 container installer results share host Linux `6.18.0+`; these remain separate from the new focused stock-kernel probes and do not imply full native-kernel install certification |
| Hosted CI on corrected source | [CI 47341864867](https://github.com/MosetiReagan/local_ai/actions/runs/47341864867) and [installation 47341864954](https://github.com/MosetiReagan/local_ai/actions/runs/47341864954) passed all jobs for exact source `7b5df376d41a83fd5b33a51d0ea5984f04a00bb5` |
| New hosted browser harness, local x86-64 | Sandbox-enabled headed/headless real PostgreSQL/API/worker/dashboard checks pass; independent final-harness execution also passes the full workflow and eight timestamps. Real-training assertion-exit and SIGTERM controls preserve failure and clean private fixtures. [Independent evidence](evidence/review/HOSTED_SCOPE_REVIEW.md). This row records local checks; hosted ARM results are listed above |

All four container invocations select the documented uv `0.13.7`, Rust `1.100.1` and an installed CPU worker. [Ubuntu 22.04](evidence/release/install-ubuntu22-f13295a.log), [Debian 12](evidence/release/install-debian12-f13295a.log), [Ubuntu 24.04](evidence/release/install-ubuntu24-6dcb3a0.log), [Debian 13](evidence/release/install-debian13-6dcb3a0.log). Exact image IDs/digests and shared host kernel are retained in [environment provenance](evidence/release/final-platform-environment.json). The historical b9 Ubuntu runs and original four-distribution audit remain separate evidence, with their original revisions.

Each completed installer suite builds the verified extracted source, invokes the installed worker for real CPU parameter updates, checkpoint integrity/recovery, continued/full/LoRA training, evaluation, exports and inference, rejects a corrupted upgrade, activates the dashboard, rolls back and uninstalls. A genuinely trained retained project includes raw source, prepared data, tokenizer, model tensors and optimizer/checkpoint state. The suite hashes those project bytes and verifies them after each install transition.

Installer rollback switches managed software releases; it does not downgrade PostgreSQL schema automatically. A matching database backup must be restored for schema rollback. That separate real PostgreSQL migration/backup/restore test belongs to the [runtime record](evidence/runtime/RUNTIME_REMEDIATION.md). Application API/TLS/browser/security and actual external llama.cpp generation are likewise separately executed checks; an installer pass does not imply that every one ran on every distribution.

## Final source archive

| Artifact | Recorded identity |
|---|---|
| Source revision | `6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d` |
| Archive | `local-ai-6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d.tar.gz` |
| Archive SHA-256 | `29cb5b97809961fc04609f6fe0fe3aa46cb6b5ff5debb99d8c6b8003d419db73` |
| Internal source-manifest SHA-256 | `130a0e6b3978c4efda5fb8d495996a1f43a3d13690a2d446adbd447adc9e8e6a` |
| Stable review location | `/home/boxd/local-ai-release/`, archive plus adjacent `.sha256` |

The exact final archive passed byte equality under umasks 022/077/000 and tested local Git/tar/gzip overrides, exact source inventory, executable modes, per-file/archive checksums, tamper detection and unsafe-input rejection. Hiding or substituting required Git source fails before publication. The final archive and internal manifest were verified after extraction and again at the stable artifact location. [Executed packaging checks](evidence/release/package-6dcb3a0.log), [stable artifact verification](evidence/release/final-source-identities.log).

Historical audit/remediation records remain in Git and are intentionally excluded from source archives. The packager rejects tested generated-data/model/credential paths and unsafe entry types; arbitrary secrets under other filenames still require source review. Archive reproducibility does not establish bitwise reproducibility of every compiled native binary or archive authenticity without a trusted checksum channel. Later commits limited to excluded evidence/reports do not change this pinned archive, and are not silently substituted for its identity.

The current reviewed hosted-CI continuation is frozen at
`aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a`. Its separate source archive and
adjacent checksum are retained in `/home/boxd/local-ai-release/`; archive SHA-256
is `47770a8d13555e2ff2a5c30b0803551e13d39f445e0c49e30918ba322449f63e`, and
internal manifest SHA-256 is `ba44be5cf9ec672c7bda295cb9b7011efb144795e49674a1626d88242065c48c`.
The complete package suite passes and all 124 source blobs match that commit.
It adds CI/browser-test/documentation changes while keeping the tested product,
installer and dependency files identical to `6dcb3a0`. No hosted/native ARM
result was attributed to that archived revision; later continuation source
`7b5df37` passed both hosted workflows, including native ARM64 jobs.
[New package identity and verification](evidence/lead/hosted-ci-final-package.json),
[full executed package suite](evidence/lead/hosted-ci-package-aedb9a3.log).

## ARM64 build and native requirements

Final-source cross-link succeeded with installed `aarch64-unknown-linux-gnu` Rust libraries and `aarch64-linux-gnu-gcc`. The ELF machine is AArch64; binary SHA-256 is `2ab2303cb61851e2a2b8c84adb11ebda895697fc2dbe17af100bf190a2feaeac`. This is compiler/linker evidence on x86-64. [Actual source, command, ELF header and digest](evidence/release/aarch64-link-6dcb3a0.log).

Hosted native ARM64 certification now has executed evidence: the corrected revision ran on `ubuntu-24.04-arm` with an `aarch64` kernel/CPU and CPU-only PyTorch. The worker suite (113 tests), ML/GGUF workflow, API/browser workflow, eight timestamp cases and installation matrix passed. [Worker artifacts](https://github.com/MosetiReagan/local_ai/actions/runs/47341864867), [installation matrix](https://github.com/MosetiReagan/local_ai/actions/runs/47341864954). The focused stock-kernel and cgroup v1 probes are recorded separately; the hosted installation userspaces share the runner kernel and full application coverage on those environments remains open. [Infrastructure scope](evidence/release/certification-infrastructure.log).

## Initial hosted-access review and corrected-source results

The initial access checks below predate hosted workflow publication and are historical. They found no enabled personal integration toolkits, an unavailable GitHub App metadata route, and no workflow runs for source `6dcb3a0`. Those observations were superseded when the user authorized workflow access and the branch was published. [Integration discovery](evidence/release/final-run-capabilities.log), [App probe](evidence/release/hosted-ci-final-app.log), [sanitized CLI results](evidence/release/hosted-ci-final-cli.log).

That earlier access snapshot reported missing `workflow` scope and pending device approval. The later authorized push triggered CI run 47341864867 and installation matrix 47341864954; both passed all jobs on source `7b5df376d41a83fd5b33a51d0ea5984f04a00bb5`. The earlier authorization limitation is no longer a blocker for these hosted workflows.

The continuation extends both native runner matrices with hardware/source provenance and retained transcripts; worker jobs measure CPU preparation/training/evaluation/inference, and browser jobs exercise the actual PostgreSQL/API/dashboard workflow and timestamp regressions. On `7b5df37`, both workflows passed; the ARM worker artifact reports all 113 tests passed on `aarch64`, and the ARM browser workflow and timestamp suites passed. The Debian installer dependency set includes `procps`, after fresh-container checks reproduced missing `free` in Debian 12 and 13. Actionlint, ShellCheck, Python lint/format and the logged-command failure-propagation probe also pass locally. [Continuation checks](evidence/lead/hosted-ci-continuation-static.json), [CI run](https://github.com/MosetiReagan/local_ai/actions/runs/47341864867), [installation matrix](https://github.com/MosetiReagan/local_ai/actions/runs/47341864954).

The final source passed ShellCheck `0.9.0`, actionlint `1.7.7`, YAML/path checks and a genuine failing logged-command probe that preserves upstream exit 23. CI retains the real PostgreSQL deadline, upload/queue/backlog, worker/GGUF and rollback gates; the installer workflow starts on remediation-branch pushes. These are local/static results, with no fabricated hosted run. [Static validation](evidence/release/final-static-validation.log).

Fresh 2026-12-04 advisory checks found zero known affected entries among 229 Rust registry versions, zero known vulnerabilities/adverse statuses in 36 Python packages with uv `0.13.7`, and zero npm vulnerabilities across 302 resolved entries. The locks match the final source. These are advisory-scan results at the recorded time, separate from application security review. [Rust OSV](evidence/release/final-osv-audit.log), [Python](evidence/release/final-uv-audit.log), [npm](evidence/release/final-npm-audit.log).

## Reproduction and remaining release gates

From `/home/boxd/local-ai-release`, verify and extract the reviewed continuation artifact:

```bash
sha256sum --check local-ai-aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a.tar.gz.sha256
tar -xzf local-ai-aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a.tar.gz
cd local-ai-aedb9a32f974b3b07cb576d75b3dfac4a5f4a55a
sha256sum --check --strict SOURCE_MANIFEST.sha256
scripts/test-install.sh "$PWD"
```

The build/tool prerequisites and operational install/backup/rollback instructions are in [contributing](../CONTRIBUTING.md) and [deployment](../docs/deployment/README.md). Reproduce the container suite with the retained [runner](evidence/release/run-container-install.sh) and [probe](evidence/release/container-install-probe.sh), preserving image digests and the actual shared kernel.

Hosted CI and native ARM64 jobs pass on source `7b5df376d41a83fd5b33a51d0ea5984f04a00bb5`. Focused native stock-kernel and cgroup v1 profile checks pass within the recorded scope; full distribution-kernel application suites and worker admission/recovery under v1 remain unverified. The original sixteen-core/32-GiB requirement was explicitly replaced by the user's six-core/32-GiB requirement; the revised measured scope and actual status are in [performance results](PERFORMANCE_RESULTS.md). The lead's [release candidate report](RELEASE_CANDIDATE_REPORT.md) owns the consolidated release classification. Container userspaces share their host kernel and do not establish stock distribution-kernel behavior.
