# Platform certification

Recorded on 2026-12-03. Certification is incomplete. The completed remediation installation results below are pinned to intermediate commit `b9e0b48b1175a52443ddc6f268ded7e5db1068ec`; they do not certify later source. Remaining candidate builds and installations are held for reviewed correction of R11, the separately reproduced stalled-PostgreSQL shutdown defect.

## Verified scope and provenance

| Scope | Actual result and boundary |
|---|---|
| Ubuntu 22.04.5, x86-64 userspace container | b9 extracted-package installation, installed CPU workflows, failed upgrade, activation, rollback and data-preserving uninstall passed |
| Ubuntu 24.04.5, x86-64 userspace container | The same b9 installer suite passed |
| Debian 12 / Debian 13, x86-64 remediation candidate | Remaining runs are held for the corrected final product boundary; no remediation pass claimed yet |
| Native x86-64 worker execution | b9 fixed-workload preparation, training, evaluation and inference ran on an eight-vCPU Ubuntu 24.04.5 KVM guest under verified four/eight-core memory/CPU envelopes |
| Distribution-specific stock kernels | Not established by the container matrix; containers share the host Linux `6.18.0+` kernel |
| Native ARM64 | Not verified; a cross-linked ELF or emulation does not satisfy native execution |
| Final-candidate ARM64 cross-link | Toolchain and compiler are available; build is held for the final Rust source and will be recorded separately as build-only |
| Hosted CI on the final source | Not executed; see current authorization and publication requirements below |

The original independent audit passed four x86-64 distribution containers at `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d`. Those historical results remain in the audit and are not relabelled as remediation verification. [Original installation scope](../audit/RELEASE_READINESS.md), [b9 Ubuntu 22.04 transcript](evidence/release/install-ubuntu22-b9e0b48.log), [b9 Ubuntu 24.04 transcript](evidence/release/install-ubuntu24-b9e0b48.log), [native benchmark environment](evidence/release/benchmark-environment-b9e0b48.log).

## Source archives and installer behavior

The b9 archive is `local-ai-b9e0b48b1175a52443ddc6f268ded7e5db1068ec.tar.gz`, SHA-256 `2a6e03f0e8078fb3c74b8224b0c0d44cfcb852180e7396af778cb02e6a706a39`. Independent package checks passed byte equality under umasks 022, 077 and 000 and local Git/tar/gzip overrides, exact source inventory, source-file and archive checksums, executable modes, tamper detection and rejection of unsafe tracked inputs. Required-file omission was rejected before publication. Audit/remediation evidence is intentionally excluded; the packager rejects common generated-data, model-artifact and credential paths and unsafe entry types. Arbitrary secrets or data stored under other source filenames still require source review. [Actual candidate package results and image digests](evidence/release/package-b9e0b48.log), [P06 reproduction and correction](evidence/release/REPORT.md#p06-root-cause-and-correction).

Each completed container suite built from the verified extracted source using the installed worker rather than an uninstalled development worker. It exercised model creation, dataset preparation, genuine parameter updates, checkpoint recovery, evaluation, exports, reload and Python-worker inference. A retained project included source text, prepared data, tokenizer, model weights and optimizer/checkpoint state. File hashes were verified after failed upgrade, successful dashboard activation, rollback and uninstall.

The installer rollback switches managed software releases and preserves project bytes. It does not automatically downgrade a PostgreSQL schema. Schema rollback requires restoring the matching database backup and is exercised separately by the real PostgreSQL runtime hardening suite against the pinned audited binary. Current candidate API/browser/security and numerical results belong in the [regression report](REGRESSION_RESULTS.md) and [security closure](SECURITY_CLOSURE.md); they are not inferred from an installer pass. External llama.cpp generation/parity is also a separately pinned ML workflow, rather than an assumed result on every distribution container.

The initial two b9 container-launch attempts exited 126 because an evidence helper with mode 644 was invoked directly. They ran no installer. Successful suites used `bash` explicitly; both initial errors and their passing executions are retained. The first assumed standalone actionlint path was also absent; the successful pinned `go run` invocation is recorded separately. These setup errors are not hidden or counted as application test passes.

## Native ARM64 requirements

The boxd CLI inspected for this task has no ARM64 machine selector. Its verified account limit is eight vCPUs. A native ARM64 environment has not yet been executed. The configured GitHub `ubuntu-24.04-arm` jobs offer a possible route once workflow publication and runner access are available; no successful run is assumed. [Observed infrastructure](evidence/release/certification-infrastructure.log).

Native certification requires an actual aarch64 CPU host or aarch64 virtual machine running on ARM hardware, with recorded CPU, OS, kernel, NUMA, affinity, cgroup and Python/PyTorch backend details. On the requested Ubuntu 22.04/24.04 and Debian 12/13 userspaces, retain installation and launch, hardware detection, real CPU training, checkpoint interruption/recovery, evaluation, supported exports and inference, API/browser smoke, failed-upgrade rollback and data-preserving uninstall. Record explicitly which results use containers and which kernel ran them. Parser fixtures and an x86-hosted cross-build provide narrower evidence.

The existing original-audit ARM64 build linked successfully. The installed `aarch64-unknown-linux-gnu` Rust target, cross-compiler and cached target are available for a fresh final-source link; that pending build will not be counted as native execution. [Original build-only evidence](../audit/evidence/repository/aarch64-link.log).

```bash
CARGO_BUILD_JOBS=2 \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
  cargo build --locked --workspace --target aarch64-unknown-linux-gnu
file target/aarch64-unknown-linux-gnu/debug/local-ai
readelf -h target/aarch64-unknown-linux-gnu/debug/local-ai
```

## Hosted CI and authorization

The earlier `run`/SDK GitHub App query failed because its metadata home service was unreachable from NYC. Further investigation found an existing authenticated `gh` CLI route: private-repository queries and HTTPS Git reads succeeded, and the repository reports admin/push access and enabled Actions. Therefore the SDK failure is not treated as proof that all GitHub access is unavailable. No source was published and no workflow was dispatched during these checks. [Sanitized CLI capabilities](evidence/release/hosted-ci-cli-capability.log), [HTTPS/Actions capabilities](evidence/release/hosted-ci-alternate-route.log).

The observed OAuth grant contains `repo` but lacks the separate `workflow` scope. The remote default branch remained at `31f8a99bc9637717bba27e2fed06a22fdc82ade9`, with zero workflow definitions and zero registered self-hosted runners. Hosted runner availability is not determined by the self-hosted runner count. Workflow publication needs appropriate workflow authorization or a working GitHub App route. The final source must then be published on the reviewed remediation branch and both CI and installation workflows executed against its exact commit, with actual run identifiers, conclusions, JUnit/log artifacts, dependency checks and archive/install evidence retained. The configured remediation-branch push trigger avoids requiring a default-branch change or an unverified release tag merely to start the installer matrix. [Current primary-source authorization/event requirements](evidence/release/github-workflow-requirements.log).

The CI implementation now uses explicit Bash with failure propagation for logged regression pipelines. It includes genuine PostgreSQL/API fault suites, an audited-baseline schema backup/restore build, worker/GGUF tests, dependency checks and the distribution/architecture installer matrix. Local/static checks are recorded; they do not replace hosted execution. [Negative shell-failure probe](evidence/release/ci-pipeline-failure-probe.log), [workflow static verification](evidence/release/ci-pipeline-static.log).

## Sixteen-core gate and remaining acceptance

The 16-core/32-GiB benchmark is unverified. The available boxd account cannot provision sixteen vCPUs, and no other sixteen-core execution environment has been obtained. A larger-memory eight-core guest, cross-compilation or extrapolation does not meet that requirement. [Actual four/eight-core measurements and remaining performance gates](PERFORMANCE_RESULTS.md).

Before certification, complete the reviewed final-source matrix, native ARM64 execution, the sixteen-core benchmark and hosted CI on the final source. Preserve exact source/archive hashes and distinguish container userspaces, actual CPU architecture, stock-kernel compatibility, compiler-only evidence and runtime evidence. The lead's [release candidate report](RELEASE_CANDIDATE_REPORT.md) owns the final release classification.

## Installation reproduction

Use a clean committed checkout with the dependencies in [CONTRIBUTING.md](../CONTRIBUTING.md). Package checks use temporary clones and do not modify the audited source.

```bash
release_verification_root=$(mktemp -d)
scripts/test-package.sh "$PWD"
scripts/package.sh "$release_verification_root/packages"
cd "$release_verification_root/packages"
sha256sum --check -- ./*.sha256
tar -xzf ./*.tar.gz
release_source=$(find . -mindepth 1 -maxdepth 1 -type d -name 'local-ai-*' -print -quit)
cd "$release_source"
sha256sum --check --strict SOURCE_MANIFEST.sha256
scripts/test-install.sh "$PWD"
```

Run that suite on each actual target, preserving OS/kernel/architecture and container-image digests. The task's retained container [runner](evidence/release/run-container-install.sh) and [probe](evidence/release/container-install-probe.sh) record the dependency setup and installed-worker checks. The [installation guide](../docs/deployment/README.md) explains operational upgrade, backup, rollback and data-preserving uninstall.
