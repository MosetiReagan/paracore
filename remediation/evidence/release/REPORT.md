# Release engineering remediation

Starting point: audited `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d`. Original audit bytes and reports are unchanged. This stream uses the separate `remediation/release-20261203` worktree; the lead integrates reviewed commits.

## P06 root cause and correction

The original script extracted Git's tar under the caller's umask and generated `RELEASE` under the same mask. Repeating the original audited revision produced SHA-256 `854e39c478b557c59d5a16fe4d66bd4b78ab5a965d858cc6d1ced5bd9095ad90` under 022 and `0e84a552f1c1b397fb2661f280204e2a92fb1741b5fd01b64d7871a8970bac7e` under 077. [Original reproduction](p06-baseline-reproduction.log).

`scripts/package.sh` fixes emitted modes, locale, commit timestamps, numeric ownership and compression options. It forces Git executable modes and explicit evidence exclusion despite local archive attributes, and rejects known credential/artifact/data paths and links before extraction. `.gitattributes` keeps historical audit and remediation records in Git while excluding them from source releases. This prevents source packages from becoming containers for historical raw logs. Post-extraction Git blob validation rejects missing or substituted required source before publication, including local attempts to hide `Cargo.lock` with export-ignore. [Completeness regression](package-completeness-regressions.log). A per-file source manifest complements the archive checksum; installation verifies it when supplied while retaining compatibility with older packages.

The real packaging regressions passed byte equality under 022, 077 and 000, a Git `tar.umask=0177` override, local attempts to export audit evidence, `TAR_OPTIONS=--mode=000`, and `GZIP=-9`. They validate the exact archive inventory, modes, checksum verification, tamper detection and unsafe tracked-file rejection. Shellcheck passed. [Regression output](package-config-regressions.log). Independent reviewer `/root/review` examined these changes and separately runs the released package test through the integrated branch.

## Installation verification

The preintegration Ubuntu 22.04 x86-64 container installed package `b0b5129f788f9527b0c9e5626bd30784677ff11d`, executed the installed CPU worker, full CLI numerical and recovery suite, model reload, LoRA, evaluation, inference and exports, rejected source corruption, upgraded the dashboard, rolled back and preserved its project on uninstall. [Transcript](install-ubuntu22-preintegration.log).

The strengthened final installer test additionally creates a genuinely trained retained project, hashes source text, prepared data, model weights and optimizer/checkpoint state, then verifies those bytes after every installation transition. The real CLI fixture was exercised independently. [Fixture smoke](retention-fixture-smoke.log). Final integrated package verification and all four target distro container runs are recorded separately below when complete. Distribution containers execute native x86-64 userspace on the host's Linux kernel; they do not establish native ARM64 or every distribution's stock-kernel behavior.

## Performance and certification boundaries

A fresh dedicated eight-vCPU / 32 GiB boxd guest was provisioned and its locked build environment prepared. The benchmark adds optional greedy inference timing, generated counts and IDs, and corpus/dataset/tokenizer hashes. Its tooling smoke exercised real CLI preparation, training, evaluation and inference; those tiny-workload numbers are not release benchmark evidence. Live cgroup v2 CPU/affinity/memory/no-swap assertions are required before each final benchmark. A separate 128 MiB allocation was actually killed in a 64 MiB/no-swap test cgroup (child status 137, `oom_kill=1`), verifying kernel enforcement without exhausting the benchmark guest. [Enforcement](memory-cap-enforcement.log), [provision](benchmark-vm-provision.json), [bootstrap](benchmark-bootstrap.log).

The installed boxd CLI offers up to eight vCPUs and this account's verified ceiling is eight; it has no native ARM64 selector. Native ARM64 and the 16-core tier remain unavailable. The GitHub personal integration is unconnected, and the GitHub App's read-only workflow query failed because the metadata home service could not be reached from NYC. No remote source was pushed or published. [Infrastructure](certification-infrastructure.log), [hosted access failure](hosted-ci-access.log).

Hosted CI definitions now include pinned real llama.cpp CPU builds on x86/ARM runners, independent API/data fault tests, independent baseline/model/GGUF workflow tests, retained logs/JUnit results and umask/package safety regressions. Both workflow files passed `actionlint v1.7.7` semantic/static validation and YAML parsing. [Actionlint output](actionlint.log), [YAML parse scope](ci-definition-validation.log). These definitions are implementation; they are not evidence of successful hosted execution on the final release commit.
