# Feature verification

Snapshot `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d`. Each row is counted once. Linked logs contain exact command arguments, test payloads where relevant, outputs and exit statuses. A probe can exit zero while intentionally documenting a product failure.

PASS **46** · PARTIAL **6** · FAIL **7** · NOT VERIFIED **4** · NOT APPLICABLE **0**

### A01 · Clean build and Rust–Python–React ownership

**PASS**

**Source** Cargo.toml; crates/local-ai/src/{api,worker,distributed}.rs; python/local_ai_worker/__main__.py; dashboard/src/api.ts

**Verification** Fresh local clone at the recorded SHA. Run cargo build --locked --workspace, uv sync --locked, npm ci and npm run build; compare process and live HTTP evidence.

**Observed** All three components built from locked inputs. Rust owns lifecycles, HTTP and PostgreSQL; its supervised Python process handles the versioned operations; the React client used live API responses.

[clean-checkout.log](evidence/repository/clean-checkout.log) · [build-rust.log](evidence/repository/build-rust.log) · [build-python.log](evidence/repository/build-python.log) · [build-dashboard.log](evidence/repository/build-dashboard.log) · [10-live-worker-and-queue-probe.log](evidence/rust/10-live-worker-and-queue-probe.log)

### A02 · Implementation inventory, dependency relationships and placeholders

**PARTIAL**

**Source** crates/local-ai; python/local_ai_worker; dashboard/src; Cargo.lock; uv.lock; dashboard/package-lock.json

**Verification** git ls-files; rg for TODO/FIXME/placeholder/unimplemented paths, registry/routes; cargo tree --locked --depth 1; trace dashboard client and worker dispatch.

**Observed** Tracked components and locks were present. No placeholder feature handlers or component-level dependency cycle was identified. Healthz is a static liveness response. The audit did not exhaustively prove dependency minimality or dead-code absence.

**Closure** Use language-specific unused-code/dependency analysis in CI; confirm each candidate by reachability review.

[source-inventory.log](evidence/repository/source-inventory.log) · [architecture-defenses.log](evidence/security/architecture-defenses.log)

### A03 · Hosted CI execution

**NOT VERIFIED**

**Source** .github/workflows/{ci,install}.yml

**Verification** Read both workflows and match commands to locally executed invocations.

**Observed** Workflow definitions include Rust, worker, npm, PG E2E and distro/runner matrices. No hosted run of this exact commit was verified.

**Closure** Run and retain hosted workflow results for the release commit.

[source-inventory.log](evidence/repository/source-inventory.log)

### ML-01 · Transformer configuration, parameter initialization, serialization and reload

**PASS**

**Source** model.py:30–175, model.py:190–204

**Verification** `model.py:30–175`, `model.py:190–204`. CLI `prepare_dataset`, `create_model` twice with seed 92, malformed 5-head config, Safetensors inspection, an independent attention graph, and downstream reload.

**Observed** 9,738 scalar parameters in 29 tensors, matching serialized tensor element counts. Same-seed tensors bitwise equal. Verified bias, normalization and initialized weight behavior. Invalid head count rejected and no artifact published.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-02 · CPU training, AdamW, accumulation, LR schedule, activation checkpointing and telemetry

**PASS**

**Source** training.py:45–220,269–296, model.py:115–131, __main__.py:74–96

**Verification** `training.py:45–220,269–296`, `model.py:115–131`, `__main__.py:74–96`. Real CLI `train` with two threads, two items per batch, three microbatches per update, activation checkpointing and warmup. Reference computes masked causal attention explicitly and uses one equivalent pooled token loss.

**Observed** First update covers 48 targets with reference loss 5.688211918 versus worker loss 5.688212236. Largest first-update parameter difference was 1.05e-6. Final telemetry included three updates and 144 targets. AdamW checkpoint counters, the LR sequence and configured thread count were observed. AdamW is the implemented optimizer.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-03 · Scratch, continued pretraining and full fine-tuning

**PASS**

**Source** training.py:227–281

**Verification** `training.py:227–281`. CLI `train` from a seeded configuration and both existing-weight mode names. Compared original, scratch, full and continued Safetensors.

**Observed** Scratch updated parameters from seed. Full and continued produced equivalent tensors with identical inputs and settings. Both resume from an initialized model and use the same causal target objective, as the current training docs describe. Base tensor bytes remained unchanged.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-04 · LoRA training, adapter and merge

**PASS**

**Source** adapters.py:39–84,88–158, training.py:443–479

**Verification** `adapters.py:39–84,88–158`, `training.py:443–479`. CLI `train` in LoRA mode and `merge_adapter`, then inspect trainable count and all merged tensor names.

**Observed** Rank-2 adapter trained 288 of 9,738 parameters. Only the QKV and attention output matrices in two layers changed on merge. Base weights remained unchanged.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-05 · Atomic checkpoint and safe persisted state

**PASS**

**Source** checkpoints.py:32–134,137–206, paths.py:78–129

**Verification** `checkpoints.py:32–134,137–206`, `paths.py:78–129`. Follow one real CLI training with `strace -f -s 256 -e trace=fsync,renameat2`. Separately verify manifest digests and inspect model tensors, AdamW moments and step counters, RNG, optimizer groups, LR scheduler and example cursor.

**Observed** File and directory fsyncs succeeded before non-overwriting atomic checkpoint publication and parent fsync. Checkpoint state held model weights, 88 optimizer/RNG tensors and the expected cursor, optimizer and scheduler values. This is process and filesystem-path evidence without simulated power loss.

[checkpoint-syscalls.log](evidence/ml/checkpoint-syscalls.log) · [fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-06 · Cancellation, resume, digest checking and retention

**PASS**

**Source** training.py:331–440, checkpoints.py:97–104,209–270, batches.py:40–100

**Verification** `training.py:331–440`, `checkpoints.py:97–104,209–270`, `batches.py:40–100`. SIGTERM the real CLI at durable checkpoint step 2. Resume with dropout and activation checkpointing, compare to uninterrupted run, then add a byte to the latest checkpoint state and rerun resume.

**Observed** CLI interruption returned status 1. Recovery was bitwise equal to uninterrupted tensors with identical final loss. Digest corruption triggered rejection and fallback, reproducing the same weights and loss. Two active checkpoints were retained.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-07 · Evaluation loss, perplexity, repeatability and metrics

**PASS**

**Source** operations.py:95–151, batches.py:40–107

**Verification** `operations.py:95–151`, `batches.py:40–107`. Evaluate twice against physical Parquet validation rows, then reconstruct mask and probabilities with independently written math.

**Observed** Independent loss 5.680571079 over 479 targets, worker loss 5.680571682, perplexity from its exponential. Repeat returned identical loss. Throughput and memory fields measured a small smoke workload.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-08 · Comparative regression evaluation

**FAIL** · Medium

**Source** operations.py:95–108, __main__.py:14–24, crates/local-ai/src/worker.rs:25–55

**Verification** `operations.py:95–108`; operation registry in `__main__.py:14–24` and `crates/local-ai/src/worker.rs:25–55`. CLI `evaluate` with a baseline and max loss increase, plus source inventory for an equivalent comparator.

**Observed** Evaluate measures each model separately. The comparative request returned status 1, `unknown fields: baseline, max_loss_increase`. No backend or dashboard regression comparator, threshold gate or comparable result pair was found. Ordinary evaluation and reproducibility checks still work.

**Closure** Medium. Close with a supported workflow for evaluation against a pinned baseline on a matching dataset/tokenizer and an automated passing and failing delta gate, or explicitly remove this acceptance requirement.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log) · [source-index.log](evidence/ml/source-index.log)

### ML-09 · Safetensors, INT8 weight export, reload and independent reconstruction

**PASS**

**Source** operations.py:44–92,154–218, model.py:134–176

**Verification** `operations.py:44–92,154–218`, `model.py:134–176`. Run both exports, compare Safetensors tensors bitwise, dequantize all two-dimensional tensors independently and inspect scale shape/half-scale rounding bound. (FP32, INT8) evaluate and infer.

**Observed** Safetensors re-export was tensor-identical. INT8 container reported 25,462 bytes compared with 49,769 for FP32, including manifests and tokenizer. Largest reconstruction error was 0.000291526, within half-scale plus numeric tolerance. INT8 loss 5.680581015 and FP32 loss 5.680571682. Runtime loads INT8 weights into FP32.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-10 · GGUF Tensor layout and llama.cpp compatibility

**PASS**

**Source** gguf_export.py:55–210, tests/test_gguf_export.py

**Verification** `gguf_export.py:55–210`. CLI export actual trained model, direct GGUF reader, CPU `llama-completion` on that file, and `tests/test_gguf_export.py` with actual `LOCAL_AI_LLAMA_SERVER`.

**Observed** 46,560-byte export, SHA-256 `d296e6b75e719637f6f19243f38f844f6e6b3da9916918a67266a891f0d80f36`. F32 embedding/QKV tensors matched source. llama.cpp loaded it and completed generation. All five GGUF tests passed, including real server tokenizer and next-token probability parity for the two supported test vocabularies.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log) · [llama-trained-export.log](evidence/ml/llama-trained-export.log) · [gguf-llama-runtime.log](evidence/ml/gguf-llama-runtime.log)

### ML-11 · Local inference

**PASS**

**Source** operations.py:221–283

**Verification** `operations.py:221–283`. Real CLI inference on both exports plus independent first-token selection.

**Observed** Returned four generated token IDs for each format; first greedy FP32 token matched the separate reference graph. The tiny synthetic model generates arbitrary text, and serves as pipeline evidence.

[fresh-build-workflow.log](evidence/ml/fresh-build-workflow.log)

### ML-12 · Numerical memory admission

**PASS**

**Source** training.py:123–145, model.py:179–187, resources.py:8–39

**Verification** `training.py:123–145`, `model.py:179–187`, `resources.py:8–39`. CLI `create_model` with a model far exceeding host memory, and a real systemd memory-limited cgroup v2 scope calling the production helper.

**Observed** Worker rejected a requested estimate of 158,348,581,011,456 bytes before allocation. In the 1 GiB scope, helper read 1,068,515,328 admissible bytes. The Python estimator reads conventional-path cgroup v2 and RLIMIT_AS. Rust separately profiles cgroup v1; no native cgroup v1 numerical execution was verified in this audit.

[memory-admission-negative.log](evidence/ml/memory-admission-negative.log) · [cgroup-admission.log](evidence/ml/cgroup-admission.log)

### ML-13 · Gloo numerical training, resume and integrity on loopback

**PASS**

**Source** distributed.py:39–128, training.py:313–320,351–424, tests/test_distributed.py

**Verification** `distributed.py:39–128`, `training.py:313–320,351–424`; independently re-executed `tests/test_distributed.py` under CPU PyTorch.

**Observed** Four real-process tests passed. They check equivalent global-batch gradient math, peer kill and bitwise replay, rank-config disagreement, and different verified checkpoint contents at the same step. These use two processes over loopback; separate-machine evidence is a separate audit.

[gloo-worker.log](evidence/ml/gloo-worker.log)

### R01 · Linux x86-64 hardware, affinity, core and thread counts, instruction flags, RAM, swap and NUMA

**PASS**

**Source** `crates/local-ai/src/hardware.rs:38–91,138–228`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** `python3 check_hardware.py <fresh-bin>` ran the real executable and compared its JSON with independently read procfs, sysfs and scheduler affinity. CPUs, core siblings, flag intersection and single NUMA node matched. RAM and total swap matched exactly, and changing free counters agreed within stated sampling tolerance.

[07-host-kernel-comparison.log](evidence/rust/07-host-kernel-comparison.log) · [check_hardware.py](evidence/rust/check_hardware.py)

### R02 · Real Linux cgroup v2 and quota-aware configuration

**PASS**

**Source** `hardware.rs:63–109,249–362`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** `systemd-run --user --scope --quiet -p CPUQuota=150% -p MemoryMax=4G -p MemorySwapMax=0 /usr/bin/python3 check_hardware.py <fresh-bin> scoped` compared kernel scope controller files against the CLI. Report showed CPU quota 1.5, effective threads 1, RAM maximum 4,294,967,296 bytes and swap maximum zero.

[08-cgroup-kernel-comparison.log](evidence/rust/08-cgroup-kernel-comparison.log) · [check_hardware.py](evidence/rust/check_hardware.py)

### R03 · Native ARM64 hardware and native legacy cgroup v1

**NOT VERIFIED**

**Source** `hardware.rs:70,138–194,297–321,439–461`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** `file target/aarch64-unknown-linux-gnu/debug/local-ai` identified an aarch64 ELF; the available kernel is x86-64 and cgroup v2. The v1 coverage is a filesystem fixture and cannot verify native controller mounting or real ARM flags and NUMA.

**Closure** Run the same procfs/sysfs assertions on native ARM64 and cgroup v1 hosts

[04-runtime-interface.log](evidence/rust/04-runtime-interface.log) · [01-protocol-hardware-source.log](evidence/rust/01-protocol-hardware-source.log)

### R04 · Separate CPU worker, thread controls, configured virtual memory and environment boundary

**PASS**

**Source** `worker.rs:131–172,193–269`, `api.rs:1116–1142`, `python/local_ai_worker/__main__.py`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** `bash run_queue_probe.sh <fresh-bin> <clean-source> <scratch>` drove actual CPU training through HTTP and PostgreSQL and observed `/proc` before cancellation. The worker ran `python -I -u -m local_ai_worker` under the same UID in a private process group and project cwd, with `NoNewPrivs=1`, empty CUDA visibility, configured two-thread OMP/MKL controls and 4 GiB kernel RLIMIT_AS. A dummy environment variable and PostgreSQL URL were absent. A checkpoint was committed.

[10-live-worker-and-queue-probe.log](evidence/rust/10-live-worker-and-queue-probe.log) · [check_queue_transition.py](evidence/rust/check_queue_transition.py)

### R05 · Versioned worker IPC, size and ordering limits, error propagation

**PASS**

**Source** `worker.rs:99–120,150–161,272–381`, `main.rs:130–145`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** `cargo test --locked -p local-ai --test worker_lifecycle -- --nocapture` passed eight tests. Controlled test workers cover wrong versions and status, data framing, event flood bounds, cancellation and malformed leases. The real Gloo and HTTP train runs corroborate the successful numerical path.

[05-rust-lifecycle-tests.log](evidence/rust/05-rust-lifecycle-tests.log) · [02-distributed-lifecycle-source.log](evidence/rust/02-distributed-lifecycle-source.log) · [10-live-worker-and-queue-probe.log](evidence/rust/10-live-worker-and-queue-probe.log)

### R06 · Cancellation, reaping and same-database restart

**PASS**

**Source** `api.rs:354–371,907–928,1010–1022,1059–1068,1165–1198`, `worker.rs:163–179,377–385`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** The same live PostgreSQL probe canceled checkpointed training through HTTP and observed the Python process disappear while the DB recorded `canceled`. After stop/restart, restoring the compatible quota resumed the old checkpoint. Rust tests separately check process cancellation, CLI abrupt exit and invalid/terminated SSH leases with test workers.

[10-live-worker-and-queue-probe.log](evidence/rust/10-live-worker-and-queue-probe.log) · [05-rust-lifecycle-tests.log](evidence/rust/05-rust-lifecycle-tests.log)

### R07 · Oversize historical job under changed scheduler config

**FAIL** · Medium

**Source** `api.rs:844–848,931–953,1023–1042,1093–1106`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** After real checkpointed two-thread training was canceled, restart with `--max-threads-per-job 1` correctly rejected a new two-thread submission with HTTP 400. The old job's `POST /resume` returned HTTP 200 and left it `queued`, `threads=2`, and `error=null` after a later one-thread job completed and an additional two seconds elapsed. Restoring the former two-thread budget caused the original job to resume. The persisted job is silently unschedulable at the reduced setting because the claim query never selects it.

**Closure** Close by enforcing configured capacity on resume and explicitly handling already-queued oversize work across restart, with a real DB regression that verifies a clear rejection or actionable blocked status

[10-live-worker-and-queue-probe.log](evidence/rust/10-live-worker-and-queue-probe.log) · [check_queue_transition.py](evidence/rust/check_queue_transition.py)

### R08 · Local Gloo registration, gradient agreement, rank failure and exact recovery

**PASS**

**Source** `distributed.rs:587–656`, `python/local_ai_worker/distributed.py`, `tests/e2e/verify_distributed.py`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** `OMP_NUM_THREADS=1 .venv/bin/python tests/e2e/verify_distributed.py --binary target/debug/local-ai` passed all three checkpoints. Two real ranks matched a single reference global batch within stated tensor tolerances, canceled on a worker SIGKILL and resumed with bit-exact final weights, and rejected a divergent dataset fingerprint. The example's measured wall speedup was 0.714× with startup and checkpoints included.

[03-distributed-local-e2e.log](evidence/rust/03-distributed-local-e2e.log)

### R09 · Cross-VM pinned SSH and Gloo, remote worker failure and distributed checkpoint recovery

**PASS**

**Source** `distributed.rs:336–405,432–466,530–656,699–806`, `distributed.py`, `training.py`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** `python check_two_vm.py local-ai-independent-audit8 <clean-source> <scratch> 26431` drove two x86-64 VMs on private eth0 addresses with different boot IDs. An audit-only SSH listener required a restricted ephemeral client key and a pinned known-host key. After SIGKILL of the remote Python rank following durable step 1, the coordinator reported the expected remote failure. Copied rank-zero run state to the peer, resumed through step 72, and matched both the exact loss (2.191247045993805) and SHA-256 of the final Safetensors file with uninterrupted training. Both completed 18,168 target tokens. The run tested the documented operator copy procedure.

[09-ssh-setup.log](evidence/rust/09-ssh-setup.log) · [11-two-vm-gloo.log](evidence/rust/11-two-vm-gloo.log) · [check_two_vm.py](evidence/rust/check_two_vm.py) · [12-ssh-cleanup.log](evidence/rust/12-ssh-cleanup.log)

### R10 · Two-VM scaling comparison

**PASS**

**Source** `tests/e2e/verify_distributed.py`, `python/local_ai_worker/training.py`, `audit/evidence/rust/check_two_vm.py`

**Verification** Independent Rust specialist performed the commands recorded in the linked transcript or harness.

**Observed** The same run trained 72 steps on the same 18,168 targets with one thread per rank and the same global batch. Single rank was 3.974 s wall and 20,140 update tokens/s. Two VMs were 5.968 s wall, with 7,639 update tokens/s at rank zero and 6,368 at rank one. Wall speedup was 0.666× and wall parallel efficiency 33.3%. The rank-zero update-rate efficiency was 19.0%. Single-rank versus two-rank loss was not equated because the dropout streams differ.

[11-two-vm-gloo.log](evidence/rust/11-two-vm-gloo.log)

### D01 · Four real ingestion formats and cleaning/filter/dedup

**PASS**

**Source** python/local_ai_worker/data.py:75–266

**Verification** Run audit_data_cli.py with real JSONL, CSV, TXT and PyArrow Parquet files through Rust prepare_dataset.

**Observed** All four formats retained the expected records. BOM, CRLF, NFC, NUL removal, cross-format dedup and filtering matched independent fixture counts.

[data-cli.log](evidence/data/data-cli.log) · [audit_data_cli.py](evidence/data/audit_data_cli.py)

### D02 · Streaming behavior and record limits

**PASS**

**Source** python/local_ai_worker/data.py:36–195,221–273,447–493

**Verification** Run the 82,000-record, 16.15 MB fixture and malformed/bound cases through actual CLI prepare and verify.

**Observed** Finished in 8.66 s on the exploratory host. Peak children RSS reported 216,632 KiB across the harness. Invalid limits/records failed without publication. This is bounded-path execution evidence rather than an asymptotic memory proof.

[data-cli.log](evidence/data/data-cli.log) · [audit_data_cli.py](evidence/data/audit_data_cli.py)

### D03 · Seeded splitting, token IDs, adjacent packing and repeatability

**PASS**

**Source** python/local_ai_worker/data.py:277–444; python/local_ai_worker/batches.py

**Verification** Prepare duplicate workspaces in separate worker invocations, inspect manifests and PyArrow values, repeat with preserved tokenizer bytes and empty validation split.

**Observed** Same seed produced identical fingerprints and expected fixed windows. Standard tokenizer reuse preserved artifact bytes and vocabulary. Empty validation was handled when requested.

[data-cli.log](evidence/data/data-cli.log) · [audit_data_cli.py](evidence/data/audit_data_cli.py)

### D04 · Dataset manifest hashes and no-clobber publication

**PASS**

**Source** python/local_ai_worker/data.py:447–630; python/local_ai_worker/paths.py:102–130

**Verification** Verify prepared datasets, mutate bytes and check rejection; concurrently submit two prepare processes against the same output directory.

**Observed** Digest changes were rejected. One concurrent publish succeeded and the loser did not replace it or leave a published artifact.

[data-cli.log](evidence/data/data-cli.log) · [audit_data_cli.py](evidence/data/audit_data_cli.py)

### D05 · Manifest semantic verification

**PARTIAL** · Low

**Source** python/local_ai_worker/data.py:501–630

**Verification** Change document metadata in the audit fixture and check verifier behavior with stale and refreshed fingerprints.

**Observed** Changed bytes and stale fingerprint were rejected; with a refreshed fingerprint the verifier accepted inconsistent document metadata.

**Closure** Validate all derivable counts and clearly define which metadata cannot be independently checked without sources.

[data-cli.log](evidence/data/data-cli.log) · [audit_data_cli.py](evidence/data/audit_data_cli.py)

### D06 · Byte-compatible tokenizer reuse without silent data loss

**FAIL** · High

**Source** python/local_ai_worker/data.py:327–345,395–429

**Verification** Prepare and verify a fixture with a valid external tokenizer configured for truncation. Compare packed IDs to untruncated reference IDs.

**Observed** A 95-token document was written as three content tokens. Prepare and verify both succeeded. The data pipeline accepts the tokenizer's embedded truncation behavior.

**Closure** Disable or reject truncation/padding options for reused tokenizers and require full-token parity on long documents in both splits.

[data-cli.log](evidence/data/data-cli.log) · [audit_data_cli.py](evidence/data/audit_data_cli.py)

### D07 · Ingestion cancellation and temporary data cleanup

**FAIL** · Medium

**Source** python/local_ai_worker/data.py:447–493; crates/local-ai/src/worker.rs:163–179,378–387

**Verification** Interrupt actual prepare_dataset with SIGINT after the logged 10,000-record ingestion event. Inspect output and hidden scratch artifacts.

**Observed** The CLI exited canceled without a published dataset. A hidden directory retained a 3.39 MB raw-text SQLite spool and a journal.

**Closure** Exercise cancellation and hard-crash recovery, then prove all orphaned scratch files are removed without deleting active work.

[data-cli.log](evidence/data/data-cli.log) · [audit_data_cli.py](evidence/data/audit_data_cli.py)

### E01 · Clean PostgreSQL migrations, runtime job API and persistence

**PASS**

**Source** crates/local-ai/src/api{.rs,/db.rs,/deployments.rs}; crates/local-ai/migrations

**Verification** Run verify_api.py --verify-tls in a fresh Unix-socket PostgreSQL database and query live migration/catalog records.

**Observed** Projects, sources, deployment records and jobs persisted. Migrations 1, 2 and 3 applied. Standard API suite passed auth, TLS, rotation, source limits, crash recovery, cancel, download and deployment checks.

[postgresql-and-corpus-v2.log](evidence/integration/postgresql-and-corpus-v2.log) · [run_postgres_v2.sh](evidence/integration/run_postgres_v2.sh) · [verify_real_v2.py](evidence/integration/verify_real_v2.py)

### E02 · Published corpus end-to-end, genuine updates and bitwise restart

**PASS**

**Source** crates/local-ai/src/api.rs; python/local_ai_worker/{data,model,training,operations}.py

**Verification** Run verify_real_v2.py using an independently downloaded NLTK Gutenberg copy of Jane Austen's Emma, log HTTP actions and compare serialized tensors and file hashes.

**Observed** 887,071 bytes uploaded; 14,174 distinct retained input records; 20,856 model parameters. All 17 serialized tensors changed during 160 updates. Canceled/resumed and uninterrupted weights matched SHA-256. Validation and FP32/INT8 reload/inference succeeded.

[postgresql-and-corpus-v2.log](evidence/integration/postgresql-and-corpus-v2.log) · [run_postgres_v2.sh](evidence/integration/run_postgres_v2.sh) · [verify_real_v2.py](evidence/integration/verify_real_v2.py)

### E03 · Concurrent HTTP inference submissions and deployment lifecycle

**PASS**

**Source** crates/local-ai/src/api/deployments.rs; crates/local-ai/src/api.rs:992–1136

**Verification** Register a real INT8 deployment and concurrently submit two generate requests via ThreadPoolExecutor; poll distinct persisted job IDs.

**Observed** Both requests returned accepted, distinct jobs and both completed with token output. Scheduler serializes work within one project. This is a concurrent-client smoke check.

[postgresql-and-corpus-v2.log](evidence/integration/postgresql-and-corpus-v2.log) · [run_postgres_v2.sh](evidence/integration/run_postgres_v2.sh) · [verify_real_v2.py](evidence/integration/verify_real_v2.py)

### E04 · GGUF acceptance and default llama.cpp compatibility for a valid decoder

**FAIL** · High

**Source** python/local_ai_worker/gguf_export.py:55–210; model.py:30–66; docs/implementation/gguf.md

**Verification** Export valid d_model=24, n_heads=4 models from real CLI/API and browser jobs. Run pinned llama-completion with default, explicit context, one-token prompt, and flash-attention off.

**Observed** Export reported success. CPU llama.cpp default/auto flash attention aborted on a 16-byte Q stride assertion at head dimension 6. Explicit context and a one-token prompt still aborted. Flash attention off generated successfully.

**Closure** Enforce and document the supported shape/runtime matrix, or make default CPU inference work for every accepted export; cover head dimension 6 and an aligned control.

[postgresql-and-corpus-v2.log](evidence/integration/postgresql-and-corpus-v2.log) · [run_postgres_v2.sh](evidence/integration/run_postgres_v2.sh) · [verify_real_v2.py](evidence/integration/verify_real_v2.py) · [gguf-context-matrix.log](evidence/integration/gguf-context-matrix.log)

### B01 · Browser login, overview, hardware, settings and project creation

**PASS**

**Source** dashboard/src/App.tsx:11–165,238–324; dashboard/src/api.ts

**Verification** Real Chromium login with invalid and valid tokens. Create and select a project in the served app, navigate Overview, Hardware and Settings.

**Observed** Expected authentication error rendered; valid token enabled workflows; x86_64 and PostgreSQL details rendered, and the created project appeared as active.

[browser-workflow-v2.log](evidence/browser/browser-workflow-v2.log) · [verify_browser_v2.py](evidence/browser/verify_browser_v2.py)

### B02 · Browser dataset preparation, validation feedback, model factory and registry

**PASS**

**Source** dashboard/src/workflows.tsx:107–244

**Verification** Upload actual Emma text with browser file input, submit with missing sources, select source, prepare/verify, and create a model.

**Observed** Missing-source feedback rendered, real prepare/verify and create jobs succeeded, and prepared dataset/model artifacts appeared in lists.

[browser-workflow-v2.log](evidence/browser/browser-workflow-v2.log) · [verify_browser_v2.py](evidence/browser/verify_browser_v2.py)

### B03 · Browser training, live monitoring, cancel/resume, checkpoints and evaluation

**PASS**

**Source** dashboard/src/workflows.tsx:246–344,532–end; dashboard/src/runs.tsx:29–222

**Verification** Submit actual full fine-tuning, wait on the real loss canvas, use Cancel and Resume controls, open Checkpoints and evaluate.

**Observed** Chart rendered updates through step 178. Training canceled and resumed to step 1,500. Checkpoint appeared and validation results included perplexity.

[browser-workflow-v2.log](evidence/browser/browser-workflow-v2.log) · [verify_browser_v2.py](evidence/browser/verify_browser_v2.py) · [experiment.png](evidence/browser/experiment.png)

### B04 · Browser export, deployment controls and generated text

**PASS**

**Source** dashboard/src/workflows.tsx:346–529

**Verification** Submit all three export formats in Chromium, register INT8 model, disable/enable it, select it and generate text.

**Observed** All export jobs completed. The enable/disable control changed state and enabled deployment produced six token IDs in the UI.

[browser-workflow-v2.log](evidence/browser/browser-workflow-v2.log) · [verify_browser_v2.py](evidence/browser/verify_browser_v2.py)

### B05 · Actual browser artifact download

**PASS**

**Source** dashboard/src/workflows.tsx:405–445; dashboard/src/api.ts

**Verification** After browser login with the existing audit project, use agent-browser download on the real GGUF download control, then compare bytes with the worker artifact.

**Observed** Downloaded bytes matched the workspace export exactly. SHA-256 4424cda2600e426064ce7cb1f2376109f98595cb94f83206dafd644127b53b42.

[browser-ancillary.log](evidence/browser/browser-ancillary.log) · [verify_ancillary.py](evidence/browser/verify_ancillary.py) · [deployment.png](evidence/browser/deployment.png)

### B06 · Mobile navigation and observed browser diagnostics

**PASS**

**Source** dashboard/src/App.tsx:261–307; dashboard/src/style.css

**Verification** Switch Chromium to 390×844, open the mobile menu, navigate to Hardware, measure DOM width and collect browser errors/console.

**Observed** Hardware navigation and real x86_64 fields worked. Document width 375 px in the 390 px viewport. No browser errors or console messages in this follow-up session.

[browser-ancillary.log](evidence/browser/browser-ancillary.log) · [verify_ancillary.py](evidence/browser/verify_ancillary.py) · [hardware-mobile.png](evidence/browser/hardware-mobile.png)

### S01 · Secure binding, token file and TLS policy

**PASS**

**Source** crates/local-ai/src/api.rs:235–341,390–478

**Verification** Run runtime_checks.py against independent PG/API. Test permissive token file, symbolic link, plaintext nonloopback, missing TLS flags, wrong token, correct token and rotation.

**Observed** Insecure startup settings were refused. Verified HTTPS worked. Rotation invalidated the old token after restart, and authenticated routes rejected missing/incorrect tokens.

[live-defenses.log](evidence/security/live-defenses.log) · [runtime_checks.py](evidence/security/runtime_checks.py)

### S02 · Authorization scope and namespace isolation

**PASS**

**Source** crates/local-ai/src/api.rs:454–478,547–724; docs/security/README.md

**Verification** Live unnamed and authenticated artifact requests, cross-project path reads and locally planted benign symlink fixtures.

**Observed** Unauthorized requests and cross-project paths were rejected or absent. One bearer token is intentionally an administrative credential for the entire instance. Multi-user ACLs are outside the described single-operator scope.

[live-defenses.log](evidence/security/live-defenses.log) · [runtime_checks.py](evidence/security/runtime_checks.py)

### S03 · Audit records and secret boundaries

**PARTIAL** · Low

**Source** crates/local-ai/migrations/0001_registry.sql:36; crates/local-ai/src/api.rs:797–820; crates/local-ai/src/worker.rs:193–269

**Verification** Inspect PG audit_log for successful project/source/job actions; observe the actual worker environment and privilege flags using a disposable non-secret marker.

**Observed** Success events were present and worker omitted parent marker and database credentials. Authentication denials do not produce durable audit events.

**Closure** State the security-event logging policy explicitly and verify any required rejection events without persisting tokens.

[live-defenses.log](evidence/security/live-defenses.log) · [runtime_checks.py](evidence/security/runtime_checks.py)

### S04 · Transactional consistency of uploaded artifacts and audit records

**FAIL** · Medium

**Source** crates/local-ai/src/api.rs:727–790

**Verification** Use real PostgreSQL to inject a disposable audit-insert fault while uploading a benign file. Query artifact and audit state, then retry.

**Observed** Upload returned HTTP 500 although the artifact remained readable (200), retry returned 409, and zero upload audit rows were present.

**Closure** Prove retries and reconciliation are correct for publish/audit/fsync failures, with audited state or a clear recoverable status.

[live-defenses.log](evidence/security/live-defenses.log) · [runtime_checks.py](evidence/security/runtime_checks.py)

### S05 · Supply-chain advisory checks

**PASS**

**Source** Cargo.lock; uv.lock; dashboard/package-lock.json

**Verification** Run Python OSV querybatch scanner on Cargo.lock, uv audit --locked, and npm audit --package-lock-only --json.

**Observed** Zero known affected entries among 229 Rust versions, 36 scanned Python dependencies, and the npm lock. These are advisory checks at audit time.

[osv-audit.log](evidence/security/osv-audit.log) · [uv-audit.log](evidence/security/uv-audit.log) · [npm-audit.log](evidence/security/npm-audit.log)

### S06 · Remote rank authentication and Gloo data plane

**PASS**

**Source** crates/local-ai/src/distributed.rs:336–405,530–656,699–806; docs/deployment/distributed.md

**Verification** Execute fresh two-VM training over a private interface using pinned SSH host key and an ephemeral restricted client key; run lease and heartbeat tests.

**Observed** Authenticated SSH registration and lease/reaping checks passed. Gloo traffic requires the documented trusted private network and supplies no independent channel authentication or encryption.

[09-ssh-setup.log](evidence/rust/09-ssh-setup.log) · [11-two-vm-gloo.log](evidence/rust/11-two-vm-gloo.log) · [rust-quality.log](evidence/repository/rust-quality.log)

### P01 · Ubuntu 24.04 x86-64 installer and removal

**PASS**

**Source** scripts/{install,local-ai-launch,test-install}.sh; .github/workflows/install.yml

**Verification** Run the unprivileged x86-64 Docker installer audit suite from the verified archive using run_container_v3.sh.

**Observed** Fresh native-architecture userspace build and installed CPU model creation succeeded. Verified dashboard activation, failed upgrade preservation, rollback and uninstall with data retained.

[install-ubuntu-24.04-v3.log](evidence/packaging/install-ubuntu-24.04-v3.log) · [run_container_v3.sh](evidence/packaging/run_container_v3.sh) · [container_install_probe_v3.sh](evidence/packaging/container_install_probe_v3.sh)

### P02 · Debian 12 x86-64 installer and removal

**PASS**

**Source** scripts/{install,local-ai-launch,test-install}.sh; .github/workflows/install.yml

**Verification** Run the unprivileged x86-64 Docker installer audit suite from the verified archive using run_container_v3.sh.

**Observed** Fresh native-architecture userspace build and installed CPU model creation succeeded. Verified dashboard activation, failed upgrade preservation, rollback and uninstall with data retained.

[install-debian-12-v3.log](evidence/packaging/install-debian-12-v3.log) · [run_container_v3.sh](evidence/packaging/run_container_v3.sh) · [container_install_probe_v3.sh](evidence/packaging/container_install_probe_v3.sh)

### P03 · Ubuntu 22.04 x86-64 installer and removal

**PASS**

**Source** scripts/{install,local-ai-launch,test-install}.sh; .github/workflows/install.yml

**Verification** Run the unprivileged x86-64 Docker installer audit suite from the verified archive using run_container_v3.sh.

**Observed** Fresh native-architecture userspace build and installed CPU model creation succeeded. Verified dashboard activation, failed upgrade preservation, rollback and uninstall with data retained.

[install-ubuntu-22.04-v3.log](evidence/packaging/install-ubuntu-22.04-v3.log) · [run_container_v3.sh](evidence/packaging/run_container_v3.sh) · [container_install_probe_v3.sh](evidence/packaging/container_install_probe_v3.sh)

### P04 · Debian 13 x86-64 installer and removal

**PASS**

**Source** scripts/{install,local-ai-launch,test-install}.sh; .github/workflows/install.yml

**Verification** Run the unprivileged x86-64 Docker installer audit suite from the verified archive using run_container_v3.sh.

**Observed** Fresh native-architecture userspace build and installed CPU model creation succeeded. Verified dashboard activation, failed upgrade preservation, rollback and uninstall with data retained.

[install-debian-13-v3.log](evidence/packaging/install-debian-13-v3.log) · [run_container_v3.sh](evidence/packaging/run_container_v3.sh) · [container_install_probe_v3.sh](evidence/packaging/container_install_probe_v3.sh)

### P05 · Upgrade migrations and database-compatible rollback procedure

**PASS**

**Source** scripts/install.sh; crates/local-ai/migrations; docs/deployment/README.md

**Verification** Build and install ancestor 8dd268a then audit HEAD on Ubuntu with disposable PostgreSQL. Upgrade and restore database backup during rollback.

**Observed** Migrations changed from 1/2 to 1/2/3 and project/source data persisted. Old executable refused schema v3 after binary-only rollback. Restoring the backup returned old service health and retained data; this requirement is documented.

[revision-upgrade.log](evidence/packaging/revision-upgrade.log) · [revision_upgrade_probe.sh](evidence/packaging/revision_upgrade_probe.sh)

### P06 · Source archive checksum and reproducibility

**FAIL** · Medium

**Source** scripts/package.sh:10–30; docs/deployment/README.md:29–32

**Verification** Rebuild two packages from the same clean revision, verify ZIP/tar inventory and SHA-256, repeat package.sh under umask 077; cmp archives.

**Observed** Normal-umask packages matched the delivered archive. Restrictive umask changed member modes and bytes; byte-for-byte reproducibility across supported shell contexts failed.

**Closure** Normalize emitted modes and prove identical SHA-256 under normal and restrictive umasks.

[source-package.log](evidence/packaging/source-package.log) · [umask-package.log](evidence/packaging/umask-package.log) · [package_probe.sh](evidence/packaging/package_probe.sh)

### P07 · Native ARM64 installation and runtime

**NOT VERIFIED**

**Source** rust-toolchain.toml; pyproject.toml; .github/workflows/install.yml

**Verification** Cross-build/link aarch64-unknown-linux-gnu and identify binary with file. Check VM host architecture and installed distro userspaces.

**Observed** Cross-linking verifies the Rust artifact target only. Available executable environments for the audit were x86-64. Native ARM64 installation, worker numerics, API, recovery and performance remain open.

**Closure** Use native ARM64 Ubuntu and Debian release runners to run installer, end-to-end, resource and performance suites.

[aarch64-link.log](evidence/repository/aarch64-link.log) · [04-runtime-interface.log](evidence/rust/04-runtime-interface.log)

### F01 · 4-vCPU/8 GiB and 8-vCPU/16 GiB workloads

**PASS**

**Source** tests/e2e/benchmark_cli.py; docs/benchmarking/ubuntu-24.04-x86_64-8vcpu-16g.md

**Verification** Fresh release build at 37e31c3; three repeats per setting under taskset/systemd CPU and memory limits on an eight-vCPU x86-64 VM.

**Observed** Measured dataset, train/eval, CPU utilization, peak/average RSS and checkpoint wall time. Median train totals 3,220 / 3,305 / 3,274 tokens/s for (4/8,4 threads), (8/16,4 threads), and (8/16,8 threads).

[remote-retry.log](evidence/performance/remote-retry.log) · [4cpu.json](evidence/performance/4cpu.json) · [8cpu.json](evidence/performance/8cpu.json)

### F02 · Single-rank versus two-rank CPU scaling

**PASS**

**Source** tests/e2e/benchmark_distributed.py; crates/local-ai/src/distributed.rs

**Verification** Run repeated fixed-global-batch Gloo bench with two threads per rank; independently run a toy Rust-coordinated comparison on two VMs.

**Observed** Same-VM medians 53,574 and 46,061 train tokens/s, yielding 0.860× speedup and 43.0% efficiency. Two-VM end-to-end wall efficiency 33.3% in one sample.

[remote-retry.log](evidence/performance/remote-retry.log) · [distributed.json](evidence/performance/distributed.json) · [11-two-vm-gloo.log](evidence/rust/11-two-vm-gloo.log)

### F03 · 16-core / 32 GiB and native ARM64 performance

**NOT VERIFIED**

**Source** tests/e2e/{benchmark_cli,benchmark_distributed}.py; ROADMAP.md

**Verification** Check available cloud sizes; fresh benchmark uses maximum eight x86-64 vCPUs and native host is x86-64.

**Observed** No usable native ARM64 or 16-core machine was present. There is no performance evidence for those tiers.

**Closure** Run the fixed and scaled workloads under dedicated 16-core/32 GiB and native ARM64 environments and publish raw samples.

[remote-retry.log](evidence/performance/remote-retry.log) · [aarch64-link.log](evidence/repository/aarch64-link.log)

### F04 · Benchmark representativeness and estimators

**PARTIAL**

**Source** tests/e2e/{benchmark_cli,benchmark_distributed}.py; docs/benchmarking

**Verification** Compare sample configs, timing boundaries, raw histograms and RSS/CPU formulas with docs and repeat sample sizes.

**Observed** Implementation reports real measurements. Older contended smokes and mixed-revision/scope results cannot isolate hardware scaling. RSS is sampled and can count shared pages; startup is included in CLI totals; rank-zero rate differs from slower peer timing.

**Closure** Keep scoped results, and add repeated controlled measurements using the same data, commits, backend, affinity and timing boundary.

[4cpu.json](evidence/performance/4cpu.json) · [8cpu.json](evidence/performance/8cpu.json) · [distributed.json](evidence/performance/distributed.json) · [11-two-vm-gloo.log](evidence/rust/11-two-vm-gloo.log)

### Q01 · Static analysis and tests at the audited commit

**PASS**

**Source** crates/local-ai/tests; tests; dashboard/src/App.test.tsx

**Verification** Run cargo fmt, Clippy -D warnings, cargo test; uv lock, Ruff lint/format and pytest with live llama-server; npm lint/test/build.

**Observed** 24 Rust, 39 Python and five dashboard tests passed. Browser Vitest fixtures and some protocol test workers simulate boundaries; fresh binary/DB/browser runs independently covered the real paths.

[rust-quality.log](evidence/repository/rust-quality.log) · [python-quality.log](evidence/repository/python-quality.log) · [build-dashboard.log](evidence/repository/build-dashboard.log) · [fresh-cli.log](evidence/integration/fresh-cli.log)

### Q02 · Coverage and blind spots

**PARTIAL**

**Source** tests; crates/local-ai/tests; dashboard/src/App.test.tsx; .github/workflows

**Verification** Map source and existing test assertions to audited negative probes and compare coverage evidence.

**Observed** Found meaningful numerical, recovery and process tests. Green suites missed tokenizer truncation, hidden ingestion data, resumed job capacity, upload fault consistency, packaging umask and unaligned GGUF compatibility. No line/branch-artifact evidence supported a coverage percentage.

**Closure** Add independent negative regression checks for the documented defect list and retain actual coverage artifacts if reporting coverage.

[test-inventory.log](evidence/security/test-inventory.log) · [data-cli.log](evidence/data/data-cli.log) · [live-defenses.log](evidence/security/live-defenses.log) · [gguf-context-matrix.log](evidence/integration/gguf-context-matrix.log)

### DOC01 · Documentation accuracy and scope

**PARTIAL**

**Source** README.md; ARCHITECTURE.md; ROADMAP.md; docs/{architecture,implementation,deployment,benchmarking,security}

**Verification** Compare build/install/CLI/API and profiling chapters against observed runs and source. Inspect GGUF and tokenizer compatibility notes and package repeatability wording.

**Observed** Principal architecture and operating procedures matched. Docs need the accepted-but-truncated tokenizer case, default GGUF constraint, scope of verification, and packaging reproducibility condition. Native ARM64 and largest benchmark remain explicitly open.

**Closure** Update the affected contracts after defect corrections and distinguish tested configurations in the release documentation.

[source-inventory.log](evidence/repository/source-inventory.log) · [gguf-context-matrix.log](evidence/integration/gguf-context-matrix.log) · [data-cli.log](evidence/data/data-cli.log) · [umask-package.log](evidence/packaging/umask-package.log)
