# ML remediation record

The source baseline is audited commit `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d`. Branch base `7964a82` adds the unchanged audit and starting-state records. No original audit file was edited. Artifacts and model weights used below live in disposable workspaces outside Git.

| Finding | Root cause and fix | Verification and status |
| --- | --- | --- |
| E04 · default CPU GGUF abort, High | The pinned llama.cpp GPT-2 graph reaches `ggml_flash_attn_ext_impl` before auto fallback. FP32 Q row stride is `4 * head_dimension`; dimension six gives 24 bytes, violating its 16-byte stride assertion. GGUF tensor-file alignment, tensor order and architecture are unchanged. Export now emits a digest-bound runtime manifest. The installed `local_ai_worker.gguf_runtime` preflights artifact metadata, dimensions and policy, selects unfused attention for unaligned default/auto, and rejects explicit unsupported `on` before spawning. It fixes the product's documented default CPU workflow. The external upstream binary remains unpatched; its direct raw default remains unsafe for this shape. | Baseline auto/on both SIGABRT; off succeeded. The actual CLI prepares data, trains and exports the original width-24/four-head/two-layer model; default installed launcher generates and matches full-vocabulary next-token log probabilities on three prompts, largest error `3.337860107421875e-05` against tolerance `2e-4`. Real-server unit matrix covers head dimension six (default/off) and twelve (default/on/off), three greedy autoregressive steps, Unicode and literal reserved-token text. Implementation, focused verification and independent execution complete; integrated final-release checks remain with the release lead. |
| ML-08 · comparative regression evaluation, Medium | Evaluation only supported one model and rejected the audited `baseline` and `max_loss_increase` fields. It now scores candidate and pinned baseline sequentially against identical validation targets/configuration, retains immutable model/dataset/tokenizer identities and environment provenance, and records loss delta, explicit threshold and boolean quality decision. File changes during evaluation are rejected. A measured failed quality gate is distinct from execution failure. | Real CLI request passes an identical baseline comparison and records a true failing quality gate on a valid model with deliberately degraded weights. Tests cover genuine full and continued training, Safetensors re-export/reload and INT8 reload, independent token-level loss reconstruction, same-size incompatible tokenizers, nonfinite/negative thresholds and artifact mutation. Implementation, focused verification and independent execution complete; integrated final-release checks remain with the release lead. |
| ML-R01 · literal reserved-token inference mismatch, independent review finding | Dataset preparation sets runtime `encode_special_tokens=True`, while native inference previously reloaded the default False. Literal `<bos>`/`<eos>` text could become injected control IDs. Inference now follows the same literal-text policy as preparation and GGUF `parse_special:false`, inserts its own BOS explicitly, and rejects embedded truncation/padding. | Audited-code probe and corrected code produce different tokens on all four reserved-token prompt fixtures. Independent greedy reference distinguishes the old and corrected paths. Three prompt/incompatible-config tests pass. Reviewer: `/root/review`; independent focused execution passed. |
| ML-R02 · nonfinite GGUF weights | A digest-valid model could contain nonfinite weights. Export now checks every tensor before opening the output writer and rejects unusable values. | Regression proves no GGUF or runtime manifest is published for a NaN tensor. |

Changed components: `python/local_ai_worker/{operations,gguf_export,gguf_runtime}.py`, `tests/test_gguf_export.py`, new `tests/{test_evaluation,test_inference}.py`, new `tests/e2e/verify_ml_remediation.py`, and `docs/implementation/{gguf,operations}.md`. The supplemental `tests/e2e/verify_original_gguf.py` retests the preserved historical artifact without modifying it.

## Executed evidence

- [Original failure reproductions](evidence/ml/baseline-reproduction.log): exact original shape, pinned llama.cpp revision, auto/on aborts, off succeeds, and original comparison request rejection. The `-initial` log retains a harness UTF-8 decoding failure; the corrected harness uses replacement decoding without changing runtime exit statuses.
- [Focused regression tests](evidence/ml/focused-tests.log): **23 passed**, with actual pinned `LOCAL_AI_LLAMA_SERVER`, including three-step probability parity and original-head-dimension policy tests.
- [Native prompt baseline](evidence/ml/native-prompt-baseline.log): actual audited native inference compared with the corrected literal-text policy. [Prompt regressions](evidence/ml/native-prompt-tests.log): **3 passed**. The initial focused log preserves a test-helper InferenceMode mutation error, corrected without changing its acceptance assertion.
- [Existing CLI suite](evidence/ml/cli-existing-regression.log): all eight stages passed, including real CPU training, exact checkpoint recovery, fine-tuning, evaluation, inference, quantization and llama.cpp loading.
- [New CLI remediation workflow](evidence/ml/cli-remediation.log): real Rust/installed-worker comparison and original-model default CPU generation, complete metric/provenance JSON, binary and worker-source digests. The initial log retains llama.cpp's omitted probability field for an EOS/incomplete-byte continuation; the corrected probe uses deterministic visible next-piece prefixes, retains the original model weights, and asserts all returned probabilities. Independent unit parity separately tests fixed ASCII/Unicode/reserved-token prompts.
- [Full worker suite](evidence/ml/full-worker-tests.log): **56 passed, 1 failed** on the final pre-integration attempt. A Gloo worker emitted its successful result then aborted during native teardown with `terminate called without an active exception`. This genuine intermittent failure is retained and under investigation, rather than reported as a passing full suite. An earlier scoped run passed 51 tests before the additional regressions were added. Repeated dedicated attempts are in [Gloo reproduction attempts](evidence/ml/gloo-reproduction-attempts.log).

Run the focused checks from a locked worker environment:

```bash
uv sync --locked --python 3.12
LOCAL_AI_LLAMA_SERVER=/path/to/pinned/llama-server uv run --locked pytest -q \
  tests/test_evaluation.py tests/test_inference.py tests/test_gguf_export.py
uv run --locked python tests/e2e/verify_ml_remediation.py \
  --binary target/debug/local-ai --llama-server /path/to/pinned/llama-server
```

`/root/review` performed an independent source review, found ML-R01 and found no other High defect in the reviewed fixes. That review covers the supplied default launcher and comparative evaluator; it does not certify raw external llama.cpp defaults, untested runtime revisions, platforms or quantized kernels. Native ARM64 and final hosted CI remain separate release gates.


## Exact historical GGUF retest and independent execution

[Exact historical artifact retest](evidence/ml/exact-original-gguf.log) re-exported a copy of the actual audited browser model, rather than only a shape-equivalent fixture. Its original GGUF SHA-256 is `4424cda2600e426064ce7cb1f2376109f98595cb94f83206dafd644127b53b42`, and native weights SHA-256 is `1f71ace02601a3bca5418ba23ca4232dad4f211c3077e70568c55c13191aa8ff`. The model has width 24, four heads, one layer, context 16 and vocabulary 320. All 17 original and re-exported tensors were bitwise equal. The supported default CPU launcher generated three autoregressive tokens on each of `Emma`, `The` and `I`; every log probability matched the original PyTorch model within `2e-4`, with maximum observed error `0.00012826919555664062`. Original GGUF and native-weight hashes remained unchanged after the test.

```bash
uv run --locked python tests/e2e/verify_original_gguf.py \
  --project /path/to/preserved/audit/project \
  --binary target/debug/local-ai --llama-server /path/to/pinned/llama-server
```

Independent reviewer `/root/review` separately executed the 23 focused tests and the complete new CLI remediation workflow. Both passed, including genuinely trained full/continued models, portable reloads, a measured failed quality gate, reserved-token inference correction and the original head-dimension default launcher.

The unchanged Gloo case passed eight dedicated repetitions and 16 repetitions with a diagnostic abort backtrace interceptor. A [full diagnostic worker run](evidence/ml/full-worker-diagnostic.log) passed all 57 tests. These later passes do not explain or close the earlier observed post-result SIGABRT; native teardown investigation and additional real-process stress remain open. The interceptor prints a C backtrace and preserves SIGABRT and test exit requirements. Its [source](evidence/ml/abort-trace.c) is diagnostic tooling, not product code. No arbitrary sleeps, hidden retries or test relaxation were added.

## Native Gloo teardown investigation disposition before continuation

The initial full run's post-result SIGABRT is a genuine unresolved observation. No product change was made to `distributed.py` or its acceptance tests: the current implementation already uses a final collective barrier and destroys the process group in `finally`, and the available evidence did not identify which native destructor aborted. Adding a sleep, accepting an abort after a result, or forcing a zero exit would conceal the failure and was rejected.

Subsequent execution completed eight ordinary focused attempts, 16 focused attempts with a diagnostic native-abort interceptor, and [40 additional real two-rank training jobs](evidence/ml/gloo-stress.log). All 128 rank processes exited zero, and each stress trial reported the identical loss `4.1566186935182605`, step three and 756 target tokens. [The standalone reproduction harness](evidence/ml/gloo_shutdown_stress.py) was separately exercised for one additional two-rank job. The [final ordinary full worker run](evidence/ml/full-worker-final.log), without the interceptor, passed **57 tests in 32.56 seconds**. A diagnostic full run also passed 57 tests. These results bound the observed reproduction rate; they do not establish a root cause or close the original native-teardown finding. Keep that finding open in the release register until a failing native backtrace and verified correction are available.

Reproduce the diagnostic stress workflow from the source tree:

```bash
gcc -shared -fPIC -g -o /tmp/local-ai-abort-trace.so remediation/evidence/ml/abort-trace.c
uv run --locked python remediation/evidence/ml/gloo_shutdown_stress.py \
  --attempts 40 --abort-trace /tmp/local-ai-abort-trace.so
```

Omit `--abort-trace` to exercise ordinary native teardown. Every attempt must have both workers exit zero and return matching genuine training metrics; the harness aborts immediately on failure. The shared library is a generated diagnostic artifact and is not committed.

## Continuation: deterministic native Gloo lifetime correction

The continuation found a reproducible resource-lifetime defect behind the previously deferred native teardown. In pinned PyTorch `2.15.0+cpu`, the first AdamW construction lazily imports TorchDynamo, which imports `torch.distributed.nn.functional`. Ten functions in that public module have `group=group.WORLD` defaults evaluated at import time. Importing it after Gloo initialization captures the live process group in ten references. `destroy_process_group()` clears the default registration but cannot release that group: the Gloo TCP loop and two run-loop threads, plus rank zero's TCPStore thread, survive into interpreter finalization. Ordinary garbage collection does not release the function defaults.

`train_rank` now imports this public module before creating the group. The defaults then contain `None`, and normal explicit teardown releases the group and joins its native threads before a successful result is published. This changes import ordering only; training arithmetic, gradients, checkpoint state, synchronization, model dimensions and exit-status requirements remain unchanged. There are no sleeps, hidden retries, forced zero exits or relaxed tests.

The fresh-interpreter regression `test_success_releases_native_gloo_resources_before_publishing_result` executes real two-rank training through the worker protocol. It requires the group weak reference to disappear and its native thread names to be absent before allowing either rank's result. The [pre-fix run](evidence/ml/continuation/gloo-lifetime-before-fix.log) fails with `native process group remains live after teardown`. The [post-fix distributed suite](evidence/ml/continuation/gloo-lifetime-and-recovery-after-fix.log) passes all five tests, including native resource release, global token-weighted updates, rank loss with exact checkpoint recovery, configuration disagreement and checkpoint-identity disagreement.

The [standalone import-order controls](evidence/ml/continuation/gloo_lifetime_probe.py) isolate the ten captured defaults in fresh real Gloo ranks and compare loading the module before and after initialization. The earlier post-result SIGABRT was not reproduced with a native backtrace; the verified correction removes the reproducible deferred-Gloo-destruction path, without claiming a captured C++ abort stack. Final stress, ordinary full-suite and independent-review results are recorded separately as they complete.
