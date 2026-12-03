# Dashboard remediation evidence

Frontend engineering ownership: `dashboard/**`, `tests/e2e/verify_dashboard_remediation.py`, and this evidence directory. Work was isolated in `/home/boxd/local_ai-remediation-frontend`, branch `remediation/frontend-20261203`. The lead owns cross-component integration and release verdict.

Current frontend result: **PASS for the integrated scope below**, including the additional status-consistency correction in `82c65fc`. This is frontend acceptance evidence, not an independent release certificate or a native-platform certification.

## Implemented

- Evaluation accepts the agreed optional `baseline` path and nonnegative absolute `max_loss_increase`. Ordinary evaluations keep their existing request shape. Completed comparisons show the measured quality decision, both models' validation metrics, exact threshold/delta precision and recorded provenance. A failed quality gate remains visible in experiment history and job details even when numerical execution succeeded.
- Upload requests use a stable UUID idempotency key for retries of the same selected `File`, agreed with the Rust owner. Credentials are never part of the key. The file remains selected after an error. Confirmation appears only after an acknowledged response, and editing a form clears its previous confirmation.
- Overlapping form submissions and job actions are guarded. Resume/cancel feedback and job status use the actual returned resource rather than assuming a queued state. Rejections display the backend's capacity/recovery explanation and refresh state.
- Runtime settings display the new queue/memory/upload limits when supplied, while remaining compatible with the previous settings fields.
- GGUF exports expose both the model and bound runtime manifest, with the supported CPU launch command and instructions to keep both files together.

## Executed checks

- `npm run lint --prefix dashboard`: PASS (ESLint and TypeScript).
- `npm test --prefix dashboard`: PASS, 12 tests. The original five remain intact. New UI tests use controlled HTTP responses to exercise request and rendering boundaries; they are not presented as real numerical verification.
- `npm run build --prefix dashboard`: PASS, production assets and license notices generated.
- `npm audit --prefix dashboard --package-lock-only --json`: zero reported advisories across the 302 dependency entries in the npm report at this run. This is a dependency scan, not a security certification.
- `ruff check` and `ruff format` on the new dashboard browser runner: PASS.
- Real headed Chromium, real PostgreSQL 16.15, real Rust API and CPU worker: PASS for the existing-workflow scope recorded in `existing-browser.log` and `existing-environment.json`. The test exercised invalid/valid auth, memory-only token storage, project creation, Emma source upload, preparation/verification, the original width-24/four-head model configuration, full fine-tuning, cancellation after a checkpoint, resume through step 1,000, ordinary evaluation, FP32/INT8/GGUF exports, deployment toggles and inference, actual authenticated GGUF browser download, and mobile navigation/layout. Browser errors and console messages were empty.
- The first browser attempt stopped after ordinary evaluation because the harness looked for a name on an unnamed output-format control. The selector was corrected and the full existing-workflow run repeated against a new empty database/workspace. The failed attempt remains in `existing-browser-harness-error.log`.

## Initial hand-off scope

`existing-browser.log` used a pre-integration Rust binary (SHA-256 recorded in `existing-environment.json`) and the installed worker from the lead worktree. It deliberately skipped the new backend idempotency/comparison contracts. It does not certify the integrated release commit.

The browser runner defaults to full remediation acceptance. Against the integrated candidate, it additionally checks identical-source retry, passing and failing real baseline comparisons, comparison provenance, and downloaded GGUF manifest/hash consistency with head dimension six. Use a fresh database and managed workspace, serve the built dashboard, and run:

```sh
python3 tests/e2e/verify_dashboard_remediation.py \
  --url http://127.0.0.1:8057 \
  --token-file /path/to/owner-only-token \
  --corpus /path/to/austen-emma.txt \
  --evidence remediation/evidence/frontend/integrated
```

The runner passes credentials over subprocess stdin without logging them, uses only real DOM/API workflows, removes downloaded weight artifacts after verification, and retains transcripts/screenshots. The integrated run was still pending at this initial hand-off. The continuation results below complete that frontend gate; the lead coordinates final independent release review.

## Integrated continuation and additional correction

The first integrated run used candidate `b9e0b48b1175a52443ddc6f268ded7e5db1068ec`, with a separate worker installation, a copied binary, a fresh PostgreSQL cluster and managed workspace. Its scripted assertions passed; the unmodified transcript and screenshots remain in [`integrated/`](integrated/). Visual review then found a brief disagreement: the selected run detail had reached `succeeded` while its history row still showed `running`. This is visible in `integrated/recovered-training.png`.

Root cause: the project list and selected-job poll have separate cadences. The detail view already chose the newest returned job by its server timestamp, but did not share that resource with the history table. Action responses likewise updated only the detail view.

Correction `82c65fc` shares observed detail/action resources with the project view, merges by server `updated_at`, and discards those extra records once the project list catches up. It changes no backend state and introduces no optimistic job transition. New and strengthened controlled-response tests cover a newer selected-job response, a subsequently stale list response and a duplicate-resume response. Both regression assertions failed before the correction; [`history-status-before-fix.log`](history-status-before-fix.log) preserves the failures. After the fix, lint/TypeScript, all **13** frontend tests, the production build and browser-runner Ruff lint/format passed; see [`history-status-quality.log`](history-status-quality.log). The original assertions remain intact.

The browser runner now checks that the selected history row agrees with each observed job outcome and explicitly sets a 1440×1000 desktop viewport before the existing 390×844 mobile check.

## Final live browser result

**PASS**, recorded 2026-12-03 19:41:30–19:42:17 UTC. The run used frontend commit `82c65fcec655a8d135a71a2b59bc1690c869b8e3` with the Rust/Python implementation byte-for-byte unchanged from integrated candidate `b9e0b48`. The copied Rust binary SHA-256 is `511d22f8963f0d21d6794d03a3756fef8271bf46da51d5d8ad33b400c099faaa`. The environment record includes the source tree, all 15 Python module hashes, all 11 dashboard source-file hashes and all 21 served-asset hashes.

The real PostgreSQL 16.15, authenticated Rust API, CPU-only PyTorch 2.15.0 worker and headed Chromium run recorded 67 acceptance assertions, including navigation. It verified:

- Invalid/valid bearer authentication, memory-only credential storage and project creation/selection.
- The original public Emma corpus, SHA-256 `71b0923d75fcf2f1faa897b22da8de8e2476d7478a2b22388eb58a3420e00215`, uploaded through the actual file input; retry of the same selected file; missing-source validation; genuine preparation and dataset verification.
- The original valid width-24/four-head model shape, actual full fine-tuning, a live loss chart, cancellation after a checkpoint and recovery through optimizer step **1,000**. History and details agreed after cancellation and completion; the final screenshot was also inspected visually.
- Ordinary held-out evaluation and both actual comparative outcomes on the pinned validation data. The identical-model comparison passed with loss delta 0 and threshold 0; the initial-model comparison failed with loss delta **2.1754054228464765** and threshold 0. The failed quality gate remained visible while numerical execution correctly displayed `succeeded`. Metric/tokenizer/model provenance rendered.
- Safetensors, INT8 and GGUF exports; deployment registration, disabling/enabling, and six-token CPU generation from the INT8 deployment.
- Actual authenticated browser downloads of both `model.gguf` and `model.runtime.json`; the manifest's GGUF hash matched the downloaded 89,824-byte file (`6a9228e763931f82f6e33d12ee9d8ecdbca6e573ab3b63384e71f95bbab40a01`). The preserved head dimension was 6 and the explicit CPU flash-attention policy was `off`. External llama.cpp generation/parity is separately owned by ML verification; this browser run verifies exports and their download contract.
- Desktop rendering, mobile navigation and a 375-pixel document within a 390-pixel viewport. Browser errors and console messages were empty.

Evidence: [`integrated-fixed/browser.log`](integrated-fixed/browser.log), [`environment.json`](integrated-fixed/environment.json), and the four screenshots in [`integrated-fixed/`](integrated-fixed/). The service and PostgreSQL cluster were stopped, the browser closed, and the disposable database/workspace, bearer token and downloaded weight artifacts removed. Only transcripts, hashes, environment metadata and screenshots are retained.

The continuation's locked npm advisory scan reported zero known advisories across 302 reported dependency entries; see [`continuation-npm-audit.json`](continuation-npm-audit.json). The initial unchanged-dashboard lint/unit/build rerun is retained in [`continuation-quality.log`](continuation-quality.log). These dependency and interface checks do not establish a universal security guarantee. Native ARM64, the OS/performance matrix, hosted CI and the final independent release verdict remain separate gates.
