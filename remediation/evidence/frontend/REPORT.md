# Dashboard remediation evidence

Frontend engineering ownership: `dashboard/**`, `tests/e2e/verify_dashboard_remediation.py`, and this evidence directory. Work was isolated in `/home/boxd/local_ai-remediation-frontend`, branch `remediation/frontend-20261203`. The lead owns cross-component integration and release verdict.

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

## Scope and remaining verification

`existing-browser.log` used a pre-integration Rust binary (SHA-256 recorded in `existing-environment.json`) and the installed worker from the lead worktree. It deliberately skipped the new backend idempotency/comparison contracts. It does not certify the integrated release commit.

The browser runner defaults to full remediation acceptance. Against the integrated candidate, it additionally checks identical-source retry, passing and failing real baseline comparisons, comparison provenance, and downloaded GGUF manifest/hash consistency with head dimension six. Use a fresh database and managed workspace, serve the built dashboard, and run:

```sh
python3 tests/e2e/verify_dashboard_remediation.py \
  --url http://127.0.0.1:8057 \
  --token-file /path/to/owner-only-token \
  --corpus /path/to/austen-emma.txt \
  --evidence remediation/evidence/frontend/integrated
```

The runner passes credentials over subprocess stdin without logging them, uses only real DOM/API workflows, removes downloaded weight artifacts after verification, and retains transcripts/screenshots. Independent review and the full integrated run are pending coordination by the lead.
