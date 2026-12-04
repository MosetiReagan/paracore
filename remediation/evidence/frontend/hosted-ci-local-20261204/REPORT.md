# Hosted dashboard harness, local verification

Executed on 2026-12-04 on native x86-64 Ubuntu 24.04 with PostgreSQL 16,
agent-browser 0.34.0 and Playwright 1.57.0's native Chromium
143.0.7499.4. Both headed (`DISPLAY=:100`) and default headless runs used
Chromium's sandbox; `--browser-no-sandbox` was not supplied.

The runner starts independent real PostgreSQL clusters and Rust API/workspaces
for the existing dashboard workflow and native timestamp suites. The worker
executes genuine CPU numerical operations. Existing assertions exercise bad and
valid authentication, no browser credential storage, source uploads and retry,
dataset preparation/verification, model creation, training cancellation and
checkpoint recovery, evaluation, passing/failing model comparisons, exports,
deployment enable/disable, inference, artifact download integrity and mobile
layout. Eight PostgreSQL timestamp instants, including one-microsecond
differences and timezone offsets, reach the actual API and browser table/details.

| Execution | Result and retained evidence |
| --- | --- |
| Visible browser | PASS workflow 37.527 s, timestamps 9.594 s; [environment](headed/environment.json), [workflow assertions](headed/workflows/assertions.log), [timestamp assertions](headed/timestamps/assertions.log), screenshots in both directories |
| Default headless CI contract | PASS workflow 38.330 s, timestamps 9.496 s; [environment](headless/environment.json), [workflow assertions](headless/workflows/assertions.log), [timestamp assertions](headless/timestamps/assertions.log) |
| Deliberate assertion exit 23 during real training | PASS negative control after actual step 27, observed live numerical worker subsequently reaped; retained suite status FAIL/exit 23, no cleanup errors, disposable root removed and no remaining fixture/namespace processes or weights/token/profile artifacts; [control result](failure-control/control-result.json), [failure state](failure-control/failure-state.json), [assertions](failure-control/assertions.log), [suite result](failure-control/result.json) |
| Repository Python quality | PASS Ruff check, Ruff formatting of all 81 files, whitespace check, 42 product-source files equal primary worktree; [executed output and source hashes](quality-and-scope.log) |

The independent reviewer owns and records the complementary top-level SIGTERM
during real training control separately. Its result is not inferred from the
assertion-exit control above.

The initial real run exposed agent-browser's 103-byte Unix-socket path limit
when a long UUID appeared in both namespace and session. That failed output
and cleanup are retained in [initial-long-socket](initial-long-socket/workflows/result.json).
The runner now uses a short random session/namespace. A first fault observer
looked for the workspace in the worker's command line; Rust instead passes the
request over stdin and sets the working directory. That observer failure is
retained in [initial-worker-observer](initial-worker-observer/result.json);
the corrected control observes `/proc/<pid>/cwd` plus a real CPU worker command.
Neither failure altered application code or an acceptance threshold.

The test binary is `/home/boxd/local_ai/target/debug/local-ai`, SHA-256
`dc49e3e97fdb3c86b26111e360491f13b5fc7dac595abc6f49f08c6d162acfc1`.
The worktree's product Rust/SQL/Python/dashboard source is byte-equal to the
primary worktree; existing built dashboard assets, lockfiles and numerical
backend identities are bound in the per-run environment records. Full passing
suite records retain the exact earlier runner hashes. Subsequent changes only
add dirty-source metadata and sanitize cleanup error strings; the final runner
SHA-256 is `fadd9ff834028b2e43c4db776afc9847b81502a0551cac81d4778119dbb47e71`,
and the unchanged adapter used by both passing suites is
`05df11524e51cbcafa84825074eb95f84615a8f97696f3bce6ce9e365e5a57db`.
The final runner was used by the retained failure control.

Reproduce from a checkout with the built Rust binary/dashboard, installed CPU
worker, PostgreSQL tools, agent-browser 0.34.0 and native pinned Chromium:

```bash
uv run --locked python tests/e2e/verify_hosted_dashboard.py \
  --source "$PWD" --binary target/debug/local-ai --python .venv/bin/python \
  --postgres-bin "$(pg_config --bindir)" --browser "$LOCAL_AI_CHROMIUM" \
  --output "$RUNNER_TEMP/dashboard-browser"
```

The output directory must be empty and outside the checkout. `--headed` uses an
existing `DISPLAY`; the default requires no desktop. Each fixture uses private
credentials and a Unix-socket-only database. Cleanup owns only its private API,
assertion driver, Chromium process group/profile, agent-browser namespace and
PostgreSQL cluster. Generated datasets, model weights, downloads, credentials and
browser profiles are removed. Process errors, cleanup errors and signals remain
failures with retained diagnostic logs. These are local x86-64 results; hosted
execution and native ARM64 execution remain separate gates.
