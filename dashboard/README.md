# Paracore Workbench

The dashboard is a React and TypeScript client for the Paracore Rust API. It uses real projects, artifacts and jobs kept by the server. Its production assets require no Node.js runtime or external asset requests.

## Build and verify

Use Node.js 22.13 or later in the 22 series, or Node.js 24 or later.

```sh
npm ci --prefix dashboard
npm run lint --prefix dashboard
npm test --prefix dashboard
npm run build --prefix dashboard
```

Configure the Rust server with `--dashboard dashboard/dist` and open its HTTP address. Sign in with the bearer token from the server's configured token file. The browser keeps the token in memory for the active page session.

For development, start the Rust server on loopback, then run `npm run dev --prefix dashboard`. Vite proxies `/api` to `http://127.0.0.1:8020` by default. Set `PARACORE_DEV_API` to use a different server address; the former `LOCAL_AI_DEV_API` setting remains supported.

## Workflow

1. Create or select a project.
2. Upload one or more sources in Datasets. Prepare a dataset or verify an existing dataset. Reuse a project's tokenizer artifact when preparing another dataset for a trained model.
3. Build an initialized model in Models or configure a from-scratch run in Training. A completed preparation or verification job can supply the vocabulary and context sizes to the model factory.
4. Select a training mode and launch a job. Watch the Experiments view for progress, loss, throughput, errors and results. Cancel a queued or running job from its details.
5. Open a stopped run with saved checkpoints from Checkpoints and request recovery.
6. Evaluate a compatible model on the validation split. Set an optional baseline model and maximum allowed loss increase to compare both models on the same validation data and settings. Results show the measured pass/fail decision, both metrics and provenance. A completed evaluation can still fail the regression check. Export and generate text from Export & deploy. Register a deployment to retain its model and tokenizer configuration. Enable or disable it from the deployment list. Choose a prepared dataset if the model lacks an embedded tokenizer.
7. Download exported files up to 32 MiB from the dashboard. Use the authenticated artifact API or the project workspace for larger files.

For GGUF inference, download `model.gguf` and `model.runtime.json` together. Keep them in the same directory and use the supported CPU runner:

```sh
python -m local_ai_worker.gguf_runtime --model model.gguf --server /path/to/llama-server
```

The runner checks artifact integrity and selects compatible CPU attention settings before launching llama.cpp. See [GGUF compatibility](../docs/implementation/gguf.md) for the pinned runtime and supported configurations.

Artifact paths are relative to the current project. The API validates job submissions, worker inputs and requests. Runtime settings are displayed from the server configuration.

Rejected submissions and resume requests retain the server's explanation. Upload confirmation appears only after the server acknowledges the source; the selected file remains available for retry when an upload fails. Changing a form clears its previous success message. Check Experiments for the recorded status and error after cancellation or recovery.
