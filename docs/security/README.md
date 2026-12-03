# Security boundaries

The API is a single-operator service. Its bearer token grants access to all projects in the registry. Store the token in an owner-only regular file and rotate it by replacing that file and restarting the API. API access defaults to loopback. Explicit non-loopback access requires TLS and the bearer token.

Keep the service's workspace and worker interpreter under the operator's control. Project-relative paths, artifact checksums and regular-file checks protect managed artifacts and reject accidental corruption and untrusted request paths. Python workers inherit the service's operating-system identity. Run the service under a dedicated unprivileged account and give only that account write access to the workspace. Checkpoints use Safetensors for model and optimizer tensors, and JSON for scalar metadata. Safeguard the service account, trusted Python environment and PostgreSQL connection separately.

The CLI integration suite tests absolute paths, traversal, symlinked artifact directories and files, modified dataset bytes, corrupted checkpoints, invalid worker thread admissions, and the optional worker address-space limit. The latter is a Linux virtual-memory limit, so its value includes mapped libraries and other address space.

Run dependency scans against the resolved locks before release. Use `uv audit --locked` for the Python workspace, `cargo audit` for the Rust workspace, and `npm audit` from the dashboard directory. These checks use advisory databases and are scoped to the dependencies and advisories available when they run.
