# Security boundaries

The API is a single-operator service. Its bearer token grants access to all projects in the registry. Store the token in an owner-only regular file and rotate it by replacing that file and restarting the API. API access defaults to loopback. Explicit non-loopback access requires TLS and the bearer token.

Keep the service's workspace and worker interpreter under the operator's control. Project-relative paths, artifact checksums and regular-file checks protect managed artifacts and reject accidental corruption and untrusted request paths. They do not provide separate operating-system identities for Python workers. Run the service under a dedicated unprivileged account and protect the workspace from writes by other accounts. Model data is stored through Safetensors. Safeguard the service account, trusted Python environment and PostgreSQL connection separately.

The CLI integration suite tests absolute paths, traversal, symlinked artifact directories and files, modified dataset bytes, corrupted checkpoints, invalid worker thread admissions, and the optional worker address-space limit. The latter is a Linux virtual-memory limit, so its value includes mapped libraries and other address space.
