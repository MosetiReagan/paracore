# Contributing

On Linux x86-64 or ARM64, install Rustup, uv 0.13.7, a C toolchain and Node.js 22.13 or later in the 22 series, or Node.js 24 or later. Rustup reads the pinned version and components from `rust-toolchain.toml`. uv can install Python 3.12 if the host does not provide it. Install PostgreSQL when running the management API. Keep generated datasets, weights, credentials and virtual environments outside Git.

## Runtime

From the repository root, run:

```bash
rustup toolchain install --profile minimal --component rustfmt --component clippy
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --workspace
```

## Worker

From the repository root, run:

```bash
uv sync --locked --python 3.12
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
uv audit --locked --preview-features audit-command
uv run --locked python -c 'import torch; assert torch.version.cuda is None and torch.version.hip is None'
```

Update the Python lockfile with `uv lock` when changing dependencies. uv installs PyTorch from the explicit CPU wheel index. Other worker packages resolve from PyPI.

## Dashboard

From the repository root, run:

```bash
cd dashboard
npm ci
npm run lint
npm test
npm run build
```

Update ROADMAP.md and TASKS.md with the checks you ran and any acceptance criteria that remain open. See AGENTS.md for worktree and component ownership conventions.

Run the independent CLI and PostgreSQL-backed API suites documented in [Verification](docs/testing/README.md) before merging changes that affect cross-component behavior.
