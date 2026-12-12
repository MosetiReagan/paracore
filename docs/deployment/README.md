# Install Paracore on Linux

The source package builds the Rust runtime and dashboard on the target machine, then installs a locked CPU-only Python worker. This avoids distributing a Rust binary tied to a newer distribution's glibc. The installation workflow targets Ubuntu 22.04 and 24.04 and Debian 12 and 13 on x86-64 and ARM64. See the roadmap for verified compatibility.

## Dependencies

Use a regular deployment account with Rustup, uv 0.13.7 and npm with Node.js 22.13 or later in the 22 series, or with Node.js 24 or later. The installer uses Rust 1.100.1 and asks uv for Python 3.12. uv can install that interpreter if your distribution ships a different version. Initial installation downloads locked dependencies and any missing toolchains.

On Ubuntu or Debian, install the build and file utilities:

```bash
sudo apt-get update
sudo apt-get install build-essential ca-certificates curl git libssl-dev openssl pkg-config util-linux
```

Set up PostgreSQL separately if you want the authenticated API and dashboard. The CPU CLI works with a local project directory.

## Install from a source package

Verify the SHA-256 manifest against a copy obtained from a trusted release channel. From the directory containing the archive and manifest:

```bash
sha256sum --check paracore-*.tar.gz.sha256
tar -xzf paracore-*.tar.gz
cd paracore-*/
sha256sum --check --strict SOURCE_MANIFEST.sha256
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
paracore hardware
paracore-manage doctor
```

You can run the same installer in a clean Git checkout. To create a source package from that checkout, run `./scripts/package.sh`. The output directory is `dist/` by default. Identical commits produce identical source archives under normal and restrictive umasks: file modes are normalized to 644 or 755 using Git's executable bits, directory modes to 755, ownership to 0:0, timestamps to the commit time, and gzip timestamps are omitted. This is source archive reproducibility; it does not assert bitwise equality of native binaries built with different compilers or systems.

Archives contain the Git source inventory, `RELEASE` with the exact commit, and a per-file `SOURCE_MANIFEST.sha256`. Historical `audit/` and `remediation/` records are retained in Git and excluded from source archives by `.gitattributes`. Generated files and operator workspaces are excluded; packaging rejects common credential filenames, model weights, managed-data directories, symlinks and submodules. Filename checks complement source review; they cannot detect every secret stored under an arbitrary name. Checksums detect changed bytes; obtain the archive checksum through a trusted release channel to establish authenticity. The installer verifies the per-file manifest when present, while continuing to accept older packages without one.

For independent verification in a clean checkout, run `scripts/test-package.sh "$PWD"`. It clones the committed revision, compares archive bytes under umasks 022, 077 and 000, checks the exact inventory, file modes, checksums and rejection of tampered or unsafe inputs. To verify a build from an extracted archive, run `scripts/test-install.sh "$PWD"` after the manifest check. This uses temporary installation paths, runs the installed CPU training, deterministic checkpoint recovery, evaluation, exports and inference, then tests upgrade failure, activation, rollback and data-preserving uninstall. It needs the documented build dependencies and network access for locked dependencies.

The managed release root remains `${XDG_DATA_HOME:-$HOME/.local/share}/local-ai` so upgrades reuse existing installations. Launchers go in `$HOME/.local/bin`; both `paracore` and the legacy `local-ai` command are installed. Set `PARACORE_INSTALL_ROOT` or `PARACORE_BIN_DIR` before installation to use other locations. Existing `LOCAL_AI_INSTALL_ROOT` and `LOCAL_AI_BIN_DIR` settings remain accepted. The CLI uses `PARACORE_TOKEN_FILE`, `PARACORE_PYTHON` and `PARACORE_DASHBOARD`; their previous `LOCAL_AI_*` names remain supported. Use a dedicated install root and store project data and credentials outside it. For a CPU CLI and worker installation without Node.js, use `./scripts/install.sh install --without-dashboard`.

## Serve the API and dashboard

Ask your PostgreSQL administrator to provision a database and role for the API. For a local Debian or Ubuntu PostgreSQL instance with peer authentication, create a role named for your Linux account and a database owned by it:

For an existing deployment, keep its configured `DATABASE_URL`, workspace, configuration directory and token file. The `paracore` database and commands below are for a fresh setup.

```bash
sudo -u postgres createuser -- "$USER"
sudo -u postgres createdb --owner="$USER" paracore
export DATABASE_URL="postgresql:///paracore?host=/var/run/postgresql&user=$USER"
```

Create your workspace and a private API token file:

```bash
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/local-ai"
workspace="${XDG_DATA_HOME:-$HOME/.local/share}/local-ai-projects"
mkdir -p -- "$workspace"
(
    umask 077
    mkdir -p -- "$config_dir"
    set -o noclobber
    openssl rand -hex 32 > "$config_dir/api-token"
)
paracore serve --workspace "$workspace" --token-file "$config_dir/api-token"
```

The launcher selects the installed Python worker and dashboard. The API binds to `127.0.0.1:8020` by default. Open `http://127.0.0.1:8020/` and supply the generated token to the dashboard. Preserve the token file on upgrade.

## Upgrade, roll back and remove

Download and verify a newer source package. Run its `scripts/install.sh` using the same install root and launcher directory. The installer builds and validates the next version before switching the active release. Running processes retain their version-specific worker paths. Restart the API to use the upgraded release. Back up PostgreSQL and project data before you start an upgraded server with existing state.

Run `paracore-manage rollback` to switch to the preceding installed build, then restart running services. Rolling back to a pre-Paracore release removes the new command aliases; use `local-ai` and `local-ai-manage` while that release is active. A software rollback preserves PostgreSQL state. If a release includes an incompatible migration, restore the database backup separately.

Stop running jobs and the API, then run `paracore-manage uninstall`. This removes the managed launchers and releases and preserves project data, configuration, database state and caches. Any build toolchains you installed are still available to other applications.
