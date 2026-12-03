# Install Local AI on Linux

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
sha256sum --check local-ai-*.tar.gz.sha256
tar -xzf local-ai-*.tar.gz
cd local-ai-*/
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
local-ai hardware
local-ai-manage doctor
```

You can run the same installer in a clean Git checkout. To create a source package from that checkout, run `./scripts/package.sh`. The output directory is `dist/` by default. Identical commits produce identical source archives.

The default install root is `${XDG_DATA_HOME:-$HOME/.local/share}/local-ai`. Launchers go in `$HOME/.local/bin`. Set `LOCAL_AI_INSTALL_ROOT` or `LOCAL_AI_BIN_DIR` before installation to use other locations. Use a dedicated install root and store project data and credentials outside it. For a CPU CLI and worker installation without Node.js, use `./scripts/install.sh install --without-dashboard`.

## Serve the API and dashboard

Ask your PostgreSQL administrator to provision a database and role for the API. For a local Debian or Ubuntu PostgreSQL instance with peer authentication, create a role named for your Linux account and a database owned by it:

```bash
sudo -u postgres createuser -- "$USER"
sudo -u postgres createdb --owner="$USER" local_ai
export DATABASE_URL="postgresql:///local_ai?host=/var/run/postgresql&user=$USER"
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
local-ai serve --workspace "$workspace" --token-file "$config_dir/api-token"
```

The launcher selects the installed Python worker and dashboard. The API binds to `127.0.0.1:8020` by default. Open `http://127.0.0.1:8020/` and supply the generated token to the dashboard. Preserve the token file on upgrade.

## Upgrade, roll back and remove

Download and verify a newer source package. Run its `scripts/install.sh` using the same install root and launcher directory. The installer builds and validates the next version before switching the active release. Running processes retain their version-specific worker paths. Restart the API to use the upgraded release. Back up PostgreSQL and project data before you start an upgraded server with existing state.

Run `local-ai-manage rollback` to switch to the preceding installed build, then restart running services. A software rollback preserves PostgreSQL state. If a release includes an incompatible migration, restore the database backup separately.

Stop running jobs and the API, then run `local-ai-manage uninstall`. This removes the managed launchers and releases and preserves project data, configuration, database state and caches. Any build toolchains you installed are still available to other applications.
