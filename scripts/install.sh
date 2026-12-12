#!/usr/bin/env bash
set -euo pipefail

fail() {
    printf '%s\n' "paracore install: $*" >&2
    exit 1
}

usage() {
    cat <<'USAGE'
Usage: scripts/install.sh [install [--without-dashboard] | doctor | rollback | uninstall]
       paracore-manage [doctor | rollback | uninstall]
       local-ai-manage [doctor | rollback | uninstall] (legacy alias)

Set PARACORE_INSTALL_ROOT and PARACORE_BIN_DIR to override the installed paths.
The legacy LOCAL_AI_INSTALL_ROOT and LOCAL_AI_BIN_DIR names are also accepted.
Install or upgrade from a clean source checkout or an extracted release archive.
USAGE
}

invoked_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
script_path=$(realpath -e -- "${BASH_SOURCE[0]}")
source_root=$(dirname -- "$(dirname -- "$script_path")")
if [[ ${script_path##*/} == manage ]]; then
    release_dir=$(dirname -- "$script_path")
    root_default=$(dirname -- "$(dirname -- "$release_dir")")
    bin_default=$invoked_dir
    action=${1:-doctor}
    [[ $action != install ]] || fail "use scripts/install.sh from a source checkout or release archive"
else
    # Keep the established install root so upgrades reuse managed releases.
    root_default="${XDG_DATA_HOME:-$HOME/.local/share}/local-ai"
    bin_default="$HOME/.local/bin"
    action=${1:-install}
fi

if (( $# > 0 )); then
    shift
fi
dashboard=yes
if [[ $action == install && ${1:-} == --without-dashboard ]]; then
    dashboard=no
    shift
fi
if (( $# > 0 )); then
    usage >&2
    exit 2
fi

case $action in
    -h|--help) usage; exit 0 ;;
    install|doctor|rollback|uninstall) ;;
    *) usage >&2; exit 2 ;;
esac

case "$(uname -s)/$(uname -m)" in
    Linux/x86_64|Linux/aarch64) ;;
    *) fail "Linux x86-64 or ARM64 is required" ;;
esac

root=$(realpath -m -- "${PARACORE_INSTALL_ROOT:-${LOCAL_AI_INSTALL_ROOT:-$root_default}}")
bin_dir=$(realpath -m -- "${PARACORE_BIN_DIR:-${LOCAL_AI_BIN_DIR:-$bin_default}}")
marker="$root/.local-ai-layout"
launcher="$root/active/current/launch"
manager="$root/active/current/manage"
stage=
pending_release=
revision=
umask 077

cleanup() {
    if [[ -n $stage ]]; then
        rm -rf -- "$stage"
    fi
    if [[ -n $pending_release && $(realpath -m -- "$root/active/current") != "$pending_release" ]]; then
        rm -rf -- "$pending_release"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

trusted_directory() {
    local mode
    [[ -d $1 && ! -L $1 && -O $1 ]] || return 1
    mode=$(stat -c '%a' -- "$1") || return 1
    (( (8#$mode & 0022) == 0 ))
}

validate_layout() {
    trusted_directory "$root" || fail "installation root is missing or writable by another user"
    [[ -f $marker && ! -L $marker &&
        $(<"$marker") == local-ai-install-v1 ]] || fail "unrecognized installation root $root"
    if ! trusted_directory "$root/releases" || ! trusted_directory "$root/activations"; then
        fail "invalid release directories under $root"
    fi
}

lock_layout() {
    command -v flock >/dev/null || fail "flock from util-linux is required"
    if [[ $action == install ]]; then
        mkdir -p -- "$root" "$bin_dir"
    fi
    trusted_directory "$root" || fail "installation root is missing or writable by another user"
    [[ ! -L $root/.install.lock ]] || fail "invalid installation lock"
    if [[ -e $root/.install.lock ]]; then
        [[ -f $root/.install.lock && -O $root/.install.lock ]] || fail "invalid installation lock"
    fi
    exec {lock_fd}<>"$root/.install.lock"
    flock -x "$lock_fd"
    if [[ $action == install && ! -e $marker && ! -L $marker ]]; then
        local existing
        existing=$(find "$root" -mindepth 1 -maxdepth 1 \
            ! -name .install.lock ! -name releases ! -name activations -print -quit)
        [[ -z $existing ]] || fail "installation root contains existing files: $root"
        local dir
        for dir in "$root/releases" "$root/activations"; do
            if [[ -e $dir || -L $dir ]]; then
                [[ -d $dir && ! -L $dir && -z $(find "$dir" -mindepth 1 -print -quit) ]] ||
                    fail "installation root contains existing files: $dir"
            fi
        done
        mkdir -p -- "$root/releases" "$root/activations"
        printf '%s\n' local-ai-install-v1 > "$marker"
    fi
    validate_layout
}

release_path() {
    local name=$1
    local path
    path=$(realpath -e -- "$root/active/$name") || return 1
    [[ ${path%/*} == "$root/releases" && -f $path/.complete && ! -L $path/.complete ]] || return 1
    printf '%s\n' "$path"
}

activate() {
    local next=$1 previous=$2 activation
    activation=$(mktemp -d -- "$root/activations/state.XXXXXX")
    ln -s -- "../../releases/${next##*/}" "$activation/current"
    if [[ -n $previous ]]; then
        ln -s -- "../../releases/${previous##*/}" "$activation/previous"
    fi
    ln -s -- "activations/${activation##*/}" "$activation/active"
    mv -Tf -- "$activation/active" "$root/active"
}

check_bin_link() {
    local path=$1 destination=$2
    if [[ -e $path || -L $path ]]; then
        [[ -L $path && $(readlink -- "$path") == "$destination" ]] ||
            fail "existing executable belongs to another installation: $path"
    fi
}

managed_release() {
    [[ -d $1 && ! -L $1 && -f $1/.managed && ! -L $1/.managed &&
        $(<"$1/.managed") == local-ai-release-v1 ]]
}

clean_incomplete_builds() {
    local path
    for path in "$root/".build.*; do
        if [[ -d $path && ! -L $path && -f $path/.managed && ! -L $path/.managed &&
            $(<"$path/.managed") == local-ai-build-v1 ]]; then
            rm -rf -- "$path"
        fi
    done
    for path in "$root/releases/"*; do
        if managed_release "$path" && [[ ! -e $path/.complete ]]; then
            rm -rf -- "$path"
        fi
    done
}

ensure_bin_link() {
    local path=$1 destination=$2
    check_bin_link "$path" "$destination"
    if [[ ! -L $path ]]; then
        ln -sT -- "$destination" "$path"
    fi
}

validate_worker() {
    "$1/venv/bin/python" -c '
import local_ai_worker
import torch

if torch.version.cuda is not None or torch.version.hip is not None:
    raise SystemExit("Expected a CPU-only PyTorch build")
if (torch.arange(5).square().sum().item() != 30):
    raise SystemExit("CPU tensor calculation failed")
print(f"Python worker verified with PyTorch {torch.__version__}")
'
}

doctor() {
    local current
    printf 'Host: %s %s (%s)\n' "$(uname -s)" "$(uname -m)" "$(getconf GNU_LIBC_VERSION)"
    printf 'Install root: %s\nLauncher directory: %s\n' "$root" "$bin_dir"
    current=$(release_path current 2>/dev/null) || current=
    if [[ -n $current ]]; then
        validate_layout
        printf 'Active build: %s\n' "$(<"$current/.complete")"
        validate_worker "$current"
        local runtime="$current/bin/paracore"
        [[ -x $runtime ]] || runtime="$current/bin/local-ai"
        "$runtime" hardware
        return
    fi
    local dependency path missing=0
    for dependency in rustup cargo uv cc git node npm flock; do
        if path=$(command -v "$dependency"); then
            printf '%s: %s\n' "$dependency" "$path"
        else
            printf '%s: missing\n' "$dependency"
            if [[ $dependency != node && $dependency != npm && $dependency != git ]]; then
                missing=1
            fi
        fi
    done
    return "$missing"
}

stage_source() {
    if [[ -d $source_root/.git || -f $source_root/.git ]]; then
        command -v git >/dev/null || fail "Git is required to install a source checkout"
        [[ -z $(git -C "$source_root" status --porcelain) ]] ||
            fail "commit source changes before installation or use a release archive"
        revision=$(git -C "$source_root" rev-parse HEAD)
        mkdir -- "$stage/source"
        git -C "$source_root" archive "$revision" | tar -x -C "$stage/source"
    else
        [[ -f $source_root/RELEASE ]] || fail "source requires Git metadata or a RELEASE file"
        revision=$(<"$source_root/RELEASE")
        if [[ -e $source_root/SOURCE_MANIFEST.sha256 ]]; then
            [[ -f $source_root/SOURCE_MANIFEST.sha256 && ! -L $source_root/SOURCE_MANIFEST.sha256 ]] ||
                fail "invalid source integrity manifest"
            (cd -- "$source_root" && sha256sum --check --strict --quiet SOURCE_MANIFEST.sha256) ||
                fail "source integrity verification failed"
        fi
        mkdir -- "$stage/source"
        local item
        for item in Cargo.toml Cargo.lock rust-toolchain.toml README.md pyproject.toml uv.lock crates python scripts; do
            cp -a -- "$source_root/$item" "$stage/source/"
        done
        for item in "$source_root"/LICENSE*; do
            if [[ -f $item ]]; then
                cp -a -- "$item" "$stage/source/"
            fi
        done
        if [[ $dashboard == yes ]]; then
            cp -a -- "$source_root/dashboard" "$stage/source/"
        fi
    fi
    [[ $revision =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]] || fail "invalid source revision"
}

install_release() {
    local dependency
    for dependency in rustup cargo uv cc; do
        command -v "$dependency" >/dev/null || fail "missing required command: $dependency"
    done
    if [[ $dashboard == yes ]]; then
        command -v npm >/dev/null || fail "npm is required to build the dashboard"
        node -e 'const [major, minor] = process.versions.node.split(".").map(Number);
                 if (!(major >= 24 || (major === 22 && minor >= 13))) process.exit(1)' ||
            fail "the dashboard requires Node.js 22.13+ in the 22 series or Node.js 24+"
    fi

    lock_layout
    trusted_directory "$bin_dir" || fail "launcher directory is writable by another user"
    clean_incomplete_builds
    check_bin_link "$bin_dir/paracore" "$launcher"
    check_bin_link "$bin_dir/paracore-manage" "$manager"
    check_bin_link "$bin_dir/local-ai" "$launcher"
    check_bin_link "$bin_dir/local-ai-manage" "$manager"
    stage=$(mktemp -d -- "$root/.build.XXXXXX")
    printf '%s\n' local-ai-build-v1 > "$stage/.managed"
    local build_source current build_key target_dir
    stage_source
    build_source="$stage/source"
    target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-$stage/target}")
    current=$(release_path current 2>/dev/null) || current=
    build_key="$revision dashboard=$dashboard"
    if [[ -n $current && $(<"$current/.complete") == "$build_key" ]]; then
        ensure_bin_link "$bin_dir/paracore" "$launcher"
        ensure_bin_link "$bin_dir/paracore-manage" "$manager"
        ensure_bin_link "$bin_dir/local-ai" "$launcher"
        ensure_bin_link "$bin_dir/local-ai-manage" "$manager"
        printf 'Paracore is already installed at %s\n' "$bin_dir/paracore"
        return
    fi

    pending_release=$(mktemp -d -- "$root/releases/$revision.XXXXXX")
    printf '%s\n' local-ai-release-v1 > "$pending_release/.managed"
    (
        cd -- "$build_source"
        unset RUSTUP_TOOLCHAIN
        rustup toolchain install --profile minimal --component rustfmt --component clippy
        cargo build --release --locked --package paracore --target-dir "$target_dir"
        UV_PROJECT_ENVIRONMENT="$pending_release/venv" uv sync --locked --no-dev --no-editable --python 3.12
    )
    install -D -m 0755 -- "$target_dir/release/paracore" "$pending_release/bin/paracore"
    install -m 0755 -- "$build_source/scripts/paracore-launch.sh" "$pending_release/launch"
    install -m 0755 -- "$build_source/scripts/install.sh" "$pending_release/manage"

    if [[ $dashboard == yes ]]; then
        (
            cd -- "$build_source/dashboard"
            npm ci --engine-strict
            npm run build
        )
        cp -a -- "$build_source/dashboard/dist" "$pending_release/dashboard"
        [[ -f $pending_release/dashboard/index.html ]] || fail "dashboard build did not produce an entry point"
    fi

    validate_worker "$pending_release"
    "$pending_release/bin/paracore" hardware >/dev/null
    printf '%s\n' "$build_key" > "$pending_release/.complete"
    ensure_bin_link "$bin_dir/paracore" "$launcher"
    ensure_bin_link "$bin_dir/paracore-manage" "$manager"
    ensure_bin_link "$bin_dir/local-ai" "$launcher"
    ensure_bin_link "$bin_dir/local-ai-manage" "$manager"
    activate "$pending_release" "$current"
    pending_release=
    printf 'Installed %s at %s\n' "$revision" "$bin_dir/paracore"
}

rollback() {
    lock_layout
    local current previous
    current=$(release_path current) || fail "no active release"
    previous=$(release_path previous) || fail "no previous release"
    activate "$previous" "$current"
    if [[ ! -x $previous/bin/paracore ]]; then
        local path
        for path in "$bin_dir/paracore" "$bin_dir/paracore-manage"; do
            if [[ -L $path ]]; then
                case "$(readlink -- "$path")" in
                    "$launcher"|"$manager") rm -- "$path" ;;
                esac
            fi
        done
        printf 'Previous build uses the legacy local-ai command names.\n'
    fi
    printf 'Activated previous build %s\n' "$(<"$previous/.complete")"
}

uninstall() {
    lock_layout
    if [[ -e $bin_dir ]]; then
        trusted_directory "$bin_dir" || fail "launcher directory is writable by another user"
    fi
    clean_incomplete_builds
    local path
    for path in "$bin_dir/paracore" "$bin_dir/paracore-manage" \
        "$bin_dir/local-ai" "$bin_dir/local-ai-manage"; do
        if [[ -L $path ]]; then
            case "$(readlink -- "$path")" in
                "$launcher"|"$manager") rm -- "$path" ;;
            esac
        fi
    done
    if [[ -L $root/active ]]; then
        rm -- "$root/active"
    fi
    for path in "$root/releases/"*; do
        if managed_release "$path"; then
            rm -rf -- "$path"
        fi
    done
    for path in "$root/activations/"state.*; do
        if [[ -d $path && ! -L $path ]]; then
            rm -f -- "$path/current" "$path/previous" "$path/active"
            if [[ -z $(find "$path" -mindepth 1 -print -quit) ]]; then
                rmdir -- "$path"
            fi
        fi
    done
    printf 'Removed Paracore executables and managed releases. Project and database storage kept.\n'
}

case $action in
    install) install_release ;;
    doctor) doctor ;;
    rollback) rollback ;;
    uninstall) uninstall ;;
esac
