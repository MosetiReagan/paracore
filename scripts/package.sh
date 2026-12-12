#!/usr/bin/env bash
set -euo pipefail

# Extraction and generated metadata must not inherit the caller's umask or locale.
umask 022
export LC_ALL=C
unset TAR_OPTIONS GZIP

root=$(dirname -- "$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")")
output_dir=${1:-"$root/dist"}
if (( $# > 1 )); then
    printf '%s\n' 'Usage: scripts/package.sh [output-directory]' >&2
    exit 2
fi
if [[ -n $(git -C "$root" status --porcelain) ]]; then
    printf '%s\n' 'Commit source changes before packaging a release.' >&2
    exit 1
fi
revision=$(git -C "$root" rev-parse HEAD)
timestamp=$(git -C "$root" show -s --format=%ct "$revision")
package="paracore-$revision"

# A source release never needs links, submodules, credentials or managed data.
# Refuse accidental tracked inputs before extracting anything. Audit/remediation
# evidence is retained in Git and intentionally omitted by .gitattributes.
while IFS= read -r -d '' entry; do
    mode=${entry%% *}
    path=${entry#*$'\t'}
    case "$path" in
        audit/*|remediation/*) continue ;;
    esac
    [[ $mode == 100644 || $mode == 100755 ]] || {
        printf 'Unsupported source entry mode %s: %s\n' "$mode" "$path" >&2
        exit 1
    }
    case "/$path/" in
        */.git/*|*/.venv/*|*/.ssh/*|*/.aws/*|*/.kube/*|*/.cache/*|*/node_modules/*|*/target/*|*/dist/*|*/workspace/*|*/artifacts/*|*/__pycache__/*)
            printf 'Generated or managed data cannot be released: %s\n' "$path" >&2
            exit 1 ;;
    esac
    case "${path##*/}" in
        .env|.env.*|.netrc|.pypirc|.npmrc|id_rsa|id_ed25519|api-token|credentials|*.pem|*.key|*.p12|*.safetensors|*.gguf|*.pt|*.pth)
            printf 'Credential or model artifact cannot be released: %s\n' "$path" >&2
            exit 1 ;;
    esac
    case "$path" in
        RELEASE|SOURCE_MANIFEST.sha256)
            printf 'Reserved release metadata path is tracked: %s\n' "$path" >&2
            exit 1 ;;
    esac
done < <(git -C "$root" ls-tree -r -z "$revision")
mkdir -p -- "$output_dir"
output_dir=$(realpath -e -- "$output_dir")
stage=$(mktemp -d -- "$output_dir/.package.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT

git -C "$root" -c tar.umask=000 archive --prefix="$package/" "$revision" -- \
    ':(exclude)audit' ':(exclude)remediation' | tar -x -C "$stage"
# Local Git attributes can omit or substitute files even with a clean checkout.
# Check every source blob before describing the export as a complete release.
while IFS= read -r -d '' entry; do
    path=${entry#*$'\t'}
    case "$path" in
        audit/*|remediation/*) continue ;;
    esac
    metadata=${entry%%$'\t'*}
    expected=${metadata##* }
    if [[ ! -f $stage/$package/$path || -L $stage/$package/$path ]] ||
        [[ $(git -C "$root" hash-object --no-filters -- "$stage/$package/$path") != "$expected" ]]; then
        printf 'Git archive omitted or changed a source file: %s\n' "$path" >&2
        exit 1
    fi
done < <(git -C "$root" ls-tree -r -z "$revision")
printf '%s\n' "$revision" > "$stage/$package/RELEASE"
(
    cd -- "$stage/$package"
    find . -type f -print0 | sort -z | xargs -0 sha256sum > "$stage/source-manifest"
    mv -- "$stage/source-manifest" SOURCE_MANIFEST.sha256
)
tar --format=gnu --sort=name --mtime="@$timestamp" --owner=0 --group=0 --numeric-owner \
    --mode='u=rwX,go=rX' \
    -C "$stage" -cf - "$package" | gzip -n -6 > "$stage/$package.tar.gz"
(
    cd -- "$stage"
    sha256sum "$package.tar.gz" > "$package.tar.gz.sha256"
)
mv -- "$stage/$package.tar.gz" "$stage/$package.tar.gz.sha256" "$output_dir/"
printf '%s\n' "$output_dir/$package.tar.gz"
