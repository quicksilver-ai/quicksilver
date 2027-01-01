#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of the release assembly & pre-publish validation of quickpack (tag qpk-v*) and
# quickserve (tag qsrv-v*), and of which tag belongs to which package.
# `rehearse-publish` in `.github/workflows/release-qpk.yml` calls it, rehearses the publish with the
# files and uploads them. `scripts/publish-qpk-release.sh` signs and publishes those same files.
#
# --publish-args gets the arguments for `qpk publish`, one per line: the package, the source archive
# of quickpack and every asset. `qpk publish` packs the source of quickserve itself: the folder without
# the packages that it names. The qpk that publishes is the one in the qpk archives of the same run: they are in
# --dist for quickpack and in --qpk-dist for quickserve.
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/release-lib.sh
source "$script_dir/release-lib.sh"

usage() {
  cat >&2 <<'EOF'
usage:
  scripts/prepare-qpk-release.sh \
    --dist <dir> \
    --native-json <file> \
    --bin-dir <dir> \
    [--package <quickpack|quickserve>] \
    [--qpk-dist <dir>] \
    [--publish-args <file>] \
    [--tag <qpk-vX.Y.Z|qsrv-vX.Y.Z>] \
    [--host-target <linux-x86_64|linux-arm64|darwin-arm64>] \
    [--summary <file>]

  scripts/prepare-qpk-release.sh --print-package --tag <qpk-vX.Y.Z|qsrv-vX.Y.Z>
EOF
  exit 2
}

print_package=0
dist=""
native_json=""
bin_dir=""
explicit_tag=""
host_target="linux-x86_64"
summary_file=""
package=""
qpk_dist=""
publish_args_file=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --print-package) print_package=1; shift ;;
    --dist) dist="${2:-}"; shift 2 ;;
    --native-json) native_json="${2:-}"; shift 2 ;;
    --bin-dir) bin_dir="${2:-}"; shift 2 ;;
    --package) package="${2:-}"; shift 2 ;;
    --qpk-dist) qpk_dist="${2:-}"; shift 2 ;;
    --publish-args) publish_args_file="${2:-}"; shift 2 ;;
    --tag) explicit_tag="${2:-}"; shift 2 ;;
    --host-target) host_target="${2:-}"; shift 2 ;;
    --summary) summary_file="${2:-}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "prepare-qpk-release: unknown argument: $1" >&2; usage ;;
  esac
done

sha256_file() {
  qs_release_sha256_file "$1"
}

sha256_stdin() {
  qs_release_sha256_stdin
}

version_of() {
  local ver
  ver=$(awk '/^  version: / {print $2; exit}' "packages/$1/quickpack.yaml")
  [[ "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
    echo "prepare-qpk-release: invalid version '$ver' in packages/$1/quickpack.yaml" >&2
    return 1
  }
  echo "$ver"
}

# `qpk publish` reads the same field.
tag_prefix_of() {
  local prefix
  prefix=$(awk '/^  tag_prefix: / {print $2; exit}' "packages/$1/quickpack.yaml")
  [[ -n "$prefix" ]] || { echo "prepare-qpk-release: no tag_prefix in packages/$1/quickpack.yaml" >&2; return 1; }
  echo "$prefix"
}

# The tag says which package it releases. Without a tag (a rehearsal), --package does.
qpk_prefix=$(tag_prefix_of quickpack)
qsrv_prefix=$(tag_prefix_of quickserve)
case "$explicit_tag" in
  "") tag_package="${package:-quickpack}" ;;
  "$qpk_prefix"-v*) tag_package=quickpack ;;
  "$qsrv_prefix"-v*) tag_package=quickserve ;;
  *) echo "prepare-qpk-release: tag '$explicit_tag' belongs to no package that this script releases" >&2; exit 1 ;;
esac
package="${package:-$tag_package}"
[[ "$package" == "$tag_package" ]] || {
  echo "prepare-qpk-release: tag '$explicit_tag' releases $tag_package, not $package" >&2
  exit 1
}
case "$package" in
  quickpack) prefix=$qpk_prefix ;;
  quickserve) prefix=$qsrv_prefix ;;
  *) echo "prepare-qpk-release: unknown package '$package'" >&2; exit 1 ;;
esac
version=$(version_of "$package")
tag="$prefix-v$version"
if [[ -n "$explicit_tag" && "$explicit_tag" != "$tag" ]]; then
  echo "prepare-qpk-release: tag '$explicit_tag' disagrees with packages/$package/quickpack.yaml version '$version'" >&2
  exit 1
fi
if [[ "$print_package" -eq 1 ]]; then
  [[ -n "$explicit_tag" ]] || usage
  echo "$package"
  exit 0
fi
qpk_ver=$(version_of quickpack)
qpk_dist="${qpk_dist:-$dist}"

[[ -n "$dist" && -n "$native_json" && -n "$bin_dir" ]] || usage
[[ -d "$dist" ]] || { echo "prepare-qpk-release: missing dist dir: $dist" >&2; exit 1; }
[[ -f "$native_json" ]] || { echo "prepare-qpk-release: missing native.json: $native_json" >&2; exit 1; }

device_ver=$(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)
[[ "$device_ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "prepare-qpk-release: invalid quickdevice/quickpack.yaml version: '$device_ver'" >&2
  exit 1
}

release_keys=$(qs_release_keys prepare-qpk-release)

source_archive="$package-$version-source.tar.gz"
archives=("$prefix-$version-darwin-arm64.tar.gz" "$prefix-$version-linux-arm64.tar.gz" "$prefix-$version-linux-x86_64.tar.gz")
# Nothing else may be in the folder, above all no archive of another package.
own_files=("${archives[@]}" provenance.json)
if [[ "$package" == quickpack ]]; then
  own_files+=("$source_archive" install-qpk.sh)
else
  own_files+=("${archives[@]/%/.meta.json}")
fi
for path in "$dist"/*; do
  name="${path##*/}"
  case " ${own_files[*]} " in *" $name "*) continue ;; esac
  echo "prepare-qpk-release: '$name' does not belong to a release of $package" >&2
  exit 1
done

other_assets=(provenance.json)
expected_tarballs=("${archives[@]}")
if [[ "$package" == quickpack ]]; then
  scripts/qpk-source-archive.sh "$dist/$source_archive"
  expected_tarballs+=("$source_archive")
  git show HEAD:scripts/install-qpk.sh > "$dist/install-qpk.sh"
  chmod 0755 "$dist/install-qpk.sh"
  other_assets+=(install-qpk.sh)
  native=$(cat "$native_json")
else
  # package-qsrv.sh writes a receipt beside each archive. `qpk publish` reads it for the platform.
  # The digests checked here go into provenance.json. The receipts in --native-json are about the qpk archives.
  native=$(python3 - "$dist" "${archives[@]}" <<'PY'
import hashlib
import json
import pathlib
import sys

dist = pathlib.Path(sys.argv[1])
native = {}
for name in sys.argv[2:]:
    try:
        meta = json.loads((dist / f"{name}.meta.json").read_text())
        digest = hashlib.sha256((dist / name).read_bytes()).hexdigest()
    except FileNotFoundError as err:
        sys.exit(f"prepare-qpk-release: missing {err.filename}")
    os_label = {"macos": "darwin", "linux": "linux"}.get(meta["os"])
    if meta["name"] != name or meta["sha256"] != digest or not name.endswith(f"-{os_label}-{meta['arch']}.tar.gz"):
        sys.exit(f"prepare-qpk-release: {name}.meta.json does not describe {name}")
    native[f"{os_label}-{meta['arch']}"] = {"archive_sha256": digest}
print(json.dumps(native, sort_keys=True))
PY
)
fi

repo_slug="${GITHUB_REPOSITORY:-quicksilver-ai/quicksilver}"
commit_sha=$(git rev-parse HEAD)
if [[ -n "${GITHUB_SERVER_URL:-}" && -n "${GITHUB_RUN_ID:-}" && -n "${GITHUB_RUN_ATTEMPT:-}" ]]; then
  run_url="$GITHUB_SERVER_URL/$repo_slug/actions/runs/$GITHUB_RUN_ID/attempts/$GITHUB_RUN_ATTEMPT"
else
  run_url="local-dry-run"
fi

jq -n --argjson native "$native" \
  --arg repository "$repo_slug" \
  --arg tag "$tag" \
  --arg commit "$commit_sha" \
  --arg quickdevice "$device_ver" \
  --arg run "$run_url" \
  '{$repository,$tag,$commit,$quickdevice,$run,zig:"0.17.1",$native}' > "$dist/provenance.json"
jq -e '.repository and .tag and .commit and .quickdevice and .zig == "0.17.1" and .native' "$dist/provenance.json" >/dev/null

for name in "${expected_tarballs[@]}"; do
  path="$dist/$name"
  [[ -s "$path" ]] || { echo "prepare-qpk-release: missing or empty archive: $path" >&2; exit 1; }
  tar -tzf "$path" >/dev/null || { echo "prepare-qpk-release: corrupt archive: $path" >&2; exit 1; }
done
for name in "${other_assets[@]}"; do
  [[ -s "$dist/$name" ]] || { echo "prepare-qpk-release: missing $name" >&2; exit 1; }
done

mkdir -p "$bin_dir"
host_archive="$qpk_dist/qpk-$qpk_ver-$host_target.tar.gz"
[[ -s "$host_archive" ]] || { echo "prepare-qpk-release: missing host archive: $host_archive" >&2; exit 1; }
tar -xzf "$host_archive" -C "$bin_dir"
[[ -x "$bin_dir/qpk" ]] || { echo "prepare-qpk-release: extracted qpk binary missing or not executable in $bin_dir" >&2; exit 1; }
got_ver=$("$bin_dir/qpk" --version 2>&1)
if ! grep -Fq "qpk $qpk_ver" <<<"$got_ver"; then
  echo "prepare-qpk-release: extracted qpk --version ('$got_ver') disagrees with version '$qpk_ver'" >&2
  exit 1
fi
if [[ "$got_ver" == *"[test-key]"* ]]; then
  echo "prepare-qpk-release: refusing test-key qpk build ('$got_ver')" >&2
  exit 1
fi
while IFS= read -r key; do
  # The key is one string in the program: qpk builds the text of release-keys.pub in.
  grep -aFq "${key#* }" "$bin_dir/qpk" || {
    echo "prepare-qpk-release: the packaged qpk does not have the release key '$key' built in" >&2
    exit 1
  }
done <<< "$release_keys"

summary_assets=("${expected_tarballs[@]}" "${other_assets[@]}")

if [[ -n "$publish_args_file" ]]; then
  {
    printf '%s\n' --package "$package"
    if [[ "$package" == quickpack ]]; then printf '%s\n' --source-archive "$dist/$source_archive"; fi
    for name in "${archives[@]}" "${other_assets[@]}"; do printf '%s\n' --asset "$dist/$name"; done
  } > "$publish_args_file"
fi

if [[ -n "$summary_file" ]]; then
  qs_release_write_summary_table \
    "Release assembly of $package ($tag @ \`${commit_sha:0:12}\`)" \
    "$dist" \
    "$summary_file" \
    "${summary_assets[@]}"
fi

echo "prepare-qpk-release: verified $tag (${#summary_assets[@]} assets, commit ${commit_sha:0:12})"
