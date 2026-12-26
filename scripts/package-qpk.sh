#!/usr/bin/env bash
# Build one staged archive. Cross builds still need target-host smoke checks.
set -euo pipefail
script_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$script_dir/.."
# shellcheck source=scripts/package-lib.sh
source "$script_dir/package-lib.sh"
zig=${ZIG:-zig}
target=${1:?expected darwin-arm64, linux-arm64 or linux-x86_64}
macos_min="15.0"
case "$target" in
  darwin-arm64) [[ "$(uname -s)-$(uname -m)" == Darwin-arm64 ]] || exit 2
    triple="aarch64-macos.${macos_min}" ;;
  linux-arm64) triple=aarch64-linux-gnu ;;
  linux-x86_64) triple=x86_64-linux-gnu ;;
  *) echo "Unsupported target $target" >&2; exit 2 ;;
esac
version=$(awk '/^  version: / {print $2; exit}' packages/quickpack/quickpack.yaml)
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "package-qpk: invalid version '$version' in packages/quickpack/quickpack.yaml" >&2
  exit 1
}
out="$PWD/zig-out/packages"
mkdir -p "$out"
stage=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf "$stage"' EXIT
args=(qpk quickdevice -Doptimize=ReleaseFast "-Dtarget=$triple" --prefix "$stage")
"$zig" build "${args[@]}"
archive="qpk-$version-$target.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$stage/$archive" -C "$stage/bin" qpk quickdevice
mkdir "$stage/extracted"
tar -xzf "$stage/$archive" -C "$stage/extracted"
for cli in qpk quickdevice; do
  cmp "$stage/bin/$cli" "$stage/extracted/$cli"
  qs_pkg_verify_binary_header package-qpk "$stage/extracted/$cli" "$target"
done
if [[ "$(uname -s)-$(uname -m)" == Darwin-arm64 && "$target" == darwin-arm64 ]] ||
   [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 && "$target" == linux-x86_64 ]] ||
   [[ "$(uname -s)-$(uname -m)" == Linux-aarch64 && "$target" == linux-arm64 ]]; then
  if [[ "$target" == darwin-arm64 ]]; then
    for cli in qpk quickdevice; do
      qs_pkg_verify_macho_minos package-qpk "$cli" "$stage/extracted/$cli" eq "$macos_min"
    done
  fi
  qpk_ver=$("$stage/extracted/qpk" --version 2>&1)
  echo "$qpk_ver"
  [[ "$qpk_ver" == "qpk $version "* ]] || {
    echo "qpk --version mismatch: got '$qpk_ver', expected prefix 'qpk $version '" >&2
    exit 1
  }
  if [[ "$qpk_ver" == *"[test-key]"* ]]; then
    echo "package-qpk: refusing test-key qpk build: '$qpk_ver'" >&2
    exit 1
  fi
  "$stage/extracted/quickdevice" --version
  "$stage/extracted/quickdevice" probe --no-overlay --no-metal --json | python3 -m json.tool >/dev/null
fi
mv "$stage/$archive" "$out/$archive"
qs_pkg_write_sha256_sidecar "$out" "$archive"
