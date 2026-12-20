#!/usr/bin/env bash
# Build one staged archive. Cross builds still need target-host smoke checks.
set -euo pipefail
cd "$(dirname "$0")/.."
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
verify_binary_header() {
  local bin="$1" target="$2" raw=""
  raw="$(od -An -tx1 -N 20 -- "$bin")"
  raw="${raw//$'\n'/ }"
  local -a b=()
  read -r -a b <<< "$raw"
  if [ "${#b[@]}" -lt 20 ]; then
    echo "package-qpk: $bin is too small for a $target executable (${#b[@]} bytes)" >&2
    return 1
  fi
  case "$target" in
    darwin-arm64)
      if [ "${b[0]}${b[1]}${b[2]}${b[3]}" = "cffaedfe" ] && [ "${b[4]}${b[5]}${b[6]}${b[7]}" = "0c000001" ]; then
        echo "$bin: Mach-O 64-bit arm64"
        return 0
      fi
      ;;
    linux-arm64)
      if [ "${b[0]}${b[1]}${b[2]}${b[3]}${b[4]}${b[5]}" = "7f454c460201" ] && [ "${b[18]}${b[19]}" = "b700" ]; then
        echo "$bin: ELF 64-bit LSB aarch64"
        return 0
      fi
      ;;
    linux-x86_64)
      if [ "${b[0]}${b[1]}${b[2]}${b[3]}${b[4]}${b[5]}" = "7f454c460201" ] && [ "${b[18]}${b[19]}" = "3e00" ]; then
        echo "$bin: ELF 64-bit LSB x86_64"
        return 0
      fi
      ;;
  esac
  echo "package-qpk: $bin header does not match expected $target executable (bytes: ${b[*]})" >&2
  return 1
}

for cli in qpk quickdevice; do
  cmp "$stage/bin/$cli" "$stage/extracted/$cli"
  verify_binary_header "$stage/extracted/$cli" "$target"
done
if [[ "$(uname -s)-$(uname -m)" == Darwin-arm64 && "$target" == darwin-arm64 ]] ||
   [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 && "$target" == linux-x86_64 ]] ||
   [[ "$(uname -s)-$(uname -m)" == Linux-aarch64 && "$target" == linux-arm64 ]]; then
  if [[ "$target" == darwin-arm64 ]]; then
    for cli in qpk quickdevice; do
      minos=$(otool -l "$stage/extracted/$cli" | awk '/cmd LC_BUILD_VERSION/,/ntools/ { if ($1 == "minos") { print $2; exit } }')
      if [[ "$minos" != "$macos_min" ]]; then
        echo "package-qpk: $cli minos is '${minos:-missing}', expected '$macos_min'" >&2
        exit 1
      fi
      echo "$cli: minos $minos"
    done
  fi
  qpk_ver=$("$stage/extracted/qpk" --version 2>&1)
  echo "$qpk_ver"
  [[ "$qpk_ver" == "qpk $version "* ]] || {
    echo "qpk --version mismatch: got '$qpk_ver', expected prefix 'qpk $version '" >&2
    exit 1
  }
  "$stage/extracted/quickdevice" --version
  "$stage/extracted/quickdevice" probe --no-overlay --no-metal --json | python3 -m json.tool >/dev/null
fi
mv "$stage/$archive" "$out/$archive"
(
  cd "$out"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$archive" > "$archive.sha256"
  else
    shasum -a 256 "$archive" > "$archive.sha256"
  fi
)
