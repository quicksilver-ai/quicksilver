#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Build and verify a ready-built `qsrv` (`packages/quickserve`) archive + `.meta.json`
# build receipt conforming to the locked `#1641` release contract.
#
# Usage:
#   scripts/package-qsrv.sh [--out-dir <dir>] [--qpk <bin>] [darwin-arm64|linux-arm64|linux-x86_64]
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
# shellcheck source=scripts/package-lib.sh
source "$repo_root/scripts/package-lib.sh"

zig="${ZIG:-zig}"
out_dir="$repo_root/zig-out/packages"
qpk_bin=""
target=""

usage() {
  echo "usage: scripts/package-qsrv.sh [--out-dir <dir>] [--qpk <bin>] [darwin-arm64|linux-arm64|linux-x86_64]" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      [[ $# -ge 2 && -n "$2" ]] || usage
      out_dir="$2"
      shift 2
      ;;
    --qpk)
      [[ $# -ge 2 && -n "$2" ]] || usage
      qpk_bin="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    -*)
      echo "package-qsrv: unknown option: $1" >&2
      usage
      ;;
    *)
      [[ -z "$target" ]] || usage
      target="$1"
      shift
      ;;
  esac
done

host_key="$(uname -s)-$(uname -m)"
if [[ -z "$target" ]]; then
  case "$host_key" in
    Darwin-arm64) target="darwin-arm64" ;;
    Linux-aarch64) target="linux-arm64" ;;
    Linux-x86_64) target="linux-x86_64" ;;
    *)
      echo "package-qsrv: unsupported host '$host_key'" >&2
      exit 2
      ;;
  esac
fi

macos_min="15.0"
case "$target" in
  darwin-arm64)
    if [[ "$host_key" != "Darwin-arm64" ]]; then
      echo "package-qsrv: darwin-arm64 requires a Darwin-arm64 host (got $host_key)" >&2
      exit 2
    fi
    os_name="macos"
    arch_name="arm64"
    triple="aarch64-macos.${macos_min}"
    ;;
  linux-arm64)
    os_name="linux"
    arch_name="arm64"
    triple="aarch64-linux-gnu"
    ;;
  linux-x86_64)
    os_name="linux"
    arch_name="x86_64"
    triple="x86_64-linux-gnu"
    ;;
  *)
    echo "package-qsrv: unsupported target '$target' (expected darwin-arm64, linux-arm64, or linux-x86_64)" >&2
    exit 2
    ;;
esac

manifest_path="packages/quickserve/quickpack.yaml"
notices_path="packages/quicktok/THIRD_PARTY_NOTICES.md"
quicktok_lock="packages/quicktok/quickpack.lock"
psf_path="packages/quickserve/src/bench_prompts/LICENSE-PSF.txt"
[[ -f "$manifest_path" ]] || { echo "package-qsrv: missing $manifest_path" >&2; exit 1; }
[[ -f LICENSE ]] || { echo "package-qsrv: missing root LICENSE" >&2; exit 1; }
[[ -f "$notices_path" ]] || { echo "package-qsrv: missing $notices_path (required for compiled-in mlx-serve code)" >&2; exit 1; }
[[ -f "$psf_path" ]] || { echo "package-qsrv: missing $psf_path (required for the CPython sources in the benchmark prompts)" >&2; exit 1; }
[[ -f "$quicktok_lock" ]] || { echo "package-qsrv: missing $quicktok_lock" >&2; exit 1; }

version="$(awk '/^  version: / {print $2; exit}' "$manifest_path")"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "package-qsrv: invalid version '$version' in $manifest_path" >&2
  exit 1
}
tag_prefix="$(awk '/^  tag_prefix: / {print $2; exit}' "$manifest_path")"
[[ "$tag_prefix" == "qsrv" ]] || {
  echo "package-qsrv: expected tag_prefix: qsrv in $manifest_path (got '${tag_prefix:-missing}')" >&2
  exit 1
}
for cmd in qsrv qslv; do
  bin_rel="$(awk -v key="$cmd:" '/^bin:/ {in_bin=1; next} in_bin && /^[^ ]/ {in_bin=0} in_bin && $1 == key {print $2; exit}' "$manifest_path")"
  [[ "$bin_rel" == "zig-out/bin/qsrv" ]] || {
    echo "package-qsrv: expected bin.$cmd: zig-out/bin/qsrv in $manifest_path (got '${bin_rel:-missing}')" >&2
    exit 1
  }
done

# Always verify/materialize the pinned `mlx_serve_text` vendor adapter before building `qsrv`
# (`fetch-adapter.sh` runs `qpk install --frozen && qpk verify`, catching any stale or modified tree).
if [[ -z "$qpk_bin" ]]; then
  if [[ -x "$repo_root/zig-out/bin/qpk" ]]; then
    qpk_bin="$repo_root/zig-out/bin/qpk"
  else
    "$zig" build qpk -Dprecompile-metal=false
    qpk_bin="$repo_root/zig-out/bin/qpk"
  fi
fi
bash "$repo_root/scripts/quicktok/fetch-adapter.sh" "$qpk_bin"

mlx_serve_commit="$(awk '
  /^[[:space:]]*mlx_serve_text:[[:space:]]*$/ { in_m=1; next }
  in_m && /^[[:space:]]*commit:[[:space:]]*/ { gsub(/"/, "", $2); print $2; exit }
' "$quicktok_lock")"
if [[ ! "$mlx_serve_commit" =~ ^[0-9a-fA-F]{40}$ ]]; then
  echo "package-qsrv: failed to parse 40-char mlx_serve_text commit from $quicktok_lock (got '${mlx_serve_commit:-empty}')" >&2
  exit 1
fi

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
stage="$(mktemp -d "$out_dir/.build-qsrv.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

build_out="$stage/build-out"
"$zig" build qsrv \
  -Doptimize=ReleaseFast \
  -Dprecompile-metal=false \
  "-Dtarget=$triple" \
  --prefix "$build_out"

built_bin="$build_out/bin/qsrv"
[[ -f "$built_bin" ]] || {
  echo "package-qsrv: build did not produce $built_bin" >&2
  exit 1
}

pkg_root="$stage/pkg"
mkdir -p "$pkg_root/zig-out/bin"
cp "$manifest_path" "$pkg_root/quickpack.yaml"
cp LICENSE "$pkg_root/LICENSE"
cp "$notices_path" "$pkg_root/THIRD_PARTY_NOTICES.md"
cp "$psf_path" "$pkg_root/LICENSE-PSF.txt"
cp "$built_bin" "$pkg_root/zig-out/bin/qsrv"
chmod 0644 "$pkg_root/quickpack.yaml" "$pkg_root/LICENSE" "$pkg_root/LICENSE-PSF.txt" "$pkg_root/THIRD_PARTY_NOTICES.md"
chmod 0755 "$pkg_root/zig-out/bin/qsrv"

staged_bin="$pkg_root/zig-out/bin/qsrv"

header_target="$target"
if [[ "$target" == "darwin-arm64" ]]; then
  header_target="darwin-arm64-execute"
fi
qs_pkg_verify_binary_header package-qsrv "$staged_bin" "$header_target"

if [[ "$target" == "darwin-arm64" ]]; then
  qs_pkg_verify_macho_exec_hygiene package-qsrv qsrv "$staged_bin" le "$macos_min"
fi

# Pack deterministic flat-root tarball (`qsrv-<ver>-<target>.tar.gz`).
archive="qsrv-${version}-${target}.tar.gz"
qs_pkg_pack_deterministic_tar_gz package-qsrv "$pkg_root" "$stage/$archive"

# Verify byte-exact round-trip extraction (exact file set, no extra files or symlinks).
extracted="$stage/extracted"
mkdir -p "$extracted"
tar -xzf "$stage/$archive" -C "$extracted"
qs_pkg_verify_extracted_exact package-qsrv "$pkg_root" "$extracted" \
  LICENSE LICENSE-PSF.txt THIRD_PARTY_NOTICES.md quickpack.yaml zig-out/bin/qsrv

# Zero-Zig, zero-Xcode, empty-HOME smoke test on matching native host.
if [[ "$host_key" == "Darwin-arm64" && "$target" == "darwin-arm64" ]] ||
   [[ "$host_key" == "Linux-x86_64" && "$target" == "linux-x86_64" ]] ||
   [[ "$host_key" == "Linux-aarch64" && "$target" == "linux-arm64" ]]; then
  empty_home="$stage/empty-home"
  mkdir -p "$empty_home"
  qsrv_ver="$(env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent "$extracted/zig-out/bin/qsrv" --version 2>&1)"
  echo "$qsrv_ver"
  if [[ "$qsrv_ver" != "qsrv $version ("*")" ]]; then
    echo "package-qsrv: qsrv --version mismatch: got '$qsrv_ver', expected 'qsrv $version (<commit>)'" >&2
    exit 1
  fi
  env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent "$extracted/zig-out/bin/qsrv" --help >/dev/null 2>&1
  echo "qsrv: zero-Zig/zero-Xcode empty-HOME smoke PASS"
fi

# Emit canonical .meta.json build receipt and .sha256 sidecar.
zig_ver="$("$zig" version 2>/dev/null || echo "unknown")"
python3 - \
  "$stage/$archive" \
  "$extracted/zig-out/bin/qsrv" \
  "$stage/${archive}.meta.json" \
  "$archive" \
  "$os_name" \
  "$arch_name" \
  "$macos_min" \
  "$zig_ver" \
  "$triple" \
  "$mlx_serve_commit" <<'PY'
import hashlib, json, sys

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

archive_path, bin_path, meta_path, archive_name, os_name, arch_name, macos_min, zig_ver, triple, mlx_commit = sys.argv[1:11]
archive_sha = sha256_file(archive_path)
bin_sha = sha256_file(bin_path)

toolchain = {
    "zig": zig_ver,
    "target": triple,
    "mlx_serve_text": mlx_commit,
}

meta = {
    "name": archive_name,
    "sha256": archive_sha,
    "os": os_name,
    "arch": arch_name,
    "binaries": [
        {
            "path": "zig-out/bin/qsrv",
            "sha256": bin_sha,
        }
    ],
    "toolchain": toolchain,
}
if os_name == "macos":
    meta["min_os"] = macos_min

with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY

qs_pkg_write_sha256_sidecar "$stage" "$archive"

mv "$stage/$archive" "$out_dir/$archive"
mv "$stage/${archive}.sha256" "$out_dir/${archive}.sha256"
mv "$stage/${archive}.meta.json" "$out_dir/${archive}.meta.json"
echo "qsrv: wrote $out_dir/$archive (+ .sha256, .meta.json)"
