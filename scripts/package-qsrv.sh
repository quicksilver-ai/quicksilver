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
[[ -f "$manifest_path" ]] || { echo "package-qsrv: missing $manifest_path" >&2; exit 1; }
[[ -f LICENSE ]] || { echo "package-qsrv: missing root LICENSE" >&2; exit 1; }
[[ -f "$notices_path" ]] || { echo "package-qsrv: missing $notices_path (required for compiled-in mlx-serve code)" >&2; exit 1; }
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
bin_rel="$(awk '/^bin:/ {in_bin=1; next} in_bin && /^[^ ]/ {in_bin=0} in_bin && /^  qsrv:[[:space:]]*/ {print $2; exit}' "$manifest_path")"
[[ "$bin_rel" == "zig-out/bin/qsrv" ]] || {
  echo "package-qsrv: expected bin.qsrv: zig-out/bin/qsrv in $manifest_path (got '${bin_rel:-missing}')" >&2
  exit 1
}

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
cp "$built_bin" "$pkg_root/zig-out/bin/qsrv"
chmod 0644 "$pkg_root/quickpack.yaml" "$pkg_root/LICENSE" "$pkg_root/THIRD_PARTY_NOTICES.md"
chmod 0755 "$pkg_root/zig-out/bin/qsrv"

staged_bin="$pkg_root/zig-out/bin/qsrv"

verify_binary_header() {
  local bin="$1" tgt="$2" raw=""
  raw="$(od -An -tx1 -N 20 -- "$bin")"
  raw="${raw//$'\n'/ }"
  local -a b=()
  read -r -a b <<< "$raw"
  if [[ "${#b[@]}" -lt 20 ]]; then
    echo "package-qsrv: $bin is too small for a $tgt executable (${#b[@]} bytes)" >&2
    return 1
  fi
  case "$tgt" in
    darwin-arm64)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}" == "cffaedfe" ]] &&
         [[ "${b[4]}${b[5]}${b[6]}${b[7]}" == "0c000001" ]] &&
         [[ "${b[12]}${b[13]}${b[14]}${b[15]}" == "02000000" ]]; then
        echo "qsrv: Mach-O 64-bit arm64 MH_EXECUTE"
        return 0
      fi
      ;;
    linux-arm64)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}${b[4]}${b[5]}" == "7f454c460201" ]] &&
         [[ "${b[18]}${b[19]}" == "b700" ]]; then
        echo "qsrv: ELF 64-bit LSB aarch64"
        return 0
      fi
      ;;
    linux-x86_64)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}${b[4]}${b[5]}" == "7f454c460201" ]] &&
         [[ "${b[18]}${b[19]}" == "3e00" ]]; then
        echo "qsrv: ELF 64-bit LSB x86_64"
        return 0
      fi
      ;;
  esac
  echo "package-qsrv: $bin header does not match expected $tgt executable (bytes: ${b[*]})" >&2
  return 1
}

verify_binary_header "$staged_bin" "$target"

if [[ "$target" == "darwin-arm64" ]]; then
  # Verify system-only otool -L dependencies, minos <= 15.0, and LC_CODE_SIGNATURE (D1).
  bad_deps=0
  while IFS= read -r dep_line; do
    dep="${dep_line%% (*}"
    dep="$(printf '%s' "$dep" | awk '{$1=$1; print}')"
    [[ -z "$dep" ]] && continue
    case "$dep" in
      /usr/lib/*|/System/Library/Frameworks/*) ;;
      *)
        echo "package-qsrv: forbidden non-system dylib dependency: $dep" >&2
        bad_deps=1
        ;;
    esac
  done < <(otool -L "$staged_bin" | tail -n +2)
  [[ "$bad_deps" -eq 0 ]] || exit 1
  echo "qsrv: otool -L clean (system libs/frameworks only)"

  otool_l_out="$(otool -l "$staged_bin")"
  minos="$(awk '/cmd LC_BUILD_VERSION/,/ntools/ { if ($1 == "minos") { print $2; exit } }' <<< "$otool_l_out")"
  if [[ -z "$minos" ]] || [[ ! "$minos" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]]; then
    echo "package-qsrv: invalid or missing LC_BUILD_VERSION minos '${minos:-missing}'" >&2
    exit 1
  fi
  python3 - "$minos" "$macos_min" <<'PY'
import sys
def parse_ver(s: str) -> tuple[int, ...]:
    parts = [int(p) for p in s.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)
if parse_ver(sys.argv[1]) > parse_ver(sys.argv[2]):
    print(f"package-qsrv: LC_BUILD_VERSION minos is '{sys.argv[1]}', exceeds min_os '{sys.argv[2]}'", file=sys.stderr)
    sys.exit(1)
PY
  echo "qsrv: minos $minos (<= $macos_min)"

  if ! grep -Fq "cmd LC_CODE_SIGNATURE" <<< "$otool_l_out"; then
    codesign --force --sign - "$staged_bin"
    otool_l_out="$(otool -l "$staged_bin")"
  fi
  if ! grep -Fq "cmd LC_CODE_SIGNATURE" <<< "$otool_l_out"; then
    echo "package-qsrv: missing LC_CODE_SIGNATURE load command" >&2
    exit 1
  fi
  codesign --verify --strict "$staged_bin"
  echo "qsrv: LC_CODE_SIGNATURE verified (ad-hoc D1)"
fi

# Pack deterministic flat-root tarball (`qsrv-<ver>-<target>.tar.gz`).
archive="qsrv-${version}-${target}.tar.gz"
python3 - "$pkg_root" "$stage/$archive" <<'PY'
import gzip, os, sys, tarfile

pkg_root = sys.argv[1]
out_path = sys.argv[2]

entries = []
for dirpath, dirnames, filenames in os.walk(pkg_root):
    dirnames.sort()
    filenames.sort()
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        if os.path.islink(full) or not os.path.isfile(full):
            print(f"package-qsrv: refusing non-regular staged file: {full}", file=sys.stderr)
            sys.exit(1)
        rel = os.path.relpath(full, pkg_root).replace(os.sep, "/")
        entries.append((rel, full))

entries.sort(key=lambda x: x[0])

with open(out_path, "wb") as raw_f:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
        with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for rel, full in entries:
                ti = tarfile.TarInfo(name=rel)
                st = os.stat(full)
                ti.size = st.st_size
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                ti.mode = 0o755 if rel == "zig-out/bin/qsrv" else 0o644
                with open(full, "rb") as src:
                    tf.addfile(ti, src)
PY

# Verify byte-exact round-trip extraction.
extracted="$stage/extracted"
mkdir -p "$extracted"
tar -xzf "$stage/$archive" -C "$extracted"
for rel in LICENSE THIRD_PARTY_NOTICES.md quickpack.yaml zig-out/bin/qsrv; do
  [[ -f "$extracted/$rel" && ! -L "$extracted/$rel" ]] || {
    echo "package-qsrv: extracted archive missing regular file: $rel" >&2
    exit 1
  }
  cmp "$pkg_root/$rel" "$extracted/$rel"
done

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

(
  cd "$stage"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$archive" > "${archive}.sha256"
  else
    shasum -a 256 "$archive" > "${archive}.sha256"
  fi
)

mv "$stage/$archive" "$out_dir/$archive"
mv "$stage/${archive}.sha256" "$out_dir/${archive}.sha256"
mv "$stage/${archive}.meta.json" "$out_dir/${archive}.meta.json"
echo "qsrv: wrote $out_dir/$archive (+ .sha256, .meta.json)"
