#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Build and verify a ready-built `quickmetal` archive + `.meta.json` build receipt
# conforming to the locked `#1641` release contract.
#
# Usage:
#   scripts/package-quickmetal.sh [--out-dir <dir>] [darwin-arm64-metal]
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
cd "$repo_root"
# shellcheck source=scripts/package-lib.sh
source "$script_dir/package-lib.sh"

zig="${ZIG:-zig}"
out_dir="$repo_root/zig-out/packages"
target="darwin-arm64-metal"
target_set=0

usage() {
  echo "usage: scripts/package-quickmetal.sh [--out-dir <dir>] [darwin-arm64-metal]" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      [[ $# -ge 2 && -n "$2" ]] || usage
      out_dir="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    -*)
      echo "package-quickmetal: unknown option: $1" >&2
      usage
      ;;
    *)
      [[ "$target_set" -eq 0 ]] || usage
      target="$1"
      target_set=1
      shift
      ;;
  esac
done

case "$target" in
  darwin-arm64-metal)
    if [[ "$(uname -s)-$(uname -m)" != "Darwin-arm64" ]]; then
      echo "package-quickmetal: darwin-arm64-metal requires a Darwin-arm64 host (got $(uname -s)-$(uname -m))" >&2
      exit 2
    fi
    macos_min="27.2"
    triple="aarch64-macos.${macos_min}"
    ;;
  *)
    echo "package-quickmetal: unsupported target '$target' (expected darwin-arm64-metal)" >&2
    exit 2
    ;;
esac

manifest_path="packages/backends/quickmetal/quickpack.yaml"
[[ -f "$manifest_path" ]] || { echo "package-quickmetal: missing $manifest_path" >&2; exit 1; }
version="$(awk '/^  version: / {print $2; exit}' "$manifest_path")"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "package-quickmetal: invalid version '$version' in $manifest_path" >&2
  exit 1
}

# Read declared `entrypoints.metal.library` from `quickpack.yaml` and expand `{ext}` -> `.dylib`.
lib_template="$(awk '
  /^entrypoints:/ { in_ep=1; next }
  in_ep && /^[^[:space:]]/ { in_ep=0 }
  in_ep && /^  metal:/ { in_metal=1; next }
  in_metal && /^  [^[:space:]]/ { in_metal=0 }
  in_metal && /^    library:/ { print $2; exit }
' "$manifest_path")"
[[ -n "$lib_template" ]] || {
  echo "package-quickmetal: missing entrypoints.metal.library in $manifest_path" >&2
  exit 1
}
lib_rel="${lib_template//\{ext\}/.dylib}"
if [[ "$lib_rel" == /* ]] || qs_pkg_has_dotdot_segment "$lib_rel" || [[ "$lib_rel" != *.dylib ]]; then
  echo "package-quickmetal: invalid expanded library path '$lib_rel' from $manifest_path" >&2
  exit 1
fi
lib_basename="$(basename "$lib_rel")"
expected_id="@rpath/${lib_basename}"

abi_header="include/quicksilver_backend.h"
[[ -f "$abi_header" ]] || { echo "package-quickmetal: missing $abi_header" >&2; exit 1; }
backend_abi="$(awk '/^#define[[:space:]]+QS_BACKEND_ABI_VERSION[[:space:]]+/ { gsub(/u$/, "", $3); print $3; exit }' "$abi_header")"
[[ "$backend_abi" =~ ^[0-9]+$ ]] || {
  echo "package-quickmetal: could not parse QS_BACKEND_ABI_VERSION from $abi_header (got '$backend_abi')" >&2
  exit 1
}

for req_file in LICENSE THIRD-PARTY-MLX.txt packages/backends/quickmetal/NOTICE; do
  [[ -f "$req_file" ]] || { echo "package-quickmetal: missing required license/notice file: $req_file" >&2; exit 1; }
done

zig_ver="$("$zig" version)"
[[ -n "$zig_ver" ]] || {
  echo "package-quickmetal: '$zig version' returned empty output" >&2
  exit 1
}

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
stage="$(mktemp -d "$out_dir/.build-quickmetal.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

build_out="$stage/build-out"
"$zig" build quickmetal \
  -Doptimize=ReleaseFast \
  -Dprecompile-metal=true \
  "-Dtarget=$triple" \
  --prefix "$build_out"

built_dylib="$build_out/lib/${lib_basename}"
[[ -f "$built_dylib" ]] || {
  echo "package-quickmetal: build did not produce $built_dylib" >&2
  exit 1
}

pkg_root="$stage/pkg"
staged_dylib="$pkg_root/$lib_rel"
mkdir -p "$(dirname "$staged_dylib")"
cp "$manifest_path" "$pkg_root/quickpack.yaml"
cp LICENSE "$pkg_root/LICENSE"
cp packages/backends/quickmetal/NOTICE "$pkg_root/NOTICE"
cp THIRD-PARTY-MLX.txt "$pkg_root/THIRD-PARTY-MLX.txt"
cp "$built_dylib" "$staged_dylib"
chmod 0644 "$pkg_root/quickpack.yaml" "$pkg_root/LICENSE" "$pkg_root/NOTICE" "$pkg_root/THIRD-PARTY-MLX.txt"
chmod 0755 "$staged_dylib"

# 1. Verify Mach-O 64-bit arm64 MH_DYLIB header.
qs_pkg_verify_binary_header package-quickmetal "$staged_dylib" darwin-arm64-dylib

# 2. Normalize LC_ID_DYLIB to @rpath/<lib>.dylib and ensure valid ad-hoc signature (D1).
current_id="$(otool -D "$staged_dylib" | sed -n '2p' | awk '{print $1}')"
if [[ "$current_id" != "$expected_id" ]]; then
  install_name_tool -id "$expected_id" "$staged_dylib"
  codesign --force --sign - "$staged_dylib"
fi

# 3. Verify LC_ID_DYLIB, system-only otool -L (no `..`), minos == 27.2, LC_RPATH, LC_CODE_SIGNATURE.
qs_pkg_verify_macho_dylib_hygiene package-quickmetal quickmetal "$staged_dylib" "$expected_id" eq "$macos_min"

# 3b. Verify embedded AOT Metal kernel archives (`MTLB`) exist and match macos_min (27.2) so
#     dylib minos, .meta.json min_os, and embedded kernel archives cannot drift.
python3 - "$staged_dylib" "$macos_min" <<'PY'
import struct, sys

dylib_path, want_os = sys.argv[1], sys.argv[2]
parts = want_os.split(".")
if len(parts) < 2:
    print(f"package-quickmetal: invalid macos_min '{want_os}'", file=sys.stderr)
    sys.exit(1)
want_maj, want_min = int(parts[0]), int(parts[1])

data = open(dylib_path, "rb").read()
n = len(data)
found = 0
mismatches = []
pos = 0
while True:
    idx = data.find(b"MTLB", pos)
    if idx < 0:
        break
    pos = idx + 4
    if idx + 88 > n:
        continue
    ver_hi = struct.unpack_from("<H", data, idx + 4)[0]
    file_maj = ver_hi & 0x7fff
    plat_byte = data[idx + 11]
    arch64 = (plat_byte >> 7) & 1
    platform = plat_byte & 0x7f
    plat_maj, plat_min = struct.unpack_from("<HH", data, idx + 12)
    file_sz, fn_off, fn_sz = struct.unpack_from("<QQQ", data, idx + 16)
    # Match genuine macOS 64-bit MTLB headers (FunctionListOffset == 0x58, bounded FileSize).
    if file_maj < 1 or arch64 != 1 or platform != 1 or fn_off != 88:
        continue
    if file_sz < 88 or idx + file_sz > n or fn_off + fn_sz > file_sz:
        continue
    found += 1
    if (plat_maj, plat_min) != (want_maj, want_min):
        mismatches.append(f"{plat_maj}.{plat_min}")

if found == 0:
    print(
        f"package-quickmetal: {dylib_path} contains 0 embedded AOT MTLB kernel archives (expected >= 1 at macOS {want_os})",
        file=sys.stderr,
    )
    sys.exit(1)
if mismatches:
    uniq = sorted(set(mismatches))
    print(
        f"package-quickmetal: embedded AOT MTLB kernel archive platform version mismatch: found {uniq}, expected {want_os}",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"quickmetal: verified {found} embedded AOT MTLB kernel archive(s) at macOS {want_os}")
PY

# 4. Pack deterministic flat-root tarball (`quickmetal-<ver>-darwin-arm64-metal.tar.gz`).
archive="quickmetal-${version}-${target}.tar.gz"
qs_pkg_pack_deterministic_tar_gz package-quickmetal "$pkg_root" "$stage/$archive"

# 5. Extract and verify exact file list + byte-exact round-trip (zero missing, zero extra, zero symlinks).
extracted="$stage/extracted"
mkdir -p "$extracted"
tar -xzf "$stage/$archive" -C "$extracted"
qs_pkg_verify_extracted_exact package-quickmetal "$pkg_root" "$extracted" \
  LICENSE NOTICE THIRD-PARTY-MLX.txt quickpack.yaml "$lib_rel"

# 6. Zero-Zig, zero-Xcode, zero-Python standalone C dlopen + qs_backend_plugin_init_v3 smoke test.
# Compiled on the packaging host against libSystem only, then executed under
# `env -i PATH=/usr/bin:/bin HOME=<empty> DEVELOPER_DIR=/nonexistent`.
cat > "$stage/dlopen_smoke.c" <<'EOF'
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*init_v3_fn)(void*, uint32_t, uint32_t*, uint32_t*);

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: dlopen_smoke <dylib> <expected_abi>\n");
        return 2;
    }
    const char* dylib_path = argv[1];
    unsigned long want_abi = strtoul(argv[2], NULL, 10);

    void* handle = dlopen(dylib_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "package-quickmetal: dlopen(%s) failed: %s\n", dylib_path, dlerror());
        return 1;
    }
    init_v3_fn init_fn = (init_v3_fn)dlsym(handle, "qs_backend_plugin_init_v3");
    if (!init_fn) {
        fprintf(stderr, "package-quickmetal: missing qs_backend_plugin_init_v3: %s\n", dlerror());
        dlclose(handle);
        return 1;
    }

    uint8_t small_buf[8];
    uint32_t written = 0;
    uint32_t abi_ver = 0;
    memset(small_buf, 0, sizeof(small_buf));
    if (init_fn(small_buf, (uint32_t)sizeof(small_buf), &written, &abi_ver) == 0) {
        fprintf(stderr, "package-quickmetal: qs_backend_plugin_init_v3 unexpectedly accepted 8-byte buffer\n");
        dlclose(handle);
        return 1;
    }

    uint8_t vt_buf[4096];
    memset(vt_buf, 0, sizeof(vt_buf));
    written = 0;
    abi_ver = 0;
    int rc = init_fn(vt_buf, (uint32_t)sizeof(vt_buf), &written, &abi_ver);
    if (rc != 0) {
        fprintf(stderr, "package-quickmetal: qs_backend_plugin_init_v3 failed with rc=%d\n", rc);
        dlclose(handle);
        return 1;
    }
    if (abi_ver != (uint32_t)want_abi) {
        fprintf(stderr, "package-quickmetal: qs_backend_plugin_init_v3 reported abi=%u, expected %lu\n", abi_ver, want_abi);
        dlclose(handle);
        return 1;
    }
    if (written < 104u || written > (uint32_t)sizeof(vt_buf)) {
        fprintf(stderr, "package-quickmetal: invalid vtable written size %u\n", written);
        dlclose(handle);
        return 1;
    }
    uint32_t struct_size = 0;
    memcpy(&struct_size, vt_buf, sizeof(struct_size));
    uint8_t kind = vt_buf[4];
    if (struct_size != written) {
        fprintf(stderr, "package-quickmetal: QsBackendVTable.struct_size=%u != written=%u\n", struct_size, written);
        dlclose(handle);
        return 1;
    }
    if (kind != 0u) {
        fprintf(stderr, "package-quickmetal: QsBackendVTable.kind=%u, expected 0 (QS_BACKEND_METAL)\n", (unsigned)kind);
        dlclose(handle);
        return 1;
    }
    printf("quickmetal: zero-Zig/zero-Xcode dlopen smoke PASS (abi=%u, kind=%u, vtable_bytes=%u)\n",
           abi_ver, (unsigned)kind, written);
    dlclose(handle);
    return 0;
}
EOF

/usr/bin/cc -O2 -target "arm64-apple-macos${macos_min}" -o "$stage/dlopen_smoke" "$stage/dlopen_smoke.c"
empty_home="$stage/empty-home"
mkdir -p "$empty_home"
env -i \
  PATH=/usr/bin:/bin \
  HOME="$empty_home" \
  DEVELOPER_DIR=/nonexistent \
  "$stage/dlopen_smoke" "$extracted/$lib_rel" "$backend_abi"

# 7. Emit canonical .meta.json build receipt and .sha256 checksum sidecar.
metal_ver=""
if [[ -x scripts/ci/fetch-pinned.sh ]]; then
  if pinned_rec="$(/bin/bash scripts/ci/fetch-pinned.sh --verify-only metal-toolchain 2>/dev/null)"; then
    metal_ver="$(awk -F'\t' '{print $4}' <<< "$pinned_rec")"
  fi
fi

python3 - \
  "$stage/$archive" \
  "$extracted/$lib_rel" \
  "$stage/${archive}.meta.json" \
  "$archive" \
  "$lib_rel" \
  "$macos_min" \
  "$backend_abi" \
  "$zig_ver" \
  "$triple" \
  "$metal_ver" <<'PY'
import hashlib, json, sys

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

(
    archive_path,
    dylib_path,
    meta_path,
    archive_name,
    lib_rel,
    min_os,
    backend_abi,
    zig_ver,
    triple,
    metal_ver,
) = sys.argv[1:11]
archive_sha = sha256_file(archive_path)
dylib_sha = sha256_file(dylib_path)

toolchain = {
    "zig": zig_ver,
    "target": triple,
}
if metal_ver:
    toolchain["metal_compiler"] = metal_ver

meta = {
    "name": archive_name,
    "sha256": archive_sha,
    "os": "macos",
    "arch": "arm64",
    "min_os": min_os,
    "backend": "metal",
    "min_metal": "3.2",
    "abi": {
        "backend_abi": int(backend_abi),
    },
    "binaries": [
        {
            "path": lib_rel,
            "sha256": dylib_sha,
        }
    ],
    "toolchain": toolchain,
}

with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY

qs_pkg_write_sha256_sidecar "$stage" "$archive"

mv "$stage/$archive" "$out_dir/$archive"
mv "$stage/${archive}.sha256" "$out_dir/${archive}.sha256"
mv "$stage/${archive}.meta.json" "$out_dir/${archive}.meta.json"
echo "quickmetal: wrote $out_dir/$archive (+ .sha256, .meta.json)"
