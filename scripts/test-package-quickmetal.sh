#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Regression tests for scripts/package-quickmetal.sh (#1641):
# - unit mode (default): compiles tiny real arm64 Mach-O stub dylibs exporting
#   qs_backend_plugin_init_v3 and exercises happy path, determinism, LC_ID_DYLIB
#   normalization, locked .meta.json schema, standalone zero-Zig/zero-Xcode C
#   dlopen smoke, and fail-closed negative checks (non-system / `..` dylib dep,
#   minos > 15.0, missing LC_CODE_SIGNATURE, failing codesign --verify, bad
#   LC_ID_DYLIB, bad/good LC_RPATH parity with binary_inspect, wrong binary header,
#   ABI mismatch, wrong backend kind).
# - --native mode: runs real scripts/package-quickmetal.sh on Darwin-arm64.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

MODE="unit"
if [ "$#" -gt 0 ]; then
  if [ "$#" -eq 1 ] && [ "$1" = "--native" ]; then
    MODE="native"
  else
    echo "usage: scripts/ci/run-test scripts/test-package-quickmetal.sh [--native]" >&2
    exit 2
  fi
fi

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

HOST_KEY="$(uname -s)-$(uname -m)"
VERSION="$(awk '/^  version: / {print $2; exit}' "$ROOT/packages/backends/quickmetal/quickpack.yaml")"
BACKEND_ABI="$(awk '/^#define[[:space:]]+QS_BACKEND_ABI_VERSION[[:space:]]+/ { gsub(/u$/, "", $3); print $3; exit }' "$ROOT/packages/quicksilver-core/include/quicksilver_backend.h")"

if [ "$HOST_KEY" != "Darwin-arm64" ]; then
  if [ "$MODE" = "native" ]; then
    echo "SKIP test-package-quickmetal --native (requires Darwin-arm64, got $HOST_KEY)"
  else
    rc=0
    out="$(bash "$ROOT/scripts/package-quickmetal.sh" 2>&1)" || rc=$?
    if [ "$rc" -eq 2 ] && grep -Fq "requires a Darwin-arm64 host" <<< "$out"; then
      pass "L1 package-quickmetal.sh fails closed on non-Darwin host ($HOST_KEY)"
    else
      fail "L1 non-Darwin refusal" "rc=$rc out=$out"
    fi
  fi
elif [ "$MODE" = "native" ]; then
  TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-package-quickmetal.XXXXXX")"
  trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT
  OUT_DIR="$TMP/out"
  rc=0
  out="$(bash "$ROOT/scripts/package-quickmetal.sh" --out-dir "$OUT_DIR" darwin-arm64-metal 2>&1)" || rc=$?
  printf '%s\n' "$out"
  archive="$OUT_DIR/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz"
  if [ "$rc" -eq 0 ] && [ -f "$archive" ] && [ -f "${archive}.sha256" ] && [ -f "${archive}.meta.json" ]; then
    qs_run_python_block python3 - "$archive" "${archive}.meta.json" "$BACKEND_ABI" <<'PY'
import hashlib, json, sys, tarfile

archive, meta_path, want_abi = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(meta_path, "r", encoding="utf-8") as f:
    meta = json.load(f)

h = hashlib.sha256()
with open(archive, "rb") as f:
    for chunk in iter(lambda: f.read(65536), b""):
        h.update(chunk)
assert meta["sha256"] == h.hexdigest(), f"archive sha mismatch: {meta['sha256']} vs {h.hexdigest()}"
assert meta["os"] == "macos"
assert meta["arch"] == "arm64"
assert meta["min_os"] == "27.0"
assert meta["backend"] == "metal"
assert meta["min_metal"] == "3.2"
assert meta["abi"] == {"backend_abi": want_abi}
assert len(meta["binaries"]) == 1
assert meta["binaries"][0]["path"] == "zig-out/lib/libquickmetal.dylib"

with tarfile.open(archive, "r:gz") as tf:
    names = [m.name for m in tf.getmembers()]
    assert names == sorted(names)
    assert names == [
        "LICENSE",
        "NOTICE",
        "THIRD-PARTY-MLX.txt",
        "quickpack.yaml",
        "zig-out/lib/libquickmetal.dylib",
    ], f"unexpected archive layout: {names}"
    for m in tf.getmembers():
        assert m.isfile() and not m.issym() and not m.islnk()
    dylib_bytes = tf.extractfile("zig-out/lib/libquickmetal.dylib").read()
    assert hashlib.sha256(dylib_bytes).hexdigest() == meta["binaries"][0]["sha256"]
PY
    pass "N1 native package-quickmetal.sh built, verified Mach-O/LC_CODE_SIGNATURE/dlopen smoke, and matched locked #1641 schema"
  else
    fail "N1 native package-quickmetal.sh" "rc=$rc"
  fi
else
# Unit mode on Darwin-arm64: isolated sandbox + real compiled arm64 stub dylibs.
TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-package-quickmetal.XXXXXX")"
trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT
SANDBOX="$TMP/repo"
mkdir -p "$SANDBOX/scripts" "$SANDBOX/packages/backends/quickmetal" "$SANDBOX/packages/quicksilver-core/include"
cp "$ROOT/scripts/package-quickmetal.sh" "$SANDBOX/scripts/package-quickmetal.sh"
cp "$ROOT/scripts/package-lib.sh" "$SANDBOX/scripts/package-lib.sh"
chmod 755 "$SANDBOX/scripts/package-quickmetal.sh" "$SANDBOX/scripts/package-lib.sh"
cp "$ROOT/packages/backends/quickmetal/quickpack.yaml" "$SANDBOX/packages/backends/quickmetal/quickpack.yaml"
cp "$ROOT/packages/backends/quickmetal/NOTICE" "$SANDBOX/packages/backends/quickmetal/NOTICE"
cp "$ROOT/LICENSE" "$SANDBOX/LICENSE"
cp "$ROOT/THIRD-PARTY-MLX.txt" "$SANDBOX/THIRD-PARTY-MLX.txt"
cp "$ROOT/packages/quicksilver-core/include/quicksilver_backend.h" "$SANDBOX/packages/quicksilver-core/include/quicksilver_backend.h"
mkdir -p "$SANDBOX/packages/quicksilver-core/backend"
cp "$ROOT/packages/quicksilver-core/backend/math_mode.zig" "$SANDBOX/packages/quicksilver-core/backend/math_mode.zig"

FIXTURES="$TMP/fixtures"
mkdir -p "$FIXTURES"

# The real reader of the metallib format, as the packaging build installs it.
(cd "$ROOT" && zig build qs-kg-validate -Dprecompile-metal=false --prefix "$TMP/kg")

# A small valid macOS metallib: header (88 bytes), function count 1, one record with AIR version 2.9.
cat > "$FIXTURES/mtlb.h" <<'EOF'
#define MTLB_FIXTURE(name, major, minor, patch)                                                      \
    __attribute__((used)) static const uint8_t name[114] = {                                         \
        'M', 'T', 'L', 'B', 0x01, 0x80, 2, 0, 9, 0, 0, 0x81, major, 0, minor, patch,                 \
        [16] = 114, [24] = 88, [32] = 22, [88] = 1, [92] = 22, [96] = 'V', 'E', 'R', 'S', 8, 0,      \
        2, 0, 9, 0, 4, 0, 0, 0, 'E', 'N', 'D', 'T'}
EOF

cat > "$FIXTURES/stub_ok.c" <<EOF
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t struct_size;
    uint8_t kind;
    char name[64];
    char version[32];
    uint64_t pad[4];
} FakeBackendVTable;
#include "mtlb.h"
MTLB_FIXTURE(qs_test_mtlb_27_0, 27, 0, 0);
int qs_backend_plugin_init_v3(void* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi_version) {
    if (!out_vt || !out_written || !out_abi_version || out_cap < sizeof(FakeBackendVTable)) return -1;
    FakeBackendVTable vt;
    memset(&vt, 0, sizeof(vt));
    vt.struct_size = (uint32_t)sizeof(FakeBackendVTable);
    vt.kind = 0u; /* QS_BACKEND_METAL */
    memcpy(vt.name, "quickmetal", 11);
    memcpy(vt.version, "0.1.0", 6);
    memcpy(out_vt, &vt, sizeof(vt));
    *out_written = (uint32_t)sizeof(FakeBackendVTable);
    *out_abi_version = ${BACKEND_ABI}u;
    return (int)qs_test_mtlb_27_0[0] == 'M' ? 0 : -1;
}
EOF

cat > "$FIXTURES/stub_bad_mtlb.c" <<EOF
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t struct_size;
    uint8_t kind;
    char name[64];
    char version[32];
    uint64_t pad[4];
} FakeBackendVTable;
/* Mismatched macOS 26.2 MTLB header inside a 27.0 dylib. */
#include "mtlb.h"
MTLB_FIXTURE(qs_test_mtlb_26_2, 26, 2, 0);
int qs_backend_plugin_init_v3(void* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi_version) {
    if (!out_vt || !out_written || !out_abi_version || out_cap < sizeof(FakeBackendVTable)) return -1;
    FakeBackendVTable vt;
    memset(&vt, 0, sizeof(vt));
    vt.struct_size = (uint32_t)sizeof(FakeBackendVTable);
    vt.kind = 0u;
    memcpy(out_vt, &vt, sizeof(vt));
    *out_written = (uint32_t)sizeof(FakeBackendVTable);
    *out_abi_version = ${BACKEND_ABI}u;
    return (int)qs_test_mtlb_26_2[0] == 'M' ? 0 : -1;
}
EOF

cat > "$FIXTURES/stub_no_mtlb.c" <<EOF
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t struct_size;
    uint8_t kind;
    char name[64];
    char version[32];
    uint64_t pad[4];
} FakeBackendVTable;
int qs_backend_plugin_init_v3(void* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi_version) {
    if (!out_vt || !out_written || !out_abi_version || out_cap < sizeof(FakeBackendVTable)) return -1;
    FakeBackendVTable vt;
    memset(&vt, 0, sizeof(vt));
    vt.struct_size = (uint32_t)sizeof(FakeBackendVTable);
    vt.kind = 0u;
    memcpy(out_vt, &vt, sizeof(vt));
    *out_written = (uint32_t)sizeof(FakeBackendVTable);
    *out_abi_version = ${BACKEND_ABI}u;
    return 0;
}
EOF

cat > "$FIXTURES/stub_bad_abi.c" <<EOF
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t struct_size;
    uint8_t kind;
    char name[64];
    char version[32];
    uint64_t pad[4];
} FakeBackendVTable;
#include "mtlb.h"
MTLB_FIXTURE(qs_test_mtlb_27_0, 27, 0, 0);
int qs_backend_plugin_init_v3(void* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi_version) {
    if (!out_vt || !out_written || !out_abi_version || out_cap < sizeof(FakeBackendVTable)) return -1;
    FakeBackendVTable vt;
    memset(&vt, 0, sizeof(vt));
    vt.struct_size = (uint32_t)sizeof(FakeBackendVTable);
    vt.kind = 0u;
    memcpy(out_vt, &vt, sizeof(vt));
    *out_written = (uint32_t)sizeof(FakeBackendVTable);
    *out_abi_version = 7u;
    return (int)qs_test_mtlb_27_0[0] == 'M' ? 0 : -1;
}
EOF

cat > "$FIXTURES/stub_bad_kind.c" <<EOF
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t struct_size;
    uint8_t kind;
    char name[64];
    char version[32];
    uint64_t pad[4];
} FakeBackendVTable;
#include "mtlb.h"
MTLB_FIXTURE(qs_test_mtlb_27_0, 27, 0, 0);
int qs_backend_plugin_init_v3(void* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi_version) {
    if (!out_vt || !out_written || !out_abi_version || out_cap < sizeof(FakeBackendVTable)) return -1;
    FakeBackendVTable vt;
    memset(&vt, 0, sizeof(vt));
    vt.struct_size = (uint32_t)sizeof(FakeBackendVTable);
    vt.kind = 1u; /* QS_BACKEND_CUDA */
    memcpy(out_vt, &vt, sizeof(vt));
    *out_written = (uint32_t)sizeof(FakeBackendVTable);
    *out_abi_version = ${BACKEND_ABI}u;
    return (int)qs_test_mtlb_27_0[0] == 'M' ? 0 : -1;
}
EOF

/usr/bin/cc -dynamiclib -target arm64-apple-macos27.0 \
  -install_name @rpath/libquickmetal.dylib \
  -o "$FIXTURES/libquickmetal_ok.dylib" "$FIXTURES/stub_ok.c"
/usr/bin/cc -dynamiclib -target arm64-apple-macos27.0 \
  -install_name /tmp/leaked/build/libquickmetal.dylib \
  -o "$FIXTURES/libquickmetal_bad_id.dylib" "$FIXTURES/stub_ok.c"
/usr/bin/cc -dynamiclib -target arm64-apple-macos27.0 \
  -install_name @rpath/libquickmetal.dylib \
  -o "$FIXTURES/libquickmetal_bad_abi.dylib" "$FIXTURES/stub_bad_abi.c"
/usr/bin/cc -dynamiclib -target arm64-apple-macos27.0 \
  -install_name @rpath/libquickmetal.dylib \
  -o "$FIXTURES/libquickmetal_bad_kind.dylib" "$FIXTURES/stub_bad_kind.c"
/usr/bin/cc -dynamiclib -target arm64-apple-macos27.0 \
  -install_name @rpath/libquickmetal.dylib \
  -o "$FIXTURES/libquickmetal_bad_mtlb.dylib" "$FIXTURES/stub_bad_mtlb.c"
/usr/bin/cc -dynamiclib -target arm64-apple-macos27.0 \
  -install_name @rpath/libquickmetal.dylib \
  -o "$FIXTURES/libquickmetal_no_mtlb.dylib" "$FIXTURES/stub_no_mtlb.c"
sed 's/MTLB_FIXTURE(qs_test_mtlb_27_0, 27, 0, 0)/MTLB_FIXTURE(qs_test_mtlb_27_0, 27, 0, 1)/' \
  "$FIXTURES/stub_ok.c" > "$FIXTURES/stub_patch_mtlb.c"
/usr/bin/cc -dynamiclib -target arm64-apple-macos27.0 \
  -install_name @rpath/libquickmetal.dylib \
  -o "$FIXTURES/libquickmetal_patch_mtlb.dylib" "$FIXTURES/stub_patch_mtlb.c"

qs_run_python_block python3 - "$FIXTURES" <<'PY'
import pathlib, sys
d = pathlib.Path(sys.argv[1])
elf = bytearray(64)
elf[0:6] = b"\x7fELF\x02\x01"
elf[18:20] = b"\xb7\x00"
(d / "libquickmetal_elf.dylib").write_bytes(elf)
PY

FAKE_ZIG="$TMP/fake-zig"
export FAKE_ZIG_KG_VALIDATE="$TMP/kg/bin/qs-kg-validate"
cat > "$FAKE_ZIG" <<'SH'
#!/bin/sh
set -eu
if [ "${1:-}" = "version" ]; then
  echo "0.17.1-mock"
  exit 0
fi
if [ -n "${FAKE_ZIG_ARGS_LOG:-}" ]; then
  printf '%s\n' "$@" > "$FAKE_ZIG_ARGS_LOG"
fi
prefix=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--prefix" ]; then
    prefix="$2"
    shift 2
  else
    shift
  fi
done
mkdir -p "$prefix/lib" "$prefix/bin"
cp "$FAKE_ZIG_KG_VALIDATE" "$prefix/bin/qs-kg-validate"
cp "$FAKE_ZIG_DYLIB" "$prefix/lib/libquickmetal.dylib"
chmod 755 "$prefix/lib/libquickmetal.dylib"
SH
chmod 755 "$FAKE_ZIG"

# Q1: happy path + determinism + exact locked .meta.json schema + args verification.
OUT1="$TMP/out1"
OUT2="$TMP/out2"
ARGS_LOG="$TMP/zig-args.txt"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" FAKE_ZIG_ARGS_LOG="$ARGS_LOG" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT1" darwin-arm64-metal 2>&1)" || rc=$?
rc2=0
ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT2" darwin-arm64-metal >/dev/null 2>&1 || rc2=$?

arc1="$OUT1/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz"
arc2="$OUT2/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz"
if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] \
   && cmp "$arc1" "$arc2" \
   && grep -Fqx -- "-Dtarget=aarch64-macos.27.0" "$ARGS_LOG" \
   && grep -Fqx -- "-Dprecompile-metal=true" "$ARGS_LOG" \
   && grep -Fq "verified 1 embedded AOT MTLB kernel archive(s) at macOS 27.0" <<< "$out" \
   && grep -Fq "zero-Zig/zero-Xcode dlopen smoke PASS (abi=${BACKEND_ABI}, kind=0," <<< "$out"; then
  qs_run_python_block python3 - "$arc1" "${arc1}.meta.json" "$BACKEND_ABI" <<'PY'
import hashlib, json, sys, tarfile
arc, meta_p, want_abi = sys.argv[1], sys.argv[2], int(sys.argv[3])
meta = json.loads(open(meta_p, "r", encoding="utf-8").read())
allowed_top = {"name", "sha256", "os", "arch", "min_os", "backend", "min_metal", "abi", "binaries", "toolchain"}
assert set(meta.keys()) == allowed_top, f"unexpected keys: {set(meta.keys())}"
assert meta["os"] == "macos" and meta["arch"] == "arm64"
assert meta["min_os"] == "27.0" and meta["backend"] == "metal" and meta["min_metal"] == "3.2"
assert meta["abi"] == {"backend_abi": want_abi}
assert len(meta["binaries"]) == 1 and meta["binaries"][0]["path"] == "zig-out/lib/libquickmetal.dylib"
with tarfile.open(arc, "r:gz") as tf:
    names = [m.name for m in tf.getmembers()]
    assert names == ["LICENSE", "NOTICE", "THIRD-PARTY-MLX.txt", "quickpack.yaml", "zig-out/lib/libquickmetal.dylib"]
    dylib_sha = hashlib.sha256(tf.extractfile("zig-out/lib/libquickmetal.dylib").read()).hexdigest()
    assert dylib_sha == meta["binaries"][0]["sha256"]
PY
  pass "Q1 happy path: deterministic archive, exact #1641 .meta.json schema, and standalone C zero-Xcode dlopen smoke"
else
  fail "Q1 happy path" "rc=$rc rc2=$rc2 out=$out"
fi

# Q2: leaked LC_ID_DYLIB is normalized to @rpath/libquickmetal.dylib and re-signed ad-hoc.
OUT_NORM="$TMP/out-norm"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_bad_id.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_NORM" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -eq 0 ] && grep -Fq "LC_ID_DYLIB @rpath/libquickmetal.dylib" <<< "$out"; then
  pass "Q2 leaked LC_ID_DYLIB auto-normalized to @rpath/libquickmetal.dylib and re-signed"
else
  fail "Q2 LC_ID_DYLIB normalization" "rc=$rc out=$out"
fi

# Q3: forbidden non-system otool -L dependency fails closed.
MOCK_BAD_DEPS="$TMP/mock-bad-deps"
mkdir -p "$MOCK_BAD_DEPS"
cat > "$MOCK_BAD_DEPS/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-L" ]; then
  echo "libquickmetal.dylib:"
  echo "	@rpath/libquickmetal.dylib (compatibility version 0.0.0, current version 0.0.0)"
  echo "	/opt/homebrew/lib/libz.1.dylib (compatibility version 1.0.0, current version 1.3.0)"
  echo "	/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)"
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_BAD_DEPS/otool"
OUT_Q3="$TMP/out-q3"
rc=0
out="$(PATH="$MOCK_BAD_DEPS:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q3" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q3/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "forbidden non-system dylib dependency: /opt/homebrew/lib/libz.1.dylib" <<< "$out"; then
  pass "Q3 forbidden non-system otool -L dependency refused"
else
  fail "Q3 non-system otool -L refusal" "rc=$rc out=$out"
fi

# Q3b: path-traversal /usr/lib/../../opt/x.dylib dependency fails closed (matches binary_inspect.zig).
MOCK_TRAV_DEPS="$TMP/mock-trav-deps"
mkdir -p "$MOCK_TRAV_DEPS"
cat > "$MOCK_TRAV_DEPS/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-L" ]; then
  echo "libquickmetal.dylib:"
  echo "	@rpath/libquickmetal.dylib (compatibility version 0.0.0, current version 0.0.0)"
  echo "	/usr/lib/../../opt/x.dylib (compatibility version 1.0.0, current version 1.0.0)"
  echo "	/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)"
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_TRAV_DEPS/otool"
OUT_Q3B="$TMP/out-q3b"
rc=0
out="$(PATH="$MOCK_TRAV_DEPS:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q3B" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q3B/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "forbidden non-system dylib dependency: /usr/lib/../../opt/x.dylib" <<< "$out"; then
  pass "Q3b path-traversal /usr/lib/../../opt/x.dylib dependency refused"
else
  fail "Q3b path-traversal dependency refusal" "rc=$rc out=$out"
fi

# Q4: LC_BUILD_VERSION minos != 27.0 fails closed (both lower 26.2 and higher 28.0).
MOCK_BAD_MINOS="$TMP/mock-bad-minos"
mkdir -p "$MOCK_BAD_MINOS"
cat > "$MOCK_BAD_MINOS/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-l" ]; then
  cat <<'EOF'
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 26.2
      sdk 27.2
   ntools 1
      cmd LC_CODE_SIGNATURE
EOF
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_BAD_MINOS/otool"
OUT_Q4="$TMP/out-q4"
rc=0
out="$(PATH="$MOCK_BAD_MINOS:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q4" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q4/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "minos is '26.2', expected '27.0'" <<< "$out"; then
  pass "Q4 LC_BUILD_VERSION minos 26.2 != 27.0 refused"
else
  fail "Q4 minos != 27.0 refusal" "rc=$rc out=$out"
fi

# Q5: missing LC_CODE_SIGNATURE fails closed.
MOCK_NO_SIG="$TMP/mock-no-sig"
mkdir -p "$MOCK_NO_SIG"
cat > "$MOCK_NO_SIG/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-l" ]; then
  cat <<'EOF'
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 27.0
      sdk 27.2
   ntools 1
EOF
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_NO_SIG/otool"
OUT_Q5="$TMP/out-q5"
rc=0
out="$(PATH="$MOCK_NO_SIG:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q5" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q5/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "missing LC_CODE_SIGNATURE" <<< "$out"; then
  pass "Q5 missing LC_CODE_SIGNATURE refused"
else
  fail "Q5 missing LC_CODE_SIGNATURE refusal" "rc=$rc out=$out"
fi

# Q6: wrong binary header (ELF) fails closed.
OUT_Q6="$TMP/out-q6"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_elf.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q6" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q6/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "header does not match expected darwin-arm64-dylib" <<< "$out"; then
  pass "Q6 ELF binary masquerading as Mach-O dylib refused"
else
  fail "Q6 wrong binary header refusal" "rc=$rc out=$out"
fi

# Q7: ABI mismatch in qs_backend_plugin_init_v3 fails closed at dlopen smoke.
OUT_Q7="$TMP/out-q7"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_bad_abi.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q7" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q7/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "reported abi=7, expected ${BACKEND_ABI}" <<< "$out"; then
  pass "Q7 qs_backend_plugin_init_v3 ABI mismatch refused at dlopen smoke"
else
  fail "Q7 ABI mismatch refusal" "rc=$rc out=$out"
fi

# Q8: forbidden absolute LC_RPATH entry fails closed.
MOCK_BAD_RPATH="$TMP/mock-bad-rpath"
mkdir -p "$MOCK_BAD_RPATH"
cat > "$MOCK_BAD_RPATH/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-l" ]; then
  cat <<'EOF'
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 27.0
      sdk 27.2
   ntools 1
      cmd LC_RPATH
  cmdsize 32
     path /opt/homebrew/lib (offset 12)
      cmd LC_CODE_SIGNATURE
EOF
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_BAD_RPATH/otool"
OUT_Q8="$TMP/out-q8"
rc=0
out="$(PATH="$MOCK_BAD_RPATH:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q8" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q8/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "forbidden LC_RPATH entry: /opt/homebrew/lib" <<< "$out"; then
  pass "Q8 forbidden absolute LC_RPATH entry refused"
else
  fail "Q8 LC_RPATH refusal" "rc=$rc out=$out"
fi

# Q8b: `..` in LC_RPATH is refused, as in binary_inspect.zig isAllowedMachoRpath.
MOCK_DOTDOT_RPATH="$TMP/mock-dotdot-rpath"
mkdir -p "$MOCK_DOTDOT_RPATH"
cat > "$MOCK_DOTDOT_RPATH/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-l" ]; then
  cat <<'EOF'
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 27.0
      sdk 27.2
   ntools 1
      cmd LC_RPATH
  cmdsize 32
     path @loader_path/../lib (offset 12)
      cmd LC_CODE_SIGNATURE
EOF
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_DOTDOT_RPATH/otool"
OUT_Q8B="$TMP/out-q8b"
rc=0
out="$(PATH="$MOCK_DOTDOT_RPATH:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q8B" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q8B/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "forbidden LC_RPATH entry: @loader_path/../lib" <<< "$out"; then
  pass "Q8b LC_RPATH entry with '..' refused"
else
  fail "Q8b LC_RPATH '..' refusal" "rc=$rc out=$out"
fi

# Q9: persistent bad LC_ID_DYLIB fails closed.
MOCK_BAD_ID="$TMP/mock-bad-id"
mkdir -p "$MOCK_BAD_ID"
cat > "$MOCK_BAD_ID/otool" <<'SH'
#!/bin/sh
if [ "$1" = "-D" ]; then
  echo "libquickmetal.dylib:"
  echo "/tmp/still-wrong/libquickmetal.dylib"
  exit 0
fi
exec /usr/bin/otool "$@"
SH
chmod 755 "$MOCK_BAD_ID/otool"
OUT_Q9="$TMP/out-q9"
rc=0
out="$(PATH="$MOCK_BAD_ID:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q9" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q9/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "LC_ID_DYLIB is '/tmp/still-wrong/libquickmetal.dylib', expected '@rpath/libquickmetal.dylib'" <<< "$out"; then
  pass "Q9 persistent bad LC_ID_DYLIB refused"
else
  fail "Q9 LC_ID_DYLIB refusal" "rc=$rc out=$out"
fi

# Q10: failing codesign --verify fails closed.
MOCK_BAD_SIGN="$TMP/mock-bad-sign"
mkdir -p "$MOCK_BAD_SIGN"
cat > "$MOCK_BAD_SIGN/codesign" <<'SH'
#!/bin/sh
if [ "$1" = "--verify" ]; then
  echo "code object is not signed at all" >&2
  exit 1
fi
exec /usr/bin/codesign "$@"
SH
chmod 755 "$MOCK_BAD_SIGN/codesign"
OUT_Q10="$TMP/out-q10"
rc=0
out="$(PATH="$MOCK_BAD_SIGN:$PATH" ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_ok.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q10" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q10/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "code object is not signed at all" <<< "$out"; then
  pass "Q10 failing codesign --verify refused"
else
  fail "Q10 codesign --verify refusal" "rc=$rc out=$out"
fi

# Q11: wrong backend kind (QS_BACKEND_CUDA != QS_BACKEND_METAL) refused at dlopen smoke.
OUT_Q11="$TMP/out-q11"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_bad_kind.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q11" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q11/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "QsBackendVTable.kind=1, expected 0" <<< "$out"; then
  pass "Q11 wrong backend kind refused by standalone C dlopen smoke"
else
  fail "Q11 wrong backend kind refusal" "rc=$rc out=$out"
fi

# Q12: embedded AOT MTLB archive with mismatched platform version (26.2 != 27.0) fails closed.
OUT_Q12="$TMP/out-q12"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_bad_mtlb.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q12" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q12/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "macOS version 26.2, expected 27.0" <<< "$out"; then
  pass "Q12 mismatched embedded MTLB platform version (26.2 != 27.0) refused"
else
  fail "Q12 mismatched MTLB version refusal" "rc=$rc out=$out"
fi

# Q13: dylib with zero embedded MTLB archives fails closed (catches accidental -Dprecompile-metal=false).
OUT_Q13="$TMP/out-q13"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_no_mtlb.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q13" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$OUT_Q13/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ] \
   && grep -Fq "NoEmbeddedMetallib" <<< "$out"; then
  pass "Q13 dylib with 0 embedded MTLB archives refused"
else
  fail "Q13 missing MTLB refusal" "rc=$rc out=$out"
fi

# Q14: an archive for a patch release (27.0.1) is accepted at macOS 27.0.
OUT_Q14="$TMP/out-q14"
rc=0
out="$(ZIG="$FAKE_ZIG" FAKE_ZIG_DYLIB="$FIXTURES/libquickmetal_patch_mtlb.dylib" \
  bash "$SANDBOX/scripts/package-quickmetal.sh" --out-dir "$OUT_Q14" darwin-arm64-metal 2>&1)" || rc=$?
if [ "$rc" -eq 0 ] && [ -f "$OUT_Q14/quickmetal-${VERSION}-darwin-arm64-metal.tar.gz" ]; then
  pass "Q14 embedded MTLB archive for 27.0.1 accepted"
else
  fail "Q14 27.0.1 archive" "rc=$rc out=$out"
fi
fi

echo "package-quickmetal tests: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
