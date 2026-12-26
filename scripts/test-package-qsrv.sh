#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Unit + --native regression tests for scripts/package-qsrv.sh (#1641).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

MODE="unit"
if [ "$#" -gt 0 ]; then
  if [ "$#" -eq 1 ] && [ "$1" = "--native" ]; then
    MODE="native"
  else
    echo "usage: scripts/ci/run-test scripts/test-package-qsrv.sh [--native]" >&2
    exit 2
  fi
fi

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

HOST_KEY="$(uname -s)-$(uname -m)"
if [ "$HOST_KEY" = "Linux-aarch64" ]; then
  NATIVE_TARGET="linux-arm64"
  NATIVE_OS="linux"
  NATIVE_ARCH="arm64"
elif [ "$HOST_KEY" = "Linux-x86_64" ]; then
  NATIVE_TARGET="linux-x86_64"
  NATIVE_OS="linux"
  NATIVE_ARCH="x86_64"
elif [ "$HOST_KEY" = "Darwin-arm64" ]; then
  NATIVE_TARGET="darwin-arm64"
  NATIVE_OS="macos"
  NATIVE_ARCH="arm64"
else
  fail "host" "unsupported host $HOST_KEY"
  exit 1
fi

VERSION="$(awk '/^  version: / {print $2; exit}' "$ROOT/packages/quickserve/quickpack.yaml")"
ver_re="${VERSION//./\\.}"

if [ "$MODE" = "native" ]; then
  TMP_OUT="$(mktemp -d "${TMPDIR:-/tmp}/test-package-qsrv-native.XXXXXX")"
  trap 'rm -rf "$TMP_OUT"' EXIT
  native_archive="$TMP_OUT/qsrv-${VERSION}-${NATIVE_TARGET}.tar.gz"
  rc=0
  out="$(bash "$ROOT/scripts/package-qsrv.sh" --out-dir "$TMP_OUT" "$NATIVE_TARGET" 2>&1)" || rc=$?
  printf '%s\n' "$out"
  if [ "$rc" -eq 0 ] \
     && [ -f "$native_archive" ] \
     && [ -f "${native_archive}.sha256" ] \
     && [ -f "${native_archive}.meta.json" ] \
     && grep -Eq "^[0-9a-f]{64}  qsrv-${ver_re}-${NATIVE_TARGET}\.tar\.gz$" "${native_archive}.sha256" \
     && grep -Eq "^qsrv ${ver_re} \(" <<< "$out"; then
    qs_run_python_block python3 - "${native_archive}" "${native_archive}.meta.json" "$NATIVE_OS" "$NATIVE_ARCH" <<'PY'
import hashlib, json, sys, tarfile

arc, meta_p, want_os, want_arch = sys.argv[1:5]
meta = json.load(open(meta_p, "r", encoding="utf-8"))
h = hashlib.sha256(open(arc, "rb").read()).hexdigest()
assert meta["name"] == arc.rsplit("/", 1)[-1], meta
assert meta["sha256"] == h, meta
assert meta["os"] == want_os and meta["arch"] == want_arch, meta
assert "abi" not in meta and "backend" not in meta, meta
if want_os == "macos":
    assert meta.get("min_os") == "15.0", meta
else:
    assert "min_os" not in meta, meta
assert len(meta["binaries"]) == 1 and meta["binaries"][0]["path"] == "zig-out/bin/qsrv", meta
with tarfile.open(arc, "r:gz") as tf:
    names = sorted(m.name for m in tf.getmembers())
    assert names == ["LICENSE", "quickpack.yaml", "zig-out/bin/qsrv"], names
    bin_bytes = tf.extractfile("zig-out/bin/qsrv").read()
    assert hashlib.sha256(bin_bytes).hexdigest() == meta["binaries"][0]["sha256"]
PY
    pass "N1 native package-qsrv.sh ($NATIVE_TARGET) built deterministic tarball, .meta.json, .sha256, and zero-Zig/empty-HOME smoke"
  else
    fail "N1 native package-qsrv.sh ($NATIVE_TARGET)" "rc=$rc"
  fi
else
  TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-package-qsrv-unit.XXXXXX")"
  trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT

  SANDBOX="$TMP/repo"
  mkdir -p "$SANDBOX/scripts" "$SANDBOX/packages/quickserve" \
           "$SANDBOX/.quickpack/quicktok/.quickpack/libs/mlx_serve_text/src/sdk/tokenizer"
  cp "$ROOT/scripts/package-qsrv.sh" "$SANDBOX/scripts/package-qsrv.sh"
  chmod 755 "$SANDBOX/scripts/package-qsrv.sh"
  cp "$ROOT/packages/quickserve/quickpack.yaml" "$SANDBOX/packages/quickserve/quickpack.yaml"
  cp "$ROOT/LICENSE" "$SANDBOX/LICENSE"
  printf '// stub\n' > "$SANDBOX/.quickpack/quicktok/.quickpack/libs/mlx_serve_text/src/sdk/tokenizer/load.zig"

  FIXTURES="$TMP/fixtures"
  mkdir -p "$FIXTURES"
  qs_run_python_block python3 - "$FIXTURES" <<'PY'
import pathlib, sys
d = pathlib.Path(sys.argv[1])
elf_arm64 = bytearray(64)
elf_arm64[0:6] = b"\x7fELF\x02\x01"
elf_arm64[18:20] = b"\xb7\x00"
(d / "elf-arm64").write_bytes(elf_arm64)

elf_x64 = bytearray(64)
elf_x64[0:6] = b"\x7fELF\x02\x01"
elf_x64[18:20] = b"\x3e\x00"
(d / "elf-x86_64").write_bytes(elf_x64)

(d / "bad-text").write_bytes(b"#!/bin/sh\necho nope\n")
PY

  FAKE_ZIG="$TMP/fake-zig"
  cat > "$FAKE_ZIG" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "version" ]]; then
  echo "0.17.1"
  exit 0
fi
prefix=""
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--prefix" ]]; then
    prefix="$2"
    shift 2
  else
    shift
  fi
done
mkdir -p "$prefix/bin"
cp "$FAKE_BIN_SRC" "$prefix/bin/qsrv"
chmod 755 "$prefix/bin/qsrv"
EOF
  chmod 755 "$FAKE_ZIG"

  # U1: cross-target linux-x86_64 succeeds with matching ELF64 x86_64 binary and omits min_os.
  out_u1="$TMP/out-u1"
  rc=0
  u1_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --out-dir "$out_u1" linux-x86_64 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ] && [ -f "$out_u1/qsrv-${VERSION}-linux-x86_64.tar.gz.meta.json" ]; then
    qs_run_python_block python3 - "$out_u1/qsrv-${VERSION}-linux-x86_64.tar.gz.meta.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], "r", encoding="utf-8"))
assert m["os"] == "linux" and m["arch"] == "x86_64", m
assert "min_os" not in m and "abi" not in m and "backend" not in m, m
assert m["binaries"][0]["path"] == "zig-out/bin/qsrv", m
PY
    pass "U1 linux-x86_64 ELF64 produces clean .meta.json (no min_os, no abi)"
  else
    fail "U1 linux-x86_64" "rc=$rc log=$u1_log"
  fi

  # U2: cross-target linux-arm64 rejects x86_64 ELF header mismatch.
  out_u2="$TMP/out-u2"
  rc=0
  u2_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --out-dir "$out_u2" linux-arm64 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "header does not match" <<< "$u2_log"; then
    pass "U2 mismatched arch ELF rejected fail-closed"
  else
    fail "U2 mismatched arch ELF" "rc=$rc log=$u2_log"
  fi

  # U3: plain script disguised as qsrv rejected fail-closed.
  out_u3="$TMP/out-u3"
  rc=0
  u3_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/bad-text" bash "$SANDBOX/scripts/package-qsrv.sh" --out-dir "$out_u3" linux-x86_64 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "header does not match" <<< "$u3_log"; then
    pass "U3 non-ELF script rejected fail-closed"
  else
    fail "U3 non-ELF script" "rc=$rc log=$u3_log"
  fi

  # U4: unsupported target rejected.
  rc=0
  bash "$SANDBOX/scripts/package-qsrv.sh" windows-x86_64 >/dev/null 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    pass "U4 unsupported target rejected"
  else
    fail "U4 unsupported target" "expected non-zero rc"
  fi
fi

echo "test-package-qsrv: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
