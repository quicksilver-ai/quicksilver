#!/usr/bin/env bash
# Regression tests for scripts/package-qpk.sh:
# - works without the `file` binary on PATH (minimal Linux runner images)
# - verifies Mach-O/ELF binary headers match the requested target and fails closed on mismatch
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

MODE="unit"
if [ "$#" -gt 0 ]; then
  if [ "$#" -eq 1 ] && [ "$1" = "--native" ]; then
    MODE="native"
  else
    echo "usage: scripts/ci/run-test scripts/test-package-qpk.sh [--native]" >&2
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
elif [ "$HOST_KEY" = "Linux-x86_64" ]; then
  NATIVE_TARGET="linux-x86_64"
elif [ "$HOST_KEY" = "Darwin-arm64" ]; then
  NATIVE_TARGET="darwin-arm64"
else
  fail "host" "unsupported host $HOST_KEY"
  NATIVE_TARGET=""
fi

if [ -z "$NATIVE_TARGET" ]; then
  : # unsupported host already recorded FAIL above
elif [ "$MODE" = "native" ]; then
  VERSION="$(awk '/^  version: / {print $2; exit}' "$ROOT/packages/quickpack/quickpack.yaml")"
  ver_re="${VERSION//./\\.}"
  native_archive="$ROOT/zig-out/packages/qpk-${VERSION}-${NATIVE_TARGET}.tar.gz"
  rm -f "$native_archive" "${native_archive}.sha256"
  rc=0
  out="$(bash "$ROOT/scripts/package-qpk.sh" "$NATIVE_TARGET" 2>&1)" || rc=$?
  printf '%s\n' "$out"
  if [ "$rc" -eq 0 ] \
     && [ -f "$native_archive" ] \
     && [ -f "${native_archive}.sha256" ] \
     && grep -Eq "^[0-9a-f]{64}  qpk-${ver_re}-${NATIVE_TARGET}\.tar\.gz$" "${native_archive}.sha256" \
     && grep -Eq "^qpk ${ver_re} " <<< "$out"; then
    pass "N1 native package-qpk.sh ($NATIVE_TARGET) built archive, .sha256, and verified qpk $VERSION"
  else
    fail "N1 native package-qpk.sh ($NATIVE_TARGET)" "rc=$rc archive=$(test -f "$native_archive" && echo yes || echo no) sha=$(test -f "${native_archive}.sha256" && echo yes || echo no)"
  fi
else
TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-package-qpk.XXXXXX")"
trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT

# Build a restricted PATH directory with POSIX/coreutils tools but NO `file` binary.
NO_FILE_BIN="$TMP/no-file-bin"
mkdir -p "$NO_FILE_BIN"
for tool in bash sh dirname uname awk mkdir mktemp rm mv cp cmp tar gzip gunzip od tr cat chmod; do
  if p="$(command -v "$tool" 2>/dev/null)"; then
    ln -sf "$p" "$NO_FILE_BIN/$tool"
  fi
done
# Provide whichever SHA-256 tool exists on this host (plus perl for shasum if needed).
for tool in sha256sum shasum perl; do
  if p="$(command -v "$tool" 2>/dev/null)"; then
    ln -sf "$p" "$NO_FILE_BIN/$tool"
  fi
done
if [ -e "$NO_FILE_BIN/file" ]; then
  fail "setup" "file must not exist in restricted PATH"
  exit 1
fi

# Isolated repo copy so fake-zig runs never write into the real zig-out/packages.
SANDBOX="$TMP/repo"
mkdir -p "$SANDBOX/scripts" "$SANDBOX/packages/quickpack"
cp "$ROOT/scripts/package-qpk.sh" "$SANDBOX/scripts/package-qpk.sh"
cp "$ROOT/scripts/package-lib.sh" "$SANDBOX/scripts/package-lib.sh"
chmod 755 "$SANDBOX/scripts/package-qpk.sh" "$SANDBOX/scripts/package-lib.sh"
cp "$ROOT/packages/quickpack/quickpack.yaml" "$SANDBOX/packages/quickpack/quickpack.yaml"
VERSION="$(awk '/^  version: / {print $2; exit}' "$SANDBOX/packages/quickpack/quickpack.yaml")"

# Generate minimal 64-byte synthetic binaries for header validation tests.
FIXTURES="$TMP/fixtures"
mkdir -p "$FIXTURES"
qs_run_python_block python3 - "$FIXTURES" <<'PY'
import pathlib, sys
d = pathlib.Path(sys.argv[1])

# ELF64 LSB aarch64 (e_machine = 0x00b7 LE at offset 18)
elf_arm64 = bytearray(64)
elf_arm64[0:6] = b"\x7fELF\x02\x01"
elf_arm64[18:20] = b"\xb7\x00"
(d / "elf-arm64").write_bytes(elf_arm64)

# ELF64 LSB x86_64 (e_machine = 0x003e LE at offset 18)
elf_x64 = bytearray(64)
elf_x64[0:6] = b"\x7fELF\x02\x01"
elf_x64[18:20] = b"\x3e\x00"
(d / "elf-x86_64").write_bytes(elf_x64)

# Mach-O 64-bit arm64 (MH_MAGIC_64 LE = cffaedfe, CPU_TYPE_ARM64 LE = 0c000001)
macho_arm64 = bytearray(64)
macho_arm64[0:4] = b"\xcf\xfa\xed\xfe"
macho_arm64[4:8] = b"\x0c\x00\x00\x01"
(d / "macho-arm64").write_bytes(macho_arm64)

# Truncated (< 20 bytes)
(d / "short").write_bytes(b"\x7fELF\x02\x01")

# Plain text script
(d / "text").write_bytes(b"#!/bin/sh\necho not-an-elf-or-macho-binary\n")
PY

FAKE_ZIG="$TMP/fake-zig"
cat > "$FAKE_ZIG" <<'SH'
#!/bin/sh
set -eu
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
mkdir -p "$prefix/bin"
cp "$FAKE_ZIG_BIN" "$prefix/bin/qpk"
cp "$FAKE_ZIG_BIN" "$prefix/bin/quickdevice"
chmod 755 "$prefix/bin/qpk" "$prefix/bin/quickdevice"
SH
chmod 755 "$FAKE_ZIG"

# Choose cross targets that never trigger the host-native exec smoke check on synthetic fixtures.
if [ "$HOST_KEY" = "Linux-aarch64" ]; then
  CROSS_TARGET="linux-x86_64"
  CROSS_GOOD="$FIXTURES/elf-x86_64"
  CROSS_WRONG_ARCH="$FIXTURES/elf-arm64"
  CROSS_EXPECT_LABEL="ELF 64-bit LSB x86_64"
  NATIVE_BAD="$FIXTURES/elf-x86_64"
elif [ "$HOST_KEY" = "Linux-x86_64" ]; then
  CROSS_TARGET="linux-arm64"
  CROSS_GOOD="$FIXTURES/elf-arm64"
  CROSS_WRONG_ARCH="$FIXTURES/elf-x86_64"
  CROSS_EXPECT_LABEL="ELF 64-bit LSB aarch64"
  NATIVE_BAD="$FIXTURES/elf-arm64"
else
  CROSS_TARGET="linux-arm64"
  CROSS_GOOD="$FIXTURES/elf-arm64"
  CROSS_WRONG_ARCH="$FIXTURES/elf-x86_64"
  CROSS_EXPECT_LABEL="ELF 64-bit LSB aarch64"
  NATIVE_BAD="$FIXTURES/elf-arm64"
fi

run_pkg() {
  local target="$1" bin_fixture="$2"
  rm -rf "$SANDBOX/zig-out"
  PATH="$NO_FILE_BIN" ZIG="$FAKE_ZIG" FAKE_ZIG_BIN="$bin_fixture" \
    "$NO_FILE_BIN/bash" "$SANDBOX/scripts/package-qpk.sh" "$target" 2>&1
}

# P1: packaging succeeds without `file` on PATH and emits expected header + sha256 file.
rc=0
out="$(run_pkg "$CROSS_TARGET" "$CROSS_GOOD")" || rc=$?
archive="$SANDBOX/zig-out/packages/qpk-${VERSION}-${CROSS_TARGET}.tar.gz"
if [ "$rc" -eq 0 ] \
   && grep -Fq "$CROSS_EXPECT_LABEL" <<< "$out" \
   && [ -f "$archive" ] \
   && grep -Eq "^[0-9a-f]{64}  qpk-${VERSION}-${CROSS_TARGET}\.tar\.gz$" "${archive}.sha256"; then
  pass "P1 package-qpk.sh ($CROSS_TARGET) succeeds without file on PATH and verifies binary header"
else
  fail "P1 package-qpk.sh ($CROSS_TARGET) without file on PATH" "rc=$rc out=$out"
fi

# On macOS we can also verify the second Linux cross-target (linux-x86_64) end-to-end.
if [ "$HOST_KEY" = "Darwin-arm64" ]; then
  rc=0
  out="$(run_pkg "linux-x86_64" "$FIXTURES/elf-x86_64")" || rc=$?
  if [ "$rc" -eq 0 ] && grep -Fq "ELF 64-bit LSB x86_64" <<< "$out"; then
    pass "P1b package-qpk.sh (linux-x86_64) succeeds without file on PATH"
  else
    fail "P1b package-qpk.sh (linux-x86_64) without file on PATH" "rc=$rc out=$out"
  fi
fi

# P2: wrong ELF architecture must fail closed (never produce an archive).
rc=0
out="$(run_pkg "$CROSS_TARGET" "$CROSS_WRONG_ARCH")" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$archive" ] && grep -Fq "header does not match expected $CROSS_TARGET" <<< "$out"; then
  pass "P2 wrong-architecture ELF header refused for $CROSS_TARGET"
else
  fail "P2 wrong-architecture ELF header must fail closed" "rc=$rc out=$out"
fi

# P3: Mach-O binary packaged for a Linux target must fail closed.
rc=0
out="$(run_pkg "$CROSS_TARGET" "$FIXTURES/macho-arm64")" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$archive" ] && grep -Fq "header does not match expected $CROSS_TARGET" <<< "$out"; then
  pass "P3 Mach-O header refused for $CROSS_TARGET"
else
  fail "P3 Mach-O header must fail closed for $CROSS_TARGET" "rc=$rc out=$out"
fi

# P4: truncated (<20 bytes) binary must fail closed.
rc=0
out="$(run_pkg "$CROSS_TARGET" "$FIXTURES/short")" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$archive" ] && grep -Fq "too small" <<< "$out"; then
  pass "P4 truncated binary (<20 bytes) refused"
else
  fail "P4 truncated binary must fail closed" "rc=$rc out=$out"
fi

# P5: plain text script masquerading as executable must fail closed.
rc=0
out="$(run_pkg "$CROSS_TARGET" "$FIXTURES/text")" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$archive" ] && grep -Fq "header does not match expected $CROSS_TARGET" <<< "$out"; then
  pass "P5 text file masquerading as executable refused"
else
  fail "P5 text file must fail closed" "rc=$rc out=$out"
fi

# P6: wrong header for the native target fails closed before native exec runs.
rc=0
out="$(run_pkg "$NATIVE_TARGET" "$NATIVE_BAD")" || rc=$?
native_archive="$SANDBOX/zig-out/packages/qpk-${VERSION}-${NATIVE_TARGET}.tar.gz"
if [ "$rc" -ne 0 ] && [ ! -e "$native_archive" ] && grep -Fq "header does not match expected $NATIVE_TARGET" <<< "$out"; then
  pass "P6 mismatched header refused for native target ($NATIVE_TARGET) before exec"
else
  fail "P6 mismatched header must fail closed for $NATIVE_TARGET" "rc=$rc out=$out"
fi

# P7 & P8 (Darwin-arm64): darwin-arm64 build passes -Dtarget=aarch64-macos.15.0 and enforces LC_BUILD_VERSION minos 15.0 via otool -l.
if [ "$HOST_KEY" = "Darwin-arm64" ]; then
  ZIG_ARGS_LOG="$TMP/darwin-zig-args.txt"
  OTOOL_BIN="$TMP/otool-bin"
  mkdir -p "$OTOOL_BIN"
  cat > "$OTOOL_BIN/otool" <<'SH'
#!/bin/sh
cat <<EOF
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform ${MOCK_PLATFORM:-1}
    minos ${MOCK_MINOS:-27.0}
      sdk ${MOCK_SDK:-27.2}
   ntools 1
EOF
SH
  chmod 755 "$OTOOL_BIN/otool"

  # P7 + P8a: darwin-arm64 must pass -Dtarget=aarch64-macos.15.0 and refuse minos != 15.0 (even when sdk == 15.0) before writing the archive.
  rm -rf "$SANDBOX/zig-out" "$ZIG_ARGS_LOG"
  rc_m=0
  out_m="$(PATH="$OTOOL_BIN:$NO_FILE_BIN" MOCK_MINOS="27.0" MOCK_SDK="15.0" ZIG="$FAKE_ZIG" FAKE_ZIG_BIN="$FIXTURES/macho-arm64" FAKE_ZIG_ARGS_LOG="$ZIG_ARGS_LOG" \
    "$NO_FILE_BIN/bash" "$SANDBOX/scripts/package-qpk.sh" darwin-arm64 2>&1)" || rc_m=$?
  if [ -f "$ZIG_ARGS_LOG" ] && grep -Fqx -- "-Dtarget=aarch64-macos.15.0" "$ZIG_ARGS_LOG"; then
    pass "P7 package-qpk.sh darwin-arm64 passes explicit -Dtarget=aarch64-macos.15.0"
  else
    fail "P7 package-qpk.sh darwin-arm64 must pass -Dtarget=aarch64-macos.15.0" "args=$(cat "$ZIG_ARGS_LOG" 2>/dev/null || echo missing)"
  fi
  if [ "$rc_m" -ne 0 ] && [ ! -e "$native_archive" ] && grep -Fq "minos is '27.0', expected '15.0'" <<< "$out_m"; then
    pass "P8a package-qpk.sh darwin-arm64 refuses binary with minos 27.0 (sdk 15.0) before writing archive"
  else
    fail "P8a package-qpk.sh darwin-arm64 must refuse wrong minos" "rc=$rc_m out=$out_m"
  fi

  # P8b: passing case — minos 15.0 with distinct sdk 27.2 passes the minos gate for both binaries.
  # The platform is accepted as a number and as a name.
  for platform in 1 MACOS; do
    rm -rf "$SANDBOX/zig-out"
    out_ok="$(PATH="$OTOOL_BIN:$NO_FILE_BIN" MOCK_PLATFORM="$platform" MOCK_MINOS="15.0" MOCK_SDK="27.2" ZIG="$FAKE_ZIG" FAKE_ZIG_BIN="$FIXTURES/macho-arm64" \
      "$NO_FILE_BIN/bash" "$SANDBOX/scripts/package-qpk.sh" darwin-arm64 2>&1)" || true
    if grep -Fq "qpk: minos 15.0" <<< "$out_ok" \
       && grep -Fq "quickdevice: minos 15.0" <<< "$out_ok" \
       && ! grep -Fq "minos is" <<< "$out_ok"; then
      pass "P8b package-qpk.sh darwin-arm64 accepts platform ${platform} and minos 15.0 with distinct sdk 27.2 for both binaries"
    else
      fail "P8b package-qpk.sh darwin-arm64 must accept platform ${platform} and minos 15.0" "out=$out_ok"
    fi
  done

  # P8c: the right minos for another platform (iOS, 2) is refused before writing the archive.
  rm -rf "$SANDBOX/zig-out"
  rc_p=0
  out_p="$(PATH="$OTOOL_BIN:$NO_FILE_BIN" MOCK_PLATFORM="2" MOCK_MINOS="15.0" ZIG="$FAKE_ZIG" FAKE_ZIG_BIN="$FIXTURES/macho-arm64" \
    "$NO_FILE_BIN/bash" "$SANDBOX/scripts/package-qpk.sh" darwin-arm64 2>&1)" || rc_p=$?
  if [ "$rc_p" -ne 0 ] && [ ! -e "$native_archive" ] && grep -Fq "is built for platform '2', expected 1 (macOS)" <<< "$out_p"; then
    pass "P8c package-qpk.sh darwin-arm64 refuses a binary built for another platform"
  else
    fail "P8c package-qpk.sh darwin-arm64 must refuse another platform" "rc=$rc_p out=$out_p"
  fi
fi
fi

echo "package-qpk tests: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
