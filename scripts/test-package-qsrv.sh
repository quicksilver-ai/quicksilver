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
WANT_MLX_COMMIT="$(awk '
  /^[[:space:]]*mlx_serve_text:[[:space:]]*$/ { in_m=1; next }
  in_m && /^[[:space:]]*commit:[[:space:]]*/ { gsub(/"/, "", $2); print $2; exit }
' "$ROOT/packages/quicktok/quickpack.lock")"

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
    qs_run_python_block python3 - "${native_archive}" "${native_archive}.meta.json" "$NATIVE_OS" "$NATIVE_ARCH" "$WANT_MLX_COMMIT" <<'PY'
import hashlib, json, sys, tarfile

arc, meta_p, want_os, want_arch, want_mlx = sys.argv[1:6]
meta = json.load(open(meta_p, "r", encoding="utf-8"))
h = hashlib.sha256(open(arc, "rb").read()).hexdigest()
assert meta["name"] == arc.rsplit("/", 1)[-1], meta
assert meta["sha256"] == h, meta
assert meta["os"] == want_os and meta["arch"] == want_arch, meta
assert "abi" not in meta and "backend" not in meta, meta
assert meta["toolchain"]["mlx_serve_text"] == want_mlx, meta
if want_os == "macos":
    assert meta.get("min_os") == "15.0", meta
else:
    assert "min_os" not in meta, meta
assert len(meta["binaries"]) == 1 and meta["binaries"][0]["path"] == "zig-out/bin/qsrv", meta
with tarfile.open(arc, "r:gz") as tf:
    names = sorted(m.name for m in tf.getmembers())
    assert names == ["LICENSE", "LICENSE-PSF.txt", "THIRD_PARTY_NOTICES.md", "quickpack.yaml", "zig-out/bin/qsrv"], names
    bin_bytes = tf.extractfile("zig-out/bin/qsrv").read()
    assert hashlib.sha256(bin_bytes).hexdigest() == meta["binaries"][0]["sha256"]
PY
    pass "N1 native package-qsrv.sh ($NATIVE_TARGET) built deterministic tarball (+ THIRD_PARTY_NOTICES.md), .meta.json (with mlx_serve_text commit), .sha256, and zero-Zig/empty-HOME smoke"
  else
    fail "N1 native package-qsrv.sh ($NATIVE_TARGET)" "rc=$rc"
  fi
else
  TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-package-qsrv-unit.XXXXXX")"
  trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT

  SANDBOX="$TMP/repo"
  PSF=packages/quickserve/src/bench_prompts/LICENSE-PSF.txt
  mkdir -p "$SANDBOX/scripts/quicktok" "$SANDBOX/$(dirname "$PSF")" "$SANDBOX/packages/quicktok" \
           "$SANDBOX/.quickpack/quicktok/.quickpack/libs/mlx_serve_text/src/sdk/tokenizer"
  cp "$ROOT/scripts/package-qsrv.sh" "$SANDBOX/scripts/package-qsrv.sh"
  cp "$ROOT/scripts/package-lib.sh" "$SANDBOX/scripts/package-lib.sh"
  chmod 755 "$SANDBOX/scripts/package-qsrv.sh"
  cp "$ROOT/packages/quickserve/quickpack.yaml" "$SANDBOX/packages/quickserve/quickpack.yaml"
  cp "$ROOT/packages/quicktok/quickpack.lock" "$SANDBOX/packages/quicktok/quickpack.lock"
  cp "$ROOT/packages/quicktok/THIRD_PARTY_NOTICES.md" "$SANDBOX/packages/quicktok/THIRD_PARTY_NOTICES.md"
  cp "$ROOT/LICENSE" "$SANDBOX/LICENSE"
  cp "$ROOT/$PSF" "$SANDBOX/$PSF"
  printf '// stub\n' > "$SANDBOX/.quickpack/quicktok/.quickpack/libs/mlx_serve_text/src/sdk/tokenizer/load.zig"

  FAKE_QPK="$TMP/fake-qpk"
  printf '#!/bin/sh\nexit 0\n' > "$FAKE_QPK"
  chmod 755 "$FAKE_QPK"

  FETCH_MARKER="$TMP/fetch-adapter-called"
  cat > "$SANDBOX/scripts/quicktok/fetch-adapter.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
if [[ "\${FAKE_FETCH_FAIL:-0}" == "1" ]]; then
  echo "fetch-adapter: simulated stale/corrupt adapter failure" >&2
  exit 1
fi
echo "\$1" > "$FETCH_MARKER"
EOF
  chmod 755 "$SANDBOX/scripts/quicktok/fetch-adapter.sh"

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

macho_arm64 = bytearray(64)
macho_arm64[0:4] = bytes.fromhex("cffaedfe")
macho_arm64[4:8] = bytes.fromhex("0c000001")
macho_arm64[12:16] = bytes.fromhex("02000000")
(d / "macho-arm64").write_bytes(macho_arm64)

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

  # U1: cross-target linux-x86_64 invokes fetch-adapter.sh, packs THIRD_PARTY_NOTICES.md,
  #     and records toolchain.mlx_serve_text commit from packages/quicktok/quickpack.lock.
  out_u1="$TMP/out-u1"
  rm -f "$FETCH_MARKER"
  rc=0
  u1_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$out_u1" linux-x86_64 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ] && [ -f "$FETCH_MARKER" ] && [ -f "$out_u1/qsrv-${VERSION}-linux-x86_64.tar.gz.meta.json" ]; then
    qs_run_python_block python3 - "$out_u1/qsrv-${VERSION}-linux-x86_64.tar.gz" "$out_u1/qsrv-${VERSION}-linux-x86_64.tar.gz.meta.json" "$WANT_MLX_COMMIT" <<'PY'
import json, sys, tarfile
arc, meta_p, want_mlx = sys.argv[1:4]
m = json.load(open(meta_p, "r", encoding="utf-8"))
assert m["os"] == "linux" and m["arch"] == "x86_64", m
assert "min_os" not in m and "abi" not in m and "backend" not in m, m
assert m["binaries"][0]["path"] == "zig-out/bin/qsrv", m
assert m["toolchain"]["mlx_serve_text"] == want_mlx, m
with tarfile.open(arc, "r:gz") as tf:
    names = sorted(mem.name for mem in tf.getmembers())
    assert names == ["LICENSE", "LICENSE-PSF.txt", "THIRD_PARTY_NOTICES.md", "quickpack.yaml", "zig-out/bin/qsrv"], names
PY
    pass "U1 linux-x86_64 verifies adapter, packs THIRD_PARTY_NOTICES.md, and records mlx_serve_text commit"
  else
    fail "U1 linux-x86_64" "rc=$rc marker=$(test -f "$FETCH_MARKER" && echo yes || echo no) log=$u1_log"
  fi

  # U2: cross-target linux-arm64 rejects x86_64 ELF header mismatch.
  out_u2="$TMP/out-u2"
  rc=0
  u2_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$out_u2" linux-arm64 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "header does not match" <<< "$u2_log"; then
    pass "U2 mismatched arch ELF rejected fail-closed"
  else
    fail "U2 mismatched arch ELF" "rc=$rc log=$u2_log"
  fi

  # U3: plain script disguised as qsrv rejected fail-closed.
  out_u3="$TMP/out-u3"
  rc=0
  u3_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/bad-text" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$out_u3" linux-x86_64 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "header does not match" <<< "$u3_log"; then
    pass "U3 non-ELF script rejected fail-closed"
  else
    fail "U3 non-ELF script" "rc=$rc log=$u3_log"
  fi

  # U4: unsupported target rejected.
  rc=0
  bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" windows-x86_64 >/dev/null 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    pass "U4 unsupported target rejected"
  else
    fail "U4 unsupported target" "expected non-zero rc"
  fi

  # U4b: a manifest without the second command name `qslv`, or with another target, is refused.
  cp "$SANDBOX/packages/quickserve/quickpack.yaml" "$TMP/quickpack.yaml.orig"
  for edit in '/^  qslv:/d' 's|^  qslv:.*|  qslv: zig-out/bin/qslv|'; do
    sed "$edit" "$TMP/quickpack.yaml.orig" > "$SANDBOX/packages/quickserve/quickpack.yaml"
    rc=0
    u4b_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$TMP/out-u4b" linux-x86_64 2>&1)" || rc=$?
    if [ "$rc" -ne 0 ] && grep -Fq "expected bin.qslv: zig-out/bin/qsrv" <<< "$u4b_log"; then
      pass "U4b manifest with wrong bin.qslv rejected ($edit)"
    else
      fail "U4b manifest with wrong bin.qslv ($edit)" "rc=$rc log=$u4b_log"
    fi
  done
  mv "$TMP/quickpack.yaml.orig" "$SANDBOX/packages/quickserve/quickpack.yaml"

  # U5: stale/corrupt adapter cannot be bypassed even when load.zig already exists.
  out_u5="$TMP/out-u5"
  rc=0
  u5_log="$(FAKE_FETCH_FAIL=1 ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$out_u5" linux-x86_64 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "simulated stale/corrupt adapter failure" <<< "$u5_log"; then
    pass "U5 fetch-adapter.sh always runs even when load.zig exists"
  else
    fail "U5 fetch-adapter.sh bypass check" "rc=$rc log=$u5_log"
  fi

  # U6: unparsable mlx_serve_text commit in quickpack.lock fails closed.
  cp "$SANDBOX/packages/quicktok/quickpack.lock" "$TMP/quickpack.lock.orig"
  printf 'version: 5\nsections: {}\n' > "$SANDBOX/packages/quicktok/quickpack.lock"
  out_u6="$TMP/out-u6"
  rc=0
  u6_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$out_u6" linux-x86_64 2>&1)" || rc=$?
  mv "$TMP/quickpack.lock.orig" "$SANDBOX/packages/quicktok/quickpack.lock"
  if [ "$rc" -ne 0 ] && grep -Fq "failed to parse 40-char mlx_serve_text commit" <<< "$u6_log"; then
    pass "U6 missing mlx_serve_text commit fails closed"
  else
    fail "U6 missing mlx_serve_text commit" "rc=$rc log=$u6_log"
  fi

  # U6b: the program holds CPython sources (the benchmark prompts), so no archive without their licence.
  mv "$SANDBOX/$PSF" "$TMP/LICENSE-PSF.orig"
  rc=0
  u6b_log="$(ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/elf-x86_64" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$TMP/out-u6b" linux-x86_64 2>&1)" || rc=$?
  mv "$TMP/LICENSE-PSF.orig" "$SANDBOX/$PSF"
  if [ "$rc" -ne 0 ] && grep -Fq "missing $PSF" <<< "$u6b_log"; then
    pass "U6b missing LICENSE-PSF.txt fails closed"
  else
    fail "U6b missing LICENSE-PSF.txt" "rc=$rc log=$u6b_log"
  fi

  # U7: single-owner resolve-git-rev.sh verifies repo root and falls back to `unknown`
  #     when unpacked inside a user's unrelated git repo or outside git.
  rev_script="$ROOT/packages/quickdevice/src/resolve-git-rev.sh"
  real_short="$(git -C "$ROOT" rev-parse --short=12 HEAD)"
  /bin/sh "$rev_script" qsrv "$ROOT/packages/quickserve" "$TMP/opts-repo.zig" "$ROOT/packages/quickserve/quickpack.yaml"
  if grep -Fq "pub const version: []const u8 = \"${VERSION}\";" "$TMP/opts-repo.zig" \
     && grep -Fq "pub const git_commit: []const u8 = \"${real_short}\";" "$TMP/opts-repo.zig"; then
    pass "U7a resolve-git-rev.sh emits monorepo version and short commit"
  else
    fail "U7a resolve-git-rev.sh monorepo" "$(cat "$TMP/opts-repo.zig")"
  fi

  foreign_repo="$TMP/foreign-user-repo"
  mkdir -p "$foreign_repo/.quickpack/libs/quickserve"
  git -C "$foreign_repo" init -q
  git -C "$foreign_repo" config user.email "test@example.com"
  git -C "$foreign_repo" config user.name "Test"
  echo "user" > "$foreign_repo/README.md"
  git -C "$foreign_repo" add README.md
  git -C "$foreign_repo" commit -q -m "user commit"
  cp "$ROOT/packages/quickserve/quickpack.yaml" "$foreign_repo/.quickpack/libs/quickserve/quickpack.yaml"
  /bin/sh "$rev_script" qsrv "$foreign_repo/.quickpack/libs/quickserve" "$TMP/opts-foreign.zig" "$foreign_repo/.quickpack/libs/quickserve/quickpack.yaml"
  if grep -Fq 'pub const git_commit: []const u8 = "unknown";' "$TMP/opts-foreign.zig"; then
    pass "U7b resolve-git-rev.sh returns unknown inside a foreign user git repo"
  else
    fail "U7b resolve-git-rev.sh foreign repo" "$(cat "$TMP/opts-foreign.zig")"
  fi

  /bin/sh "$rev_script" qsrv "$TMP" "$TMP/opts-nogit.zig" "$ROOT/packages/quickserve/quickpack.yaml"
  /bin/sh "$rev_script" qsrv "$TMP" "$TMP/opts-ovr.zig" "$ROOT/packages/quickserve/quickpack.yaml" "deadbeef1234"
  if grep -Fq 'pub const git_commit: []const u8 = "unknown";' "$TMP/opts-nogit.zig" \
     && grep -Fq 'pub const git_commit: []const u8 = "deadbeef1234";' "$TMP/opts-ovr.zig"; then
    pass "U7c resolve-git-rev.sh non-git fallback (unknown) and explicit override"
  else
    fail "U7c resolve-git-rev.sh fallback/override" "nogit=$(cat "$TMP/opts-nogit.zig") ovr=$(cat "$TMP/opts-ovr.zig")"
  fi

  # U8 (Darwin-arm64): negative tests for macOS dylib, minos > 15.0, forbidden LC_RPATH, and missing LC_CODE_SIGNATURE.
  if [ "$HOST_KEY" = "Darwin-arm64" ]; then
    FAKE_BIN_DIR="$TMP/fake-mac-tools"
    mkdir -p "$FAKE_BIN_DIR"
    cat > "$FAKE_BIN_DIR/otool" <<'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" == "-L" ]]; then
  echo "$2:"
  if [[ "${FAKE_OTOOL_CASE:-}" == "bad-dylib" ]]; then
    echo "	/opt/homebrew/lib/libevil.dylib (compatibility version 1.0.0)"
  else
    echo "	/usr/lib/libSystem.B.dylib (compatibility version 1.0.0)"
  fi
  exit 0
fi
if [[ "${1:-}" == "-l" ]]; then
  echo "Load command 0"
  echo "      cmd LC_BUILD_VERSION"
  echo " platform 1"
  if [[ "${FAKE_OTOOL_CASE:-}" == "hi-minos" ]]; then
    echo "    minos 15.2"
  else
    echo "    minos 15.0"
  fi
  echo "   ntools 0"
  if [[ "${FAKE_OTOOL_CASE:-}" == "bad-rpath" ]]; then
    echo "Load command 1"
    echo "      cmd LC_RPATH"
    echo "     path /opt/homebrew/lib (offset 12)"
  fi
  if [[ "${FAKE_OTOOL_CASE:-}" != "no-sig" ]]; then
    echo "      cmd LC_CODE_SIGNATURE"
  fi
  exit 0
fi
exit 1
EOF
    cat > "$FAKE_BIN_DIR/codesign" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    chmod 755 "$FAKE_BIN_DIR/otool" "$FAKE_BIN_DIR/codesign"

    for mac_case in bad-dylib hi-minos bad-rpath no-sig; do
      out_m="$TMP/out-u8-$mac_case"
      rc=0
      m_log="$(PATH="$FAKE_BIN_DIR:$PATH" FAKE_OTOOL_CASE="$mac_case" ZIG="$FAKE_ZIG" FAKE_BIN_SRC="$FIXTURES/macho-arm64" bash "$SANDBOX/scripts/package-qsrv.sh" --qpk "$FAKE_QPK" --out-dir "$out_m" darwin-arm64 2>&1)" || rc=$?
      case "$mac_case" in
        bad-dylib) want="forbidden non-system dylib" ;;
        hi-minos) want="exceeds min_os" ;;
        bad-rpath) want="forbidden LC_RPATH entry" ;;
        no-sig) want="missing LC_CODE_SIGNATURE" ;;
      esac
      if [ "$rc" -ne 0 ] && grep -Fq "$want" <<< "$m_log"; then
        pass "U8 ($mac_case) macOS negative rule rejected fail-closed"
      else
        fail "U8 ($mac_case)" "rc=$rc log=$m_log"
      fi
    done
  fi
fi

echo "test-package-qsrv: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
