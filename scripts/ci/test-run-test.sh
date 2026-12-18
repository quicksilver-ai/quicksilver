#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Tests for scripts/ci/run-test, scripts/ci/test-lib.sh, and the live [[ ]] fixes (#538).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

RUN_TEST="$ROOT/scripts/ci/run-test"
TEST_LIB="$ROOT/scripts/ci/test-lib.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-run-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { PASS=$((PASS + 1)); echo "PASS $1"; }
fail() { FAIL=$((FAIL + 1)); echo "FAIL $1: $2" >&2; }

expect_fail() {
  local label="$1" needle="$2"
  shift 2
  local rc=0 out=""
  out="$("$@" 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && printf '%s\n' "$out" | grep -Fq "$needle"; then
    pass "$label"
  else
    fail "$label" "rc=$rc expected '$needle' got: $out"
  fi
}

cat > "$TMP/t1_setu.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
tdir="\$(mktemp -d)"
trap 'rm -rf "\$tdir"' EXIT
echo "before-unset"
if grep -Fq needle "\$unset_root_var/quickpack.yaml" || grep -Fq other "\$unset_root_var/quickpack.yaml"; then
  echo "matched"
fi
echo "after-unset"
qs_test_done
SH
chmod 755 "$TMP/t1_setu.sh"
if [ "${BASH_VERSINFO[0]}" -eq 3 ]; then
  expect_fail "T1 set -u unset variable in if-or with EXIT trap fails through run-test (exited 0 caught)" "exited 0 without exact trailing 'QS-TEST-DONE <nonce>'" \
    bash "$RUN_TEST" "$TMP/t1_setu.sh"
else
  expect_fail "T1 set -u unset variable in if-or with EXIT trap fails through run-test" "run-test: FAIL" \
    bash "$RUN_TEST" "$TMP/t1_setu.sh"
fi

if [ "$(uname -s)" = "Darwin" ]; then
  if [ "${BASH_VERSINFO[0]}" -ne 3 ]; then
    fail "T1b macOS /bin/bash version" "expected bash 3.x on Darwin, got ${BASH_VERSION:-unknown}"
  else
    cat > "$TMP/t1_raw_32.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
tdir="$(mktemp -d)"
trap 'rm -rf "$tdir"' EXIT
if grep -Fq needle "$unset_root_var/quickpack.yaml" || grep -Fq other "$unset_root_var/quickpack.yaml"; then
  echo "matched"
fi
echo "REACHED-END"
SH
    raw_rc=0
    raw_out="$(/bin/bash "$TMP/t1_raw_32.sh" 2>&1)" || raw_rc=$?
    if [ "$raw_rc" -eq 0 ] && ! printf '%s\n' "$raw_out" | grep -Fq "REACHED-END"; then
      pass "T1b macOS /bin/bash 3.2 raw set -u in if-or with EXIT trap reproduces silent exit-0 skip"
    else
      fail "T1b bash 3.2 raw repro" "rc=$raw_rc out=$raw_out"
    fi
  fi
fi

FAKE_BASH_DIR="$TMP/fake-bash-bin"
mkdir -p "$FAKE_BASH_DIR"
cat > "$FAKE_BASH_DIR/bash" <<'SH'
#!/bin/sh
echo "FAKE-PATH-BASH-RAN" >&2
exit 99
SH
chmod 755 "$FAKE_BASH_DIR/bash"
cat > "$TMP/t1c_check_bin_bash.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "ran-under-bin-bash"
qs_test_done
SH
t1c_out="$(PATH="$FAKE_BASH_DIR:$PATH" /bin/bash "$RUN_TEST" "$TMP/t1c_check_bin_bash.sh" 2>&1)"
if printf '%s\n' "$t1c_out" | grep -Fq "ran-under-bin-bash" && ! printf '%s\n' "$t1c_out" | grep -Fq "FAKE-PATH-BASH-RAN"; then
  pass "T1c run-test invokes /bin/bash explicitly and ignores PATH bash"
else
  fail "T1c /bin/bash explicit" "out=$t1c_out"
fi

cat > "$TMP/t2_child_early.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "child stopping early"
exit 0
SH
cat > "$TMP/t2_parent_calls_early.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
bash "$RUN_TEST" "$TMP/t2_child_early.sh"
qs_test_done
SH
expect_fail "T2a parent fails when child invoked via run-test stops early" "run-test: FAIL" \
  bash "$RUN_TEST" "$TMP/t2_parent_calls_early.sh"

cat > "$TMP/t2_child_ok.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "child ok"
qs_test_done
SH
cat > "$TMP/t2_parent_stops_after_child.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
bash "$RUN_TEST" "$TMP/t2_child_ok.sh"
exit 0
SH
expect_fail "T2b child QS-TEST-DONE nonce cannot satisfy parent that stops early" "without exact trailing 'QS-TEST-DONE <nonce>'" \
  bash "$RUN_TEST" "$TMP/t2_parent_stops_after_child.sh"

expect_fail "T3a test script run directly fails without QS_TEST_SCRIPT" "must be run through scripts/ci/run-test" \
  env -u QS_TEST_SCRIPT -u QS_TEST_NONCE bash "$TMP/t2_child_ok.sh"

cat > "$TMP/t3_parent_direct_child.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
bash "$TMP/t2_child_ok.sh"
qs_test_done
SH
expect_fail "T3b nested child called directly without run-test fails QS_TEST_SCRIPT check" "must be run through scripts/ci/run-test" \
  bash "$RUN_TEST" "$TMP/t3_parent_direct_child.sh"

expect_fail "T3c wrong QS_TEST_SCRIPT refused by test-lib.sh" "must be run through scripts/ci/run-test" \
  env QS_TEST_SCRIPT="/nonexistent/other.sh" QS_TEST_NONCE="0123456789abcdef0123456789abcdef" bash "$TMP/t2_child_ok.sh"
expect_fail "T3d malformed QS_TEST_NONCE refused by test-lib.sh" "missing or malformed QS_TEST_NONCE" \
  env QS_TEST_SCRIPT="$(realpath -- "$TMP/t2_child_ok.sh")" QS_TEST_NONCE="not-hex" bash "$TMP/t2_child_ok.sh"

cat > "$TMP/t3e_child_env.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
child_seen="\$(/bin/bash -c 'printf "%s" "\${QS_TEST_NONCE:-UNSET}"')"
[ "\$child_seen" = "UNSET" ] || { echo "leaked nonce to child: \$child_seen" >&2; exit 1; }
env_seen="\$(env | grep '^QS_TEST_NONCE=' || true)"
[ -z "\$env_seen" ] || { echo "QS_TEST_NONCE still exported: \$env_seen" >&2; exit 1; }
qs_test_done
SH
if /bin/bash "$RUN_TEST" "$TMP/t3e_child_env.sh" >/dev/null 2>&1; then
  pass "T3e test-lib.sh keeps nonce in unexported shell var and unsets exported QS_TEST_NONCE"
else
  fail "T3e unset exported QS_TEST_NONCE" "expected pass"
fi

cat > "$TMP/t3f_child_forge.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
/bin/bash -c 'printf "QS-TEST-DONE %s\n" "\${QS_TEST_NONCE:-}"'
exit 0
SH
expect_fail "T3f non-test child cannot echo parent's QS-TEST-DONE marker" "without exact trailing" \
  /bin/bash "$RUN_TEST" "$TMP/t3f_child_forge.sh"

# T4: happy path (arguments with spaces, nested run-test, symlink, cd before source).
cat > "$TMP/t4_args.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
cd /tmp
source "$TEST_LIB"
printf 'argc=%d a1=[%s] a2=[%s] a3=[%s]\n' "\$#" "\$1" "\$2" "\$3"
bash "$RUN_TEST" "$TMP/t2_child_ok.sh"
qs_test_done
SH
ln -s "$TMP/t4_args.sh" "$TMP/t4_symlink.sh"
t4_out="$(bash "$RUN_TEST" "$TMP/t4_symlink.sh" "hello world" "" "--flag=1")"
if printf '%s\n' "$t4_out" | grep -Fq 'argc=3 a1=[hello world] a2=[] a3=[--flag=1]' \
   && printf '%s\n' "$t4_out" | grep -Fq 'child ok'; then
  pass "T4a happy path preserves args with spaces, cd-before-source, symlink, and nested run-test"
else
  fail "T4a happy path" "out=$t4_out"
fi

mkdir -p "$TMP/dir with space"
cp "$TMP/t2_child_ok.sh" "$TMP/dir with space/child test.sh"
if bash "$RUN_TEST" "$TMP/dir with space/child test.sh" >/dev/null 2>&1; then
  pass "T4b script path containing spaces passes through run-test and test-lib.sh"
else
  fail "T4b script path with spaces" "expected pass"
fi

# T5: marker edge cases and bad runner invocations.
cat > "$TMP/t5_empty.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
SH
expect_fail "T5a empty stdout with exit 0 fails" "without exact trailing" bash "$RUN_TEST" "$TMP/t5_empty.sh"

cat > "$TMP/t5_trailing_line.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
qs_test_done
echo "extra line after done"
SH
expect_fail "T5b output after qs_test_done fails" "without exact trailing" bash "$RUN_TEST" "$TMP/t5_trailing_line.sh"

cat > "$TMP/t5_trailing_blank.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
qs_test_done
echo ""
SH
expect_fail "T5c trailing blank line after qs_test_done fails" "without exact trailing" bash "$RUN_TEST" "$TMP/t5_trailing_blank.sh"

cat > "$TMP/t5_no_nl.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
printf 'QS-TEST-DONE %s' "\$_QS_TEST_NONCE"
SH
expect_fail "T5d marker without trailing LF fails" "without exact trailing" bash "$RUN_TEST" "$TMP/t5_no_nl.sh"

cat > "$TMP/t5_stderr_only.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
qs_test_done >&2
SH
expect_fail "T5e marker on stderr only fails" "without exact trailing" bash "$RUN_TEST" "$TMP/t5_stderr_only.sh"

cat > "$TMP/t5_done_then_fail.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
qs_test_done
exit 7
SH
rc_5f=0
out_5f="$(bash "$RUN_TEST" "$TMP/t5_done_then_fail.sh" 2>&1)" || rc_5f=$?
if [ "$rc_5f" -eq 7 ] && printf '%s\n' "$out_5f" | grep -Fq "exit 7 despite QS-TEST-DONE marker"; then
  pass "T5f non-zero exit after qs_test_done fails and preserves exit code"
else
  fail "T5f non-zero after done" "rc=$rc_5f out=$out_5f"
fi

cat > "$TMP/t5_only_done.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
qs_test_done
SH
if bash "$RUN_TEST" "$TMP/t5_only_done.sh" >/dev/null 2>&1; then
  pass "T5g single-line stdout (exact 46-byte marker) passes"
else
  fail "T5g single-line marker" "expected pass"
fi

expect_fail "T5h direct execution of test-lib.sh fails" "must be sourced" bash "$TEST_LIB"
expect_fail "T5i run-test on test-lib.sh fails" "must be sourced" bash "$RUN_TEST" "$TEST_LIB"
expect_fail "T5j run-test with no args fails" "usage:" bash "$RUN_TEST"
expect_fail "T5k run-test on missing file fails" "not found" bash "$RUN_TEST" "$TMP/no_such_test.sh"
expect_fail "T5l run-test on directory fails" "not found" bash "$RUN_TEST" "$TMP"

cat > "$TMP/t5_prefix.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
printf 'prefix QS-TEST-DONE %s\n' "\$_QS_TEST_NONCE"
SH
expect_fail "T5m prefixed marker line fails" "without exact trailing" bash "$RUN_TEST" "$TMP/t5_prefix.sh"

cat > "$TMP/t5_crlf.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
printf 'QS-TEST-DONE %s\r\n' "\$_QS_TEST_NONCE"
SH
expect_fail "T5n CRLF marker fails" "without exact trailing" bash "$RUN_TEST" "$TMP/t5_crlf.sh"

# T5o: stdout streams live via tee (visible BEFORE exit) and survives SIGTERM cancellation.
cat > "$TMP/t5_stream_term.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "STREAMED-BEFORE-TERM"
printf '%s\n' "\$\$" > "$TMP/stream_child.pid"
exec sleep 30
SH
rm -f "$TMP/stream_child.pid" "$TMP/stream.out"
/bin/bash "$RUN_TEST" "$TMP/t5_stream_term.sh" >"$TMP/stream.out" 2>&1 &
stream_pid=$!
for _ in $(seq 1 50); do
  [ -s "$TMP/stream_child.pid" ] && grep -Fq "STREAMED-BEFORE-TERM" "$TMP/stream.out" 2>/dev/null && break
  sleep 0.1
done
seen_live=0
if grep -Fq "STREAMED-BEFORE-TERM" "$TMP/stream.out" 2>/dev/null; then
  seen_live=1
fi
child_pid="$(cat "$TMP/stream_child.pid" 2>/dev/null || true)"
if [ -n "$child_pid" ]; then
  kill -TERM "$child_pid" 2>/dev/null || true
fi
stream_rc=0
wait "$stream_pid" 2>/dev/null || stream_rc=$?
if [ "$seen_live" -eq 1 ] && [ "$stream_rc" -eq 143 ] && grep -Fq "STREAMED-BEFORE-TERM" "$TMP/stream.out"; then
  pass "T5o stdout streams live via tee before exit and survives SIGTERM (rc=143)"
else
  fail "T5o streaming on SIGTERM" "live=$seen_live rc=$stream_rc out=$(cat "$TMP/stream.out" 2>/dev/null || true)"
fi

# T6: live [[ ]] fixes (G12 check-mlx-abi.sh:7-8, G14 package-qpk.sh:15) actually fail on /bin/bash.
MLX_FAKE="$TMP/mlx-c-fake"
mkdir -p "$MLX_FAKE/mlx/c"
printf 'int x;\n' > "$MLX_FAKE/mlx/c/mlx.h"
git -C "$MLX_FAKE" init -q -b main
git -C "$MLX_FAKE" -c commit.gpgsign=false -c user.name=fx -c user.email=fx add -A
git -C "$MLX_FAKE" -c commit.gpgsign=false -c user.name=fx -c user.email=fx commit -qm init
expect_fail "T6a check-mlx-abi.sh fails closed on wrong mlx-c commit under /bin/bash" "does not match pin" \
  /bin/bash "$ROOT/scripts/check-mlx-abi.sh" "$MLX_FAKE"

# Copy check-mlx-abi.sh with pin set to MLX_FAKE's HEAD and dirty mlx/c to test line 8.
FAKE_SHA="$(git -C "$MLX_FAKE" rev-parse HEAD)"
mkdir -p "$TMP/abi-repo/scripts"
sed "s/^pin=.*/pin=${FAKE_SHA}/" "$ROOT/scripts/check-mlx-abi.sh" > "$TMP/abi-repo/scripts/check-mlx-abi.sh"
printf '// dirty\n' >> "$MLX_FAKE/mlx/c/mlx.h"
expect_fail "T6b check-mlx-abi.sh fails closed on dirty mlx/c tree under /bin/bash" "dirty mlx/c tree" \
  /bin/bash "$TMP/abi-repo/scripts/check-mlx-abi.sh" "$MLX_FAKE"

# Copy package-qpk.sh into a scratch repo with an invalid version in packages/quickpack/quickpack.yaml.
mkdir -p "$TMP/pkg-repo/scripts" "$TMP/pkg-repo/packages/quickpack"
cp "$ROOT/scripts/package-qpk.sh" "$TMP/pkg-repo/scripts/package-qpk.sh"
printf 'package:\n  name: quickpack\n  version: not-a-semver\n' > "$TMP/pkg-repo/packages/quickpack/quickpack.yaml"
target_arg="linux-x86_64"
if [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ]; then
  target_arg="darwin-arm64"
fi
expect_fail "T6c package-qpk.sh fails closed on invalid SemVer version under /bin/bash" "invalid version 'not-a-semver'" \
  /bin/bash "$TMP/pkg-repo/scripts/package-qpk.sh" "$target_arg"

echo "run-test suite: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
qs_test_done
