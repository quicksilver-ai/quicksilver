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
  if [ "$rc" -ne 0 ] && grep -Fq -- "$needle" <<< "$out"; then
    pass "$label"
  else
    fail "$label" "rc=$rc expected '$needle' got: $out"
  fi
}

# T1: bash 3.2 #533 set -u abort in eval, /bin/bash explicit, set -e, mid-file syntax error.
cat > "$TMP/t1_setu.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
tdir="\$(mktemp -d)"
trap 'rm -rf "\$tdir"; echo "trap-ran"' EXIT
echo "before-unset"
if grep -Fq needle "\$unset_root_var/quickpack.yaml" || grep -Fq other "\$unset_root_var/quickpack.yaml"; then
  echo "matched"
fi
echo "after-unset"
SH
chmod 755 "$TMP/t1_setu.sh"
if [ "${BASH_VERSINFO[0]}" -eq 3 ]; then
  expect_fail "T1a #533 set -u unset var in if-or with EXIT trap fails through run-test (exited 0 caught)" "exited 0 without reaching end of script" \
    /bin/bash "$RUN_TEST" "$TMP/t1_setu.sh"
else
  expect_fail "T1a #533 set -u unset var in if-or with EXIT trap fails through run-test" "run-test: FAIL" \
    /bin/bash "$RUN_TEST" "$TMP/t1_setu.sh"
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
    if [ "$raw_rc" -eq 0 ] && ! grep -Fq "REACHED-END" <<< "$raw_out"; then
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
cat > "$TMP/t1c_bin_bash.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "ran-under-bin-bash"
SH
t1c_out="$(PATH="$FAKE_BASH_DIR:$PATH" /bin/bash "$RUN_TEST" "$TMP/t1c_bin_bash.sh" 2>&1)"
if grep -Fq "ran-under-bin-bash" <<< "$t1c_out" && ! grep -Fq "FAKE-PATH-BASH-RAN" <<< "$t1c_out"; then
  pass "T1c run-test invokes /bin/bash explicitly and ignores PATH bash"
else
  fail "T1c /bin/bash explicit" "out=$t1c_out"
fi

cat > "$TMP/t1d_sete.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
false
echo "after-false"
SH
expect_fail "T1d set -e failing simple command stops eval and fails" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t1d_sete.sh"

cat > "$TMP/t1e_syntax.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "before-syntax-err"
if then fi
echo "after-syntax-err"
SH
expect_fail "T1e mid-file syntax error fails run-test" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t1e_syntax.sh"

# T2: rev 3.1 completion-bypass probes (each must fail).
cat > "$TMP/t2a_return.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
return 0
echo "after-return"
SH
expect_fail "T2a top-level return 0 fails under eval" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t2a_return.sh"

cat > "$TMP/t2b_err_return.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
trap 'return 0' ERR
false
echo "after-err-return"
SH
expect_fail "T2b trap return 0 on ERR fails under eval" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t2b_err_return.sh"

cat > "$TMP/t2c_set_plus_e.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
set +e
false
SH
expect_fail "T2c set +e with failing last command fails" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t2c_set_plus_e.sh"

cat > "$TMP/t2d_bg_subshell.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
( echo "done" ) &
wait
exit 0
SH
expect_fail "T2d background/subshell print followed by early exit 0 fails" "exited 0 without reaching end of script" \
  /bin/bash "$RUN_TEST" "$TMP/t2d_bg_subshell.sh"

cat > "$TMP/t2e_exec.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
exec /usr/bin/true
SH
expect_fail "T2e exec replacing test shell fails" "exited 0 without reaching end of script" \
  /bin/bash "$RUN_TEST" "$TMP/t2e_exec.sh"

cat > "$TMP/t2f_early_exit.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "stopping early"
exit 0
SH
expect_fail "T2f explicit early exit 0 fails" "exited 0 without reaching end of script" \
  /bin/bash "$RUN_TEST" "$TMP/t2f_early_exit.sh"

cat > "$TMP/t2g_failing_exit_trap.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
trap 'exit 1' EXIT
echo "body ok"
SH
expect_fail "T2g failing EXIT trap fails even after body finishes" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t2g_failing_exit_trap.sh"

cat > "$TMP/t2h_parent_calls_early.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
/bin/bash "$RUN_TEST" "$TMP/t2f_early_exit.sh"
SH
expect_fail "T2h parent fails when nested run-test child stops early" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t2h_parent_calls_early.sh"

cat > "$TMP/t2_child_ok.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "child ok"
SH
cat > "$TMP/t2i_parent_stops_after_child.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
/bin/bash "$RUN_TEST" "$TMP/t2_child_ok.sh"
exit 0
SH
expect_fail "T2i passing child done file cannot satisfy parent that exits 0 early" "exited 0 without reaching end of script" \
  /bin/bash "$RUN_TEST" "$TMP/t2i_parent_stops_after_child.sh"

cat > "$TMP/t2j_no_sete.sh" <<SH
#!/usr/bin/env bash
source "$TEST_LIB"
false
echo "after-false"
SH
expect_fail "T2j body without set -e fails on false via runner -e" "run-test: FAIL" \
  /bin/bash "$RUN_TEST" "$TMP/t2j_no_sete.sh"

# T3: test-lib.sh unexported guard variable.
expect_fail "T3a direct bash run fails test-lib.sh guard" "must be sourced by a test script run through scripts/ci/run-test" \
  /bin/bash "$TMP/t2_child_ok.sh"

cat > "$TMP/t3b_nested_plain_bash.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
/bin/bash "$TMP/t2_child_ok.sh"
SH
expect_fail "T3b nested plain bash call fails because qs_run_test_shell is unexported" "must be sourced by a test script run through scripts/ci/run-test" \
  /bin/bash "$RUN_TEST" "$TMP/t3b_nested_plain_bash.sh"

expect_fail "T3c direct execution of test-lib.sh fails" "must be sourced" /bin/bash "$TEST_LIB"
expect_fail "T3d run-test invoked directly on test-lib.sh fails" "must be sourced" /bin/bash "$RUN_TEST" "$TEST_LIB"

cat > "$TMP/t3e_env_unexported.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
leaked="\$(/bin/bash -c 'printf "%s" "\${qs_run_test_shell:-UNSET}"')"
[ "\$leaked" = "UNSET" ] || { echo "leaked qs_run_test_shell=\$leaked" >&2; exit 1; }
SH
if env qs_run_test_shell=1 /bin/bash "$RUN_TEST" "$TMP/t3e_env_unexported.sh" >/dev/null 2>&1; then
  pass "T3e run-test unsets inherited qs_run_test_shell so it stays unexported"
else
  fail "T3e unexported guard var" "expected pass"
fi

# T3f: test-lib.sh refuses an exported guard variable (plain -x and readonly -rx).
expect_fail "T3f1 env qs_run_test_shell=1 direct bash run refused by test-lib.sh" "must be sourced by a test script run through scripts/ci/run-test" \
  env qs_run_test_shell=1 /bin/bash "$TMP/t2_child_ok.sh"

expect_fail "T3f2 readonly+exported (-rx) qs_run_test_shell refused by test-lib.sh" "must be sourced by a test script run through scripts/ci/run-test" \
  /bin/bash -c 'export qs_run_test_shell=1; readonly qs_run_test_shell; decl="$(declare -p qs_run_test_shell)"; case "$decl" in *" -rx "*|*" -xr "*) ;; *) echo "unexpected decl: $decl" >&2; exit 9 ;; esac; source "$1"' _ "$TEST_LIB"

# T3g: test-lib.sh refuses to load twice in one shell (blocks sourcing another test from a body).
cat > "$TMP/t3g_second.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "SECOND-SHOULD-NOT-RUN"
SH
cat > "$TMP/t3g_source_other.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
source "$TMP/t3g_second.sh"
SH
expect_fail "T3g1 run-test body sourcing a second test is refused by load-once guard" "cannot load test-lib.sh more than once" \
  /bin/bash "$RUN_TEST" "$TMP/t3g_source_other.sh"

cat > "$TMP/t3g_subshell_dot.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
( . "$TMP/t3g_second.sh" )
SH
expect_fail "T3g2 subshell sourcing a second test via dot is refused by load-once guard" "cannot load test-lib.sh more than once" \
  /bin/bash "$RUN_TEST" "$TMP/t3g_subshell_dot.sh"

if env qs_test_lib_loaded=1 /bin/bash "$RUN_TEST" "$TMP/t2_child_ok.sh" >/dev/null 2>&1; then
  pass "T3g3 run-test unsets inherited qs_test_lib_loaded so legitimate runs still pass"
else
  fail "T3g3 unset qs_test_lib_loaded" "expected pass"
fi

# T4: happy path ($0, args with spaces, stdin, cd + relative TMPDIR, symlink, shadowed names).
cat > "$TMP/t4a_happy.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
self_dir="\$(cd "\$(dirname "\$0")" && pwd -P)"
/bin/bash "$RUN_TEST" "$TMP/t2_child_ok.sh"
cd /tmp
stdin_line="\$(cat)"
printf 'dir=%s argc=%d a1=[%s] a2=[%s] a3=[%s] in=[%s]\n' "\$self_dir" "\$#" "\$1" "\$2" "\$3" "\$stdin_line"
SH
ln -s "$TMP/t4a_happy.sh" "$TMP/t4a_symlink.sh"
mkdir -p "$TMP/reltmp"
t4a_out="$(cd "$TMP" && printf 'stdin-payload' | TMPDIR="reltmp" /bin/bash "$RUN_TEST" "$TMP/t4a_symlink.sh" "hello world" "" "--flag=1")"
tmp_real="$(cd "$TMP" && pwd -P)"
if grep -Fq "dir=${tmp_real} argc=3 a1=[hello world] a2=[] a3=[--flag=1] in=[stdin-payload]" <<< "$t4a_out" \
   && grep -Fq "child ok" <<< "$t4a_out"; then
  pass "T4a happy path preserves \$0, args with spaces, stdin, cd+relative TMPDIR, symlink, and nested run-test"
else
  fail "T4a happy path" "out=$t4a_out"
fi

mkdir -p "$TMP/dir with space"
cp "$TMP/t2_child_ok.sh" "$TMP/dir with space/child test.sh"
if /bin/bash "$RUN_TEST" "$TMP/dir with space/child test.sh" >/dev/null 2>&1; then
  pass "T4b script path containing spaces passes"
else
  fail "T4b script path with spaces" "expected pass"
fi

cat > "$TMP/t4c_shadow.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
printf() { return 1; }
tmp="clobbered"
rc=99
marker="clobbered"
done_file="/nonexistent"
qs_body="clobbered"
: "\$tmp" "\$rc" "\$marker" "\$done_file" "\$qs_body"
SH
if /bin/bash "$RUN_TEST" "$TMP/t4c_shadow.sh" >/dev/null 2>&1; then
  pass "T4c shadowed printf function and runner-like variables cannot break completion"
else
  fail "T4c shadowed names" "expected pass"
fi

# T5: runner error paths and INT/TERM signal forwarding with live streaming.
rc_5a=0; out_5a="$(/bin/bash "$RUN_TEST" 2>&1)" || rc_5a=$?
if [ "$rc_5a" -eq 2 ] && grep -Fq "usage:" <<< "$out_5a"; then
  pass "T5a run-test with no args exits 2"
else
  fail "T5a no args" "rc=$rc_5a out=$out_5a"
fi
expect_fail "T5b run-test on missing file fails" "not found" /bin/bash "$RUN_TEST" "$TMP/no_such_test.sh"
expect_fail "T5c run-test on directory fails" "not found" /bin/bash "$RUN_TEST" "$TMP"

cat > "$TMP/t5d_rc7.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
exit 7
SH
rc_5d=0; out_5d="$(/bin/bash "$RUN_TEST" "$TMP/t5d_rc7.sh" 2>&1)" || rc_5d=$?
if [ "$rc_5d" -eq 7 ] && grep -Fq "exit 7" <<< "$out_5d"; then
  pass "T5d non-zero exit code preserved (exit 7)"
else
  fail "T5d exit 7" "rc=$rc_5d out=$out_5d"
fi

if python3 - "$RUN_TEST" "$TEST_LIB" "$TMP" <<'PY'
import os, signal, subprocess, sys, time

run_test, test_lib, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
for sig_name, sig, expected_rc in [("INT", signal.SIGINT, 130), ("TERM", signal.SIGTERM, 143)]:
    pid_file = os.path.join(tmp, f"sig_body_{sig_name}.pid")
    log_file = os.path.join(tmp, f"sig_body_{sig_name}.log")
    script = os.path.join(tmp, f"t5_sig_{sig_name}.sh")
    with open(script, "w") as f:
        f.write(f"""#!/usr/bin/env bash
set -euo pipefail
source {test_lib!r}
echo "$$" > {pid_file!r}
echo "STREAMED-BEFORE-{sig_name}"
sleep 30
echo "NEVER-REACHED"
""")
    def reset_sigs():
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with open(log_file, "wb") as lf:
        p = subprocess.Popen(["/bin/bash", run_test, script], stdout=lf, stderr=subprocess.STDOUT, preexec_fn=reset_sigs)
        t0 = time.monotonic()
        while not (os.path.exists(pid_file) and os.path.getsize(pid_file) > 0):
            if time.monotonic() - t0 > 5.0:
                p.kill()
                raise SystemExit(f"{sig_name}: body failed to start")
            time.sleep(0.05)
        time.sleep(0.1)
        body_pid = int(open(pid_file).read().strip())
        p.send_signal(sig)
        try:
            rc = p.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            p.kill()
            raise SystemExit(f"{sig_name}: runner hung past 5s")
    alive = True
    try:
        os.kill(body_pid, 0)
    except OSError:
        alive = False
    out = open(log_file).read()
    if rc != expected_rc or alive or f"STREAMED-BEFORE-{sig_name}" not in out or "NEVER-REACHED" in out:
        raise SystemExit(f"{sig_name}: rc={rc} exp={expected_rc} alive={alive} out={out!r}")
PY
then
  pass "T5e SIGINT (130) and SIGTERM (143) stop eval body promptly and preserve streamed output"
else
  fail "T5e signal forwarding" "INT/TERM forwarding probe failed"
fi

mkdir -p "$TMP/keep-cwd"
printf 'sentinel\n' > "$TMP/keep-cwd/keep.txt"
rc_5f=0; (cd "$TMP/keep-cwd" && TMPDIR="$TMP/missing-tmpdir" /bin/bash "$RUN_TEST" "$TMP/t2_child_ok.sh" >/dev/null 2>&1) || rc_5f=$?
if [ "$rc_5f" -ne 0 ] && [ -f "$TMP/keep-cwd/keep.txt" ]; then
  pass "T5f nonexistent TMPDIR fails cleanly without touching CWD"
else
  fail "T5f bad TMPDIR" "rc=$rc_5f keep=$(test -f "$TMP/keep-cwd/keep.txt" && echo yes || echo no)"
fi

cat > "$TMP/t5g_int_default.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
kill -INT "\$\$"
echo "AFTER-INT"
SH
rc_5g1=0; out_5g1="$(/bin/bash "$RUN_TEST" "$TMP/t5g_int_default.sh" 2>&1)" || rc_5g1=$?

cat > "$TMP/t5g_int_trap.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
trap 'echo "CAUGHT-BODY-INT"; exit 130' INT
kill -INT "\$\$"
echo "AFTER-INT"
SH
rc_5g2=0; out_5g2="$(/bin/bash "$RUN_TEST" "$TMP/t5g_int_trap.sh" 2>&1)" || rc_5g2=$?
if [ "$rc_5g1" -eq 130 ] && ! grep -Fq "AFTER-INT" <<< "$out_5g1" \
   && [ "$rc_5g2" -eq 130 ] && grep -Fq "CAUGHT-BODY-INT" <<< "$out_5g2" && ! grep -Fq "AFTER-INT" <<< "$out_5g2"; then
  pass "T5g eval body has SIGINT restored to SIG_DFL (default termination and body INT trap both work)"
else
  fail "T5g body SIGINT" "rc1=$rc_5g1 out1=$out_5g1 rc2=$rc_5g2 out2=$out_5g2"
fi

CLEAN_TMP="$TMP/clean-tmpdir"
mkdir -p "$CLEAN_TMP"
TMPDIR="$CLEAN_TMP" /bin/bash "$RUN_TEST" "$TMP/t2_child_ok.sh" >/dev/null 2>&1
left_pass="$(find "$CLEAN_TMP" -mindepth 1 -name 'qs-run-test.*' | wc -l | tr -d ' ')"
TMPDIR="$CLEAN_TMP" /bin/bash "$RUN_TEST" "$TMP/t5d_rc7.sh" >/dev/null 2>&1 || true
left_fail="$(find "$CLEAN_TMP" -mindepth 1 -name 'qs-run-test.*' | wc -l | tr -d ' ')"
python3 - "$RUN_TEST" "$TEST_LIB" "$TMP" "$CLEAN_TMP" <<'PY'
import os, signal, subprocess, sys, time

run_test, test_lib, tmp, clean_tmp = sys.argv[1:5]
env = os.environ.copy()
env["TMPDIR"] = clean_tmp
for sig_name, sig in [("TERM", signal.SIGTERM), ("INT", signal.SIGINT)]:
    pid_file = os.path.join(tmp, f"clean_sig_{sig_name}.pid")
    script = os.path.join(tmp, f"t5h_sig_{sig_name}.sh")
    with open(script, "w") as f:
        f.write(f"#!/usr/bin/env bash\nset -euo pipefail\nsource {test_lib!r}\necho \"$$\" > {pid_file!r}\nsleep 30\n")
    def reset_sigs():
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    p = subprocess.Popen(["/bin/bash", run_test, script], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=reset_sigs)
    t0 = time.monotonic()
    while not (os.path.exists(pid_file) and os.path.getsize(pid_file) > 0):
        if time.monotonic() - t0 > 5.0:
            p.kill()
            raise SystemExit(f"{sig_name}: start timeout")
        time.sleep(0.05)
    time.sleep(0.1)
    p.send_signal(sig)
    p.wait(timeout=5.0)
PY
left_sig="$(find "$CLEAN_TMP" -mindepth 1 -name 'qs-run-test.*' | wc -l | tr -d ' ')"
if [ "$left_pass" = "0" ] && [ "$left_fail" = "0" ] && [ "$left_sig" = "0" ]; then
  pass "T5h zero leftover qs-run-test.* temp dirs after pass, fail, TERM, and INT"
else
  fail "T5h leftover temp dirs" "pass=$left_pass fail=$left_fail sig=$left_sig"
fi

cat > "$TMP/t5i_sigpipe.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
set +e
yes | head -n 1 >/dev/null
ps0="\${PIPESTATUS[0]}"
set -e
echo "PIPE_RC=\$ps0"
SH
if python3 - "$RUN_TEST" "$TMP/t5i_sigpipe.sh" <<'PY'
import signal, subprocess, sys

run_test, script = sys.argv[1:3]

p_dfl = subprocess.run(
    ["/bin/bash", run_test, script],
    preexec_fn=lambda: signal.signal(signal.SIGPIPE, signal.SIG_DFL),
    restore_signals=True,
    capture_output=True,
    text=True,
    timeout=5.0,
)
if p_dfl.returncode != 0 or p_dfl.stdout != "PIPE_RC=141\n" or p_dfl.stderr != "":
    raise SystemExit(f"SIG_DFL failed: rc={p_dfl.returncode} out={p_dfl.stdout!r} err={p_dfl.stderr!r}")

p_bash_ign = subprocess.run(
    ["/bin/bash", "-c", 'set +e; yes | head -n 1 >/dev/null; echo "PIPE_RC=${PIPESTATUS[0]}"'],
    preexec_fn=lambda: signal.signal(signal.SIGPIPE, signal.SIG_IGN),
    restore_signals=False,
    capture_output=True,
    text=True,
    timeout=5.0,
)
p_ign = subprocess.run(
    ["/bin/bash", run_test, script],
    preexec_fn=lambda: signal.signal(signal.SIGPIPE, signal.SIG_IGN),
    restore_signals=False,
    capture_output=True,
    text=True,
    timeout=5.0,
)
if (
    p_ign.returncode != 0
    or p_ign.stdout != p_bash_ign.stdout
    or p_ign.stdout == "PIPE_RC=141\n"
    or "Broken pipe" not in p_ign.stderr
):
    raise SystemExit(
        f"SIG_IGN failed: rc={p_ign.returncode} out={p_ign.stdout!r} "
        f"bash_out={p_bash_ign.stdout!r} err={p_ign.stderr!r}"
    )
PY
then
  pass "T5i SIGPIPE disposition preserved in both directions (SIG_DFL -> 141 clean stderr; SIG_IGN -> 1 EPIPE)"
else
  fail "T5i SIGPIPE preserved" "two-way SIGPIPE preservation probe failed"
fi

cat > "$TMP/t5j_pty_read.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
rc=0
IFS= read -r line || rc=\$?
echo "READ_RC=\$rc LINE=\${line:-}"
SH
if python3 - "$RUN_TEST" "$TMP/t5j_pty_read.sh" <<'PY'
import fcntl, os, pty, signal, subprocess, sys, termios

run_test, script = sys.argv[1:3]
master, slave = pty.openpty()
def attach_ctty():
    os.setsid()
    fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
p = subprocess.Popen(
    ["/bin/bash", run_test, script],
    stdin=slave,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    preexec_fn=attach_ctty,
    close_fds=True,
    text=True,
)
os.close(slave)
try:
    try:
        out, err = p.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.kill(p.pid, signal.SIGTERM)
            p.wait(timeout=2.0)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(timeout=2.0)
        raise SystemExit("run-test hung on TTY stdin read (SIGTTIN)")
finally:
    os.close(master)
if p.returncode != 0 or out != "READ_RC=1 LINE=\n" or err != "":
    raise SystemExit(f"unexpected PTY read result: rc={p.returncode} out={out!r} err={err!r}")
PY
then
  pass "T5j TTY stdin is detached to /dev/null so body read gets EOF instead of hanging on SIGTTIN"
else
  fail "T5j PTY stdin read" "PTY stdin probe failed or hung"
fi

cat > "$TMP/t5k_trivial.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
:
SH
if python3 - "$RUN_TEST" "$TMP/t5k_trivial.sh" <<'PY'
import signal, subprocess, sys

run_test, script = sys.argv[1:3]
for i in range(1, 101):
    p = subprocess.run(
        ["/bin/bash", run_test, script],
        preexec_fn=lambda: signal.signal(signal.SIGPIPE, signal.SIG_DFL),
        restore_signals=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if p.returncode != 0 or p.stderr != "":
        raise SystemExit(f"run {i}/100 failed: rc={p.returncode} stderr={p.stderr!r}")
PY
then
  pass "T5k 100 consecutive trivial runs exit 0 with strictly empty stderr (#594)"
else
  fail "T5k 100 clean-stderr runs" "stderr noise or non-zero exit during 100 runs"
fi

if python3 - "$RUN_TEST" "$TEST_LIB" "$TMP" <<'PY'
import os, signal, subprocess, sys, time

run_test, test_lib, tmp = sys.argv[1:4]
for sig_name, sig, expected_rc in [("TERM", signal.SIGTERM, 143), ("INT", signal.SIGINT, 130)]:
    gc_pid_file = os.path.join(tmp, f"t5l_gc_{sig_name}.pid")
    script = os.path.join(tmp, f"t5l_gc_{sig_name}.sh")
    with open(script, "w") as f:
        f.write(
            f"#!/usr/bin/env bash\n"
            f"set -euo pipefail\n"
            f"source {test_lib!r}\n"
            f"( sleep 30 & echo \"$!\" > {gc_pid_file!r}; wait ) &\n"
            f"wait\n"
        )
    def reset_sigs():
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    p = subprocess.Popen(
        ["/bin/bash", run_test, script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=reset_sigs,
    )
    gc_pid = None
    try:
        t0 = time.monotonic()
        while not (os.path.exists(gc_pid_file) and os.path.getsize(gc_pid_file) > 0):
            if time.monotonic() - t0 > 5.0:
                p.kill()
                raise SystemExit(f"{sig_name}: grandchild pid file timeout")
            time.sleep(0.05)
        gc_pid = int(open(gc_pid_file).read().strip())
        p.send_signal(sig)
        rc = p.wait(timeout=5.0)
        if rc != expected_rc:
            raise SystemExit(f"{sig_name}: rc={rc}, expected {expected_rc}")
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(gc_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        if alive:
            raise SystemExit(f"{sig_name}: grandchild pid {gc_pid} still alive after 2s")
    finally:
        if gc_pid is not None:
            try:
                os.kill(gc_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
PY
then
  pass "T5l TERM (143) and INT (130) kill background sleep grandchildren within 2s"
else
  fail "T5l grandchild cleanup" "grandchild survived TERM or INT or wrong exit code"
fi

HUP_TMP="$TMP/hup-tmpdir"
mkdir -p "$HUP_TMP"
if python3 - "$RUN_TEST" "$TEST_LIB" "$TMP" "$HUP_TMP" <<'PY'
import os, signal, subprocess, sys, time

run_test, test_lib, tmp, hup_tmp = sys.argv[1:5]
body_pid_file = os.path.join(tmp, "t5m_hup.pid")
script = os.path.join(tmp, "t5m_hup.sh")
with open(script, "w") as f:
    f.write(
        f"#!/usr/bin/env bash\n"
        f"set -euo pipefail\n"
        f"source {test_lib!r}\n"
        f"echo \"$$\" > {body_pid_file!r}\n"
        f"sleep 30\n"
    )
env = os.environ.copy()
env["TMPDIR"] = hup_tmp
def reset_sigs():
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
p = subprocess.Popen(
    ["/bin/bash", run_test, script],
    env=env,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    preexec_fn=reset_sigs,
)
body_pid = None
try:
    t0 = time.monotonic()
    while not (os.path.exists(body_pid_file) and os.path.getsize(body_pid_file) > 0):
        if time.monotonic() - t0 > 5.0:
            p.kill()
            raise SystemExit("HUP: body pid file timeout")
        time.sleep(0.05)
    body_pid = int(open(body_pid_file).read().strip())
    time.sleep(0.1)
    p.send_signal(signal.SIGHUP)
    rc = p.wait(timeout=5.0)
    if rc != 129:
        raise SystemExit(f"HUP: rc={rc}, expected 129")
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(body_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    if alive:
        raise SystemExit(f"HUP: body pid {body_pid} still alive after 2s")
finally:
    if body_pid is not None:
        try:
            os.kill(body_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
PY
then
  left_hup="$(find "$HUP_TMP" -mindepth 1 -name 'qs-run-test.*' | wc -l | tr -d ' ')"
  if [ "$left_hup" = "0" ]; then
    pass "T5m SIGHUP (129) stops eval body and leaves zero qs-run-test.* temp dirs"
  else
    fail "T5m SIGHUP forwarding" "leftover temp dirs: $left_hup"
  fi
else
  fail "T5m SIGHUP forwarding" "HUP forwarding probe failed"
fi

cat > "$TMP/t5n_tty_stderr.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
echo "BODY-OUT"
echo "BODY-STDERR-MARK" >&2
SH
if python3 - "$RUN_TEST" "$TMP/t5n_tty_stderr.sh" <<'PY'
import fcntl, os, pty, signal, subprocess, sys, termios

run_test, script = sys.argv[1:3]
master, slave = pty.openpty()
def attach_ctty():
    os.setsid()
    fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
p = subprocess.Popen(
    ["/bin/bash", run_test, script],
    stdin=slave,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    preexec_fn=attach_ctty,
    close_fds=True,
    text=True,
)
os.close(slave)
try:
    try:
        out, err = p.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        os.kill(p.pid, signal.SIGKILL)
        p.wait(timeout=2.0)
        raise SystemExit("T5n: TTY stderr probe timed out")
finally:
    os.close(master)
if p.returncode != 0 or out != "BODY-OUT\n" or err != "BODY-STDERR-MARK\n":
    raise SystemExit(f"T5n: rc={p.returncode} out={out!r} err={err!r}")
PY
then
  pass "T5n TTY-stdin body stderr reaches run-test stderr intact"
else
  fail "T5n TTY stderr" "TTY-stdin body lost stderr or failed"
fi

cat > "$TMP/t5o_no_fd9.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
if [ -e /dev/fd/9 ]; then
  echo "BODY-HAS-FD9" >&2
  exit 1
fi
if ( : >&9 ) 2>/dev/null; then
  echo "BODY-WRITABLE-FD9" >&2
  exit 1
fi
echo "BODY-NO-FD9"
SH
if python3 - "$RUN_TEST" "$TMP/t5o_no_fd9.sh" "$TMP/t5o_caller_fd9.txt" <<'PY'
import fcntl, os, pty, signal, subprocess, sys, termios

run_test, script, fd9_path = sys.argv[1:4]
fd9_raw = os.open(fd9_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
if fd9_raw != 9:
    os.dup2(fd9_raw, 9)
    os.close(fd9_raw)
try:
    # Piped (non-TTY) branch with caller fd 9 open.
    p_pipe = subprocess.run(
        ["/bin/bash", run_test, script],
        input="",
        capture_output=True,
        text=True,
        close_fds=True,
        pass_fds=(9,),
        timeout=5.0,
    )
    if p_pipe.returncode != 0 or p_pipe.stdout != "BODY-NO-FD9\n" or p_pipe.stderr != "":
        raise SystemExit(
            f"T5o piped failed: rc={p_pipe.returncode} out={p_pipe.stdout!r} err={p_pipe.stderr!r}"
        )

    # TTY branch with caller fd 9 open.
    master, slave = pty.openpty()
    def attach_ctty():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
    p_tty = subprocess.Popen(
        ["/bin/bash", run_test, script],
        stdin=slave,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=attach_ctty,
        close_fds=True,
        pass_fds=(9,),
        text=True,
    )
    os.close(slave)
    try:
        try:
            out, err = p_tty.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            os.kill(p_tty.pid, signal.SIGKILL)
            p_tty.wait(timeout=2.0)
            raise SystemExit("T5o tty timed out")
    finally:
        os.close(master)
    if p_tty.returncode != 0 or out != "BODY-NO-FD9\n" or err != "":
        raise SystemExit(
            f"T5o tty failed: rc={p_tty.returncode} out={out!r} err={err!r}"
        )
finally:
    os.close(9)
PY
then
  pass "T5o body does not inherit caller fd 9 in piped or TTY branch"
else
  fail "T5o fd 9 closed" "body inherited fd 9 in piped or TTY branch"
fi

# T6: live [[ ]] fixes (G12 check-mlx-abi.sh:7-8, G14 package-qpk.sh:15) fail closed on /bin/bash.
MLX_FAKE="$TMP/mlx-c-fake"
mkdir -p "$MLX_FAKE/mlx/c"
printf 'int x;\n' > "$MLX_FAKE/mlx/c/mlx.h"
git -C "$MLX_FAKE" init -q -b main
git -C "$MLX_FAKE" -c commit.gpgsign=false -c user.name=fx -c user.email=fx add -A
git -C "$MLX_FAKE" -c commit.gpgsign=false -c user.name=fx -c user.email=fx commit -qm init
expect_fail "T6a check-mlx-abi.sh fails closed on wrong mlx-c commit under /bin/bash" "does not match pin" \
  /bin/bash "$RUN_TEST" "$ROOT/scripts/check-mlx-abi.sh" "$MLX_FAKE"

FAKE_SHA="$(git -C "$MLX_FAKE" rev-parse HEAD)"
mkdir -p "$TMP/abi-repo/scripts/ci"
cp "$TEST_LIB" "$TMP/abi-repo/scripts/ci/test-lib.sh"
sed "s/^pin=.*/pin=${FAKE_SHA}/" "$ROOT/scripts/check-mlx-abi.sh" > "$TMP/abi-repo/scripts/check-mlx-abi.sh"
printf '// dirty\n' >> "$MLX_FAKE/mlx/c/mlx.h"
expect_fail "T6b check-mlx-abi.sh fails closed on dirty mlx/c tree under /bin/bash" "dirty mlx/c tree" \
  /bin/bash "$RUN_TEST" "$TMP/abi-repo/scripts/check-mlx-abi.sh" "$MLX_FAKE"

mkdir -p "$TMP/pkg-repo/scripts" "$TMP/pkg-repo/packages/quickpack"
cp "$ROOT/scripts/package-qpk.sh" "$TMP/pkg-repo/scripts/package-qpk.sh"
cp "$ROOT/scripts/package-lib.sh" "$TMP/pkg-repo/scripts/package-lib.sh"
printf 'package:\n  name: quickpack\n  version: not-a-semver\n' > "$TMP/pkg-repo/packages/quickpack/quickpack.yaml"
target_arg="linux-x86_64"
if [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ]; then
  target_arg="darwin-arm64"
fi
expect_fail "T6c package-qpk.sh fails closed on invalid SemVer version under /bin/bash" "invalid version 'not-a-semver'" \
  /bin/bash "$TMP/pkg-repo/scripts/package-qpk.sh" "$target_arg"

# T6d: native package smoke runs package-qpk.sh and fails under run-test if an early exit 0 is injected after package-qpk.sh.
PKG_SMOKE_REPO="$TMP/pkg-smoke-repo"
PKG_SMOKE_CALLED="$TMP/pkg-smoke-called"
mkdir -p "$PKG_SMOKE_REPO/scripts/ci" "$PKG_SMOKE_REPO/packages/quickpack"
cp "$TEST_LIB" "$PKG_SMOKE_REPO/scripts/ci/test-lib.sh"
cp "$ROOT/packages/quickpack/quickpack.yaml" "$PKG_SMOKE_REPO/packages/quickpack/quickpack.yaml"
PKG_SMOKE_VER="$(awk '/^  version: / {print $2; exit}' "$PKG_SMOKE_REPO/packages/quickpack/quickpack.yaml")"
cat > "$PKG_SMOKE_REPO/scripts/package-qpk.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
touch "$PKG_SMOKE_CALLED"
target="\$1"
out="$PKG_SMOKE_REPO/zig-out/packages"
mkdir -p "\$out"
archive="qpk-${PKG_SMOKE_VER}-\${target}.tar.gz"
printf 'stub-archive\n' > "\$out/\$archive"
printf '0000000000000000000000000000000000000000000000000000000000000000  %s\n' "\$archive" > "\$out/\${archive}.sha256"
echo "qpk ${PKG_SMOKE_VER} (stub)"
SH
chmod 755 "$PKG_SMOKE_REPO/scripts/package-qpk.sh"
cp "$ROOT/scripts/test-package-qpk.sh" "$PKG_SMOKE_REPO/scripts/test-package-qpk.sh"
rm -f "$PKG_SMOKE_CALLED"
t6d_ok_rc=0
t6d_ok_out="$(/bin/bash "$RUN_TEST" "$PKG_SMOKE_REPO/scripts/test-package-qpk.sh" --native 2>&1)" || t6d_ok_rc=$?
awk '
  { print }
  /package-qpk\.sh" "\$NATIVE_TARGET"/ { print "  exit 0"; injected = 1 }
  END { if (!injected) exit 9 }
' "$ROOT/scripts/test-package-qpk.sh" > "$PKG_SMOKE_REPO/scripts/test-package-qpk.sh"
rm -f "$PKG_SMOKE_CALLED"
t6d_inj_rc=0
t6d_inj_out="$(/bin/bash "$RUN_TEST" "$PKG_SMOKE_REPO/scripts/test-package-qpk.sh" --native 2>&1)" || t6d_inj_rc=$?
if [ "$t6d_ok_rc" -eq 0 ] \
   && grep -Fq "PASS N1 native package-qpk.sh" <<< "$t6d_ok_out" \
   && [ "$t6d_inj_rc" -ne 0 ] \
   && [ -f "$PKG_SMOKE_CALLED" ] \
   && grep -Fq "exited 0 without reaching end of script" <<< "$t6d_inj_out"; then
  pass "T6d test-package-qpk.sh --native runs package-qpk.sh and fails under run-test on early exit 0 after package-qpk.sh"
else
  fail "T6d test-package-qpk.sh --native early exit 0" \
       "ok_rc=$t6d_ok_rc inj_rc=$t6d_inj_rc called=$(test -f "$PKG_SMOKE_CALLED" && echo yes || echo no) ok_out=$t6d_ok_out inj_out=$t6d_inj_out"
fi

# T6e: --native removes any stale archive and .sha256 before running package-qpk.sh.
PKG_STALE_REPO="$TMP/pkg-stale-repo"
PKG_STALE_HOST="$(uname -s)-$(uname -m)"
if [ "$PKG_STALE_HOST" = "Linux-aarch64" ]; then
  PKG_STALE_TARGET="linux-arm64"
elif [ "$PKG_STALE_HOST" = "Linux-x86_64" ]; then
  PKG_STALE_TARGET="linux-x86_64"
else
  PKG_STALE_TARGET="darwin-arm64"
fi
mkdir -p "$PKG_STALE_REPO/scripts/ci" "$PKG_STALE_REPO/packages/quickpack" "$PKG_STALE_REPO/zig-out/packages"
cp "$TEST_LIB" "$PKG_STALE_REPO/scripts/ci/test-lib.sh"
cp "$ROOT/packages/quickpack/quickpack.yaml" "$PKG_STALE_REPO/packages/quickpack/quickpack.yaml"
cp "$ROOT/scripts/test-package-qpk.sh" "$PKG_STALE_REPO/scripts/test-package-qpk.sh"
stale_archive="qpk-${PKG_SMOKE_VER}-${PKG_STALE_TARGET}.tar.gz"
printf 'stale-archive\n' > "$PKG_STALE_REPO/zig-out/packages/$stale_archive"
printf '0000000000000000000000000000000000000000000000000000000000000000  %s\n' "$stale_archive" \
  > "$PKG_STALE_REPO/zig-out/packages/${stale_archive}.sha256"
cat > "$PKG_STALE_REPO/scripts/package-qpk.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
echo "qpk ${PKG_SMOKE_VER} (no-build stub)"
SH
chmod 755 "$PKG_STALE_REPO/scripts/package-qpk.sh"
t6e_rc=0
t6e_out="$(/bin/bash "$RUN_TEST" "$PKG_STALE_REPO/scripts/test-package-qpk.sh" --native 2>&1)" || t6e_rc=$?
if [ "$t6e_rc" -ne 0 ] \
   && grep -Fq "FAIL N1 native package-qpk.sh" <<< "$t6e_out" \
   && grep -Fq "archive=no" <<< "$t6e_out" \
   && grep -Fq "sha=no" <<< "$t6e_out"; then
  pass "T6e test-package-qpk.sh --native deletes stale archive/.sha256 before package-qpk.sh and fails N1 on no-build"
else
  fail "T6e test-package-qpk.sh --native stale archive" "rc=$t6e_rc out=$t6e_out"
fi

# T7: callee-owned file-level gate (T7 root-cause design rev 2, bash/awk, no Python).
# Every tracked test-*/check-*/*_test .sh file (except scripts/ci/test-lib.sh) must contain
# exactly one unconditional `source "$<VAR>/scripts/ci/test-lib.sh"` line, preceded ONLY by:
#   1. line-1 shebang (`^#!`) — interpreter declaration;
#   2. blank lines — whitespace only, cannot execute;
#   3. comment lines (`^#`) — inert comments (including `# shellcheck source=`);
#   4. `set -euo pipefail` — strict shell flags (required before source so a failed source cannot fall through);
#   5. `<VAR>="$(cd "$(dirname "$0")/..[/..]" && pwd)"` (balanced or omitted outer quotes) — repo-root path bound to the source var;
#   6. `cd "$(dirname "$0")/..[/..]"` — repo-root cwd (required before `source "$PWD/scripts/ci/test-lib.sh"`).
# CRLF line endings are refused. Deny by default: no file exemptions.
check_test_lib_gate() {
  local repo_dir="$1"
  local files_rc=0 files_out="" errs=""
  files_out="$(git -C "$repo_dir" ls-files '*.sh' 2>&1)" || files_rc=$?
  if [ "$files_rc" -ne 0 ]; then
    echo "git ls-files failed (rc=$files_rc): $files_out"
    return 1
  fi
  local targets=""
  targets="$(grep -E '(^|/)(test-[^/]*|check-[^/]*|[^/]*_test)\.sh$' <<< "$files_out" | grep -v '^scripts/ci/test-lib\.sh$' | LC_ALL=C sort || true)"
  if [ -z "$targets" ]; then
    echo "no tracked test/check/*_test .sh files found in $repo_dir"
    return 1
  fi
  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    local full="${repo_dir}/${rel}"
    if [ ! -f "$full" ]; then
      errs="${errs}${rel}: tracked file missing on disk"$'\n'
      continue
    fi
    local file_err=""
    file_err="$(awk -v rel="$rel" '
      BEGIN { found = 0; bad_pre = 0; seen_strict = 0; seen_cd = 0; bad = "" }
      {
        if (index($0, "\r") > 0) {
          bad = bad rel ":" NR ": CRLF carriage return disallowed\n"
          next
        }
        if ($0 ~ /^source "\$(\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)\/scripts\/ci\/test-lib\.sh"$/) {
          found++
          if (found > 1) {
            bad = bad rel ":" NR ": duplicate test-lib.sh source line\n"
            next
          }
          if (seen_strict == 0) {
            bad = bad rel ":" NR ": missing set -euo pipefail before test-lib.sh source\n"
          }
          var_expr = $0
          sub(/^source "\$/, "", var_expr)
          sub(/\/scripts\/ci\/test-lib\.sh"$/, "", var_expr)
          gsub(/^[{}]|[{}]$/, "", var_expr)
          if (var_expr == "PWD") {
            if (seen_cd == 0) {
              bad = bad rel ":" NR ": source uses $PWD without allowlisted cd root line in preamble\n"
            }
          } else if (!(var_expr in assigned)) {
            bad = bad rel ":" NR ": source var $" var_expr " not assigned by allowlisted root line in preamble\n"
          }
          next
        }
        if (found == 0 && bad_pre == 0) {
          # Allowlisted preamble lines (see comment above check_test_lib_gate):
          if (NR == 1 && $0 ~ /^#!/) next
          if ($0 ~ /^[ \t]*$/) next
          if ($0 ~ /^[ \t]*#/) next
          if ($0 == "set -euo pipefail") { seen_strict = 1; next }
          if ($0 ~ /^[A-Za-z_][A-Za-z0-9_]*="\$\(cd "\$\(dirname "\$0"\)\/(\.\.\/)*\.\." && pwd\)"$/ \
              || $0 ~ /^[A-Za-z_][A-Za-z0-9_]*=\$\(cd "\$\(dirname "\$0"\)\/(\.\.\/)*\.\." && pwd\)$/) {
            lhs = substr($0, 1, index($0, "=") - 1)
            assigned[lhs] = 1
            next
          }
          if ($0 ~ /^cd "\$\(dirname "\$0"\)\/(\.\.\/)*\.\."$/) { seen_cd = 1; next }
          bad = bad rel ":" NR ": disallowed line before test-lib.sh source: " $0 "\n"
          bad_pre = 1
        }
      }
      END {
        if (found == 0) {
          bad = bad rel ": missing unconditional source \"$<VAR>/scripts/ci/test-lib.sh\"\n"
        }
        printf "%s", bad
      }
    ' "$full")"
    if [ -n "$file_err" ]; then
      errs="${errs}${file_err}"
    fi
  done <<< "$targets"
  if [ -n "$errs" ]; then
    printf '%s' "$errs"
    return 1
  fi
  return 0
}

t7_rc=0
t7_out="$(check_test_lib_gate "$ROOT" 2>&1)" || t7_rc=$?
if [ "$t7_rc" -eq 0 ] && [ -z "$t7_out" ]; then
  pass "T7 file-level gate: every tracked test/check/*_test .sh unconditionally sources test-lib.sh with allowlisted preamble only"
else
  fail "T7 file-level test-lib.sh gate" "rc=$t7_rc out=$t7_out"
fi

# T7a: fixture self-tests for check_test_lib_gate (must-fail and must-pass cases).
make_t7_fx() {
  local dir="$1" rel="$2" content="$3"
  rm -rf "$dir"
  mkdir -p "$dir/$(dirname "$rel")"
  git -C "$dir" init -q -b main
  printf '%s' "$content" > "$dir/$rel"
  git -C "$dir" add "$rel"
}

t7_fx_expect_fail() {
  local label="$1" dir="$2" rel="$3" needle="$4" content="$5"
  make_t7_fx "$dir" "$rel" "$content"
  local rc=0 out=""
  out="$(check_test_lib_gate "$dir" 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "$needle" <<< "$out"; then
    pass "$label"
  else
    fail "$label" "rc=$rc needle=$needle out=$out"
  fi
}

t7_fx_expect_pass() {
  local label="$1" dir="$2" rel="$3" content="$4"
  make_t7_fx "$dir" "$rel" "$content"
  local rc=0 out=""
  out="$(check_test_lib_gate "$dir" 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ] && [ -z "$out" ]; then
    pass "$label"
  else
    fail "$label" "rc=$rc out=$out"
  fi
}

t7_fx_expect_fail "T7a1 gate refuses test file missing test-lib.sh source" \
  "$TMP/t7-missing" "scripts/test-missing.sh" "missing unconditional source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\necho hi\n'

t7_fx_expect_fail "T7a2 gate refuses exit 0 before test-lib.sh source" \
  "$TMP/t7-exit" "scripts/test-exit.sh" "disallowed line before test-lib.sh source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nexit 0\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\nsource "$ROOT/scripts/ci/test-lib.sh"\n'

t7_fx_expect_fail "T7a3 gate refuses exec bash before test-lib.sh source" \
  "$TMP/t7-exec" "scripts/check-exec.sh" "disallowed line before test-lib.sh source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nexec bash x\ncd "$(dirname "$0")/.."\nsource "$PWD/scripts/ci/test-lib.sh"\n'

t7_fx_expect_fail "T7a4 gate refuses source inside if block" \
  "$TMP/t7-if" "scripts/test-if.sh" "disallowed line before test-lib.sh source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\nif true; then\n  source "$ROOT/scripts/ci/test-lib.sh"\nfi\n'

t7_fx_expect_fail "T7a5 gate refuses dot (.) instead of source" \
  "$TMP/t7-dot" "packages/foo/x_test.sh" "disallowed line before test-lib.sh source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nROOT="$(cd "$(dirname "$0")/../.." && pwd)"\n. "$ROOT/scripts/ci/test-lib.sh"\n'

t7_fx_expect_pass "T7a6 gate accepts comment containing exit, set -euo pipefail, and var root form" \
  "$TMP/t7-pass-var" "scripts/test-pass-var.sh" \
  $'#!/usr/bin/env bash\n# comment mentioning exit 0 and return 0\n\nset -euo pipefail\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\n# shellcheck source=scripts/ci/test-lib.sh\nsource "$ROOT/scripts/ci/test-lib.sh"\necho ok\n'

t7_fx_expect_pass "T7a7 gate accepts cd root form and PWD source" \
  "$TMP/t7-pass-cd" "scripts/check-pass-cd.sh" \
  $'#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")/.."\n# shellcheck source=scripts/ci/test-lib.sh\nsource "$PWD/scripts/ci/test-lib.sh"\necho ok\n'

t7_fx_expect_fail "T7a8 gate refuses missing set -euo pipefail before test-lib.sh source" \
  "$TMP/t7-no-strict" "scripts/test-no-strict.sh" "missing set -euo pipefail" \
  $'#!/usr/bin/env bash\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\nsource "$ROOT/scripts/ci/test-lib.sh"\nexit 0\n'

t7_fx_expect_fail "T7a9a gate refuses unset source var (never assigned in preamble)" \
  "$TMP/t7-unset-var" "scripts/test-unset-var.sh" "not assigned by allowlisted root line" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nsource "$ROOT/scripts/ci/test-lib.sh"\nexit 0\n'

t7_fx_expect_fail "T7a9b gate refuses unmatched source var (different from assigned root var)" \
  "$TMP/t7-unmatched-var" "scripts/test-unmatched-var.sh" "not assigned by allowlisted root line" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nDIR="$(cd "$(dirname "$0")/.." && pwd)"\nsource "$ROOT/scripts/ci/test-lib.sh"\nexit 0\n'

t7_fx_expect_fail "T7a10 gate refuses \$PWD source without allowlisted cd root line" \
  "$TMP/t7-pwd-no-cd" "scripts/test-pwd-no-cd.sh" "source uses \$PWD without allowlisted cd root line" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\nsource "$PWD/scripts/ci/test-lib.sh"\nexit 0\n'

t7_fx_expect_fail "T7a10b gate refuses PWD= root line followed by \$PWD source without cd" \
  "$TMP/t7-pwd-assign" "scripts/test-pwd-assign.sh" "source uses \$PWD without allowlisted cd root line" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nPWD=$(cd "$(dirname "$0")/.." && pwd)\nsource "$PWD/scripts/ci/test-lib.sh"\nexit 0\n'

t7_fx_expect_fail "T7a11a gate refuses unbalanced opening quote in root line" \
  "$TMP/t7-unbal-open" "scripts/test-unbal-open.sh" "disallowed line before test-lib.sh source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nROOT="$(cd "$(dirname "$0")/.." && pwd)\nsource "$ROOT/scripts/ci/test-lib.sh"\necho ok\n'

t7_fx_expect_fail "T7a11b gate refuses unbalanced closing quote in root line" \
  "$TMP/t7-unbal-close" "scripts/test-unbal-close.sh" "disallowed line before test-lib.sh source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nROOT=$(cd "$(dirname "$0")/.." && pwd)"\nsource "$ROOT/scripts/ci/test-lib.sh"\necho ok\n'

t7_fx_expect_fail "T7a12 gate refuses CRLF line endings" \
  "$TMP/t7-crlf" "scripts/test-crlf.sh" "CRLF" \
  $'#!/usr/bin/env bash\r\nset -euo pipefail\r\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\r\nsource "$ROOT/scripts/ci/test-lib.sh"\r\necho ok\r\n'

t7_fx_expect_fail "T7a13 gate refuses duplicate test-lib.sh source lines" \
  "$TMP/t7-dup-src" "scripts/test-dup-src.sh" "duplicate test-lib.sh source" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\nsource "$ROOT/scripts/ci/test-lib.sh"\nsource "$ROOT/scripts/ci/test-lib.sh"\necho ok\n'

# T7b: each converted / reordered script refuses a direct /bin/bash run.
t7b_bad=""
for rel in \
  scripts/test-qpk-recovery.sh \
  scripts/check-kernel-groups-aot.sh; do
  rc_dir=0
  out_dir="$(env -u qs_run_test_shell /bin/bash "$ROOT/$rel" 2>&1)" || rc_dir=$?
  if [ "$rc_dir" -eq 0 ] || ! grep -Fq "must be sourced by a test script run through scripts/ci/run-test" <<< "$out_dir"; then
    t7b_bad="${t7b_bad}${rel}(rc=${rc_dir}) "
  fi
done
rc_dir_opt=0
out_dir_opt="$(env -u qs_run_test_shell /bin/bash "$ROOT/scripts/check-kernel-groups-aot.sh" --help 2>&1)" || rc_dir_opt=$?
if [ "$rc_dir_opt" -eq 0 ] || ! grep -Fq "must be sourced by a test script run through scripts/ci/run-test" <<< "$out_dir_opt"; then
  t7b_bad="${t7b_bad}check-kernel-groups-aot.sh(--help,rc=${rc_dir_opt}) "
fi
if [ -z "$t7b_bad" ]; then
  pass "T7b converted and reordered scripts refuse direct /bin/bash invocation"
else
  fail "T7b converted scripts refuse direct /bin/bash invocation" "failed: $t7b_bad"
fi

# ── #646 (T7 design D1): embedded Python early sys.exit(0) detection ─────────
# T8: file-level gate requiring every tracked test/check/*_test .sh script
# to run non-background embedded Python heredocs through `qs_run_python_block`.
# Excludes `scripts/ci/test-lib.sh` (defines the guard) and `scripts/ci/test-run-test.sh`
# (the runner self-test harness uses raw `python3` sub-probes to test PTYs, signals,
# and fd-9 isolation against `run-test` itself). Joins backslash line continuations.
check_embedded_python_gate() {
  local repo_dir="$1"
  local files_rc=0 files_out="" errs=""
  files_out="$(git -C "$repo_dir" ls-files '*.sh' 2>&1)" || files_rc=$?
  if [ "$files_rc" -ne 0 ]; then
    echo "git ls-files failed (rc=$files_rc): $files_out"
    return 1
  fi
  local targets=""
  targets="$(grep -E '(^|/)(test-[^/]*|check-[^/]*|[^/]*_test)\.sh$' <<< "$files_out" \
    | grep -v '^scripts/ci/test-lib\.sh$' \
    | grep -v '^scripts/ci/test-run-test\.sh$' \
    | LC_ALL=C sort || true)"
  if [ -z "$targets" ]; then
    echo "no tracked test/check/*_test .sh files found in $repo_dir"
    return 1
  fi
  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    local full="${repo_dir}/${rel}"
    if [ ! -f "$full" ]; then
      errs="${errs}${rel}: tracked file missing on disk"$'\n'
      continue
    fi
    local file_err=""
    file_err="$(awk -v rel="$rel" '
      BEGIN { in_hd = 0; hd_delim = ""; hd_strip_tabs = 0; cont = ""; cont_nr = 0; bad = "" }
      {
        if (in_hd) {
          line = $0
          if (hd_strip_tabs) sub(/^\t+/, "", line)
          if (line == hd_delim) { in_hd = 0; hd_delim = ""; hd_strip_tabs = 0 }
          next
        }
        if (cont == "" && $0 ~ /^[ \t]*#/) next
        if (cont == "") cont_nr = NR
        if ($0 ~ /\\$/) {
          piece = substr($0, 1, length($0) - 1)
          cont = (cont == "") ? piece : (cont " " piece)
          next
        }
        cmd = (cont == "") ? $0 : (cont " " $0)
        cmd_nr = cont_nr
        cont = ""
        cont_nr = 0
        # Detect heredoc start on a non-comment logical shell line.
        if (match(cmd, /<<-?[ \t]*(\x27[A-Za-z_][A-Za-z0-9_]*\x27|"[A-Za-z_][A-Za-z0-9_]*"|[A-Za-z_][A-Za-z0-9_]*)/)) {
          tok = substr(cmd, RSTART, RLENGTH)
          hd_strip_tabs = (substr(tok, 1, 3) == "<<-") ? 1 : 0
          sub(/^<<-?[ \t]*/, "", tok)
          gsub(/^[\x27"]|[\x27"]$/, "", tok)
          hd_delim = tok
          in_hd = 1
          # Check whether this command invokes python/python3 via heredoc.
          if (cmd ~ /(^|[^A-Za-z0-9_])python3?([ \t]|$)/) {
            # Backgrounded helper daemons (killed on cleanup) do not run to completion.
            if (cmd ~ /(^|[^&])&[ \t]*(#.*)?$/) next
            if (cmd !~ /(^|[^A-Za-z0-9_])qs_run_python_block[ \t]+python3?([ \t]|$)/) {
              bad = bad rel ":" cmd_nr ": embedded python heredoc must use qs_run_python_block: " cmd "\n"
            }
          }
        }
      }
      END { printf "%s", bad }
    ' "$full")"
    if [ -n "$file_err" ]; then
      errs="${errs}${file_err}"
    fi
  done <<< "$targets"
  if [ -n "$errs" ]; then
    printf '%s' "$errs"
    return 1
  fi
  return 0
}

t8_gate_rc=0
t8_gate_out="$(check_embedded_python_gate "$ROOT" 2>&1)" || t8_gate_rc=$?
if [ "$t8_gate_rc" -eq 0 ] && [ -z "$t8_gate_out" ]; then
  pass "T8 file-level gate: every tracked test/check/*_test .sh runs embedded Python heredocs through qs_run_python_block"
else
  fail "T8 file-level embedded Python gate" "rc=$t8_gate_rc out=$t8_gate_out"
fi

# T8c: fixture self-tests for check_embedded_python_gate.
t8_fx_expect_fail() {
  local label="$1" dir="$2" rel="$3" needle="$4" content="$5"
  make_t7_fx "$dir" "$rel" "$content"
  local rc=0 out=""
  out="$(check_embedded_python_gate "$dir" 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "$needle" <<< "$out"; then
    pass "$label"
  else
    fail "$label" "rc=$rc needle=$needle out=$out"
  fi
}

t8_fx_expect_pass() {
  local label="$1" dir="$2" rel="$3" content="$4"
  make_t7_fx "$dir" "$rel" "$content"
  local rc=0 out=""
  out="$(check_embedded_python_gate "$dir" 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ] && [ -z "$out" ]; then
    pass "$label"
  else
    fail "$label" "rc=$rc out=$out"
  fi
}

t8_fx_expect_fail "T8c1 gate refuses raw embedded python3 heredoc" \
  "$TMP/t8-raw" "scripts/test-raw-py.sh" "must use qs_run_python_block" \
  $'#!/usr/bin/env bash\nset -euo pipefail\npython3 - <<\'PY\'\nprint("hi")\nPY\n'

t8_fx_expect_fail "T8c2 gate refuses raw python3 heredoc inside command substitution" \
  "$TMP/t8-subst" "scripts/test-subst-py.sh" "must use qs_run_python_block" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nX=$(python3 - <<\'PY\'\nprint("hi")\nPY\n)\n'

t8_fx_expect_pass "T8c3 gate accepts qs_run_python_block python3 heredoc" \
  "$TMP/t8-wrapped" "scripts/test-wrapped-py.sh" \
  $'#!/usr/bin/env bash\nset -euo pipefail\nqs_run_python_block python3 -I - <<\'PY\'\nprint("hi")\nPY\n'

t8_fx_expect_pass "T8c4 gate allows backgrounded python3 helper daemon" \
  "$TMP/t8-bg" "scripts/test-bg-py.sh" \
  $'#!/usr/bin/env bash\nset -euo pipefail\npython3 - <<\'PY\' &\nimport time; time.sleep(1)\nPY\n'

t8_fx_expect_fail "T8c5 gate refuses line-continued raw python3 heredoc" \
  "$TMP/t8-cont" "scripts/test-cont-py.sh" "must use qs_run_python_block" \
  $'#!/usr/bin/env bash\nset -euo pipefail\npython3 - "$a" \\\n  "$b" <<\'PY\'\nprint("hi")\nPY\n'

# Build a temp repo mirror sharing the real scripts/ci so real script copies load
# the real test-lib.sh verbatim without rewriting their preamble.
mkdir -p "$TMP/d1-repo/scripts"
ln -s "$ROOT/scripts/ci" "$TMP/d1-repo/scripts/ci"

inject_early_py_exit() {
  local src="$1" dst="$2"
  awk '
    { print }
    !done && /<<\x27PY\x27/ {
      print "import sys; sys.exit(0)"
      done = 1
    }
    END { if (!done) exit 2 }
  ' "$src" > "$dst"
}

# T8a: real scripts with injected early `sys.exit(0)` must FAIL through run-test.
for rel in scripts/test-qpk-acceptance.sh scripts/test-qpk-recovery.sh; do
  dst="$TMP/d1-repo/$rel"
  inject_early_py_exit "$ROOT/$rel" "$dst"
  rc_d1=0
  if [ "$rel" = "scripts/test-qpk-recovery.sh" ]; then
    out_d1="$("$RUN_TEST" "$dst" /bin/true 2>&1)" || rc_d1=$?
  else
    out_d1="$("$RUN_TEST" "$dst" 2>&1)" || rc_d1=$?
  fi
  if [ "$rc_d1" -ne 0 ] && grep -Fq "exited 0 without reaching end of block" <<< "$out_d1"; then
    pass "T8a injected sys.exit(0) in $rel fails closed"
  else
    fail "T8a injected sys.exit(0) in $rel fails closed" "rc=${rc_d1} out=${out_d1}"
  fi
done

# T8a-dp: test-qpk-device-profile.sh runs qpk/quickdevice setup before its Python heredoc;
# preserve its real preamble + real Python invocation line with injected early sys.exit(0).
dp_dst="$TMP/d1-repo/scripts/test-qpk-device-profile.sh"
awk '
  /^#!/ || /^set -euo pipefail/ || /^repo=/ || /^# shellcheck/ || /^source "\$repo\/scripts\/ci\/test-lib\.sh"/ {
    if (!in_py) print
    next
  }
  /python3 .*<<\x27PY\x27/ && !in_py {
    print "qpk=/bin/true; quickdevice_bin=/bin/true; work=/tmp; qd=/tmp; live_has_nax=0"
    print
    print "import sys; sys.exit(0)"
    in_py = 1
    next
  }
  in_py { print }
  END { if (!in_py) exit 2 }
' "$ROOT/scripts/test-qpk-device-profile.sh" > "$dp_dst"
rc_dp=0
out_dp="$("$RUN_TEST" "$dp_dst" 2>&1)" || rc_dp=$?
if [ "$rc_dp" -ne 0 ] && grep -Fq "exited 0 without reaching end of block" <<< "$out_dp"; then
  pass "T8a injected sys.exit(0) in scripts/test-qpk-device-profile.sh fails closed"
else
  fail "T8a injected sys.exit(0) in scripts/test-qpk-device-profile.sh fails closed" "rc=${rc_dp} out=${out_dp}"
fi

# T8b: qs_run_python_block unit cases (normal pass, command substitution, stdout redirect,
# top-level sys.exit(0), raise SystemExit(0), try/finally sys.exit(0), os._exit(0),
# non-zero exit 7 preserved, relative TMPDIR + os.chdir, TMPDIR with spaces, zero leftovers).
t8_script="$TMP/d1-repo/scripts/test-py-helper.sh"
cat > "$t8_script" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
mode="\$1"
case "\$mode" in
  ok)
    qs_run_python_block python3 -I - hello <<'PY'
import sys
assert sys.argv[1] == "hello"
print("PY_OK")
PY
    ;;
  subst)
    got=\$(qs_run_python_block python3 -I - world <<'PY'
import sys
print("SUB_" + sys.argv[1])
PY
)
    echo "GOT=\$got"
    ;;
  redir)
    out_f="\$2"
    qs_run_python_block python3 -I - > "\$out_f" <<'PY'
print("REDIR_OK")
PY
    ;;
  chdir)
    qs_run_python_block python3 -I - <<'PY'
import os
os.chdir("/")
print("CHDIR_OK")
PY
    ;;
  early)
    qs_run_python_block python3 -I - <<'PY'
import sys
sys.exit(0)
PY
    ;;
  system_exit)
    qs_run_python_block python3 -I - <<'PY'
raise SystemExit(0)
PY
    ;;
  try_finally)
    qs_run_python_block python3 -I - <<'PY'
import sys
try:
    sys.exit(0)
finally:
    print("FINALLY_RAN")
PY
    ;;
  os_exit)
    qs_run_python_block python3 -I - <<'PY'
import os
os._exit(0)
PY
    ;;
  nonzero)
    qs_run_python_block python3 -I - <<'PY'
import sys
sys.exit(7)
PY
    ;;
esac
SH

rc_ok=0
out_ok="$("$RUN_TEST" "$t8_script" ok 2>&1)" || rc_ok=$?
if [ "$rc_ok" -eq 0 ] && grep -Fq "PY_OK" <<< "$out_ok"; then
  pass "T8b1 qs_run_python_block passes normal block and preserves stdout/argv"
else
  fail "T8b1 qs_run_python_block passes normal block" "rc=${rc_ok} out=${out_ok}"
fi

rc_sub=0
out_sub="$("$RUN_TEST" "$t8_script" subst 2>&1)" || rc_sub=$?
if [ "$rc_sub" -eq 0 ] && grep -Fq "GOT=SUB_world" <<< "$out_sub"; then
  pass "T8b2 qs_run_python_block works inside command substitution"
else
  fail "T8b2 qs_run_python_block works inside command substitution" "rc=${rc_sub} out=${out_sub}"
fi

rc_rd=0
out_rd="$("$RUN_TEST" "$t8_script" redir "$TMP/t8_redir.txt" 2>&1)" || rc_rd=$?
if [ "$rc_rd" -eq 0 ] && [ -f "$TMP/t8_redir.txt" ] && [ "$(cat "$TMP/t8_redir.txt")" = "REDIR_OK" ]; then
  pass "T8b3 qs_run_python_block preserves stdout redirection"
else
  fail "T8b3 qs_run_python_block preserves stdout redirection" "rc=${rc_rd} out=${out_rd}"
fi

for bad_mode in early system_exit try_finally os_exit; do
  rc_b=0
  out_b="$("$RUN_TEST" "$t8_script" "$bad_mode" 2>&1)" || rc_b=$?
  if [ "$rc_b" -ne 0 ] && grep -Fq "exited 0 without reaching end of block" <<< "$out_b"; then
    pass "T8b qs_run_python_block refuses $bad_mode"
  else
    fail "T8b qs_run_python_block refuses $bad_mode" "rc=${rc_b} out=${out_b}"
  fi
done

rc_nz=0
out_nz="$("$RUN_TEST" "$t8_script" nonzero 2>&1)" || rc_nz=$?
if [ "$rc_nz" -eq 7 ]; then
  pass "T8b qs_run_python_block preserves non-zero exit status (7)"
else
  fail "T8b qs_run_python_block preserves non-zero exit status (7)" "rc=${rc_nz} out=${out_nz}"
fi

mkdir -p "$TMP/dir with spaces"
rc_sp=0
out_sp="$(TMPDIR="$TMP/dir with spaces" "$RUN_TEST" "$t8_script" ok 2>&1)" || rc_sp=$?
leftover_sp="$(find "$TMP/dir with spaces" -maxdepth 1 -name 'qs-py-block.*' 2>/dev/null || true)"
if [ "$rc_sp" -eq 0 ] && grep -Fq "PY_OK" <<< "$out_sp" && [ -z "$leftover_sp" ]; then
  pass "T8b qs_run_python_block works with spaced TMPDIR and leaves zero temp dirs"
else
  fail "T8b qs_run_python_block works with spaced TMPDIR" "rc=${rc_sp} out=${out_sp} leftover=${leftover_sp}"
fi

mkdir -p "$TMP/reltmp"
rc_cd=0
out_cd="$(cd "$TMP" && TMPDIR="./reltmp" "$RUN_TEST" "$t8_script" chdir 2>&1)" || rc_cd=$?
leftover_cd="$(find "$TMP/reltmp" -maxdepth 1 -name 'qs-py-block.*' 2>/dev/null || true)"
if [ "$rc_cd" -eq 0 ] && grep -Fq "CHDIR_OK" <<< "$out_cd" && [ -z "$leftover_cd" ]; then
  pass "T8b qs_run_python_block works with relative TMPDIR + os.chdir and leaves zero temp dirs"
else
  fail "T8b qs_run_python_block works with relative TMPDIR + os.chdir" "rc=${rc_cd} out=${out_cd} leftover=${leftover_cd}"
fi

# T9: run-test reports the last failing command when a shell test aborts silently under set -e.
cat > "$TMP/t9a_silent_top.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
test -d /nonexistent/t9a-sentinel
SH
rc_9a=0
out_9a="$(/bin/bash "$RUN_TEST" "$TMP/t9a_silent_top.sh" 2>&1)" || rc_9a=$?
if [ "$rc_9a" -eq 1 ] && grep -Eq 'run-test: last failing command \(line [34]\): test -d /nonexistent/t9a-sentinel' <<< "$out_9a"; then
  pass "T9a silent top-level set -e failure reports exact line and command"
else
  fail "T9a silent top-level failure" "rc=${rc_9a} out=${out_9a}"
fi

cat > "$TMP/t9b_silent_subshell.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
(
  true
  test -d /nonexistent/t9b-inner
)
SH
rc_9b=0
out_9b="$(/bin/bash "$RUN_TEST" "$TMP/t9b_silent_subshell.sh" 2>&1)" || rc_9b=$?
if [ "$rc_9b" -eq 1 ] && grep -Eq 'run-test: last failing command \(line [56]\): test -d /nonexistent/t9b-inner' <<< "$out_9b"; then
  pass "T9b silent nested subshell failure reports exact inner line and command"
else
  fail "T9b silent subshell failure" "rc=${rc_9b} out=${out_9b}"
fi

cat > "$TMP/t9c_no_stale.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
if ( false ); then
  echo no
fi
false || true
set +e
test -d /nonexistent/t9c-ignored
set -e
exit 7
SH
rc_9c=0
out_9c="$(/bin/bash "$RUN_TEST" "$TMP/t9c_no_stale.sh" 2>&1)" || rc_9c=$?
if [ "$rc_9c" -eq 7 ] && ! grep -Fq "t9c-ignored" <<< "$out_9c" && ! grep -Fq "last failing command" <<< "$out_9c"; then
  pass "T9c tested branches and set +e failures do not emit stale command on explicit exit"
else
  fail "T9c no stale command" "rc=${rc_9c} out=${out_9c}"
fi

cat > "$TMP/t9d_func.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
helper_fn() {
  test -f /nonexistent/t9d-func-target
}
(
  helper_fn
)
SH
rc_9d=0
out_9d="$(TMPDIR="$TMP/dir with spaces" /bin/bash "$RUN_TEST" "$TMP/t9d_func.sh" 2>&1)" || rc_9d=$?
leftover_9d="$(find "$TMP/dir with spaces" -maxdepth 1 -name 'qs-run-test.*' 2>/dev/null || true)"
if [ "$rc_9d" -eq 1 ] && grep -Fq "run-test: last failing command" <<< "$out_9d" && grep -Fq "test -f /nonexistent/t9d-func-target" <<< "$out_9d" && [ -z "$leftover_9d" ]; then
  pass "T9d function failure inside subshell with spaced TMPDIR reports inner command and cleans up"
else
  fail "T9d function failure" "rc=${rc_9d} out=${out_9d} leftover=${leftover_9d}"
fi

cat > "$TMP/t9e_py_fail.py" <<'PY'
import sys
sys.exit(3)
PY
rc_9e=0
out_9e="$(/bin/bash "$RUN_TEST" "$TMP/t9e_py_fail.py" 2>&1)" || rc_9e=$?
if [ "$rc_9e" -eq 3 ] && grep -Fq "run-test: FAIL" <<< "$out_9e" && ! grep -Fq "unbound variable" <<< "$out_9e"; then
  pass "T9e failing Python gate exits with original code cleanly without err_file unbound"
else
  fail "T9e failing Python gate" "rc=${rc_9e} out=${out_9e}"
fi

# T10: no test sees the settings of the user (#2090). The probe fails if the config folder has anything in it.
mkdir -p "$TMP/user-config/qpk" "$TMP/t10-tmp"
echo "publish:" > "$TMP/user-config/qpk/config.yaml"
cat > "$TMP/t10_config.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
source "$TEST_LIB"
[ -d "\$XDG_CONFIG_HOME" ] && [ -z "\$(ls -A "\$XDG_CONFIG_HOME")" ]
SH
cat > "$TMP/t10_config.py" <<'PY'
import os
assert os.listdir(os.environ["XDG_CONFIG_HOME"]) == []
PY
for t10 in t10_config.sh t10_config.py; do
  rc_10=0
  out_10="$(XDG_CONFIG_HOME="$TMP/user-config" TMPDIR="$TMP/t10-tmp" /bin/bash "$RUN_TEST" "$TMP/$t10" 2>&1)" || rc_10=$?
  if [ "$rc_10" -eq 0 ] && [ -z "$(ls -A "$TMP/t10-tmp")" ]; then
    pass "T10 $t10 gets an empty config folder, and nothing of it stays"
  else
    fail "T10 $t10 config folder" "rc=${rc_10} out=${out_10}"
  fi
done

echo "run-test suite: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
