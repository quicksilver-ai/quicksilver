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
printf 'package:\n  name: quickpack\n  version: not-a-semver\n' > "$TMP/pkg-repo/packages/quickpack/quickpack.yaml"
target_arg="linux-x86_64"
if [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ]; then
  target_arg="darwin-arm64"
fi
expect_fail "T6c package-qpk.sh fails closed on invalid SemVer version under /bin/bash" "invalid version 'not-a-semver'" \
  /bin/bash "$TMP/pkg-repo/scripts/package-qpk.sh" "$target_arg"

# T7: static check — no workflow or script starts a shell test script with plain bash or sh.
# Single-owner scanner used by both T7 (real repo) and T7a (fixture self-test).
# Joins POSIX backslash-newline continuations and accepts shell flags between the shell and path.
t7_scan_repo() {
  local repo_dir="$1"
  python3 - "$repo_dir" <<'PY'
import os, re, subprocess, sys

root = sys.argv[1]
t7_re = re.compile(
    r"""(?:^|[\s;|&('"`])"""
    r"""(?:(?:(?:/usr/bin/)?env\s+(?:(?:-S|-i|-u\s+\S+|--[^\s=]+(?:=\S+)?|[A-Za-z_][A-Za-z0-9_]*=\S*)\s+)*)?)"""
    r"""(?:(?:/bin/|/usr/bin/)?(?:ba)?sh)\s+"""
    r"""(?:(?:-[a-zA-Z]*[oO]|\+[a-zA-Z]*[oO])\s+\S+\s+|(?:--[^\s;|&]*|-(?![a-zA-Z]*c(?:\s|$))[^\s;|&]+|\+[^\s;|&]+)\s+)*"""
    r"""["']?(?:[^\s"'`;|&]*/)?(?:test-[^\s"'`;|&]*\.sh|[^\s"'`;|&]*_test\.sh|check-qpk-recovery\.sh|check-math-order\.sh)(?:[\s"'`;|&]|$)"""
)

def has_continuation(s: str) -> bool:
    return (len(s) - len(s.rstrip("\\"))) % 2 == 1

out = subprocess.check_output(
    ["git", "-C", root, "ls-files", "-z", "--", ".github/workflows", "scripts"]
)
for raw_path in out.split(b"\0"):
    if not raw_path:
        continue
    rel = raw_path.decode("utf-8", errors="surrogateescape")
    full = os.path.join(root, rel)
    with open(full, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    i = 0
    while i < len(lines):
        start = i + 1
        line = lines[i]
        i += 1
        if line.lstrip().startswith("#"):
            continue
        logical = line
        while has_continuation(logical) and i < len(lines):
            logical = logical[:-1] + lines[i]
            i += 1
        if t7_re.search(logical):
            print(f"{rel}:{start}:{logical.strip()}")
PY
}

t7_rc=0
t7_hits="$(t7_scan_repo "$ROOT" 2>&1)" || t7_rc=$?
if [ "$t7_rc" -eq 0 ] && [ -z "$t7_hits" ]; then
  pass "T7 static check: zero plain bash/sh invocations of shell test scripts in .github/workflows and scripts"
else
  fail "T7 direct test invocation static check" "rc=$t7_rc hits=$t7_hits"
fi

# T7a: self-test the T7 matcher on a synthetic repo covering plain, env, quoted, flags,
# backslash-newline continuations, and allowed (non-matching) lines.
T7_FX="$TMP/t7-fixture"
mkdir -p "$T7_FX/scripts" "$T7_FX/.github/workflows"
git -C "$T7_FX" init -q -b main
python3 - "$T7_FX" <<'PY'
import os, sys

fx = sys.argv[1]
sh_b = "ba" + "sh"
sh_s = "s" + "h"
bad_cases = [
    f"{sh_b} scripts/test-plain.sh",
    f"/usr/bin/env {sh_b} scripts/x_test.sh",
    f'{sh_b} "$ROOT/scripts/test-quoted.sh"',
    f"{sh_b} -x scripts/test-flag-x.sh",
    f"{sh_b} -euo pipefail scripts/test-flag-euo.sh",
    f"{sh_b} --norc -- scripts/check-math-order.sh",
    f"{sh_b} \\\n  scripts/test-cont.sh",
    f"{sh_b} -x \\\n  scripts/test-cont-flag.sh",
    f"{sh_s} -e \\\n  scripts/check-qpk-recovery.sh",
]
with open(os.path.join(fx, "scripts", "bad.sh"), "w") as f:
    f.write("#!/usr/bin/env bash\n" + "\n".join(bad_cases) + "\n")

with open(os.path.join(fx, ".github", "workflows", "good.yml"), "w") as f:
    f.write(
        "jobs:\n  t:\n    steps:\n      - run: |\n"
        "          scripts/ci/run-test scripts/test-ok.sh\n"
        f"          # {sh_b} -x scripts/test-comment.sh\n"
        f"          {sh_b} scripts/ci/fetch-pinned.sh zig zig.tar.xz\n"
        f"          {sh_b} -ec 'scripts/ci/run-test scripts/test-ok.sh'\n"
    )
PY
git -C "$T7_FX" add -A
git -C "$T7_FX" -c commit.gpgsign=false -c user.name=fx -c user.email=fx commit -qm init
t7a_rc=0
t7a_hits="$(t7_scan_repo "$T7_FX" 2>&1)" || t7a_rc=$?
t7a_expected=(
  "scripts/bad.sh:2:"
  "scripts/bad.sh:3:"
  "scripts/bad.sh:4:"
  "scripts/bad.sh:5:"
  "scripts/bad.sh:6:"
  "scripts/bad.sh:7:"
  "scripts/bad.sh:8:"
  "scripts/bad.sh:10:"
  "scripts/bad.sh:12:"
)
t7a_missing=""
for prefix in "${t7a_expected[@]}"; do
  if ! grep -Fq "$prefix" <<< "$t7a_hits"; then
    t7a_missing="${t7a_missing} ${prefix}"
  fi
done
t7a_count="$(grep -c . <<< "$t7a_hits" || true)"
if [ "$t7a_rc" -eq 0 ] && [ -z "$t7a_missing" ] && [ "$t7a_count" -eq "${#t7a_expected[@]}" ] \
   && ! grep -Fq "good.yml" <<< "$t7a_hits"; then
  pass "T7a static check self-test catches plain, env, quoted, flag, and line-continued forms without false positives"
else
  fail "T7a static check self-test" "rc=$t7a_rc count=$t7a_count missing=[$t7a_missing] hits=$t7a_hits"
fi

echo "run-test suite: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
