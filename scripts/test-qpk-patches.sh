#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=$PWD/zig-out/bin/qpk
root=$(mktemp -d)
trap 'chmod -R u+rwx "$root" 2>/dev/null || true; rm -rf "$root"' EXIT
cd "$root"
mkdir -p upstream/src
printf 'original\n' > upstream/src/value.txt
cat > upstream/quickpack.yaml <<'YAML'
package:
  name: demo
  version: 1.0.0
  kind: lib
  license: MIT
YAML
cat > quickpack.yaml <<'YAML'
package:
  name: consumer
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
YAML
reject() {
  if "$@" >unexpected.log 2>&1; then echo "Unexpected success: $*" >&2; exit 1; fi
}
file=.quickpack/libs/demo/src/value.txt
overlay=patches/demo/src/value.txt
"$qpk" install demo
reject "$qpk" patch edit demo ../quickpack.yaml
reject "$qpk" patch edit demo .git/config
ln -s upstream patches
reject "$qpk" patch edit demo src/value.txt
unlink patches
"$qpk" patch edit demo src/value.txt
cmp "$overlay" upstream/src/value.txt
echo changed > "$overlay"
"$qpk" patch edit demo src/value.txt
"$qpk" patch list demo 2>&1 | grep -F "$overlay"
"$qpk" install demo
grep -qx changed "$file"
"$qpk" verify
echo refreshed > "$overlay"
reject "$qpk" verify
"$qpk" install demo
grep -qx refreshed "$file"
"$qpk" patch remove demo "$overlay"
test -f "$overlay"
"$qpk" install demo
cmp upstream/src/value.txt "$file"
# #1397: re-running `qpk patch edit` re-registers the kept file without overwriting user edits,
# while still refusing a symlink placed at the patch path.
"$qpk" patch edit demo src/value.txt
grep -qx refreshed "$overlay"
"$qpk" patch list demo 2>&1 | grep -F "$overlay"
"$qpk" install demo
grep -qx refreshed "$file"
"$qpk" verify
"$qpk" patch remove demo "$overlay"
rm -f "$overlay"
ln -s ../../../upstream/src/value.txt "$overlay"
reject "$qpk" patch edit demo src/value.txt
unlink "$overlay"
"$qpk" install demo
cmp upstream/src/value.txt "$file"
cat > fix.patch <<'PATCH'
--- a/src/value.txt
+++ b/src/value.txt
@@ -1,1 +1,1 @@
-original
+patched
PATCH
"$qpk" patch add demo fix.patch
"$qpk" install demo
grep -qx patched "$file"
"$qpk" verify
grep -qx original upstream/src/value.txt
echo drift > upstream/src/value.txt
reject "$qpk" install demo

# P05: patch capture (patch edit) MUST call manifest.validateLockedPin and reject
# a remote lock entry lacking a full commit SHA even when its v2 tree digest matches.
mkdir -p "$root/pin-capture"
cd "$root/pin-capture"
mkdir -p upstream/src
printf 'original\n' > upstream/src/value.txt
cat > upstream/quickpack.yaml <<'YAML'
package:
  name: rdemo
  version: 1.0.0
  kind: lib
  license: MIT
YAML
cat > quickpack.yaml <<'YAML'
package:
  name: consumer
  version: 0.1.0
libs:
  rdemo:
    source: path
    path: upstream
YAML
"$qpk" install rdemo
cp quickpack.lock base.lock
cat > quickpack.yaml <<'YAML'
package:
  name: consumer
  version: 0.1.0
libs:
  rdemo:
    source: github
    repo: fixture/rdemo
    rev: 0123456789abcdef0123456789abcdef01234567
YAML
awk '{
  if ($0 == "        source: path") print "        source: github"
  else if ($0 == "        resolved: path:upstream") print "        resolved: git+https://github.com/fixture/rdemo.git@main"
  else print
}' base.lock > quickpack.lock
reject "$qpk" patch edit rdemo src/value.txt
grep -q InvalidLockfile unexpected.log
awk '{
  if ($0 == "        source: path") print "        source: github"
  else if ($0 == "        resolved: path:upstream") { print "        resolved: git+https://github.com/fixture/rdemo.git@main"; print "        commit: main" }
  else print
}' base.lock > quickpack.lock
reject "$qpk" patch edit rdemo src/value.txt
grep -q InvalidLockfile unexpected.log
awk '{
  if ($0 == "        source: path") print "        source: github"
  else if ($0 == "        resolved: path:upstream") { print "        resolved: git+https://github.com/fixture/rdemo.git@0123456789abcdef0123456789abcdef01234567"; print "        commit: 0123456789abcdef0123456789abcdef01234567" }
  else print
}' base.lock > quickpack.lock
"$qpk" patch edit rdemo src/value.txt
cmp patches/rdemo/src/value.txt upstream/src/value.txt

# ── lockpath PR 2 (#336): patchsrc single owner, L1/L3 closure, FIFO/size/symlink/recipe-dir ──
QPK_HANG_TIMEOUT_S=300

reject_fast() {
  case_name=${REJECT_FAST_CASE:-unspecified}
  t0=$(perl -MTime::HiRes=time -e 'print time')
  rc=0
  perl -e 'my $t = shift; alarm $t; exec @ARGV' "$QPK_HANG_TIMEOUT_S" "$@" >unexpected.log 2>&1 || rc=$?
  elapsed=$(perl -MTime::HiRes=time -e 'printf "%.3fs", time - $ARGV[0]' "$t0")
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 142 ]; then
    echo "Expected fast refusal [case=$case_name, elapsed=$elapsed, limit=${QPK_HANG_TIMEOUT_S}s] (got rc=$rc): $*" >&2
    cat unexpected.log >&2
    exit 1
  fi
}

run_reject_capture() {
  case_name=$1
  out_log=$2
  shift 2
  t0=$(perl -MTime::HiRes=time -e 'print time')
  rc=0
  perl -e 'my $t = shift; alarm $t; exec @ARGV' "$QPK_HANG_TIMEOUT_S" "$@" >"$out_log" 2>&1 || rc=$?
  elapsed=$(perl -MTime::HiRes=time -e 'printf "%.3fs", time - $ARGV[0]' "$t0")
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 142 ]; then
    echo "Expected fast refusal [case=$case_name, elapsed=$elapsed, limit=${QPK_HANG_TIMEOUT_S}s] (got rc=$rc): $*" >&2
    cat "$out_log" >&2
    exit 1
  fi
  LAST_RC=$rc
}

mkdir -p "$root/lockpath-pr2"
cd "$root/lockpath-pr2"
mkdir -p upstream/src patches/demo
printf 'original\n' > upstream/src/value.txt
cat > upstream/quickpack.yaml <<'YAML'
package:
  name: demo
  version: 1.0.0
  kind: lib
  license: MIT
YAML
cat > quickpack.yaml <<'YAML'
package:
  name: lp2
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
YAML
"$qpk" install

# 1. `qpk patch add` refuses a directory, a FIFO (fast), and a symlink.
mkdir -p patches/adir
reject_fast "$qpk" patch add demo patches/adir
mkfifo patches/trap.fifo
reject_fast "$qpk" patch add demo patches/trap.fifo
rm patches/trap.fifo
printf 'overlay\n' > patches/real.txt
ln -s real.txt patches/link.txt
reject_fast "$qpk" patch add demo patches/link.txt
rm patches/link.txt

# 2. L1: missing vs tampered patch gives byte-identical output and exit code in both
#    `qpk verify` and frozen/offline preflight, and never leaks the on-disk hash.
cat > quickpack.yaml <<'YAML'
package:
  name: lp2
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
    patches:
      - replace: src/value.txt
        path: patches/real.txt
YAML
"$qpk" install
"$qpk" verify
"$qpk" install --frozen --offline

printf 'tampered-on-disk-secret\n' > patches/real.txt
tampered_sha=$(shasum -a 256 patches/real.txt | awk '{print $1}')
run_reject_capture "l1:verify-tampered" verify-tampered.log "$qpk" verify
rc_vt=$LAST_RC
run_reject_capture "l1:pre-tampered" pre-tampered.log "$qpk" install --frozen --offline
rc_pt=$LAST_RC
if grep -Fq "$tampered_sha" verify-tampered.log || grep -Fq "$tampered_sha" pre-tampered.log; then
  echo "L1 regression: on-disk patch sha256 leaked" >&2
  exit 1
fi

rm patches/real.txt
run_reject_capture "l1:verify-missing" verify-missing.log "$qpk" verify
rc_vm=$LAST_RC
run_reject_capture "l1:pre-missing" pre-missing.log "$qpk" install --frozen --offline
rc_pm=$LAST_RC
test "$rc_vt" -eq "$rc_vm"
test "$rc_pt" -eq "$rc_pm"
# Compare user-facing diagnostic and error lines (Debug builds append stack frames).
grep -E '^(qpk|error:)' verify-tampered.log > verify-tampered.msg
grep -E '^(qpk|error:)' verify-missing.log > verify-missing.msg
grep -E '^(qpk|error:)' pre-tampered.log > pre-tampered.msg
grep -E '^(qpk|error:)' pre-missing.log > pre-missing.msg
cmp verify-tampered.msg verify-missing.msg
cmp pre-tampered.msg pre-missing.msg
grep -Fq "patch source 'patches/real.txt' does not match quickpack.lock" verify-missing.msg
grep -Fq "patch source 'patches/real.txt' does not match quickpack.lock" pre-missing.msg

# 3. FIFO, oversize (16 MiB + 1 byte), and symlinked `patches/` fail fast in install, verify, and preflight.
mkfifo patches/real.txt
reject_fast "$qpk" verify
reject_fast "$qpk" install --frozen --offline
reject_fast "$qpk" install
rm patches/real.txt

python3 -c 'import os; f=open("patches/real.txt","wb"); f.truncate(16*1024*1024+1); f.close()'
reject_fast "$qpk" verify
reject_fast "$qpk" install --frozen --offline
reject_fast "$qpk" install
rm patches/real.txt

mkdir -p outside-patches
printf 'overlay\n' > outside-patches/real.txt
rm -rf patches
ln -s outside-patches patches
reject_fast "$qpk" verify
reject_fast "$qpk" install --frozen --offline
reject_fast "$qpk" install
unlink patches

# 4. Absolute patch paths injected into quickpack.lock (e.g. `/net/example/x.patch`) fail closed
#    without any recipe or filesystem access (#823).
mkdir -p patches
printf 'overlay\n' > patches/ov.txt
cat > quickpack.yaml <<'YAML'
package:
  name: lp2
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
    patches:
      - replace: src/value.txt
        path: patches/ov.txt
YAML
"$qpk" install --endpoint cpu
"$qpk" verify --endpoint cpu
cp quickpack.lock abs-orig.lock
sed 's|patches/ov.txt|/net/example/x.patch|' abs-orig.lock > quickpack.lock
grep -Fq "/net/example/x.patch" quickpack.lock
reject_fast "$qpk" verify --endpoint cpu
mv abs-orig.lock quickpack.lock

echo "Dependency patch checks passed"
