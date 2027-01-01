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
HANG_LIMIT_S=300

reject_fast() {
  case_name=${REJECT_FAST_CASE:-unspecified}
  t0=$(perl -MTime::HiRes=time -e 'print time')
  rc=0
  perl -e 'my $t = shift; alarm $t; exec @ARGV' "$HANG_LIMIT_S" "$@" >unexpected.log 2>&1 || rc=$?
  elapsed=$(perl -MTime::HiRes=time -e 'printf "%.3fs", time - $ARGV[0]' "$t0")
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 142 ]; then
    echo "Expected fast refusal [case=$case_name, elapsed=$elapsed, limit=${HANG_LIMIT_S}s] (got rc=$rc): $*" >&2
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
  perl -e 'my $t = shift; alarm $t; exec @ARGV' "$HANG_LIMIT_S" "$@" >"$out_log" 2>&1 || rc=$?
  elapsed=$(perl -MTime::HiRes=time -e 'printf "%.3fs", time - $ARGV[0]' "$t0")
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 142 ]; then
    echo "Expected fast refusal [case=$case_name, elapsed=$elapsed, limit=${HANG_LIMIT_S}s] (got rc=$rc): $*" >&2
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

# 5. A patch never chooses the commit. Upstream has 1.1.0, the lock has 1.0.0: after `patch edit`, `add`
#    and `remove`, an install keeps 1.0.0, and only `qpk update` moves it.
export QPK_GITHUB_API_URL=off QUICKSILVER_ENDPOINT=cpu GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.com GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.com
upstream=$root/keep-commit/upstream
other=$root/keep-commit/other
export GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0="url.file://$upstream.insteadOf" GIT_CONFIG_VALUE_0=https://github.com/fixture/demo.git
export GIT_CONFIG_KEY_1="url.file://$other.insteadOf" GIT_CONFIG_VALUE_1=https://github.com/fixture/other.git

release() { # <repository> <name> <version>
  printf 'value of %s\n' "$3" > "$1/value.txt"
  printf 'original\n' > "$1/same.txt"
  printf 'package:\n  name: %s\n  version: %s\n  kind: lib\n  license: MIT\n' "$2" "$3" > "$1/quickpack.yaml"
  git -C "$1" add -A
  git -C "$1" commit -qm "$3"
  git -C "$1" tag "v$3"
}

expect_locked() { # <commit> <step>
  grep -Fq "commit: $1" quickpack.lock || { echo "[$selector, $2] the lock does not have commit $1" >&2; cat quickpack.lock >&2; exit 1; }
}

for selector in 'version: ^1.0.0' 'rev: main' '' 'rev: full'; do
  rm -rf "$root/keep-commit"
  mkdir -p "$upstream" "$other" "$root/keep-commit/app"
  git init -q -b main "$upstream"
  git init -q -b main "$other"
  release "$upstream" demo 1.0.0
  release "$other" other 1.0.0
  old=$(git -C "$upstream" rev-parse HEAD)
  cd "$root/keep-commit/app"
  cat > quickpack.yaml <<YAML
package:
  name: app
  version: 0.1.0
libs:
  demo:
    source: github
    repo: fixture/demo
    ${selector/full/$old}
  other:
    source: github
    repo: fixture/other
    version: ^1.0.0
YAML
  printf -- '--- a/same.txt\n+++ b/same.txt\n@@ -1,1 +1,1 @@\n-original\n+patched\n' > fix.patch
  "$qpk" lock
  "$qpk" install
  release "$upstream" demo 1.1.0
  new=$(git -C "$upstream" rev-parse HEAD)
  release "$other" other 1.1.0

  # The command that `patch edit` prints is the one that works.
  "$qpk" patch edit demo value.txt 2>&1 | tee edit.log
  grep -Fq 'then run qpk install demo' edit.log
  echo mine > patches/demo/value.txt
  reject "$qpk" install --frozen
  # shellcheck disable=SC2016
  grep -Fq '`qpk lock`' unexpected.log || { cat unexpected.log >&2; exit 1; }
  "$qpk" install demo
  expect_locked "$old" "patch edit, install demo"
  grep -qx mine .quickpack/libs/demo/value.txt
  "$qpk" install --frozen
  "$qpk" verify

  "$qpk" patch add demo fix.patch
  "$qpk" install
  expect_locked "$old" "patch add, install"
  grep -qx patched .quickpack/libs/demo/same.txt
  "$qpk" verify

  "$qpk" patch remove demo fix.patch
  "$qpk" lock
  expect_locked "$old" "patch remove, lock"
  "$qpk" install
  grep -qx original .quickpack/libs/demo/same.txt

  # A command for another package keeps it too, before the patch is in the lock.
  "$qpk" patch add demo fix.patch
  "$qpk" update other
  expect_locked "$old" "patch add, update other"
  "$qpk" install demo
  expect_locked "$old" "update other, install demo"
  # `update other` left the lock incomplete, because of the patch. Only a full install completes it.
  reject "$qpk" verify
  "$qpk" install
  expect_locked "$old" "update other, install demo, install"
  "$qpk" verify

  "$qpk" update demo 2>&1 | tee update.log
  if [ "$selector" = 'rev: full' ]; then
    expect_locked "$old" "update"
    if grep -Fq "demo moves" update.log; then exit 1; fi
  else
    expect_locked "$new" "update"
    grep -Fq "qpk: demo moves from" update.log
    grep -Fq "patches/demo/value.txt still replaces value.txt" update.log
  fi
  grep -qx mine .quickpack/libs/demo/value.txt

  "$qpk" patch remove demo patches/demo/value.txt
  "$qpk" patch remove demo fix.patch
  "$qpk" install demo
  "$qpk" verify
  cmp .quickpack/libs/demo/quickpack.yaml <(git -C "$upstream" show "$(sed -n '/^      demo:/,/commit:/s/.*commit: //p' quickpack.lock)":quickpack.yaml)
done

# 6. Two packages give one child the same patch, so they share its slot. An update of another package keeps
#    the child. When one of them drops its patch, the child has two slots, and both keep the locked commit.
selector="shared child"
rm -rf "$root/keep-commit"
mkdir -p "$upstream" "$other" "$root/keep-commit/app"
git init -q -b main "$upstream"
git init -q -b main "$other"
release "$upstream" demo 1.0.0
release "$other" other 1.0.0
old=$(git -C "$upstream" rev-parse HEAD)

parent() { # <name> <patches line>
  mkdir -p "$root/keep-commit/$1"
  printf -- '--- a/same.txt\n+++ b/same.txt\n@@ -1,1 +1,1 @@\n-original\n+patched\n' > "$root/keep-commit/$1/fix.patch"
  cat > "$root/keep-commit/$1/quickpack.yaml" <<YAML
package:
  name: $1
  version: 1.0.0
  kind: lib
  license: MIT
libs:
  demo:
    source: github
    repo: fixture/demo
    version: ^1.0.0
    $2
YAML
}

expect_slots() { # <number of slots> <step>
  expect_locked "$old" "$2"
  slots=(.quickpack/libs/demo*)
  if [ "${#slots[@]}" -ne "$1" ] || [ "$(grep -Fc "commit: $old" quickpack.lock)" -ne "$1" ]; then
    echo "[$2] expected $1 slot(s) of demo at $old, found: ${slots[*]}" >&2
    cat quickpack.lock >&2
    exit 1
  fi
  "$qpk" install --frozen
  "$qpk" verify
}

parent first 'patches: [fix.patch]'
parent second 'patches: [fix.patch]'
cd "$root/keep-commit/app"
cat > quickpack.yaml <<'YAML'
package:
  name: app
  version: 0.1.0
libs:
  first:
    source: path
    path: ../first
  second:
    source: path
    path: ../second
  other:
    source: github
    repo: fixture/other
    version: ^1.0.0
YAML
"$qpk" lock
"$qpk" install
release "$upstream" demo 1.1.0
release "$other" other 1.1.0
"$qpk" update other
expect_slots 1 "shared child, update other"

parent first ''
"$qpk" install
expect_slots 2 "one parent drops its patch, install"
test "$(cat .quickpack/libs/demo*/same.txt | sort | tr '\n' ' ')" = "original patched "
"$qpk" update other
expect_slots 2 "two slots, update other"

parent first 'patches: [fix.patch]'
"$qpk" lock
"$qpk" install
expect_slots 1 "the patch is back, lock and install"

echo "Dependency patch checks passed"
