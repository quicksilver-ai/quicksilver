#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=$PWD/zig-out/bin/qpk
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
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
  if ($0 == "    source: path") print "    source: github"
  else if ($0 == "    resolved: path:upstream") print "    resolved: git+https://github.com/fixture/rdemo.git@main"
  else print
}' base.lock > quickpack.lock
reject "$qpk" patch edit rdemo src/value.txt
grep -q UnpinnedLockEntry unexpected.log
awk '{
  if ($0 == "    source: path") print "    source: github"
  else if ($0 == "    resolved: path:upstream") { print "    resolved: git+https://github.com/fixture/rdemo.git@main"; print "    commit: main" }
  else print
}' base.lock > quickpack.lock
reject "$qpk" patch edit rdemo src/value.txt
grep -q UnpinnedLockEntry unexpected.log
awk '{
  if ($0 == "    source: path") print "    source: github"
  else if ($0 == "    resolved: path:upstream") { print "    resolved: git+https://github.com/fixture/rdemo.git@0123456789abcdef0123456789abcdef01234567"; print "    commit: 0123456789abcdef0123456789abcdef01234567" }
  else print
}' base.lock > quickpack.lock
"$qpk" patch edit rdemo src/value.txt
cmp patches/rdemo/src/value.txt upstream/src/value.txt
echo "Dependency patch checks passed"
