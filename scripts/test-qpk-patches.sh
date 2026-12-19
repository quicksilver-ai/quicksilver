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

# #346 & #416: recipe-relative `patches:` and `adapter:` paths share one canonical resolver
# across `./`, `../`, `./../`, and absolute `--recipe` paths while still refusing traversal and symlinks.
mkdir -p "$root/rec-rel/proj" "$root/rec-rel/upstream/src" "$root/rec-rel/recipes/patches" "$root/rec-rel/recipes/adapters"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$root/rec-rel/upstream/LICENSE"
printf 'original\n' > "$root/rec-rel/upstream/src/value.txt"
cat > "$root/rec-rel/upstream/quickpack.yaml" <<'YAML'
package:
  name: demo
  version: 1.0.0
  kind: lib
  license: MIT
YAML
cat > "$root/rec-rel/recipes/patches/fix.patch" <<'PATCH'
--- a/src/value.txt
+++ b/src/value.txt
@@ -1,1 +1,1 @@
-original
+patched
PATCH
cat > "$root/rec-rel/recipes/r-patch.yaml" <<'YAML'
schema: 1
recipe:
  name: r-patch
  version: 1
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      patches:
        - patches/fix.patch
YAML
cat > "$root/rec-rel/recipes/adapters/ov.yaml" <<'YAML'
schema: 1
kind: raw_asset
language: c
YAML
cat > "$root/rec-rel/recipes/r-adapter.yaml" <<'YAML'
schema: 1
recipe:
  name: r-adapter
  version: 1
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      adapter: adapters/ov.yaml
YAML
cat > "$root/rec-rel/recipes/r-bad-adapter.yaml" <<'YAML'
schema: 1
recipe:
  name: r-bad-adapter
  version: 1
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      adapter: ../escape.yaml
YAML
ln -s "$root/rec-rel/recipes/adapters/ov.yaml" "$root/rec-rel/recipes/adapters/sym.yaml"
cat > "$root/rec-rel/recipes/r-sym-adapter.yaml" <<'YAML'
schema: 1
recipe:
  name: r-sym-adapter
  version: 1
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      adapter: adapters/sym.yaml
YAML
ln -s "$root/rec-rel/recipes/patches/fix.patch" "$root/rec-rel/recipes/patches/sym.patch"
cat > "$root/rec-rel/recipes/r-sym-patch.yaml" <<'YAML'
schema: 1
recipe:
  name: r-sym-patch
  version: 1
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      patches:
        - patches/sym.patch
YAML
mkdir -p "$root/rec-rel/proj/local-recipes/patches" "$root/rec-rel/proj/local-recipes/adapters"
cp "$root/rec-rel/recipes/patches/fix.patch" "$root/rec-rel/proj/local-recipes/patches/fix.patch"
cp "$root/rec-rel/recipes/r-patch.yaml" "$root/rec-rel/proj/local-recipes/r-patch.yaml"
cp "$root/rec-rel/recipes/adapters/ov.yaml" "$root/rec-rel/proj/local-recipes/adapters/ov.yaml"
cp "$root/rec-rel/recipes/r-adapter.yaml" "$root/rec-rel/proj/local-recipes/r-adapter.yaml"
cat > "$root/rec-rel/proj/quickpack.yaml" <<'YAML'
package:
  name: consumer
  version: 0.1.0
libs:
  demo:
    source: path
    path: ../upstream
YAML
cd "$root/rec-rel/proj"
for rarg in ./local-recipes/r-patch.yaml ../recipes/r-patch.yaml ./../recipes/r-patch.yaml "$root/rec-rel/recipes/r-patch.yaml"; do
  rm -rf .quickpack .qpk-history quickpack.lock
  "$qpk" install --endpoint cpu --recipe "$rarg"
  grep -qx patched .quickpack/libs/demo/src/value.txt
  "$qpk" verify --endpoint cpu --recipe "$rarg"
done
for rarg in ./local-recipes/r-adapter.yaml ../recipes/r-adapter.yaml ./../recipes/r-adapter.yaml "$root/rec-rel/recipes/r-adapter.yaml"; do
  rm -rf .quickpack .qpk-history quickpack.lock
  "$qpk" lock --endpoint cpu --recipe "$rarg"
  "$qpk" install --frozen --no-build --endpoint cpu --recipe "$rarg"
  grep -q 'adapter: ' quickpack.lock
  "$qpk" verify --endpoint cpu --recipe "$rarg"
done
reject "$qpk" lock --endpoint cpu --recipe "$root/rec-rel/recipes/r-bad-adapter.yaml"
grep -q InvalidAdapter unexpected.log
reject "$qpk" install --endpoint cpu --recipe "$root/rec-rel/recipes/r-sym-adapter.yaml"
grep -q InvalidAdapter unexpected.log
rm -rf .quickpack .qpk-history quickpack.lock
reject "$qpk" install --endpoint cpu --recipe ../recipes/r-sym-patch.yaml
grep -q PathEscape unexpected.log
test ! -e .quickpack/libs/demo/src/value.txt
reject "$qpk" install --endpoint cpu --recipe "$root/rec-rel/recipes/r-sym-patch.yaml"
grep -q PathEscape unexpected.log
test ! -e .quickpack/libs/demo/src/value.txt

echo "Dependency patch checks passed"
