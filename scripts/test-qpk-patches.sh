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
reject_fast() {
  rc=0
  perl -e 'alarm 5; exec @ARGV' "$@" >unexpected.log 2>&1 || rc=$?
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 142 ]; then
    echo "Expected fast refusal (got rc=$rc): $*" >&2
    cat unexpected.log >&2
    exit 1
  fi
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
set +e
perl -e 'alarm 5; exec @ARGV' "$qpk" verify >verify-tampered.log 2>&1
rc_vt=$?
perl -e 'alarm 5; exec @ARGV' "$qpk" install --frozen --offline >pre-tampered.log 2>&1
rc_pt=$?
set -e
test "$rc_vt" -ne 0
test "$rc_pt" -ne 0
if grep -Fq "$tampered_sha" verify-tampered.log || grep -Fq "$tampered_sha" pre-tampered.log; then
  echo "L1 regression: on-disk patch sha256 leaked" >&2
  exit 1
fi

rm patches/real.txt
set +e
perl -e 'alarm 5; exec @ARGV' "$qpk" verify >verify-missing.log 2>&1
rc_vm=$?
perl -e 'alarm 5; exec @ARGV' "$qpk" install --frozen --offline >pre-missing.log 2>&1
rc_pm=$?
set -e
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

# 4. Absolute recipe patch path: installs and verifies with `--recipe` or `QPK_RECIPES`,
#    refuses plain `qpk verify`, wrong recipe dir, leaf symlink, and `/net/example/x.patch`.
mkdir -p "$root/ext-recipes/patches" "$root/other-recipes"
printf 'recipe-overlay\n' > "$root/ext-recipes/patches/ov.txt"
cat > "$root/ext-recipes/r.yaml" <<'YAML'
version: 1
name: ext-patch
target:
  endpoint: metal
overrides:
  libs:
    demo:
      patches:
        - replace: src/value.txt
          path: patches/ov.txt
YAML
cat > "$root/other-recipes/other.yaml" <<'YAML'
version: 1
name: other-rec
target:
  endpoint: metal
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
"$qpk" install --endpoint metal --device apple-m4 --recipe "$root/ext-recipes/r.yaml"
grep -qx recipe-overlay .quickpack/libs/demo/src/value.txt
"$qpk" verify --endpoint metal --device apple-m4 --recipe "$root/ext-recipes/r.yaml"
QPK_RECIPES="$root/ext-recipes/r.yaml" "$qpk" verify --endpoint metal --device apple-m4
"$qpk" install --frozen --offline --endpoint metal --device apple-m4 --recipe "$root/ext-recipes/r.yaml"

# Plain verify without recipe refuses fast with resolution drift (F12: plain verify
# always validates the current lock section fingerprint when quickpack.yaml exists),
# and without quickpack.yaml refuses with the L1 patch message + recipe hint.
reject_fast env -u QUICKSILVER_ENDPOINT "$qpk" verify
grep -Fq "FAIL resolution drift" unexpected.log || { cat unexpected.log >&2; exit 1; }
mv quickpack.yaml quickpack.yaml.bak
reject_fast env -u QUICKSILVER_ENDPOINT "$qpk" verify
grep -Fq "does not match quickpack.lock" unexpected.log
grep -Fq "pass the recipe that declares this patch" unexpected.log
mv quickpack.yaml.bak quickpack.yaml

# Wrong recipe directory refuses: with --recipe or QPK_RECIPES (resolution drift on v3 lock,
# and LegacyLockfile on a v1 lock).
reject_fast "$qpk" verify --endpoint metal --device apple-m4 --recipe "$root/other-recipes/other.yaml"
reject_fast env QPK_RECIPES="$root/other-recipes/other.yaml" "$qpk" verify --endpoint metal --device apple-m4
grep -Fq "FAIL resolution drift" unexpected.log || { cat unexpected.log >&2; exit 1; }
cp quickpack.lock abs-orig.lock
python3 - <<'PY'
import pathlib, re
text = pathlib.Path("abs-orig.lock").read_text("ascii")
m = re.search(r'^    packages:\n((?:      .*\n)+)', text, flags=re.M)
assert m, text
pkgs = "\n".join(line[4:] for line in m.group(1).splitlines()) + "\n"
pkgs = re.sub(r"^    (?:base_identity_sha256|source_sha256|prepared_sha256): .*\n", "", pkgs, flags=re.M)
pkgs = re.sub(r"^    edges:\n(?:      .*\n)+", "    required_by:\n      - lp2\n", pkgs, flags=re.M)
pathlib.Path("quickpack.lock").write_text("version: 1\npackages:\n" + pkgs, "ascii")
PY
reject_fast env QPK_RECIPES="$root/other-recipes/other.yaml" "$qpk" verify --endpoint metal --device apple-m4
grep -Fq "legacy v1 lockfile; run \`qpk lock\` to migrate" unexpected.log || { cat unexpected.log >&2; exit 1; }
mv abs-orig.lock quickpack.lock

# Leaf symlink under the recipe directory is refused by verify and install.
mv "$root/ext-recipes/patches/ov.txt" "$root/ext-recipes/patches/ov-target.txt"
ln -s ov-target.txt "$root/ext-recipes/patches/ov.txt"
reject_fast "$qpk" verify --endpoint metal --device apple-m4 --recipe "$root/ext-recipes/r.yaml"
reject_fast "$qpk" install --endpoint metal --device apple-m4 --recipe "$root/ext-recipes/r.yaml"
unlink "$root/ext-recipes/patches/ov.txt"
mv "$root/ext-recipes/patches/ov-target.txt" "$root/ext-recipes/patches/ov.txt"

# `/net/example/x.patch` injected into quickpack.lock refuses fast without any recipe
# (resolution drift with quickpack.yaml; L1 recipe hint on standalone lock verify).
cp quickpack.lock abs-orig.lock
sed "s|[^[:space:]\"']*ext-recipes/patches/ov.txt|/net/example/x.patch|" abs-orig.lock > quickpack.lock
grep -Fq "/net/example/x.patch" quickpack.lock
reject_fast env -u QUICKSILVER_ENDPOINT "$qpk" verify
grep -Fq "FAIL resolution drift" unexpected.log || { cat unexpected.log >&2; exit 1; }
mv quickpack.yaml quickpack.yaml.bak
reject_fast env -u QUICKSILVER_ENDPOINT "$qpk" verify
grep -Fq "pass the recipe that declares this patch" unexpected.log
mv quickpack.yaml.bak quickpack.yaml
mv abs-orig.lock quickpack.lock

# 5. Recipe-relative patches: (#346) and string adapter: (#416) unified under patchsrc
#    (Option A: .typed on the user-typed recipe dir, .field per-component O_NOFOLLOW beneath it).
mkdir -p "$root/rec-cases/recipes/patches" "$root/rec-cases/recipes/adapters" \
         "$root/rec-cases/proj/upstream/src" "$root/rec-cases/outside"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$root/rec-cases/proj/upstream/LICENSE"
printf 'original\n' > "$root/rec-cases/proj/upstream/src/value.txt"
printf 'patched-from-recipe\n' > "$root/rec-cases/recipes/patches/ov.txt"
printf 'outside-secret\n' > "$root/rec-cases/outside/ov.txt"
cat > "$root/rec-cases/recipes/adapters/custom.yaml" <<'YAML'
schema: 1
kind: raw_asset
language: c
YAML
cat > "$root/rec-cases/outside/custom.yaml" <<'YAML'
schema: 1
kind: raw_asset
language: c
YAML
cat > "$root/rec-cases/recipes/r-patch.yaml" <<'YAML'
version: 1
name: rel-patch
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      patches:
        - replace: src/value.txt
          path: patches/ov.txt
YAML
cat > "$root/rec-cases/recipes/r-adapter.yaml" <<'YAML'
version: 1
name: rel-adapter
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      adapter: adapters/custom.yaml
YAML
cat > "$root/rec-cases/proj/quickpack.yaml" <<'YAML'
package:
  name: relapp
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
YAML
cd "$root/rec-cases/proj"

# Relative `../`, `./../`, and absolute `--recipe` all install, verify, and frozen-install cleanly.
for rspec in "../recipes/r-patch.yaml" "./../recipes/r-patch.yaml" "$root/rec-cases/recipes/r-patch.yaml"; do
    rm -rf .quickpack .qpk-history quickpack.lock
    "$qpk" install --endpoint cpu --recipe "$rspec"
    grep -qx patched-from-recipe .quickpack/libs/demo/src/value.txt
    "$qpk" verify --endpoint cpu --recipe "$rspec"
    "$qpk" install --frozen --offline --endpoint cpu --recipe "$rspec"
done

# String `adapter:` relative to recipe works via `../`, `./../`, and absolute `--recipe`.
for rspec in "../recipes/r-adapter.yaml" "./../recipes/r-adapter.yaml" "$root/rec-cases/recipes/r-adapter.yaml"; do
    rm -rf .quickpack .qpk-history quickpack.lock
    "$qpk" lock --endpoint cpu --recipe "$rspec"
    "$qpk" install --endpoint cpu --recipe "$rspec"
    "$qpk" verify --endpoint cpu --recipe "$rspec"
done

# L4 Repro 1a: symlinked `recipes/patches -> ../outside` is refused by install (no patched file)
# for both `../` and absolute `--recipe` (per-component O_NOFOLLOW beneath recipe dir).
mv "$root/rec-cases/recipes/patches" "$root/rec-cases/recipes/patches.real"
ln -s "$root/rec-cases/outside" "$root/rec-cases/recipes/patches"
for rspec in "../recipes/r-patch.yaml" "$root/rec-cases/recipes/r-patch.yaml"; do
    rm -rf .quickpack .qpk-history quickpack.lock
    reject_fast "$qpk" install --endpoint cpu --recipe "$rspec"
    test ! -e .quickpack/libs/demo/src/value.txt
done
unlink "$root/rec-cases/recipes/patches"
mv "$root/rec-cases/recipes/patches.real" "$root/rec-cases/recipes/patches"

# L4 Repro 1b: symlinked `recipes/adapters -> ../outside` is refused by lock and install.
mv "$root/rec-cases/recipes/adapters" "$root/rec-cases/recipes/adapters.real"
ln -s "$root/rec-cases/outside" "$root/rec-cases/recipes/adapters"
for rspec in "../recipes/r-adapter.yaml" "$root/rec-cases/recipes/r-adapter.yaml"; do
    rm -rf .quickpack .qpk-history quickpack.lock
    reject_fast "$qpk" lock --endpoint cpu --recipe "$rspec"
    reject_fast "$qpk" install --endpoint cpu --recipe "$rspec"
done
unlink "$root/rec-cases/recipes/adapters"
mv "$root/rec-cases/recipes/adapters.real" "$root/rec-cases/recipes/adapters"

# L4 Repro 3: FIFO adapter under recipe directory fails fast in `qpk lock` (no hang).
mkfifo "$root/rec-cases/recipes/adapters/trap.yaml"
cat > "$root/rec-cases/recipes/r-fifo-adapter.yaml" <<'YAML'
version: 1
name: fifo-adapter
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      adapter: adapters/trap.yaml
YAML
rm -rf .quickpack .qpk-history quickpack.lock
reject_fast "$qpk" lock --endpoint cpu --recipe "../recipes/r-fifo-adapter.yaml"
rm "$root/rec-cases/recipes/adapters/trap.yaml"

# L4 Repro 2: `--recipe foo/../recipes/r-patch.yaml` with `foo` a symlink into `other/sub`:
# kernel loads `other/recipes/r-patch.yaml`, so qpk MUST apply `other/recipes/patches/ov.txt`
# (never lexical `proj/recipes/patches/ov.txt`). A decoy `proj/recipes/r-patch.yaml` is also
# planted so a lexical-collapse mutant would apply the DECOY patch instead of failing with
# RecipeNotFound, truly exercising the "applied the right patch, not the decoy" assertion.
mkdir -p "$root/rec-repro2/other/sub" "$root/rec-repro2/other/recipes/patches" \
         "$root/rec-repro2/proj/recipes/patches" "$root/rec-repro2/proj/upstream/src"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$root/rec-repro2/proj/upstream/LICENSE"
printf 'original\n' > "$root/rec-repro2/proj/upstream/src/value.txt"
printf 'from-other-kernel-recipe\n' > "$root/rec-repro2/other/recipes/patches/ov.txt"
printf 'DECOY-from-proj-lexical-collapse\n' > "$root/rec-repro2/proj/recipes/patches/ov.txt"
cat > "$root/rec-repro2/other/recipes/r-patch.yaml" <<'YAML'
version: 1
name: kernel-dir-patch
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      patches:
        - replace: src/value.txt
          path: patches/ov.txt
YAML
cat > "$root/rec-repro2/proj/recipes/r-patch.yaml" <<'YAML'
version: 1
name: lexical-decoy-patch
target:
  endpoint: cpu
overrides:
  libs:
    demo:
      patches:
        - replace: src/value.txt
          path: patches/ov.txt
YAML
cat > "$root/rec-repro2/proj/quickpack.yaml" <<'YAML'
package:
  name: repro2
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
YAML
cd "$root/rec-repro2/proj"
ln -s ../other/sub foo
"$qpk" install --endpoint cpu --recipe foo/../recipes/r-patch.yaml
grep -qx from-other-kernel-recipe .quickpack/libs/demo/src/value.txt
if grep -q DECOY .quickpack/libs/demo/src/value.txt; then
  echo "FAIL: decoy patch applied" >&2
  exit 1
fi
grep -q 'recipe: kernel-dir-patch' quickpack.lock
"$qpk" verify --endpoint cpu --recipe foo/../recipes/r-patch.yaml
"$qpk" install --frozen --offline --endpoint cpu --recipe foo/../recipes/r-patch.yaml

# Option A positive + negative: typed symlink to the recipe dir itself (`linked_recipes/r-patch.yaml`)
# is allowed when `patches/` beneath it is real, and refused when `patches/` beneath it is a symlink.
ln -s ../other/recipes linked_recipes
rm -rf .quickpack .qpk-history quickpack.lock
"$qpk" install --endpoint cpu --recipe linked_recipes/r-patch.yaml
grep -qx from-other-kernel-recipe .quickpack/libs/demo/src/value.txt
"$qpk" verify --endpoint cpu --recipe linked_recipes/r-patch.yaml
mv "$root/rec-repro2/other/recipes/patches" "$root/rec-repro2/other/recipes/patches.real"
ln -s "$root/rec-cases/outside" "$root/rec-repro2/other/recipes/patches"
rm -rf .quickpack .qpk-history quickpack.lock
reject_fast "$qpk" install --endpoint cpu --recipe linked_recipes/r-patch.yaml
test ! -e .quickpack/libs/demo/src/value.txt
unlink "$root/rec-repro2/other/recipes/patches"
mv "$root/rec-repro2/other/recipes/patches.real" "$root/rec-repro2/other/recipes/patches"

# Leaf symlink (`patches/ov.txt -> outside`) beneath typed recipe dir is also rejected fail-closed.
mv "$root/rec-repro2/other/recipes/patches/ov.txt" "$root/rec-repro2/other/recipes/patches/ov.txt.real"
ln -s "$root/rec-cases/outside/ov.txt" "$root/rec-repro2/other/recipes/patches/ov.txt"
for rspec in "linked_recipes/r-patch.yaml" "foo/../recipes/r-patch.yaml"; do
    rm -rf .quickpack .qpk-history quickpack.lock
    reject_fast "$qpk" install --endpoint cpu --recipe "$rspec"
    test ! -e .quickpack/libs/demo/src/value.txt
done
unlink "$root/rec-repro2/other/recipes/patches/ov.txt"
mv "$root/rec-repro2/other/recipes/patches/ov.txt.real" "$root/rec-repro2/other/recipes/patches/ov.txt"

echo "Dependency patch checks passed"
