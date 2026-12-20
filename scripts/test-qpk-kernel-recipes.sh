#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk="$PWD/zig-out/bin/qpk"
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
cd "$root"
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.file://$root/.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/fixture/
for repo in sky sea; do
  git init -q "$repo.git"
  for ver in 1.0.0 1.4.0 2.0.0; do
    echo "$repo $ver" > "$repo.git/kernel.txt"
    printf 'package:\n  name: attention\n  version: %s\n  license: MIT\n' "$ver" > "$repo.git/quickpack.yaml"
    git -C "$repo.git" add .
    git -C "$repo.git" -c user.name=fixture -c user.email=fixture@example.invalid commit -qm "$ver"
    git -C "$repo.git" tag "v$ver"
  done
done
cat > quickpack.yaml <<'YAML'
package:
  name: consumer
kernels:
  attention:
    source: github
    repo: fixture/sky
    version: "^2.0.0"
YAML
cp quickpack.yaml original
cat > device.yaml <<'YAML'
schema_version: 1
endpoints: [metal, cpu]
features: [tuned]
YAML
device="$root/device.yaml"
recipe() {
  local fallback=${4:-}
  local fallback_line=""
  local target_extra=""
  if [[ -n $fallback ]]; then
    fallback_line="  fallback: $fallback"
    target_extra="  required_features: [tuned]"
  fi
  cat > "$1" <<YAML
recipe:
  name: $2
$fallback_line
target:
  endpoint: metal
$target_extra
overrides:
  kernels:
    attention:
      source: github
      repo: fixture/$2
      $3
YAML
}
recipe one.yaml sky 'tag: v1.0.0'
recipe two.yaml sea 'tag: v2.0.0' sky
recipe range.yaml sea 'version: "^1.0.0"'
recipe missing.yaml sky 'tag: v8.0.0'
recipe ambiguous.yaml sky 'tag: v1.0.0'
echo '      version: "^2.0.0"' >> ambiguous.yaml
check() {
  local repo_name=$1
  local ver=$2
  shift 2
  cat .quickpack/kernels/attention/kernel.txt
  grep -Fxq "$repo_name $ver" .quickpack/kernels/attention/kernel.txt
  grep -q "recipe: $repo_name" quickpack.lock
  grep -q "$(git -C "$repo_name.git" rev-parse "v$ver")" quickpack.lock
  grep -Fq "fixture/$repo_name.git" quickpack.lock
  cmp original quickpack.yaml
  "$qpk" verify "$@"
}
# P12: `qpk recipe apply` is strictly install-from-lock and refuses moving refs (tag/range) without a lock.
if "$qpk" recipe apply one.yaml --endpoint metal --device "$device" >bad 2>&1; then
  echo "ERROR: recipe apply resolved unpinned tag without qpk lock" >&2
  exit 1
fi
grep -q UnboundEdge bad
if "$qpk" lock --recipe one.yaml --endpoint metal --device "$device" --allow-builds >bad 2>&1; then
  echo "ERROR: qpk lock accepted --allow-builds" >&2
  exit 1
fi
"$qpk" lock --recipe one.yaml --endpoint metal --device "$device"
"$qpk" recipe apply one.yaml --endpoint metal --device "$device"
check sky 1.0.0 --recipe one.yaml --endpoint metal --device "$device"
"$qpk" recipe inspect one.yaml --endpoint metal --device "$device" >plan 2>&1
grep -Fq 'fixture/sky' plan
# Chain sky -> sea applies root to winner regardless of CLI order (rev 3: CLI order ignored).
"$qpk" lock --recipe one.yaml --recipe two.yaml --endpoint metal --device "$device"
check sea 2.0.0 --recipe one.yaml --recipe two.yaml --endpoint metal --device "$device"
"$qpk" lock --recipe two.yaml --recipe one.yaml --endpoint metal --device "$device"
check sea 2.0.0 --recipe two.yaml --recipe one.yaml --endpoint metal --device "$device"
# Two off-chain recipes that accept the same device are refused at seal, naming both.
cp quickpack.lock lock.before
if "$qpk" install --recipe one.yaml --recipe range.yaml --endpoint metal --device "$device" >seal.log 2>&1; then exit 1; fi
grep -Fq AmbiguousOffChain seal.log
grep -Fq sky seal.log
grep -Fq sea seal.log
cmp lock.before quickpack.lock
if "$qpk" recipe apply range.yaml --endpoint metal --device "$device" >bad 2>&1; then
  echo "ERROR: recipe apply resolved unpinned SemVer range without qpk lock" >&2
  exit 1
fi
"$qpk" lock --recipe range.yaml --endpoint metal --device "$device"
"$qpk" recipe apply range.yaml --endpoint metal --device "$device"
check sea 1.4.0 --recipe range.yaml --endpoint metal --device "$device"
cp quickpack.lock lock
for recipe in ambiguous missing; do
  if "$qpk" lock --recipe "$recipe.yaml" --endpoint metal --device "$device" >bad 2>&1; then exit 1; fi
  if "$qpk" recipe apply "$recipe.yaml" --endpoint metal --device "$device" >bad 2>&1; then exit 1; fi
  cmp lock quickpack.lock
  check sea 1.4.0 --recipe range.yaml --endpoint metal --device "$device"
done
"$qpk" install --offline --recipe range.yaml --endpoint metal --device "$device"
if "$qpk" install --frozen --recipe one.yaml --endpoint metal --device "$device"; then exit 1; fi
cmp lock quickpack.lock
# Introduce a new kernel, selecting only the files needed by this endpoint.
echo 'MIT License' > sky.git/LICENSE
echo 'Permission is hereby granted, free of charge, without restriction.' >> sky.git/LICENSE
echo 'irrelevant' > sky.git/unselected
git -C sky.git add .
git -C sky.git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm selected
git -C sky.git tag source-only
cat > extra.yaml <<'YAML'
recipe:
  name: extra
target:
  endpoint: metal
overrides:
  kernels:
    optional:
      source: github
      repo: fixture/sky
      tag: source-only
      files: [kernel.txt]
YAML
if "$qpk" recipe apply extra.yaml --endpoint metal --device "$device" >bad 2>&1; then
  echo "ERROR: recipe apply resolved unpinned extra.yaml tag without qpk lock" >&2
  exit 1
fi
"$qpk" lock --recipe extra.yaml --endpoint metal --device "$device"
"$qpk" recipe apply extra.yaml --endpoint metal --device "$device"
test -f .quickpack/kernels/optional/kernel.txt
test -f .quickpack/kernels/optional/LICENSE
test ! -e .quickpack/kernels/optional/unselected
cmp original quickpack.yaml
"$qpk" lock --recipe extra.yaml --endpoint cpu
"$qpk" install --recipe extra.yaml --endpoint cpu
test ! -e .quickpack/kernels/optional
