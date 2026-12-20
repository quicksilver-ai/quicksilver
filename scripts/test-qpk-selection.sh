#!/usr/bin/env bash
# Exercise the GitHub fetch path without outbound traffic.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
qpk=$PWD/zig-out/bin/qpk
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir -p upstream/src/core upstream/tests
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo Attribution > upstream/NOTICE
echo 'pub const ok = true;' > upstream/src/core/file.zig
echo unrelated > upstream/tests/fixture
ln -s tests upstream/link
git init -q upstream
git -C upstream add .
git -C upstream -c user.email=test@example.invalid -c user.name=fixture commit -qm fixture
export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_KEY_0="url.file://$tmp/upstream.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/fixture/selected.git
cat > manifest <<YAML
package:
  name: consumer
libs:
  selected:
    source: github
    repo: fixture/selected
    rev: "$(git -C upstream rev-parse HEAD)"
YAML
install_paths() {
  cp manifest quickpack.yaml
  echo "    files: [$1]" >> quickpack.yaml
  "$qpk" install
}
install_paths src/core
pkg=.quickpack/libs/selected
cmp upstream/src/core/file.zig "$pkg/src/core/file.zig"
cmp upstream/LICENSE "$pkg/LICENSE"
cmp upstream/NOTICE "$pkg/NOTICE"
test ! -e "$pkg/tests"
test ! -e "$pkg/.git"
cp quickpack.lock original
for bad in ../src src/missing link 'src, src/core'; do
  if install_paths "$bad" >failure 2>&1; then echo "accepted $bad" >&2; exit 1; fi
  cmp quickpack.lock original
  cmp upstream/src/core/file.zig "$pkg/src/core/file.zig"
done
install_paths src/core
cmp quickpack.lock original
"$qpk" verify

# A moved tag must only advance on update or an explicit selector change via `qpk lock`.
git -C upstream tag release
sed 's/rev:.*/rev: release/' manifest > tagged
mv tagged manifest
cp manifest quickpack.yaml
echo "    files: [src/core]" >> quickpack.yaml
if "$qpk" install >unpinned.log 2>&1; then
  echo "bare install accepted unlocked moving tag" >&2
  exit 1
fi
grep -q "UnpinnedDependency" unpinned.log
"$qpk" lock
cp quickpack.lock tagged.lock
echo changed >> upstream/src/core/file.zig
git -C upstream -c user.email=test@example.invalid -c user.name=fixture commit -qam changed
git -C upstream tag -f release
install_paths src/core
cmp tagged.lock quickpack.lock
# Stripping commit from quickpack.lock must make verify and install refuse fail-closed.
grep -v '^    commit:' quickpack.lock > nocommit.lock
mv nocommit.lock quickpack.lock
if "$qpk" verify >nocommit.log 2>&1; then echo "verify accepted lock without commit" >&2; exit 1; fi
grep -q "UnpinnedLockEntry" nocommit.log
if "$qpk" install >nocommit.log 2>&1; then echo "install accepted lock without commit" >&2; exit 1; fi
grep -q "UnpinnedLockEntry" nocommit.log
cp tagged.lock quickpack.lock
"$qpk" update selected
cmp upstream/src/core/file.zig "$pkg/src/core/file.zig"
git -C upstream tag older HEAD^
sed 's/rev: release/rev: older/' manifest > quickpack.yaml
echo '    files: [src/core]' >> quickpack.yaml
if "$qpk" install >unpinned2.log 2>&1; then
  echo "bare install accepted changed moving tag without qpk lock" >&2
  exit 1
fi
grep -q "UnpinnedDependency" unpinned2.log
"$qpk" lock
git -C upstream show HEAD^:src/core/file.zig | cmp - "$pkg/src/core/file.zig"

# The first parent permits the newest release, but a common older one
# satisfies both. An incompatible major must still get its own flat slot.
git -C upstream tag v1.0.0 HEAD^
git -C upstream tag v1.8.0 HEAD
git -C upstream tag v2.0.0 HEAD
mkdir diamond
cd diamond
parent() {
  mkdir -p "$1"
  cat > "$1/quickpack.yaml" <<YAML
package:
  name: $1
  license: MIT
libs:
  selected:
    source: github
    repo: fixture/selected
    version: "$2"
    files: [src/core]
YAML
}
parent a '^1.0.0'
parent b '<1.5.0'
"$qpk" init diamond
if "$qpk" install ./a ./b >log 2>&1; then
  echo "ERROR: qpk install resolved unpinned transitive SemVer ranges without qpk lock" >&2
  exit 1
fi
grep -q UnpinnedDependency log
"$qpk" add ./a --no-install
"$qpk" add ./b --no-install
"$qpk" lock
left=$("$qpk" path selected --from a)
test "$left" = "$("$qpk" path selected --from b)"
git -C ../upstream show HEAD^:src/core/file.zig | cmp - "$left/src/core/file.zig"
cp quickpack.lock original
"$qpk" install
cmp original quickpack.lock
parent c '^2.0.0'
"$qpk" add ./c
test "$left" != "$("$qpk" path selected --from c)"
"$qpk" install --offline
# Re-resolve all three together without pins. The incompatible branch
# must not prevent the first two from sharing the older release.
"$qpk" update
test "$("$qpk" path selected --from a)" = "$("$qpk" path selected --from b)"
test "$("$qpk" path selected --from a)" != "$("$qpk" path selected --from c)"
test "$(find .quickpack/libs -name 'selected*' -type d | wc -l)" -eq 2
"$qpk" verify

# Updating one parent cannot advance a shared slot or an unrelated major,
# even when both have a newly published compatible release.
shared=$("$qpk" path selected --from b)
unrelated=$("$qpk" path selected --from c)
cp "$shared/src/core/file.zig" shared.before
cp "$unrelated/src/core/file.zig" unrelated.before
echo new-release >> ../upstream/src/core/file.zig
git -C ../upstream -c user.email=test@example.invalid -c user.name=fixture commit -qam new-release
git -C ../upstream tag v1.3.0
git -C ../upstream tag v2.1.0
"$qpk" update a
test "$shared" = "$("$qpk" path selected --from a)"
test "$shared" = "$("$qpk" path selected --from b)"
test "$unrelated" = "$("$qpk" path selected --from c)"
cmp shared.before "$shared/src/core/file.zig"
cmp unrelated.before "$unrelated/src/core/file.zig"
"$qpk" install --offline
"$qpk" update c
cmp ../upstream/src/core/file.zig "$("$qpk" path selected --from c)/src/core/file.zig"
cmp shared.before "$shared/src/core/file.zig"
"$qpk" verify

# Sparse-checkout //subdir, package-scoped tags, and backend: approval
cd "$tmp"
export QUICKPACK_HOME="$tmp/home"
mkdir -p "$tmp/no-git-template"
export GIT_TEMPLATE_DIR="$tmp/no-git-template"

# Local monorepo mirror with two sibling packages and unrelated docs.
mkdir -p mono/packages/alpha mono/packages/beta mono/docs
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > mono/LICENSE
cat > mono/packages/alpha/quickpack.yaml <<'YAML'
package:
  name: alpha
  version: 1.0.0
  license: MIT
YAML
echo alpha-v1 > mono/packages/alpha/data.txt
cat > mono/packages/beta/quickpack.yaml <<'YAML'
package:
  name: beta
  version: 1.0.0
  license: MIT
YAML
echo beta-v1 > mono/packages/beta/data.txt
echo notes > mono/docs/notes.txt
git init -q mono
git -C mono symbolic-ref HEAD refs/heads/main
git -C mono add .
git -C mono -c user.email=test@example.invalid -c user.name=fixture commit -qm alpha-v1
git -C mono tag v1.0.0
echo alpha-v2 > mono/packages/alpha/data.txt
git -C mono config uploadpack.allowfilter true
git -C mono -c user.email=test@example.invalid -c user.name=fixture commit -qam alpha-v2
git -C mono tag v2.0.0
echo alpha-v3 > mono/packages/alpha/data.txt
git -C mono -c user.email=test@example.invalid -c user.name=fixture commit -qam alpha-v3

# Local mirror tagged with package-scoped `<pkg>@X.Y.Z` releases plus root tags.
mkdir scoped
git init -q scoped
git -C scoped symbolic-ref HEAD refs/heads/main
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > scoped/LICENSE
scoped_commit() {
  printf '%s\n' "$1" > "$tmp/scoped/lib.txt"
  git -C "$tmp/scoped" add .
  git -C "$tmp/scoped" -c user.email=test@example.invalid -c user.name=fixture commit -qm "$1"
  git -C "$tmp/scoped" tag "$2"
}
scoped_commit root-1-0-0 v1.0.0
scoped_commit scoped-1-2-0 'lib@1.2.0'
scoped_commit other-1-5-0 'other@1.5.0'
scoped_commit root-1-1-0 v1.1.0
scoped_commit root-1-2-0 v1.2.0
lib_120=$(git -C scoped rev-parse 'lib@1.2.0^{commit}')
other_150=$(git -C scoped rev-parse 'other@1.5.0^{commit}')
root_120=$(git -C scoped rev-parse 'v1.2.0^{commit}')

# Local mirror of the quicksilver layout selected by backend:metal/cuda.
mkdir -p qs/include qs/src qs/scripts qs/packages/backends/quickmetal/src
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > qs/LICENSE
cat > qs/quickpack.yaml <<'YAML'
package:
  name: quicksilver
  version: 0.1.0
  license: MIT
YAML
echo '// fixture build root' > qs/build.zig
echo '.{}' > qs/build.zig.zon
echo '/* fixture header */' > qs/include/quicksilver.h
echo 'pub const ok = true;' > qs/src/root.zig
echo 'notices' > qs/THIRD-PARTY-MLX.txt
cat > qs/packages/backends/quickmetal/quickpack.yaml <<'YAML'
package:
  name: quickmetal
  version: 0.1.0
  kind: backend
  license: MIT
YAML
echo 'pub const plugin = true;' > qs/packages/backends/quickmetal/src/plugin.zig
git init -q qs
git -C qs symbolic-ref HEAD refs/heads/main
git -C qs add .
git -C qs -c user.email=test@example.invalid -c user.name=fixture commit -qm fixture

export GIT_CONFIG_COUNT=4
export GIT_CONFIG_KEY_0="url.file://$tmp/upstream.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/fixture/selected.git
export GIT_CONFIG_KEY_1="url.file://$tmp/mono.insteadOf"
export GIT_CONFIG_VALUE_1=https://github.com/fixture/mono.git
export GIT_CONFIG_KEY_2="url.file://$tmp/scoped.insteadOf"
export GIT_CONFIG_VALUE_2=https://github.com/fixture/scoped.git
export GIT_CONFIG_KEY_3="url.file://$tmp/qs.insteadOf"
export GIT_CONFIG_VALUE_3=https://github.com/quicksilver-ai/quicksilver.git

# Git sparse-checkout installs only the requested monorepo subdir.
real_git=$(command -v git)
mkdir -p trace-bin
cat > trace-bin/git <<EOF
#!/bin/sh
printf '%s\n' "\$*" >> "$tmp/git.log"
exec "$real_git" "\$@"
EOF
chmod +x trace-bin/git
: > "$tmp/git.log"
mkdir "$tmp/sparse"
cd "$tmp/sparse"
"$qpk" init sparse
PATH="$tmp/trace-bin:$PATH" "$qpk" add github:fixture/mono//packages/alpha@v2.0.0
alpha_sha=$(git -C "$tmp/mono" rev-parse 'v2.0.0^{commit}')
grep -Fq "sparse-checkout init --cone" "$tmp/git.log"
grep -Fq "sparse-checkout set -- packages/alpha" "$tmp/git.log"
if grep -Fq "clone --depth 1 -- " "$tmp/git.log"; then
  echo "sparse-checkout fell back to a full clone" >&2
  exit 1
fi
grep -Fq "git+https://github.com/fixture/mono.git//packages/alpha@$alpha_sha" quickpack.lock
test "$(cat .quickpack/kernels/alpha/data.txt)" = alpha-v2
cmp "$tmp/mono/LICENSE" .quickpack/kernels/alpha/LICENSE
test ! -e .quickpack/kernels/alpha/packages
test ! -e .quickpack/kernels/alpha/docs
"$qpk" verify
PATH="$tmp/trace-bin:$PATH" "$qpk" add github:fixture/mono//packages/beta
grep -Fq "sparse-checkout set -- packages/beta" "$tmp/git.log"
if grep -Fq "clone --depth 1 -- " "$tmp/git.log"; then
  echo "sparse-checkout fell back to a full clone" >&2
  exit 1
fi
beta_sha=$(git -C "$tmp/mono" rev-parse 'main^{commit}')
grep -Fq "git+https://github.com/fixture/mono.git//packages/beta@$beta_sha" quickpack.lock
test "$(cat .quickpack/kernels/beta/data.txt)" = beta-v1
test "$(cat .quickpack/kernels/alpha/data.txt)" = alpha-v2
"$qpk" verify

# Package-scoped `<pkg>@X.Y.Z` tags win over root tags for that package only.
mkdir "$tmp/tagged"
cd "$tmp/tagged"
cat > quickpack.yaml <<'YAML'
package:
  name: tagged
libs:
  lib:
    source: github
    repo: fixture/scoped
    version: "^1.0.0"
  other:
    source: github
    repo: fixture/scoped
    version: "^1.0.0"
YAML
if "$qpk" install >unpinned_scoped.log 2>&1; then
  echo "bare install accepted unlocked SemVer range" >&2
  exit 1
fi
grep -q "UnpinnedDependency" unpinned_scoped.log
"$qpk" lock
grep -Fxq scoped-1-2-0 .quickpack/libs/lib/lib.txt
grep -Fxq other-1-5-0 .quickpack/libs/other/lib.txt
grep -Fq "    version: 1.2.0" quickpack.lock
grep -Fq "git+https://github.com/fixture/scoped.git@$lib_120" quickpack.lock
grep -Fq "git+https://github.com/fixture/scoped.git@$other_150" quickpack.lock
if grep -Fq "$root_120" quickpack.lock; then echo "root tag selected over scoped tag" >&2; exit 1; fi
"$qpk" verify

# PG-0Q (#531): root quickpack.yaml must not declare quickmetal / backend:metal;
# `qpk add backend:metal` and manifests using `backend:metal` must be refused with
# UnsupportedBackendMetal leaving no files; `backend:cuda` remains unaffected.
test -f "$root/quickpack.yaml"
if grep -Fq 'quickmetal' "$root/quickpack.yaml" || grep -Fq 'backend:metal' "$root/quickpack.yaml"; then
  echo "root quickpack.yaml still declares quickmetal / backend:metal" >&2
  exit 1
fi

mkdir -p "$tmp/fakebin"
cat > "$tmp/fakebin/zig" <<EOF
#!/bin/sh
set -eu
printf '%s\n' "\$*" >> "$tmp/fakebin/invoked"
case "\$(uname -s)" in
  Darwin) suffix=dylib ;;
  *) suffix=so ;;
esac
case "\$2" in
  quickcuda) lib="libquickcuda.\$suffix" ;;
  *) echo "unexpected zig build: \$*" >&2; exit 2 ;;
esac
mkdir -p zig-out/lib
printf 'fixture %s library\n' "\$2" > "zig-out/lib/\$lib"
EOF
chmod +x "$tmp/fakebin/zig"
export PATH="$tmp/fakebin:$PATH" QUICKPACK_HOME="$tmp/home"

mkdir "$tmp/backend-metal"
cd "$tmp/backend-metal"
"$qpk" init consumer
cp quickpack.yaml quickpack.yaml.before
if "$qpk" add backend:metal --endpoint metal > log 2>&1; then
  echo "backend:metal shorthand was unexpectedly accepted" >&2
  exit 1
fi
grep -Fq "UnsupportedBackendMetal" log
grep -Fq "backend:metal" log
grep -Fq "#531" log
cmp quickpack.yaml quickpack.yaml.before
test ! -e quickpack.lock
test ! -e .quickpack/backends/quickmetal
test ! -e "$tmp/fakebin/invoked"

if "$qpk" add backend:metal@main --endpoint metal > log 2>&1; then
  echo "backend:metal@main shorthand was unexpectedly accepted" >&2
  exit 1
fi
grep -Fq "UnsupportedBackendMetal" log
cmp quickpack.yaml quickpack.yaml.before
test ! -e quickpack.lock
test ! -e .quickpack/backends/quickmetal

mkdir "$tmp/backend-metal-manifest"
cd "$tmp/backend-metal-manifest"
cat > quickpack.yaml <<'YAML'
package:
  name: metal-consumer
  version: 0.1.0
  license: MIT
backends:
  quickmetal:
    source: "backend:metal"
    endpoints: [metal]
YAML
if "$qpk" install --endpoint metal > log 2>&1; then
  echo "manifest with backend:metal was unexpectedly accepted" >&2
  exit 1
fi
grep -Fq "UnsupportedBackendMetal" log
grep -Fq "backend:metal" log
test ! -e quickpack.lock
test ! -e .quickpack/backends/quickmetal
test ! -e "$tmp/fakebin/invoked"

mkdir "$tmp/backend-cuda"
cd "$tmp/backend-cuda"
"$qpk" init consumer
"$qpk" add backend:cuda@main --endpoint cuda
if "$qpk" install --endpoint cuda --allow-builds > log 2>&1; then
  echo "unapproved backend:cuda build was allowed" >&2
  exit 1
fi
grep -Fq "unapproved build for quickcuda" log
test ! -e "$tmp/fakebin/invoked"
"$qpk" approve quickcuda --endpoint cuda
"$qpk" install --endpoint cuda --allow-builds
test "$(wc -l < "$tmp/fakebin/invoked" | tr -d ' ')" -eq 1
grep -Fq "build quickcuda -Doptimize=ReleaseFast" "$tmp/fakebin/invoked"
"$qpk" verify

# qpk-tag-verify route table + per-run ls-remote listing cache:
# (a) Every fetch shape x variant x ref kind (moved and unmoved) goes through the single
#     `fetchCheckout -> verifyCheckout` exit: moved refs fail closed with RefMoved (leaving
#     quickpack.lock and .quickpack untouched); unmoved refs lock to the listed peeled commit.
#     Plus locked replay per shape, R19 shared-listing move, full-SHA rev:, annotated-tag-OID
#     RevNotCommit, D1 refusals (short SHA, refs/pull/*), and git rule-order (tags before heads).
# (b) Two SemVer deps on the same git URL invoke ls-remote at most once during `qpk lock` and 0 times during `qpk install --frozen`.
cd "$tmp"
mkdir -p m13-repo/sub m13-repo/sub2
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > m13-repo/LICENSE
cp m13-repo/LICENSE m13-repo/sub/LICENSE
cp m13-repo/LICENSE m13-repo/sub2/LICENSE
echo v1 > m13-repo/data.txt
echo v1 > m13-repo/sub/data.txt
echo v1 > m13-repo/sub2/data.txt
git init -q m13-repo
git -C m13-repo symbolic-ref HEAD refs/heads/main
git -C m13-repo add .
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture commit -qm v1
m13_v1_sha=$(git -C m13-repo rev-parse HEAD)
git -C m13-repo tag v1.0.0
echo v1.3 > m13-repo/data.txt
echo v1.3 > m13-repo/sub/data.txt
echo v1.3 > m13-repo/sub2/data.txt
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture commit -qam v1.3
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture tag -a v1.3.0 -m "release v1.3.0"
git -C m13-repo tag v1.3.1
m13_v130_sha=$(git -C m13-repo rev-parse 'v1.3.0^{commit}')
m13_v130_tag_oid=$(git -C m13-repo rev-parse refs/tags/v1.3.0)
test "$m13_v130_tag_oid" != "$m13_v130_sha"
git -C m13-repo update-ref refs/pull/1/head "$m13_v130_sha"
echo moved-payload > m13-repo/data.txt
echo moved-payload > m13-repo/sub/data.txt
echo moved-payload > m13-repo/sub2/data.txt
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture commit -qam moved
m13_moved_sha=$(git -C m13-repo rev-parse HEAD)
git -C m13-repo update-ref refs/heads/moved-src "$m13_moved_sha"
git -C m13-repo update-ref refs/heads/main "$m13_v130_sha"

export GIT_CONFIG_COUNT=5
export GIT_CONFIG_KEY_4="url.file://$tmp/m13-repo.insteadOf"
export GIT_CONFIG_VALUE_4=https://github.com/fixture/m13.git

mkdir -p "$tmp/m13-bin"
cat > "$tmp/m13-bin/git" <<EOF
#!/bin/sh
set -eu
is_ls_remote=0
is_fetch=0
is_clone=0
is_checkout=0
has_depth=0
has_filter=0
has_unshallow=0
for arg in "\$@"; do
  case "\$arg" in
    ls-remote) is_ls_remote=1 ;;
    fetch) is_fetch=1 ;;
    clone) is_clone=1 ;;
    checkout) is_checkout=1 ;;
    --depth) has_depth=1 ;;
    --filter=blob:none) has_filter=1 ;;
    --unshallow) has_unshallow=1 ;;
  esac
done
if [ "\$is_clone" -eq 1 ] && [ "\$has_filter" -eq 1 ] && [ -f "$tmp/m13-fail-sparse-clone" ]; then
  exit 1
fi
if [ "\$is_fetch" -eq 1 ] && [ "\$has_depth" -eq 1 ] && [ -f "$tmp/m13-fail-depth1-fetch" ]; then
  exit 1
fi
if [ "\$is_checkout" -eq 1 ] && [ -f "$tmp/m13-fail-sparse-checkout" ]; then
  rm -f "$tmp/m13-fail-sparse-checkout"
  printf 'sparse-co-fail\n' >> "$tmp/m13-sparse-co-fail.count"
  exit 1
fi
if [ "\$is_fetch" -eq 1 ] && [ "\$has_unshallow" -eq 1 ]; then
  printf 'unshallow\n' >> "$tmp/m13-unshallow.count"
fi
if [ "\$is_ls_remote" -eq 1 ]; then
  printf 'ls-remote\n' >> "$tmp/m13-ls.count"
  rc=0
  "$real_git" "\$@" || rc=\$?
  if [ -f "$tmp/m13-arm" ]; then
    rm -f "$tmp/m13-arm"
    "$real_git" -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a v1.3.0 -m "moved v1.3.0" "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f v1.3.1 "$m13_moved_sha"
  fi
  if [ -f "$tmp/m13-arm-branch" ]; then
    rm -f "$tmp/m13-arm-branch"
    "$real_git" -C "$tmp/m13-repo" update-ref refs/heads/main "$m13_moved_sha"
  fi
  if [ -f "$tmp/m13-arm-head" ]; then
    rm -f "$tmp/m13-arm-head"
    "$real_git" -C "$tmp/m13-repo" update-ref refs/heads/main "$m13_moved_sha"
  fi
  exit "\$rc"
fi
if [ "\$is_fetch" -eq 1 ] && [ -f "$tmp/m13-arm-second-fetch" ]; then
  rc=0
  "$real_git" "\$@" || rc=\$?
  if [ "\$rc" -eq 0 ]; then
    rm -f "$tmp/m13-arm-second-fetch"
    "$real_git" -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a v1.3.0 -m "moved v1.3.0" "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f v1.3.1 "$m13_moved_sha"
  fi
  exit "\$rc"
fi
exec "$real_git" "\$@"
EOF
chmod +x "$tmp/m13-bin/git"

m13_reset() {
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a v1.3.0 -m "release v1.3.0" "$m13_v130_sha"
  git -C "$tmp/m13-repo" tag -f v1.3.1 "$m13_v130_sha"
  git -C "$tmp/m13-repo" update-ref refs/heads/main "$m13_v130_sha"
  rm -f \
    "$tmp/m13-arm" \
    "$tmp/m13-arm-branch" \
    "$tmp/m13-arm-head" \
    "$tmp/m13-arm-second-fetch" \
    "$tmp/m13-fail-depth1-fetch" \
    "$tmp/m13-fail-sparse-clone" \
    "$tmp/m13-fail-sparse-checkout"
  : > "$tmp/m13-ls.count"
  : > "$tmp/m13-unshallow.count"
  : > "$tmp/m13-sparse-co-fail.count"
}

run_route_cell() {
  local shape="$1" variant="$2" ref_kind="$3"
  local cell="${shape}-${variant}-${ref_kind}"
  local proj="$tmp/rt-${cell}"
  mkdir -p "$proj"
  cd "$proj"

  local shape_yaml="" lock_sub=""
  case "$shape" in
    full) ;;
    subdir-sparse|subdir-nonsparse) shape_yaml="    subdir: sub"; lock_sub="//sub" ;;
    files) shape_yaml="    files: [data.txt]" ;;
    *) echo "unknown shape $shape" >&2; exit 1 ;;
  esac

  local ref_yaml="" arm_flag=""
  case "$ref_kind" in
    ann) ref_yaml='    version: "=1.3.0"'; arm_flag="m13-arm" ;;
    lw) ref_yaml='    version: "=1.3.1"'; arm_flag="m13-arm" ;;
    branch) ref_yaml='    rev: main'; arm_flag="m13-arm-branch" ;;
    head) ref_yaml=''; arm_flag="m13-arm-head" ;;
    *) echo "unknown ref_kind $ref_kind" >&2; exit 1 ;;
  esac

  # Seed project at v1.0.0 so we prove RefMoved leaves lock & .quickpack untouched.
  m13_reset
  cat > quickpack.yaml <<YAML
package:
  name: rt-consumer
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
    version: "=1.0.0"
${shape_yaml}
YAML
  "$qpk" lock
  cp quickpack.lock lock.before
  test "$(cat .quickpack/libs/m13/data.txt)" = v1

  cat > quickpack.yaml <<YAML
package:
  name: rt-consumer
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
${shape_yaml}
${ref_yaml}
YAML

  # (1) Moved ref: must exit non-zero with RefMoved, leaving quickpack.lock & .quickpack unchanged.
  m13_reset
  touch "$tmp/$arm_flag"
  [ "$shape" = "subdir-nonsparse" ] && touch "$tmp/m13-fail-sparse-clone"
  [ "$variant" = "unshallow" ] && touch "$tmp/m13-fail-depth1-fetch"
  [ "$variant" = "sparse-co-fail" ] && touch "$tmp/m13-fail-sparse-checkout"
  if PATH="$tmp/m13-bin:$PATH" "$qpk" lock > moved.log 2>&1; then
    echo "route-table [$cell] moved: qpk lock silently installed moved ref" >&2
    cat moved.log >&2
    exit 1
  fi
  grep -Fq "RefMoved" moved.log || { echo "route-table [$cell] moved: missing RefMoved" >&2; cat moved.log >&2; exit 1; }
  cmp lock.before quickpack.lock
  test "$(cat .quickpack/libs/m13/data.txt)" = v1
  if [ "$variant" = "unshallow" ]; then
    test "$(wc -l < "$tmp/m13-unshallow.count" | tr -d ' ')" -ge 1
  fi
  if [ "$variant" = "sparse-co-fail" ]; then
    test "$(wc -l < "$tmp/m13-sparse-co-fail.count" | tr -d ' ')" -eq 1
  fi

  # (2) Unmoved ref: must exit 0 and lock to the listed peeled commit SHA.
  m13_reset
  [ "$shape" = "subdir-nonsparse" ] && touch "$tmp/m13-fail-sparse-clone"
  [ "$variant" = "unshallow" ] && touch "$tmp/m13-fail-depth1-fetch"
  [ "$variant" = "sparse-co-fail" ] && touch "$tmp/m13-fail-sparse-checkout"
  PATH="$tmp/m13-bin:$PATH" "$qpk" lock
  test "$(cat .quickpack/libs/m13/data.txt)" = v1.3
  grep -Fq "git+https://github.com/fixture/m13.git${lock_sub}@$m13_v130_sha" quickpack.lock
  if [ "$variant" = "unshallow" ]; then
    test "$(wc -l < "$tmp/m13-unshallow.count" | tr -d ' ')" -ge 1
  fi
  if [ "$variant" = "sparse-co-fail" ]; then
    test "$(wc -l < "$tmp/m13-sparse-co-fail.count" | tr -d ' ')" -eq 1
  fi
  "$qpk" verify
}

# Real cells only:
# 1. full: depth1 & unshallow (ann, lw, branch); head (no depth-1 fetch).
for ref_kind in ann lw branch; do
  run_route_cell full depth1 "$ref_kind"
  run_route_cell full unshallow "$ref_kind"
done
run_route_cell full head head

# 2. subdir sparse: depth1, unshallow, sparse-co-fail (:1204 -> non-sparse) for ann/lw/branch; head + sparse-co-fail head.
for ref_kind in ann lw branch; do
  run_route_cell subdir-sparse depth1 "$ref_kind"
  run_route_cell subdir-sparse unshallow "$ref_kind"
  run_route_cell subdir-sparse sparse-co-fail "$ref_kind"
done
run_route_cell subdir-sparse head head
run_route_cell subdir-sparse sparse-co-fail head

# 3. subdir non-sparse: depth1 & unshallow (ann, lw, branch); head.
for ref_kind in ann lw branch; do
  run_route_cell subdir-nonsparse depth1 "$ref_kind"
  run_route_cell subdir-nonsparse unshallow "$ref_kind"
done
run_route_cell subdir-nonsparse head head

# 4. files: single fetch (no unshallow fallback) for ann, lw, branch, head.
for ref_kind in ann lw branch head; do
  run_route_cell files single "$ref_kind"
done

# 5. Locked replay per shape (closes R16): after locking v1.3.0, moving the tag on the remote
#    still replays the locked commit with 0 ls-remote calls and passes `qpk verify`.
for shape in full subdir-sparse subdir-nonsparse files; do
  proj="$tmp/rt-replay-${shape}"
  mkdir -p "$proj"
  cd "$proj"
  shape_yaml=""
  case "$shape" in
    full) ;;
    subdir-sparse|subdir-nonsparse) shape_yaml="    subdir: sub" ;;
    files) shape_yaml="    files: [data.txt]" ;;
  esac
  cat > quickpack.yaml <<YAML
package:
  name: rt-replay
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
    version: "=1.3.0"
${shape_yaml}
YAML
  m13_reset
  [ "$shape" = "subdir-nonsparse" ] && touch "$tmp/m13-fail-sparse-clone"
  PATH="$tmp/m13-bin:$PATH" "$qpk" lock
  rm -rf .quickpack
  m13_reset
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a v1.3.0 -m "moved after lock" "$m13_moved_sha"
  [ "$shape" = "subdir-nonsparse" ] && touch "$tmp/m13-fail-sparse-clone"
  PATH="$tmp/m13-bin:$PATH" "$qpk" install --frozen
  test "$(wc -l < "$tmp/m13-ls.count" | tr -d ' ')" -eq 0
  test "$(cat .quickpack/libs/m13/data.txt)" = v1.3
  "$qpk" verify
done

# 6. R19: two dependencies share one ls-remote listing; tag moves before the second fetch -> RefMoved.
mkdir "$tmp/rt-r19"
cd "$tmp/rt-r19"
cat > quickpack.yaml <<'YAML'
package:
  name: rt-r19
  version: 0.1.0
libs:
  m13a:
    source: github
    repo: fixture/m13
    subdir: sub
    version: "=1.0.0"
  m13b:
    source: github
    repo: fixture/m13
    subdir: sub2
    version: "=1.0.0"
YAML
m13_reset
"$qpk" lock
cp quickpack.lock lock.before
cat > quickpack.yaml <<'YAML'
package:
  name: rt-r19
  version: 0.1.0
libs:
  m13a:
    source: github
    repo: fixture/m13
    subdir: sub
    version: "^1.3.0"
  m13b:
    source: github
    repo: fixture/m13
    subdir: sub2
    version: "^1.3.0"
YAML
m13_reset
touch "$tmp/m13-arm-second-fetch"
if PATH="$tmp/m13-bin:$PATH" "$qpk" lock > r19.log 2>&1; then
  echo "R19: qpk lock accepted tag moved between two deps sharing one listing" >&2
  exit 1
fi
grep -Fq "RefMoved" r19.log
test "$(wc -l < "$tmp/m13-ls.count" | tr -d ' ')" -eq 1
cmp lock.before quickpack.lock
test "$(cat .quickpack/libs/m13a/data.txt)" = v1
test "$(cat .quickpack/libs/m13b/data.txt)" = v1

# 7. Full-SHA rev: succeeds with 0 ls-remote calls; full-SHA rev: naming an annotated tag object
#    is refused at lock with RevNotCommit; short SHA and refs/pull/* are refused loudly at lock (D1).
mkdir "$tmp/rt-rev-rules"
cd "$tmp/rt-rev-rules"
cat > quickpack.yaml <<YAML
package:
  name: rt-rev-rules
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
    rev: "$m13_v130_sha"
YAML
m13_reset
PATH="$tmp/m13-bin:$PATH" "$qpk" lock
test "$(wc -l < "$tmp/m13-ls.count" | tr -d ' ')" -eq 0
test "$(cat .quickpack/libs/m13/data.txt)" = v1.3
grep -Fq "git+https://github.com/fixture/m13.git@$m13_v130_sha" quickpack.lock
"$qpk" verify
cp quickpack.lock lock.before

# Full-SHA rev naming annotated tag object -> refused with RevNotCommit, lock unchanged.
cat > quickpack.yaml <<YAML
package:
  name: rt-rev-rules
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
    rev: "$m13_v130_tag_oid"
YAML
m13_reset
if PATH="$tmp/m13-bin:$PATH" "$qpk" lock > rev-not-commit.log 2>&1; then
  echo "D1: qpk lock accepted annotated tag object OID as rev:" >&2
  exit 1
fi
grep -Fq "RevNotCommit" rev-not-commit.log
cmp lock.before quickpack.lock

# Short-SHA rev -> refused loudly at lock, lock unchanged.
cat > quickpack.yaml <<YAML
package:
  name: rt-rev-rules
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
    rev: "$(printf '%s' "$m13_v130_sha" | cut -c1-12)"
YAML
m13_reset
if PATH="$tmp/m13-bin:$PATH" "$qpk" lock > short-sha.log 2>&1; then
  echo "D1: qpk lock accepted short SHA rev:" >&2
  exit 1
fi
grep -Fq "short commit SHA" short-sha.log
cmp lock.before quickpack.lock

# Ref outside refs/heads/* and refs/tags/* (even when present on remote) -> refused loudly at lock.
cat > quickpack.yaml <<'YAML'
package:
  name: rt-rev-rules
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
    rev: refs/pull/1/head
YAML
m13_reset
if PATH="$tmp/m13-bin:$PATH" "$qpk" lock > refs-pull.log 2>&1; then
  echo "D1: qpk lock accepted refs/pull/1/head" >&2
  exit 1
fi
grep -Fq "refs outside refs/heads/* and refs/tags/*" refs-pull.log
cmp lock.before quickpack.lock

# 8. Git rule-order check (kills heads-before-tags mutant): when both refs/tags/main (v1)
#    and refs/heads/main (v1.3) exist, `rev: main` MUST resolve to refs/tags/main (v1).
mkdir "$tmp/rt-rule-order"
cd "$tmp/rt-rule-order"
cat > quickpack.yaml <<'YAML'
package:
  name: rt-rule-order
  version: 0.1.0
libs:
  m13:
    source: github
    repo: fixture/m13
    rev: main
YAML
m13_reset
git -C "$tmp/m13-repo" tag -f main "$m13_v1_sha"
PATH="$tmp/m13-bin:$PATH" "$qpk" lock
git -C "$tmp/m13-repo" tag -d main >/dev/null
test "$(cat .quickpack/libs/m13/data.txt)" = v1
grep -Fq "git+https://github.com/fixture/m13.git@$m13_v1_sha" quickpack.lock
"$qpk" verify
m13_reset

# (b) Two SemVer deps referencing the same git URL invoke ls-remote at most once on lock, and 0 times on frozen install.
mkdir "$tmp/ls-cache-proj"
cd "$tmp/ls-cache-proj"
cat > quickpack.yaml <<'YAML'
package:
  name: ls-cache-consumer
  version: 0.1.0
libs:
  lib:
    source: github
    repo: fixture/scoped
    version: "^1.0.0"
  other:
    source: github
    repo: fixture/scoped
    version: "^1.0.0"
YAML
: > "$tmp/m13-ls.count"
PATH="$tmp/m13-bin:$PATH" "$qpk" lock
ls_lock_count=$(wc -l < "$tmp/m13-ls.count" | tr -d ' ')
if [ "$ls_lock_count" -ne 1 ]; then
  echo "expected 1 ls-remote call for two deps on same URL during qpk lock, got $ls_lock_count" >&2
  exit 1
fi
grep -Fxq scoped-1-2-0 .quickpack/libs/lib/lib.txt
grep -Fxq other-1-5-0 .quickpack/libs/other/lib.txt

: > "$tmp/m13-ls.count"
PATH="$tmp/m13-bin:$PATH" "$qpk" install --frozen
ls_warm_count=$(wc -l < "$tmp/m13-ls.count" | tr -d ' ')
if [ "$ls_warm_count" -ne 0 ]; then
  echo "expected 0 ls-remote calls during warm qpk install --frozen, got $ls_warm_count" >&2
  exit 1
fi

rm -rf .quickpack
: > "$tmp/m13-ls.count"
PATH="$tmp/m13-bin:$PATH" "$qpk" install --frozen
ls_cold_count=$(wc -l < "$tmp/m13-ls.count" | tr -d ' ')
if [ "$ls_cold_count" -ne 0 ]; then
  echo "expected 0 ls-remote calls during cold qpk install --frozen, got $ls_cold_count" >&2
  exit 1
fi
"$qpk" verify

# 9. Exact-HEAD rule (qpk-tag-verify D1): unborn/missing remote HEAD MUST be refused at lock
#    even if refs/tags/HEAD exists, for both omitted rev: and explicit rev: HEAD, leaving no
#    lock or staging dirt. Explicit rev: refs/tags/HEAD still resolves as an explicit ref.
cd "$tmp"
mkdir -p unborn-head-repo
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > unborn-head-repo/LICENSE
echo unborn-c1 > unborn-head-repo/data.txt
git init -q unborn-head-repo
git -C unborn-head-repo symbolic-ref HEAD refs/heads/main
git -C unborn-head-repo add .
git -C unborn-head-repo -c user.email=test@example.invalid -c user.name=fixture commit -qm c1
unborn_c1=$(git -C unborn-head-repo rev-parse HEAD)
git -C unborn-head-repo update-ref refs/tags/HEAD "$unborn_c1"
git -C unborn-head-repo update-ref -d refs/heads/main
# Confirm fixture precondition: ls-remote lists refs/tags/HEAD and has no HEAD line.
ls_unborn=$(git ls-remote "file://$tmp/unborn-head-repo")
printf '%s\n' "$ls_unborn" | grep -Fq "refs/tags/HEAD"
if printf '%s\n' "$ls_unborn" | grep -Eq $'\tHEAD$'; then
  echo "fixture error: unborn-head-repo unexpectedly advertised HEAD" >&2
  exit 1
fi

export GIT_CONFIG_COUNT=6
export GIT_CONFIG_KEY_5="url.file://$tmp/unborn-head-repo.insteadOf"
export GIT_CONFIG_VALUE_5=https://github.com/fixture/unborn-head.git

mkdir "$tmp/rt-unborn-omitted"
cd "$tmp/rt-unborn-omitted"
cat > quickpack.yaml <<'YAML'
package:
  name: rt-unborn-omitted
  version: 0.1.0
libs:
  unborn:
    source: github
    repo: fixture/unborn-head
YAML
if "$qpk" lock > unborn-omitted.log 2>&1; then
  echo "D1: qpk lock with omitted rev: fell back to refs/tags/HEAD when remote HEAD was unborn" >&2
  cat unborn-omitted.log >&2
  exit 1
fi
grep -Fq "not found in HEAD" unborn-omitted.log
test ! -e quickpack.lock
test ! -e .quickpack/libs/unborn
if [ -d .quickpack ] && [ -n "$(find .quickpack -name '*staging*' -o -name '*.tmp*' 2>/dev/null)" ]; then
  echo "D1: unborn HEAD failure (omitted rev:) left staging dirt under .quickpack" >&2
  find .quickpack >&2
  exit 1
fi

mkdir "$tmp/rt-unborn-explicit-head"
cd "$tmp/rt-unborn-explicit-head"
cat > quickpack.yaml <<'YAML'
package:
  name: rt-unborn-explicit-head
  version: 0.1.0
libs:
  unborn:
    source: github
    repo: fixture/unborn-head
    rev: HEAD
YAML
if "$qpk" lock > unborn-head.log 2>&1; then
  echo "D1: qpk lock with rev: HEAD fell back to refs/tags/HEAD when remote HEAD was unborn" >&2
  cat unborn-head.log >&2
  exit 1
fi
grep -Fq "not found in HEAD" unborn-head.log
test ! -e quickpack.lock
test ! -e .quickpack/libs/unborn
if [ -d .quickpack ] && [ -n "$(find .quickpack -name '*staging*' -o -name '*.tmp*' 2>/dev/null)" ]; then
  echo "D1: unborn HEAD failure (rev: HEAD) left staging dirt under .quickpack" >&2
  find .quickpack >&2
  exit 1
fi

mkdir "$tmp/rt-unborn-explicit-tag"
cd "$tmp/rt-unborn-explicit-tag"
cat > quickpack.yaml <<'YAML'
package:
  name: rt-unborn-explicit-tag
  version: 0.1.0
libs:
  unborn:
    source: github
    repo: fixture/unborn-head
    rev: refs/tags/HEAD
YAML
"$qpk" lock
test "$(cat .quickpack/libs/unborn/data.txt)" = unborn-c1
grep -Fq "git+https://github.com/fixture/unborn-head.git@$unborn_c1" quickpack.lock
"$qpk" verify
