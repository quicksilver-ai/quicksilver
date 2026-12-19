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
printf '#!/bin/sh\nexit 0\n' > qs/scripts/precompile_metallibs.sh
chmod 755 qs/scripts/precompile_metallibs.sh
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

# #418: root pinning rev: + transitive dep requesting compatible SemVer range for the same package
# must share a single slot (no duplicate __qpk_<digest> copy, qpk path succeeds without AmbiguousDependency).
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
# Add a second commit + tag v0.2.0 (manifest still declares 0.1.0) and an untagged commit on main
# to verify fail-closed slot separation when a rev: pin does not match the range's resolved commit.
echo qb-020 > "$tmp/mono-418/packages/quickbatch/lib.txt"
git -C "$tmp/mono-418" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qam "v0.2.0"
git -C "$tmp/mono-418" tag v0.2.0
echo qb-untagged > "$tmp/mono-418/packages/quickbatch/lib.txt"
git -C "$tmp/mono-418" -c commit.gpgsign=false -c user.email=test@example.invalid -c user.name=fixture commit -qam "untagged main"

export GIT_CONFIG_COUNT=5
export GIT_CONFIG_KEY_4="url.file://$tmp/mono-418.insteadOf"
export GIT_CONFIG_VALUE_4=https://github.com/fixture/mono418.git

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
  echo "duplicate __qpk_ slot created for identical rev+semver dependency" >&2
  cat quickpack.lock >&2
  exit 1
fi
test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 1
qb_path=$("$qpk" path quickbatch)
test -d "$qb_path"
"$qpk" verify

# Finding 2: partial install of a requester (`qpk install quickengine`) on a deduplicated lock
# must keep the shared rev-pinned slot instead of failing with UnpinnedDependency.
"$qpk" install quickengine --no-build
if grep -q 'quickbatch__qpk_' quickpack.lock; then
  echo "partial install split deduplicated slot" >&2
  cat quickpack.lock >&2
  exit 1
fi
test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 1
"$qpk" verify

# Finding 1a: rev: v0.2.0 (manifest still declares 0.1.0, but commit != quickbatch@0.1.0)
# must NOT capture sibling's `^0.1.0` range; the range must get its own suffixed slot at 0.1.0.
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
grep -q 'quickbatch__qpk_' quickpack.lock
grep -Fxq qb-020 .quickpack/libs/quickbatch/lib.txt
qb_suffixed=$(find .quickpack/libs -maxdepth 1 -name 'quickbatch__qpk_*' -type d | head -n 1)
test -n "$qb_suffixed"
grep -Fxq qb-010 "$qb_suffixed/lib.txt"
"$qpk" verify

# Finding 1b: rev: main (untagged commit whose manifest says 0.1.0) must NOT capture `^0.1.0`.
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
grep -q 'quickbatch__qpk_' quickpack.lock
grep -Fxq qb-untagged .quickpack/libs/quickbatch/lib.txt
qb_suffixed_m=$(find .quickpack/libs -maxdepth 1 -name 'quickbatch__qpk_*' -type d | head -n 1)
test -n "$qb_suffixed_m"
grep -Fxq qb-010 "$qb_suffixed_m/lib.txt"
"$qpk" verify

# Real reverse visit order: two local roots where `parent_a` pulls `quickbatch ^0.1.0` FIRST
# (creating the range-resolved slot), and `parent_b` pulls `quickbatch rev: v0.1.0` (and in
# a second project `rev: <full sha>`) SECOND — actually exercising the reverse `same_rev_target` path.
qb_010_sha=$(git -C "$tmp/mono-418" rev-parse 'v0.1.0^{commit}')
mkdir -p "$tmp/rev-parents/parent_range" "$tmp/rev-parents/parent_rev_tag" "$tmp/rev-parents/parent_rev_sha" "$tmp/rev-parents/parent_rev_v020"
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
    rev: $qb_010_sha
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

# Reverse with rev: v0.1.0 (tag form from #418).
mkdir "$tmp/dedup-418-rev-tag"
cd "$tmp/dedup-418-rev-tag"
cat > quickpack.yaml <<YAML
package:
  name: dedup418revtag
libs:
  parent_range:
    source: path
    path: $tmp/rev-parents/parent_range
  parent_rev_tag:
    source: path
    path: $tmp/rev-parents/parent_rev_tag
YAML
"$qpk" lock
if grep -q 'quickbatch__qpk_' quickpack.lock; then
  echo "duplicate __qpk_ slot created in reverse visit order (tag form)" >&2
  cat quickpack.lock >&2
  exit 1
fi
test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 1
test -d "$("$qpk" path quickbatch)"
"$qpk" verify

# Reverse with rev: <full sha>.
mkdir "$tmp/dedup-418-rev-sha"
cd "$tmp/dedup-418-rev-sha"
cat > quickpack.yaml <<YAML
package:
  name: dedup418revsha
libs:
  parent_range:
    source: path
    path: $tmp/rev-parents/parent_range
  parent_rev_sha:
    source: path
    path: $tmp/rev-parents/parent_rev_sha
YAML
"$qpk" lock
if grep -q 'quickbatch__qpk_' quickpack.lock; then
  echo "duplicate __qpk_ slot created in reverse visit order (sha form)" >&2
  cat quickpack.lock >&2
  exit 1
fi
test "$(find .quickpack/libs -maxdepth 1 -name 'quickbatch*' -type d | wc -l)" -eq 1
test -d "$("$qpk" path quickbatch)"
"$qpk" verify

# Reverse negative control: range `^0.1.0` visited first, then `rev: v0.2.0` -> must conflict.
mkdir "$tmp/conflict-418-rev"
cd "$tmp/conflict-418-rev"
cat > quickpack.yaml <<YAML
package:
  name: conflict418rev
libs:
  parent_range:
    source: path
    path: $tmp/rev-parents/parent_range
  parent_rev_v020:
    source: path
    path: $tmp/rev-parents/parent_rev_v020
YAML
if "$qpk" lock >conflict418rev.log 2>&1; then
  echo "reverse-order conflicting rev: v0.2.0 was silently merged into ^0.1.0 slot" >&2
  exit 1
fi
grep -q "DependencyVersionConflict" conflict418rev.log

# Finding 3: non-git source (`path`) with mismatched rev/version still gets a suffix slot instead
# of DependencyVersionConflict when base identity matches (not collapsed as git rev-pin sharing).
mkdir -p "$tmp/nongit-418/dep" "$tmp/nongit-418/mid"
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
grep -q 'localdep__qpk_' quickpack.lock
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
