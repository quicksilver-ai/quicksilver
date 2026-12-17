#!/bin/sh
# Run with an absolute path to the built qpk.
set -eu
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
export QUICKPACK_HOME="$work/home"
mkdir upstream
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo original > upstream/data
echo first > replacement
cat > quickpack.yaml <<'YAML'
package:
  name: transaction
  version: 0.1.0
kernels:
  fixture:
    source: path
    path: upstream
    build: "echo allowed > marker"
    patches:
      - replace: data
        path: replacement
YAML
pkg=.quickpack/kernels/fixture
"$qpk" install
test ! -e "$pkg/marker"
test "$(cat "$pkg/data")" = first
cp quickpack.lock first.lock
"$qpk" install
cmp first.lock quickpack.lock
test "$(cat upstream/data)" = original
"$qpk" approve fixture
test ! -e "$pkg/marker"
echo second > replacement
if "$qpk" install --allow-builds; then exit 1; fi
test ! -e "$pkg/marker"
cmp first.lock quickpack.lock
"$qpk" approve fixture
cmp first.lock quickpack.lock
"$qpk" install --allow-builds
test "$(cat "$pkg/marker")" = allowed
test "$(cat "$pkg/data")" = second
mv upstream unavailable
if "$qpk" install; then exit 1; fi
test "$(cat "$pkg/data")" = second
rm replacement
"$qpk" rollback
cmp first.lock quickpack.lock
test "$(cat "$pkg/data")" = first
test ! -e "$pkg/marker"

# A transitive package needs its own permit. Neither a changed command nor
# a different prepared tree can reuse an earlier authorization.
mkdir -p sub nested
cp unavailable/LICENSE sub/
cp sub/LICENSE nested/
cat > quickpack.yaml <<'YAML'
package:
  name: permissions
libs:
  parent:
    source: path
    path: sub
YAML
cat > sub/quickpack.yaml <<'YAML'
package:
  name: parent
  version: 1.0.0
libs:
  child:
    source: path
    path: nested
    build: "echo approved > marker"
YAML
"$qpk" install
if "$qpk" install --allow-builds; then exit 1; fi
"$qpk" approve child
"$qpk" install --allow-builds
test "$(cat .quickpack/libs/child/marker)" = approved
echo new > nested/change
if "$qpk" install --allow-builds; then exit 1; fi
test ! -e .quickpack/libs/child/change
rm nested/change
sed 's/echo approved/echo unapproved/' sub/quickpack.yaml > other
mv other sub/quickpack.yaml
if "$qpk" install --allow-builds; then exit 1; fi
test "$(cat .quickpack/libs/child/marker)" = approved

# Approved code gets a disposable build home and declared environment only.
export QPK_PRIVATE_SENTINEL=should_stay_private
cat >quickpack.yaml <<'YAML'
package:
  name: scoped
libs:
  isolated:
    source: path
    path: nested
    build: 'test -z "$QPK_PRIVATE_SENTINEL" && test -z "$QUICKPACK_HOME" && test -d "$HOME" && test -w "$TMPDIR" && echo scoped > marker'
YAML
"$qpk" approve isolated
"$qpk" install --allow-builds
test "$(cat .quickpack/libs/isolated/marker)" = scoped
cp quickpack.lock scoped.lock
if PATH="$PATH:$work" "$qpk" install --allow-builds; then exit 1; fi
cmp scoped.lock quickpack.lock

# A declared, approved backend can produce its native library. An extra
# executable from that very same command must still be rejected.
case "$(uname)" in
    Darwin) suffix=dylib; link=-dynamiclib ;;
    Linux) suffix=so; link=-shared ;;
esac
printf 'int fixture(void) { return 1; }\n' > nested/fixture.c
cat >quickpack.yaml <<YAML
package:
  name: native
backends:
  example:
    source: path
    path: nested
    adapter:
      kind: raw_asset
      entrypoints:
        cpu:
          library: libexample.$suffix
          symbol: fixture
          build: "cc -fPIC $link fixture.c -o libexample.$suffix"
YAML
"$qpk" approve example --endpoint cpu
"$qpk" install --endpoint cpu --allow-builds
cmp ".quickpack/backends/example/libexample.$suffix" ".quickpack/backends/libexample.$suffix"
cp quickpack.lock native.lock
cp quickpack.yaml native.yaml
"$qpk" install --endpoint cpu --allow-builds --offline
printf broken > ".quickpack/backends/libexample.$suffix"
if "$qpk" install --endpoint cpu --allow-builds --offline >log 2>&1; then exit 1; fi
grep HashMismatch log
cp ".quickpack/backends/example/libexample.$suffix" ".quickpack/backends/libexample.$suffix"
sed "s| -o libexample.$suffix| -o libexample.$suffix \\&\\& cp libexample.$suffix undeclared|" quickpack.yaml >other
mv other quickpack.yaml
"$qpk" approve example --endpoint cpu
if "$qpk" install --endpoint cpu --allow-builds >log 2>&1; then exit 1; fi
grep 'undeclared.*unexpected-native-binary' log
cmp native.lock quickpack.lock

# Runtime copies are separate files, outside the locked package tree.
wired=".quickpack/backends/libexample.$suffix"
original=".quickpack/backends/example/libexample.$suffix"
printf broken > "$wired"
if "$qpk" verify >log 2>&1; then exit 1; fi
grep HashMismatch log
rm "$wired"
ln -s "example/libexample.$suffix" "$wired"
if "$qpk" verify >log 2>&1; then exit 1; fi
rm "$wired"
if "$qpk" verify >log 2>&1; then exit 1; fi
cp "$original" "$wired"
cp "$original" ".quickpack/backends/libextra.$suffix"
if "$qpk" verify >log 2>&1; then exit 1; fi
rm ".quickpack/backends/libextra.$suffix"
"$qpk" verify
cp native.yaml quickpack.yaml
"$qpk" remove example
test ! -e "$wired"
if "$qpk" verify >log 2>&1; then exit 1; fi
grep EmptyLockfile log
saved=".qpk-history/$(cat .quickpack/.qpk-previous)/store/backends"
printf broken > "$saved/libexample.$suffix"
if "$qpk" rollback >log 2>&1; then exit 1; fi
grep HashMismatch log
test ! -e "$wired"
cp "$saved/example/libexample.$suffix" "$saved/libexample.$suffix"
"$qpk" rollback
cmp "$original" "$wired"
"$qpk" verify
# Two packages cannot silently overwrite the same runtime library.
cp native.yaml quickpack.yaml
cp -R nested second
sed -n '/^  example:/,$p' native.yaml | sed 's/^  example:/  other:/;s/path: nested/path: second/' >>quickpack.yaml
"$qpk" approve other --endpoint cpu
if "$qpk" install --endpoint cpu --allow-builds >log 2>&1; then exit 1; fi
grep RuntimeLibraryConflict log
cmp native.lock quickpack.lock
cmp "$original" "$wired"

# R27: `qpk scan` anchors store native binaries to quickpack.lock and never
# calls a zero-finding run clean.
"$qpk" scan >scan.log 2>&1
grep -F 'no known pattern' scan.log
if grep -Fq 'clean' scan.log; then cat scan.log; exit 1; fi
cp "$wired" saved-wired
printf '\177ELF\002\001\001\000' > "$wired"
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'unexpected-native-binary' scan.log
cp saved-wired "$wired"
cp "$original" saved-original
printf '\177ELF\002\001\001\000' > "$original"
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'lock-hash-mismatch' scan.log
grep 'unexpected-native-binary' scan.log
cp saved-original "$original"
cp "$original" ".quickpack/backends/libextra.$suffix"
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'unexpected-native-binary' scan.log
rm ".quickpack/backends/libextra.$suffix"
"$qpk" scan >scan.log 2>&1

# R29: the license pass over `.quickpack` fails closed on a missing, empty or
# corrupt lock and still checks package directories the lock does not list.
mkdir -p .quickpack/libs/gplpkg
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > .quickpack/libs/gplpkg/COPYING
rm quickpack.lock
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" != 0
grep 'lockfile-missing' scan.log
grep 'license-compliance' scan.log
printf 'version: 2\nresolution: null\npackages: {}\n' > quickpack.lock
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'lockfile-empty' scan.log
grep 'license-compliance' scan.log
printf 'version: 2\npackages: {\n' > quickpack.lock
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'lockfile-invalid' scan.log
cp native.lock quickpack.lock
rm -rf .quickpack/libs/gplpkg
"$qpk" scan >scan.log 2>&1

# A plain folder scan (e.g. `qpk scan src/`) runs the security scan only; the
# license check runs on package roots, not arbitrary source folders.
mkdir -p plain
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > plain/COPYING
echo 'int x;' > plain/source.c
"$qpk" scan plain >scan.log 2>&1
if grep -Fq 'license-compliance' scan.log; then cat scan.log; exit 1; fi

# Dot-name directories in the store are still license-checked even when the
# lock does not list them.
mkdir -p .quickpack/libs/.hidden
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > .quickpack/libs/.hidden/COPYING
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'license-compliance' scan.log
grep '\.hidden/COPYING' scan.log
rm -rf .quickpack/libs/.hidden

# .quickpack/plugins holds flat wired libraries only: a subdirectory there is
# unexpected (HIGH) and gets the license check too.
mkdir -p .quickpack/plugins/hiddenplugin
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > .quickpack/plugins/hiddenplugin/COPYING
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'unexpected-plugin-dir' scan.log
grep 'license-compliance' scan.log
rm -rf .quickpack/plugins/hiddenplugin

# The store scan is recognised by canonical realpath, so an absolute path to
# the store runs the same lock anchoring and license pass.
"$qpk" scan "$PWD/.quickpack" >scan.log 2>&1
mkdir -p .quickpack/libs/gplpkg
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > .quickpack/libs/gplpkg/COPYING
rc=0
"$qpk" scan "$PWD/.quickpack" >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'license-compliance' scan.log
rm -rf .quickpack/libs/gplpkg
"$qpk" scan "$PWD/.quickpack" >scan.log 2>&1

# M8: tampering a non-binary file in a locked package leaves the binary itself
# untouched, yet the package is no longer anchored, so the binary is HIGH.
cp .quickpack/backends/example/fixture.c saved-fixture-c
echo '/* tampered */' >> .quickpack/backends/example/fixture.c
cmp "$original" "$wired"
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'lock-hash-mismatch' scan.log
grep 'unexpected-native-binary' scan.log
cp saved-fixture-c .quickpack/backends/example/fixture.c
"$qpk" scan >scan.log 2>&1

# A remote lock entry with a valid tree digest on disk but no full commit SHA
# is unpinned: qpk scan fails closed and does not anchor its binary.
sed 's/^    source: path$/    source: github/' native.lock > unpinned.lock
cp unpinned.lock quickpack.lock
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'lock-pin-unpinned' scan.log
grep 'unexpected-native-binary' scan.log
awk '{print} /^    resolved: path:nested$/{print "    commit: main"}' unpinned.lock > branch.lock
grep -q '^    commit: main$' branch.lock
cp branch.lock quickpack.lock
rc=0
"$qpk" scan >scan.log 2>&1 || rc=$?
test "$rc" = 2
grep 'lock-pin-unpinned' scan.log
grep 'unexpected-native-binary' scan.log
cp native.lock quickpack.lock
"$qpk" scan >scan.log 2>&1
