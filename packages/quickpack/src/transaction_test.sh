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
sed "s| -o libexample.$suffix| -o libexample.$suffix \\&\\& cp libexample.$suffix undeclared|" quickpack.yaml >other
mv other quickpack.yaml
"$qpk" approve example --endpoint cpu
if "$qpk" install --endpoint cpu --allow-builds >log 2>&1; then exit 1; fi
grep 'undeclared.*unexpected-native-binary' log
cmp native.lock quickpack.lock
