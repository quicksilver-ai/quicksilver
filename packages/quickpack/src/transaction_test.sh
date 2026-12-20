#!/usr/bin/env bash
# Run with an absolute path to the built qpk.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../../.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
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
rm -f quickpack.lock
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
cp native.yaml quickpack.yaml

# Runtime copies are separate files, outside the locked package tree.
wired=".quickpack/backends/libexample.$suffix"
original=".quickpack/backends/example/libexample.$suffix"
printf broken > "$wired"
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
grep HashMismatch log
rm "$wired"
ln -s "example/libexample.$suffix" "$wired"
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
rm "$wired"
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
cp "$original" "$wired"
cp "$original" ".quickpack/backends/libextra.$suffix"
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
rm ".quickpack/backends/libextra.$suffix"
"$qpk" verify --endpoint cpu
"$qpk" remove example --endpoint cpu
test ! -e "$wired"
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
grep EmptyLockfile log
saved=".qpk-history/$(cat .quickpack/.qpk-previous)/store/backends"
printf broken > "$saved/libexample.$suffix"
if "$qpk" rollback >log 2>&1; then exit 1; fi
grep HashMismatch log
test ! -e "$wired"
cp "$saved/example/libexample.$suffix" "$saved/libexample.$suffix"
"$qpk" rollback
cmp "$original" "$wired"
cp native.yaml quickpack.yaml
"$qpk" verify --endpoint cpu
# Two packages cannot silently overwrite the same runtime library.
cp -R nested second
sed -n '/^  example:/,$p' native.yaml | sed 's/^  example:/  other:/;s/path: nested/path: second/' >>quickpack.yaml
"$qpk" approve other --endpoint cpu
if "$qpk" install --endpoint cpu --allow-builds >log 2>&1; then exit 1; fi
grep RuntimeLibraryConflict log
cmp native.lock quickpack.lock
cmp "$original" "$wired"

# qpk rollback in a fresh project (no .quickpack/.qpk-previous or no .quickpack/)
# must return NoPreviousInstallation, not raw FileNotFound (#417).
for rb_case in initialized empty; do
    rb_dir="$work/rollback-$rb_case"
    mkdir -p "$rb_dir"
    (
        cd "$rb_dir"
        if [ "$rb_case" = initialized ]; then
            "$qpk" init fresh
        fi
        if "$qpk" rollback >rb.log 2>&1; then exit 1; fi
        grep -q '^error: NoPreviousInstallation$' rb.log
        if grep -q '^error: FileNotFound$' rb.log; then exit 1; fi
    )
done

# qpk init must refuse to overwrite an existing quickpack.yaml unless --force (#441).
init_dir="$work/init-guard"
mkdir -p "$init_dir"
(
    cd "$init_dir"

    # Unknown flags and extra positionals must fail with InvalidArgs even in an empty folder
    # (and with --force), without creating quickpack.yaml or .quickpack.
    if "$qpk" init --bogus >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    if "$qpk" init one two >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    if "$qpk" init --force --bogus >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    if "$qpk" init --force one two >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack

    "$qpk" init myapp
    grep -q '^  name: myapp$' quickpack.yaml
    test -d .quickpack/backends
    printf 'libs:\n  keep:\n    source: path\n    path: ../upstream\n' >> quickpack.yaml
    cp quickpack.yaml saved.yaml

    if "$qpk" init otherapp >init.log 2>&1; then exit 1; fi
    grep -q 'already exists' init.log
    grep -q -- '--force' init.log
    cmp saved.yaml quickpack.yaml

    if "$qpk" init --force --bogus >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    cmp saved.yaml quickpack.yaml
    if "$qpk" init --force one two >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    cmp saved.yaml quickpack.yaml

    "$qpk" init otherapp --force
    grep -q '^  name: otherapp$' quickpack.yaml
    if grep -q '^  keep:$' quickpack.yaml; then exit 1; fi

    "$qpk" init --force thirdapp
    grep -q '^  name: thirdapp$' quickpack.yaml

    # Dangling or live symlink at quickpack.yaml must be refused both with and without --force.
    printf 'keep-target\n' > external.yaml
    rm quickpack.yaml
    ln -s external.yaml quickpack.yaml
    if "$qpk" init symapp >init.log 2>&1; then exit 1; fi
    if "$qpk" init --force symapp >init.log 2>&1; then exit 1; fi
    test -L quickpack.yaml
    test "$(cat external.yaml)" = keep-target
)

# qpk remove must parse --endpoint/--device/--recipe, refuse unknown flags and extra
# positionals, and preserve a valid resolution fingerprint (#438).
rm_dir="$work/remove-flags"
mkdir -p "$rm_dir/pc" "$rm_dir/pd" "$rm_dir/profiles" "$rm_dir/recipes"
(
    cd "$rm_dir"
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > pc/LICENSE
    printf 'pc\n' > pc/data.txt
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > pd/LICENSE
    printf 'pd\n' > pd/data.txt
    cat > profiles/dev-a.yaml <<'YAML'
schema_version: 1
device_id: dev-a
vendor: apple
endpoints: [cpu]
YAML
    cat > recipes/r1.yaml <<'YAML'
schema: 1
recipe:
  name: r1
  version: 1
target:
  endpoint: cpu
env:
  R1_FLAG: "1"
YAML
    cat > quickpack.yaml <<'YAML'
package:
  name: recapp
  version: 0.1.0
libs:
  pc:
    source: path
    path: pc
  pd:
    source: path
    path: pd
YAML
    "$qpk" install --no-build --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml
    grep -Eq '^[[:space:]]*resolution: "[0-9a-f]{64}"$' quickpack.lock
    cp quickpack.yaml before.yaml
    cp quickpack.lock before.lock

    if "$qpk" remove pd --bogus >rm.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' rm.log
    cmp before.yaml quickpack.yaml
    cmp before.lock quickpack.lock

    if "$qpk" remove pd extra >rm.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' rm.log
    cmp before.yaml quickpack.yaml
    cmp before.lock quickpack.lock

    "$qpk" remove pd --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml
    grep -Eq '^[[:space:]]*resolution: "[0-9a-f]{64}"$' quickpack.lock
    "$qpk" verify --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml
    "$qpk" install --frozen --no-build --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml

    # Removing a dep from a `--allow-builds` lock must also preserve a valid resolution fingerprint.
    cat > quickpack.yaml <<'YAML'
package:
  name: recapp
  version: 0.1.0
libs:
  pc:
    source: path
    path: pc
  pd:
    source: path
    path: pd
YAML
    rm -rf .quickpack .qpk-history quickpack.lock
    "$qpk" install --allow-builds --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml
    grep -Eq '^[[:space:]]*resolution: "[0-9a-f]{64}"$' quickpack.lock
    "$qpk" remove pd --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml
    grep -Eq '^[[:space:]]*resolution: "[0-9a-f]{64}"$' quickpack.lock
    "$qpk" verify --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml
    "$qpk" install --frozen --allow-builds --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/r1.yaml
)
