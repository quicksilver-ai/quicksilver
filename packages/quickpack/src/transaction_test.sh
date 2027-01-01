#!/usr/bin/env bash
# Run with an absolute path to the built qpk.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../../.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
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
"$qpk" install --no-build
test ! -e "$pkg/marker"
test "$(cat "$pkg/data")" = first
cp quickpack.lock first.lock
"$qpk" install --no-build
cmp first.lock quickpack.lock
test "$(cat upstream/data)" = original
if "$qpk" install; then exit 1; fi
test ! -e "$pkg/marker"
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
    path: ../nested
    build: "echo approved > marker"
YAML
"$qpk" install --no-build
if "$qpk" install; then exit 1; fi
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
          library: libquickmetal.$suffix
          symbol: fixture
          build: "cc -fPIC $link fixture.c -o libquickmetal.$suffix"
YAML
"$qpk" approve example --endpoint cpu
"$qpk" install --endpoint cpu --allow-builds
cmp ".quickpack/backends/example/libquickmetal.$suffix" ".quickpack/backends/libquickmetal.$suffix"
cp quickpack.lock native.lock
cp quickpack.yaml native.yaml
"$qpk" install --endpoint cpu --allow-builds --offline
printf broken > ".quickpack/backends/libquickmetal.$suffix"
if "$qpk" install --endpoint cpu --allow-builds --offline >log 2>&1; then exit 1; fi
grep HashMismatch log
cp ".quickpack/backends/example/libquickmetal.$suffix" ".quickpack/backends/libquickmetal.$suffix"
sed "s| -o libquickmetal.$suffix| -o libquickmetal.$suffix \\&\\& cp libquickmetal.$suffix undeclared|" quickpack.yaml >other
mv other quickpack.yaml
"$qpk" approve example --endpoint cpu
if "$qpk" install --endpoint cpu --allow-builds >log 2>&1; then exit 1; fi
grep 'undeclared.*unexpected-native-binary' log
cmp native.lock quickpack.lock
cp native.yaml quickpack.yaml

# Runtime copies are separate files, outside the locked package tree.
wired=".quickpack/backends/libquickmetal.$suffix"
original=".quickpack/backends/example/libquickmetal.$suffix"
printf broken > "$wired"
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
grep HashMismatch log
rm "$wired"
ln -s "example/libquickmetal.$suffix" "$wired"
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
# Without packages there is nothing wrong, unless the store or the project's file has some (#2090).
"$qpk" verify --endpoint cpu >log 2>&1
grep 'no packages for cpu/' log
mkdir -p .quickpack/libs/extra
echo extra > .quickpack/libs/extra/data
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
grep HashMismatch log
rm -r .quickpack/libs/extra
cp quickpack.yaml empty.yaml
cp native.yaml quickpack.yaml
if "$qpk" verify --endpoint cpu >log 2>&1; then exit 1; fi
grep ResolutionDrift log
mv empty.yaml quickpack.yaml
saved=".qpk-history/$(cat .quickpack/.qpk-previous)/store/backends"
printf broken > "$saved/libquickmetal.$suffix"
if "$qpk" rollback >log 2>&1; then exit 1; fi
grep HashMismatch log
test ! -e "$wired"
cp "$saved/example/libquickmetal.$suffix" "$saved/libquickmetal.$suffix"
# The lock keeps its resolution only if it fits quickpack.yaml at the time of the rollback.
cp native.yaml quickpack.yaml
"$qpk" rollback
cmp "$original" "$wired"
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

# No error ends as a bare name: a line above it says what failed and what helps.
(
    mkdir -p "$work/reason/source/sub"
    cd "$work/reason"
    echo 1 > source/sub/data
    project() {
        printf 'package:\n  name: reason\n  version: 0.1.0\nlibs:\n  part:\n    source: path\n    path: source\n    subdir: %s\n' "$1" > quickpack.yaml
    }
    project missing
    if "$qpk" install >reason.log 2>&1; then exit 1; fi
    grep -qF "qpk: 'part': 'source' has no folder 'missing'" reason.log
    grep -q '^qpk install: the source of a package does not have the folder' reason.log
    test "$(tail -n 1 reason.log)" = 'error: SubdirNotFound'

    # A changed earlier installation.
    project sub
    "$qpk" install
    echo 2 > source/sub/data
    "$qpk" update
    chmod -R u+w .qpk-history
    for data in .qpk-history/qpk-*/store/libs/part/data; do echo changed > "$data"; done
    if "$qpk" rollback >reason.log 2>&1; then exit 1; fi
    slot=".qpk-history/$(cat .quickpack/.qpk-previous)"
    expected=$(sed 's/^sha256-tree-v2://' "$slot/digest")
    grep -qE "^qpk rollback: the files in $slot changed after they were saved: their digest is [0-9a-f]{64}, not $expected\. " reason.log
    grep -qF ", not $expected. Run \`qpk clean && qpk install --frozen\` to install quickpack.lock again; then \`qpk gc\` removes that folder" reason.log
    grep -qF 'qpk rollback: files are not the ones that were expected' reason.log
    # shellcheck disable=SC2016 # the backticks are part of the message
    grep -qF 'run `qpk clean && qpk install --frozen`' reason.log
    test "$(tail -n 1 reason.log)" = 'error: HashMismatch'
)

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
    test ! -e .gitignore
    if "$qpk" init one two >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    test ! -e .gitignore
    if "$qpk" init --force --bogus >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    test ! -e .gitignore
    if "$qpk" init --force one two >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidArgs$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    test ! -e .gitignore

    "$qpk" init myapp
    grep -q '^  name: myapp$' quickpack.yaml
    grep -q '^  version: 0\.1\.0$' quickpack.yaml
    test -d .quickpack/backends
    test -f .gitignore
    grep -Fxq '.quickpack/' .gitignore
    grep -Fxq '.qpk-history/' .gitignore
    grep -Fxq '.quickpack-adapted.yaml' .gitignore
    grep -Fxq '.zig-cache/' .gitignore
    grep -Fxq 'zig-out/' .gitignore
    grep -Fxq '.DS_Store' .gitignore
    if grep -q 'device\.yaml' .gitignore; then exit 1; fi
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

# Bare `qpk init` defaults package.name to the current folder name (like `npm init`),
# preserves pre-existing `.gitignore` bytes, CRLF/LF line endings, and fails closed on
# oversized `.gitignore` before writing `quickpack.yaml` or `.quickpack/`.
init_default_dir="$work/my-starter-folder"
mkdir -p "$init_default_dir"
(
    cd "$init_default_dir"
    printf 'my-custom-output/\r\n.quickpack/\r\n' > .gitignore
    "$qpk" init
    grep -q '^  name: my-starter-folder$' quickpack.yaml
    grep -q '^  version: 0\.1\.0$' quickpack.yaml
    python3 -c '
data = open(".gitignore", "rb").read()
prefix = b"my-custom-output/\r\n.quickpack/\r\n"
assert data.startswith(prefix), repr(data)
suffix = data[len(prefix):]
assert suffix == b"\r\n# Quickpack (added by qpk init)\r\n.qpk-history/\r\n.quickpack-adapted.yaml\r\n", repr(suffix)
'
    cp .gitignore gi-before.txt
    "$qpk" init --force
    cmp gi-before.txt .gitignore
)

init_big_gi_dir="$work/init-oversized-gitignore"
mkdir -p "$init_big_gi_dir"
(
    cd "$init_big_gi_dir"
    python3 -c 'open(".gitignore", "wb").write(b"a" * (512 * 1024 + 16))'
    if "$qpk" init biggi >init.log 2>&1; then exit 1; fi
    grep -q 'TooLarge' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    test ! -e .qpk-history
)

# `qpk add` refuses a dependency whose variables in `qpk run` have the names of another one's.
env_dir="$work/env-name-conflict"
same_names="qpk: 'foo-bar' and 'foo_bar' would get the same QPK_* variable names; rename one of the two dependencies"
mkdir -p "$env_dir"
(
    cd "$env_dir"
    "$qpk" init envapp
    "$qpk" add --no-install --kind lib --name foo-bar path:../one
    cp quickpack.yaml before.yaml
    if "$qpk" add --no-install --kind lib --name foo_bar path:../two >add.log 2>&1; then exit 1; fi
    grep -Fxq "$same_names" add.log
    cmp quickpack.yaml before.yaml
    # The same name replaces the old entry, as before.
    "$qpk" add --no-install --kind lib --name foo-bar path:../two
    grep -Fq '../two' quickpack.yaml
    # With `-g` too, the message names no command that would need `-g`.
    export QUICKPACK_HOME="$env_dir/home"
    "$qpk" add -g --no-install --kind lib --name foo-bar "path:$env_dir/one"
    cp "$QUICKPACK_HOME/global/quickpack.yaml" before.yaml
    if "$qpk" add -g --no-install --kind lib --name foo_bar "path:$env_dir/two" >add.log 2>&1; then exit 1; fi
    grep -Fxq "$same_names" add.log
    cmp "$QUICKPACK_HOME/global/quickpack.yaml" before.yaml
)

# Root package.name validation via single isSafeName validator (#1300).
name_dir="$work/root-name-validation"
mkdir -p "$name_dir/r1" "$name_dir/r2" "$name_dir/r3" "$name_dir/r4"
(
    # Row 1: qpk init "" (and other unsafe names) exits non-zero with InvalidName,
    # names allowed characters, and writes no files.
    cd "$name_dir/r1"
    for bad_name in "" "a b" "a/b" "a..b" "root:x" ".git"; do
        if "$qpk" init "$bad_name" >init.log 2>&1; then exit 1; fi
        grep -q '^error: InvalidName$' init.log
        grep -q 'invalid package\.name' init.log
        grep -Fq '[A-Za-z0-9._-]' init.log
        test ! -e quickpack.yaml
        test ! -e .quickpack
        test ! -e .gitignore
    done
    if "$qpk" init --force "" >init.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidName$' init.log
    test ! -e quickpack.yaml
    test ! -e .quickpack
    test ! -e .gitignore

    # Row 2: hand-written name: "" makes qpk lock fail with InvalidName (not InvalidLockfile)
    # and stage nothing.
    cd "$name_dir/r2"
    cat > quickpack.yaml <<YAML
package:
  name: ""
  version: 0.1.0
libs:
  fixture:
    source: path
    path: $work/unavailable
YAML
    if "$qpk" lock --endpoint cpu --device apple-m4 >lock.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidName$' lock.log
    if grep -q '^error: InvalidLockfile$' lock.log; then exit 1; fi
    grep -q 'invalid package\.name' lock.log
    grep -Fq '[A-Za-z0-9._-]' lock.log
    test ! -e .quickpack
    test -z "$(find .qpk-history -maxdepth 1 -name 'qpk-*' 2>/dev/null)"
    test ! -e quickpack.lock

    # Row 3: hand-written name: "a b" is refused with InvalidName and allowed-characters message,
    # staging nothing.
    cd "$name_dir/r3"
    cat > quickpack.yaml <<YAML
package:
  name: "a b"
  version: 0.1.0
libs:
  fixture:
    source: path
    path: $work/unavailable
YAML
    if "$qpk" lock --endpoint cpu --device apple-m4 >lock.log 2>&1; then exit 1; fi
    grep -q '^error: InvalidName$' lock.log
    grep -q 'invalid package\.name' lock.log
    grep -Fq '[A-Za-z0-9._-]' lock.log
    test ! -e .quickpack
    test -z "$(find .qpk-history -maxdepth 1 -name 'qpk-*' 2>/dev/null)"
    test ! -e quickpack.lock

    # Row 4: control valid name still locks cleanly.
    cd "$name_dir/r4"
    cat > quickpack.yaml <<YAML
package:
  name: control-app
  version: 0.1.0
libs:
  fixture:
    source: path
    path: $work/unavailable
YAML
    "$qpk" lock --endpoint cpu --device apple-m4
    test -f quickpack.lock
    grep -q 'from: root:control-app' quickpack.lock
)

# qpk remove must parse --endpoint/--device, refuse unknown flags and extra
# positionals, and preserve a valid resolution fingerprint (#438).
rm_dir="$work/remove-flags"
mkdir -p "$rm_dir/pc" "$rm_dir/pd" "$rm_dir/profiles"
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
os: macos
arch: arm64
endpoints: [cpu]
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
    "$qpk" install --no-build --endpoint cpu --device profiles/dev-a.yaml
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

    "$qpk" remove pd --endpoint cpu --device profiles/dev-a.yaml
    grep -Eq '^[[:space:]]*resolution: "[0-9a-f]{64}"$' quickpack.lock
    "$qpk" verify --endpoint cpu --device profiles/dev-a.yaml
    "$qpk" install --frozen --no-build --endpoint cpu --device profiles/dev-a.yaml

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
    "$qpk" install --allow-builds --endpoint cpu --device profiles/dev-a.yaml
    grep -Eq '^[[:space:]]*resolution: "[0-9a-f]{64}"$' quickpack.lock
    "$qpk" remove pd --endpoint cpu --device profiles/dev-a.yaml
    grep -Eq '^[[:space:]]*resolution: "[0-9a-f]{64}"$' quickpack.lock
    "$qpk" verify --endpoint cpu --device profiles/dev-a.yaml
    "$qpk" install --frozen --allow-builds --endpoint cpu --device profiles/dev-a.yaml
)

# Fresh-user global `qpk list -g` / `status -g` must exit 0, print the empty
# global summary, and create no files under `$QUICKPACK_HOME/global/`.
fresh_global_home="$work/fresh-global-home"
(
    cd "$work"
    QUICKPACK_HOME="$fresh_global_home" "$qpk" list -g >"$work/fresh-list-g.log" 2>&1
    grep -Fq 'Global packages: none' "$work/fresh-list-g.log"
    QUICKPACK_HOME="$fresh_global_home" "$qpk" status -g >"$work/fresh-status-g.log" 2>&1
    grep -Fq 'Global packages: none' "$work/fresh-status-g.log"
    test -z "$(ls -A "$fresh_global_home/global" 2>/dev/null || true)"
)

# Without a manifest, `qpk init` helps only a project: it has no `-g`.
mkdir "$work/no-manifest"
(
    cd "$work/no-manifest"
    export QUICKPACK_HOME="$work/no-manifest-home"
    # `remove x` works on the packages of the user here, also without `-g`.
    for args in "remove -g x" "remove x" "lock -g"; do
        # shellcheck disable=SC2086 # two or three words
        if "$qpk" $args >"$work/no-manifest.log" 2>&1; then exit 1; fi
        grep -Fxq "qpk: 'quickpack.yaml' not found (run \`qpk add -g <spec>\` first)" "$work/no-manifest.log"
    done
    if "$qpk" lock >"$work/no-manifest.log" 2>&1; then exit 1; fi
    grep -Fxq "qpk: 'quickpack.yaml' not found (run \`qpk init\` first)" "$work/no-manifest.log"
)

# A package or a build may hold a read-only folder. Every command that replaces or removes it must
# still work, and nothing of a build may stay in the live store.
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/upstream-license"
mkdir "$work/read-only"
cd "$work/read-only"
for p in locked other; do
  mkdir -p "pkgs/$p/inside"
  cp ../upstream-license "pkgs/$p/LICENSE"
  echo one > "pkgs/$p/inside/data"
  printf 'package:\n  name: %s\n  version: 0.1.0\n  kind: lib\n  license: MIT\n' "$p" > "pkgs/$p/quickpack.yaml"
done
chmod 555 pkgs/locked/inside
"$qpk" init read-only
"$qpk" add path:pkgs/locked
"$qpk" add path:pkgs/other
test "$(cat .quickpack/libs/locked/inside/data)" = one
read_only_bad=''
chmod 755 pkgs/locked/inside
echo two > pkgs/locked/inside/data
chmod 555 pkgs/locked/inside
"$qpk" update locked || read_only_bad+=' update'
test "$(cat .quickpack/libs/locked/inside/data)" = two || read_only_bad+=' update-content'
"$qpk" remove locked || read_only_bad+=' remove'
test ! -e .quickpack/libs/locked || read_only_bad+=' remove-content'
test -e .quickpack/libs/other/inside/data || read_only_bad+=' other-package'

mkdir "$work/read-only-build"
cd "$work/read-only-build"
mkdir upstream
cp ../upstream-license upstream/LICENSE
cat > quickpack.yaml <<'YAML'
package:
  name: read-only-build
  version: 0.1.0
kernels:
  fixture:
    source: path
    path: upstream
    build: "mkdir -p $HOME/left && echo x > $HOME/left/file && chmod 555 $HOME/left && echo built > marker"
YAML
"$qpk" install --no-build
"$qpk" approve fixture
"$qpk" install --allow-builds
test "$(cat .quickpack/kernels/fixture/marker)" = built
if test -e .quickpack/.staging; then
  find .quickpack/.staging
  read_only_bad+=' build-home'
fi
if [[ -n "$read_only_bad" ]]; then
  echo "read-only folders:$read_only_bad" >&2
  exit 1
fi

# `qpk verify` finds everything that install, rollback and recovery refuse: a package that the lock
# does not name, a file between the packages, and a link that leads out of its package.
mkdir "$work/verify-extra"
cd "$work/verify-extra"
mkdir -p pkgs/kept
cp ../upstream-license pkgs/kept/LICENSE
echo kept > pkgs/kept/data
printf 'package:\n  name: kept\n  version: 0.1.0\n  kind: lib\n  license: MIT\n' > pkgs/kept/quickpack.yaml
"$qpk" init verify-extra
"$qpk" add path:pkgs/kept
"$qpk" verify
verify_bad=''
refused_by_verify() {
  local out status=0
  out=$("$qpk" verify 2>&1) || status=$?
  printf '%s\n' "$out"
  if [[ $status -eq 0 ]] || ! grep -Fq "$2" <<< "$out"; then verify_bad+=" $1"; fi
}
mkdir -p .quickpack/libs/extra
echo x > .quickpack/libs/extra/data
refused_by_verify extra-package "libs/extra"
rm -r .quickpack/libs/extra
mkdir -p .quickpack/kernels
echo x > .quickpack/kernels/stray
refused_by_verify stray-file "kernels/stray"
rm .quickpack/kernels/stray
"$qpk" verify

# qpk 0.6.0 can have published a work folder. Every command that makes a new store drops it, a
# rollback to that store still works, and a file of the Finder is no error.
leave_work_folder() {
  mkdir -p .quickpack/.staging/build-old-1/left
  echo x > .quickpack/.staging/build-old-1/left/file
  chmod 555 .quickpack/.staging/build-old-1/left
}
leave_work_folder
refused_by_verify work-folder "unexpected entry '.staging'"
"$qpk" install || verify_bad+=' install-with-work-folder'
"$qpk" verify || verify_bad+=' verify-after-install'
mkdir -p pkgs/second
cp ../upstream-license pkgs/second/LICENSE
printf 'package:\n  name: second\n  version: 0.1.0\n  kind: lib\n  license: MIT\n' > pkgs/second/quickpack.yaml
leave_work_folder
"$qpk" add path:pkgs/second || verify_bad+=' add-with-work-folder'
"$qpk" verify || verify_bad+=' verify-after-add'
"$qpk" rollback || verify_bad+=' rollback-to-work-folder'
test -e .quickpack/.staging || verify_bad+=' rollback-did-not-test-anything'
"$qpk" install || verify_bad+=' install-after-rollback'
"$qpk" verify || verify_bad+=' verify-after-rollback'
"$qpk" add path:pkgs/second || verify_bad+=' add-again'
leave_work_folder
"$qpk" remove second || verify_bad+=' remove-with-work-folder'
"$qpk" verify || verify_bad+=' verify-after-remove'
echo x > .quickpack/.DS_Store
echo x > .quickpack/libs/.DS_Store
"$qpk" verify || verify_bad+=' finder-file'
rm .quickpack/.DS_Store .quickpack/libs/.DS_Store

# The digest would refuse this too. The check for links comes first and names the reason.
ln -s ../../../pkgs/kept/data .quickpack/libs/kept/outside
refused_by_verify link-out-of-package "a link leads out of the package"
if [[ -n "$verify_bad" ]]; then
  echo "qpk verify accepts:$verify_bad" >&2
  exit 1
fi
