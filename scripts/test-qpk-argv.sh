#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CLI contract tests for `qpk` single-owner argv parsing (qpk-argv rev 1.1; #704, #705, #707).
# Covers all 67 FAIL rows in paths.tsv (+ Sc01-Sc02), with the 12 destructive rows first,
# plus D1/D2/D4/D5 and `--flag=-value` (S4) semantics.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-$repo_root/zig-out/bin/qpk}
if [ ! -x "$qpk" ]; then
    echo "FAIL: qpk binary not found or not executable at $qpk" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

export HOME="$work/home"
export QUICKPACK_HOME="$work/qpk-home"
mkdir -p "$HOME" "$QUICKPACK_HOME"

pass_count=0
fail_count=0

note_pass() {
    pass_count=$((pass_count + 1))
}

note_fail() {
    echo "FAIL [$1]: $2" >&2
    if [ -f "$work/out.log" ]; then
        sed 's/^/  | /' "$work/out.log" >&2
    fi
    fail_count=$((fail_count + 1))
}

# Run a command expecting exact exit code $2 (D4: 1 on refusal, 0 on --help).
# Captures combined stdout+stderr in $work/out.log.
run_expect_code() {
    local id=$1
    local want_rc=$2
    shift 2
    local rc=0
    "$@" >"$work/out.log" 2>&1 || rc=$?
    if [ "$rc" -ne "$want_rc" ]; then
        note_fail "$id" "expected exit $want_rc, got $rc (cmd: $*)"
        return 1
    fi
    return 0
}

expect_refused() {
    local id=$1
    local needle=$2
    shift 2
    if ! run_expect_code "$id" 1 "$@"; then
        return 1
    fi
    if [ -n "$needle" ] && ! grep -Fq -- "$needle" "$work/out.log"; then
        note_fail "$id" "expected '$needle' in output"
        return 1
    fi
    note_pass
    return 0
}

expect_help() {
    local id=$1
    shift
    if ! run_expect_code "$id" 0 "$@"; then
        return 1
    fi
    if ! grep -Eiq 'usage:|qpk ' "$work/out.log"; then
        note_fail "$id" "expected usage text on --help"
        return 1
    fi
    note_pass
    return 0
}

make_pkg() {
    local dir=$1
    local name=$2
    mkdir -p "$dir/src"
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' >"$dir/LICENSE"
    printf 'int %s(void) { return 0; }\n' "$name" >"$dir/src/lib.c"
    cat >"$dir/quickpack.yaml" <<YAML
package:
  name: $name
  version: 1.0.0
  kind: lib
  license: MIT
YAML
}

# ============================================================================
# GROUP 1: 12 DESTRUCTIVE FAIL ROWS (Cl01-Cl06, R02-R04, R06-R08) — FIRST
# ============================================================================

# --- Cl01-Cl06: qpk clean must refuse any args and never delete .quickpack/ (#704) ---
clean_proj="$work/clean-proj"
mkdir -p "$clean_proj"
make_pkg "$clean_proj/pkg_foo" foo
cat >"$clean_proj/quickpack.yaml" <<'YAML'
package:
  name: clean-app
  version: 0.1.0
libs:
  foo:
    source: path
    path: pkg_foo
YAML
cd "$clean_proj"
"$qpk" install --endpoint cpu --no-build >/dev/null 2>&1
test -d .quickpack/libs/foo

# Cl01: clean --dry-run
expect_refused "Cl01" "--dry-run" "$qpk" clean --dry-run || true
test -d .quickpack/libs/foo || note_fail "Cl01" ".quickpack/ was deleted!"

# Cl02: clean --help
expect_help "Cl02" "$qpk" clean --help || true
test -d .quickpack/libs/foo || note_fail "Cl02" ".quickpack/ was deleted on --help!"

# Cl03: clean -h
expect_help "Cl03" "$qpk" clean -h || true
test -d .quickpack/libs/foo || note_fail "Cl03" ".quickpack/ was deleted on -h!"

# Cl04: clean --bogus
expect_refused "Cl04" "--bogus" "$qpk" clean --bogus || true
test -d .quickpack/libs/foo || note_fail "Cl04" ".quickpack/ was deleted!"

# Cl05: clean somedir
expect_refused "Cl05" "somedir" "$qpk" clean somedir || true
test -d .quickpack/libs/foo || note_fail "Cl05" ".quickpack/ was deleted!"

# Cl06: clean --
expect_refused "Cl06" "--" "$qpk" clean -- || true
test -d .quickpack/libs/foo || note_fail "Cl06" ".quickpack/ was deleted!"

# Cl07 positive control: bare `qpk clean` deletes .quickpack/
if run_expect_code "Cl07" 0 "$qpk" clean && [ ! -e .quickpack ]; then
    note_pass
else
    note_fail "Cl07" "bare qpk clean did not remove .quickpack/"
fi

# --- Cl08-Cl13: a project command never replaces or removes the qpk home (#1992) ---
# Makes a folder that looks like a used qpk home.
make_qpk_home() {
    mkdir -p "$1/store/src" "$1/global/.quickpack/libs/tool" "$1/approvals"
    echo keep >"$1/store/src/entry"
    echo keep >"$1/approvals/token"
}
# In folder $2, with HOME $3 and QUICKPACK_HOME $4 ("" = not set), `qpk $6...` must stop and keep the home $5.
home_survives() {
    local id=$1 dir=$2 user_home=$3 qpk_home=$4 real_home=$5
    shift 5
    local -a home_env=(env -u QUICKPACK_HOME HOME="$user_home")
    [ -z "$qpk_home" ] || home_env+=(QUICKPACK_HOME="$qpk_home")
    cd "$dir"
    expect_refused "$id" "the folder of qpk itself" "${home_env[@]}" "$qpk" "$@" || true
    if [ ! -f "$real_home/store/src/entry" ] || [ ! -f "$real_home/approvals/token" ]; then
        note_fail "$id" "qpk $* lost the qpk home"
        rm -rf "$real_home"
        make_qpk_home "$real_home"
    fi
}
printf 'package:\n  name: app\n  version: 0.1.0\n' >"$work/app.yaml"

# Cl08: the default home, in the user's home folder, without and with a quickpack.yaml.
user_home="$work/user-home"
make_qpk_home "$user_home/.quickpack"
home_survives "Cl08a" "$user_home" "$user_home" "" "$user_home/.quickpack" clean
home_survives "Cl08b" "$user_home" "$user_home" "" "$user_home/.quickpack" init
cp "$work/app.yaml" "$user_home/quickpack.yaml"
home_survives "Cl08c" "$user_home" "$user_home" "" "$user_home/.quickpack" clean
home_survives "Cl08d" "$user_home" "$user_home" "" "$user_home/.quickpack" install --endpoint cpu
home_survives "Cl08e" "$user_home" "$user_home" "" "$user_home/.quickpack" gc

# Cl09: QUICKPACK_HOME is a link to the .quickpack of this folder.
linked="$work/linked-home"
make_qpk_home "$linked/.quickpack"
cp "$work/app.yaml" "$linked/quickpack.yaml"
ln -s "$linked/.quickpack" "$work/home-link"
home_survives "Cl09" "$linked" "$HOME" "$work/home-link" "$linked/.quickpack" clean

# Cl09b: the other way round, .quickpack of the project is a link to the home. qpk refuses a linked store.
mkdir -p "$work/link-store"
make_qpk_home "$work/link-store-home"
cp "$work/app.yaml" "$work/link-store/quickpack.yaml"
ln -s "$work/link-store-home" "$work/link-store/.quickpack"
cd "$work/link-store"
for cmd in clean "install --endpoint cpu" gc; do
    # shellcheck disable=SC2086 # the words of the command
    expect_refused "Cl09b" "" env QUICKPACK_HOME="$work/link-store-home" "$qpk" $cmd || true
    if [ ! -L .quickpack ] || [ ! -f "$work/link-store-home/store/src/entry" ] || [ ! -f "$work/link-store-home/approvals/token" ]; then
        note_fail "Cl09b" "qpk $cmd changed the linked qpk home"
    fi
done

# Cl10: the home is deeper in .quickpack, by its own name and through a link into it.
deep="$work/deep-home"
make_qpk_home "$deep/.quickpack/a/home"
cp "$work/app.yaml" "$deep/quickpack.yaml"
ln -s "$deep/.quickpack/a" "$work/deep-link"
home_survives "Cl10a" "$deep" "$HOME" "$deep/.quickpack/a/home" "$deep/.quickpack/a/home" clean
home_survives "Cl10b" "$deep" "$HOME" "$work/deep-link/home" "$deep/.quickpack/a/home" install --endpoint cpu

# Cl11: the home does not exist yet. An install here would create it inside the project store.
fresh="$work/fresh-home"
mkdir -p "$fresh"
cp "$work/app.yaml" "$fresh/quickpack.yaml"
cd "$fresh"
expect_refused "Cl11" "the folder of qpk itself" env -u QUICKPACK_HOME HOME="$fresh" "$qpk" install --endpoint cpu || true
[ ! -e "$fresh/.quickpack" ] || note_fail "Cl11" "the refused install made .quickpack"

# Cl12: clean in a folder that is no project.
mkdir -p "$work/no-project/.quickpack"
echo keep >"$work/no-project/.quickpack/file"
cd "$work/no-project"
expect_refused "Cl12" "no quickpack.yaml" "$qpk" clean || true
[ -f .quickpack/file ] || note_fail "Cl12" "qpk clean removed .quickpack of a folder without quickpack.yaml"

# Cl14: the home does not exist yet, and QUICKPACK_HOME spells .quickpack of this folder in another way (#2036).
spelled="$work/spelled"
mkdir -p "$spelled"
ln -s "$spelled/.quickpack" "$work/link-to-nothing"
spelling_refused() {
    local id=$1 needle=$2 home=$3 cmd
    for cmd in "install --endpoint cpu" clean init; do
        rm -rf "$spelled/quickpack.yaml"
        [ "$cmd" = init ] || cp "$work/app.yaml" "$spelled/quickpack.yaml"
        cd "$spelled"
        # shellcheck disable=SC2086 # the words of the command
        expect_refused "$id" "$needle" env QUICKPACK_HOME="$home" "$qpk" $cmd || true
        if [ -e .quickpack ] || [ -e .Quickpack ] || [ -e .QUICKPACK ] || [ -e missing ]; then
            note_fail "$id" "the refused qpk $cmd made a folder"
            rm -rf .quickpack .Quickpack .QUICKPACK missing
        fi
        rm -rf .qpk-history quickpack.lock
    done
}
spelling_refused "Cl14a" "the folder of qpk itself" "$spelled//.quickpack"
spelling_refused "Cl14b" "without '..'" "$spelled/missing/../.quickpack"
spelling_refused "Cl14c" "the folder of qpk itself" "$work/link-to-nothing"
if [ "$(uname -s)" = Darwin ]; then
    spelling_refused "Cl14d" "the folder of qpk itself" "$spelled/.Quickpack"
    spelling_refused "Cl14e" "the folder of qpk itself" "$spelled/.QUICKPACK/sub"
fi

# Cl15: .quickpack of this folder is a home, but not the one of this command (#2036).
home_survives "Cl15a" "$user_home" "$user_home" "$work/other-home" "$user_home/.quickpack" clean
home_survives "Cl15b" "$user_home" "$user_home" "$work/other-home" "$user_home/.quickpack" install --endpoint cpu
cd "$user_home"
for cmd in clean "install --endpoint cpu"; do
    # shellcheck disable=SC2086 # the words of the command
    expect_refused "Cl15c" "the folder of qpk itself" env -u HOME QUICKPACK_HOME="$work/other-home" "$qpk" $cmd || true
    if [ ! -f .quickpack/store/src/entry ] || [ ! -f .quickpack/approvals/token ]; then
        note_fail "Cl15c" "qpk $cmd without HOME lost the qpk home"
        rm -rf .quickpack
        make_qpk_home .quickpack
    fi
done

# Cl16: another qpk makes its home here while this command waits for the project lock (#2036).
waited="$work/waited"
for cmd in clean "install --endpoint cpu"; do
    rm -rf "$waited"
    mkdir -p "$waited/.qpk-history"
    cp "$work/app.yaml" "$waited/quickpack.yaml"
    cd "$waited"
    python3 -c '
import fcntl, pathlib, sys, time
with open(".qpk-history/.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    pathlib.Path("held").touch()
    while not pathlib.Path("home-made").exists():
        time.sleep(0.05)
' &
    holder=$!
    until [ -e held ]; do sleep 0.05; done
    # shellcheck disable=SC2086 # the words of the command
    env QUICKPACK_HOME="$work/other-home" "$qpk" $cmd >"$work/out.log" 2>&1 &
    waiting=$!
    sleep 1
    make_qpk_home "$waited/.quickpack"
    touch home-made
    wait "$holder"
    rc=0
    wait "$waiting" || rc=$?
    if [ "$rc" -eq 1 ] && grep -Fq "the folder of qpk itself" "$work/out.log" && [ -f .quickpack/store/src/entry ] && [ -f .quickpack/approvals/token ]; then
        note_pass
    else
        note_fail "Cl16" "qpk $cmd did not keep the home that appeared while it waited (exit $rc)"
    fi
done

# Cl13 positive control: the global project, whose store is inside the home.
if run_expect_code "Cl13" 0 "$qpk" install -g --endpoint cpu --no-build "path:$clean_proj/pkg_foo" &&
    run_expect_code "Cl13" 0 "$qpk" clean -g && [ ! -e "$QUICKPACK_HOME/global/.quickpack" ] && [ -d "$QUICKPACK_HOME/store" ]; then
    note_pass
else
    note_fail "Cl13" "qpk clean -g did not remove exactly the store of the global project"
fi
cd "$clean_proj"

# --- R02-R04, R06-R08: qpk remove / rm must refuse bad args without mutating yaml/lock/store ---
rm_proj="$work/rm-proj"
mkdir -p "$rm_proj"
make_pkg "$rm_proj/pkg_foo" foo
make_pkg "$rm_proj/pkg_bar" bar
cat >"$rm_proj/quickpack.yaml" <<'YAML'
package:
  name: rm-app
  version: 0.1.0
libs:
  foo:
    source: path
    path: pkg_foo
  bar:
    source: path
    path: pkg_bar
YAML
cd "$rm_proj"
"$qpk" install --endpoint cpu --no-build >/dev/null 2>&1
cp quickpack.yaml before.yaml
cp quickpack.lock before.lock
test -d .quickpack/libs/foo
test -d .quickpack/libs/bar

check_rm_untouched() {
    local id=$1
    cmp -s before.yaml quickpack.yaml || note_fail "$id" "quickpack.yaml mutated"
    cmp -s before.lock quickpack.lock || note_fail "$id" "quickpack.lock mutated"
    test -d .quickpack/libs/foo || note_fail "$id" ".quickpack/libs/foo deleted"
}

# R02: remove foo --bogus
expect_refused "R02" "--bogus" "$qpk" remove foo --bogus || true
check_rm_untouched "R02"

# R03: remove foo bar
expect_refused "R03" "bar" "$qpk" remove foo bar || true
check_rm_untouched "R03"

# R04: remove foo --help and -h
expect_help "R04" "$qpk" remove foo --help || true
check_rm_untouched "R04"
expect_help "R04-h" "$qpk" rm foo -h || true
check_rm_untouched "R04-h"

# R07: remove foo --endpoint (missing value)
expect_refused "R07" "--endpoint" "$qpk" remove foo --endpoint || true
check_rm_untouched "R07"

# R08: remove foo --dry-run
expect_refused "R08" "--dry-run" "$qpk" remove foo --dry-run || true
check_rm_untouched "R08"

# R06 (repeated endpoint refused; valid --endpoint cpu accepted & preserves resolution)
expect_refused "R06-repeat" "--endpoint" "$qpk" remove foo --endpoint cpu --endpoint metal || true
check_rm_untouched "R06-repeat"

if run_expect_code "R06" 0 "$qpk" remove foo --endpoint cpu &&
    ! grep -q '^  foo:' quickpack.yaml &&
    [ ! -d .quickpack/libs/foo ] &&
    "$qpk" verify --endpoint cpu >/dev/null 2>&1; then
    note_pass
else
    note_fail "R06" "qpk remove foo --endpoint cpu did not cleanly remove on cpu endpoint"
fi

# ============================================================================
# GROUP 2: OTHER SIDE-EFFECT FAIL ROWS (33 rows)
# ============================================================================

# --- A08, A09, A12: qpk add with local fetchable path dep (S1 fixture) ---
add_proj="$work/add-proj"
mkdir -p "$add_proj"
make_pkg "$add_proj/localdep" localdep
cat >"$add_proj/quickpack.yaml" <<'YAML'
package:
  name: add-app
  version: 0.1.0
YAML
cd "$add_proj"
cp quickpack.yaml before.yaml

# A08: repeated --name
expect_refused "A08" "--name" "$qpk" add ./localdep --name a --name b || true
cmp -s before.yaml quickpack.yaml || note_fail "A08" "quickpack.yaml mutated"
test ! -e quickpack.lock || note_fail "A08" "quickpack.lock written"

# A09: repeated --endpoint
expect_refused "A09" "--endpoint" "$qpk" add ./localdep --endpoint cpu --endpoint cpu || true
cmp -s before.yaml quickpack.yaml || note_fail "A09" "quickpack.yaml mutated"
test ! -e quickpack.lock || note_fail "A09" "quickpack.lock written"

# A12: --build swallows --no-install (value starting with -)
expect_refused "A12" "--build" "$qpk" add ./localdep --build --no-install || true
cmp -s before.yaml quickpack.yaml || note_fail "A12" "quickpack.yaml mutated"
test ! -e quickpack.lock || note_fail "A12" "quickpack.lock written"

# --- P06, P09: qpk approve ---
approve_proj="$work/approve-proj"
mkdir -p "$approve_proj"
make_pkg "$approve_proj/pkg_b" pkg_b
cat >"$approve_proj/quickpack.yaml" <<'YAML'
package:
  name: approve-app
  version: 0.1.0
libs:
  pkg_b:
    source: path
    path: pkg_b
    build: "true"
YAML
cd "$approve_proj"
"$qpk" lock --endpoint cpu >/dev/null 2>&1

# P06: repeated --endpoint
expect_refused "P06" "--endpoint" "$qpk" approve pkg_b --endpoint cpu --endpoint cpu || true
test ! -e "$QUICKPACK_HOME/approvals" || note_fail "P06" "approval written on repeated --endpoint"

# P09: undocumented --no-build on approve
expect_refused "P09" "--no-build" "$qpk" approve pkg_b --no-build || true
test ! -e "$QUICKPACK_HOME/approvals" || note_fail "P09" "approval written with --no-build"

# --- L07, N06, U04, C07: lock, install, update repeated flags + removed recipe command/flag ---
inst_proj="$work/inst-proj"
mkdir -p "$inst_proj"
make_pkg "$inst_proj/pkg_x" pkg_x
cat >"$inst_proj/quickpack.yaml" <<'YAML'
package:
  name: inst-app
  version: 0.1.0
libs:
  pkg_x:
    source: path
    path: pkg_x
YAML
cd "$inst_proj"

# L07: lock repeated --endpoint
expect_refused "L07" "--endpoint" "$qpk" lock --endpoint cpu --endpoint cpu || true
test ! -e quickpack.lock || note_fail "L07" "quickpack.lock written"

# N06 (S1 fixture: metal twice so red on main on any host)
expect_refused "N06" "--endpoint" "$qpk" install --endpoint metal --endpoint metal || true
test ! -e quickpack.lock || note_fail "N06" "quickpack.lock written"
expect_refused "N06-dev" "--device" "$qpk" install --device a --device b || true
test ! -e quickpack.lock || note_fail "N06-dev" "quickpack.lock written"

# L08 (#2090): lock takes names only, and says so for an address.
cp quickpack.yaml before.yaml
expect_refused "L08" "qpk lock: 'github:owner/repo' is the address of a package, but lock takes only the names of packages in quickpack.yaml; to add the package and lock it, run \`qpk add --endpoint cpu github:owner/repo\`" \
    "$qpk" lock github:owner/repo --endpoint cpu || true
test ! -e quickpack.lock || note_fail "L08" "quickpack.lock written"
cmp -s before.yaml quickpack.yaml || note_fail "L08" "quickpack.yaml mutated"

# N07 (#2090): two short names of one package are one package given twice, not two packages with one name.
expect_refused "N07" "qpk install: 'qsrv' and 'qslv' name the same package, 'quickserve'; give it once" \
    "$qpk" install qsrv qslv --endpoint cpu || true
! grep -Fq "two packages want the same name" "$work/out.log" || note_fail "N07" "the row of two packages answered one package"
test ! -e quickpack.lock || note_fail "N07" "quickpack.lock written"
cmp -s before.yaml quickpack.yaml || note_fail "N07" "quickpack.yaml mutated"

# C07 (#823): removed `qpk recipe` command and `--recipe` flag fail closed pointing to qsrv
expect_refused "C07-recipe-cmd" "qsrv" "$qpk" recipe apply r1.yaml --endpoint cpu || true
test ! -e quickpack.lock || note_fail "C07-recipe-cmd" "quickpack.lock written"
expect_refused "C07-recipe-flag" "qsrv" "$qpk" install --recipe r1.yaml --endpoint cpu || true
test ! -e quickpack.lock || note_fail "C07-recipe-flag" "quickpack.lock written"

# U04: update repeated --endpoint (create lock first so update would otherwise run)
"$qpk" lock --endpoint cpu >/dev/null 2>&1
cp quickpack.lock before.lock
expect_refused "U04" "--endpoint" "$qpk" update --endpoint cpu --endpoint cpu || true
cmp -s before.lock quickpack.lock || note_fail "U04" "quickpack.lock mutated"

# --- Retired `qpk runtime` command and `toolchain:` manifest section print migration hints ---
rt_proj="$work/rt-proj"
mkdir -p "$rt_proj"
cd "$rt_proj"
expect_refused "Rt-retired" "was removed in qpk 0.7.0" "$qpk" runtime || true
expect_refused "Rt-retired-use" "was removed in qpk 0.7.0" "$qpk" runtime use 1.0 || true
expect_refused "Rt-retired-install" "was removed in qpk 0.7.0" "$qpk" runtime install --allow-builds || true

cat > "$rt_proj/quickpack.yaml" <<'YAML'
package:
  name: legacy-toolchain-app
  version: 0.1.0
  license: MIT
toolchain:
  quicksilver: main
YAML
expect_refused "Toolchain-retired-list" "was removed in qpk 0.7.0" "$qpk" list || true
expect_refused "Toolchain-retired-install" "was removed in qpk 0.7.0" "$qpk" install || true

# --- D04, D06, S4 (--flag=-value): qpk adapt ---
adapt_proj="$work/adapt-proj"
mkdir -p "$adapt_proj/upstream"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' >"$adapt_proj/upstream/LICENSE"
printf 'pub fn hello() void {}\n' >"$adapt_proj/upstream/build.zig"
cd "$adapt_proj"

# D04: repeated --name with --write must refuse and NOT write quickpack.yaml
expect_refused "D04" "--name" "$qpk" adapt upstream --name a --name b --write || true
test ! -e upstream/quickpack.yaml || note_fail "D04" "upstream/quickpack.yaml was written"

# D06: --name swallows --write (value starting with -)
expect_refused "D06" "--name" "$qpk" adapt upstream --name --write || true
test ! -e upstream/quickpack.yaml || note_fail "D06" "upstream/quickpack.yaml was written"

    # S4: --flag=-value accepted with exact '-value', whereas --flag -value refused
    expect_refused "S4-space" "--name" "$qpk" adapt upstream --name -dashpkg || true
    if run_expect_code "S4-eq" 0 "$qpk" adapt upstream --name=-dashpkg; then
        note_pass
    else
        note_fail "S4-eq" "expected --name=-dashpkg to be accepted by parser"
    fi
    # Also verify exact '-value' round-trip via `qpk add --build=-dashcmd --no-install`
    s4_proj="$work/s4-proj"
    mkdir -p "$s4_proj"
    make_pkg "$s4_proj/s4dep" s4dep
    cat >"$s4_proj/quickpack.yaml" <<'YAML'
package:
  name: s4-app
  version: 0.1.0
YAML
    cd "$s4_proj"
    expect_refused "S4-build-space" "--build" "$qpk" add ./s4dep --build -dashcmd --no-install || true
    if run_expect_code "S4-build-eq" 0 "$qpk" add ./s4dep --build=-dashcmd --no-install &&
        grep -Fq -- "-dashcmd" quickpack.yaml; then
        note_pass
    else
        note_fail "S4-build-eq" "expected --build=-dashcmd to write -dashcmd into quickpack.yaml"
    fi

# --- Li01-Li09 & No01-No08 (S1 fixture: installed store so main reaches write!) + D5 ---
lic_proj="$work/lic-proj"
mkdir -p "$lic_proj"
make_pkg "$lic_proj/pkg_m" pkg_m
cat >"$lic_proj/quickpack.yaml" <<'YAML'
package:
  name: lic-app
  version: 0.1.0
libs:
  pkg_m:
    source: path
    path: pkg_m
YAML
cd "$lic_proj"
"$qpk" install --endpoint cpu --no-build >/dev/null 2>&1

# Li01: licenses --bogus
expect_refused "Li01" "--bogus" "$qpk" licenses --bogus || true
# Li02: licenses --help / -h
expect_help "Li02" "$qpk" licenses --help || true
expect_help "Li02-h" "$qpk" licenses -h || true
# Li03: licenses foo
expect_refused "Li03" "foo" "$qpk" licenses foo || true
# Li05 (S1 fixture): licenses --write-notices --help must NOT write THIRD_PARTY_NOTICES.md
expect_help "Li05" "$qpk" licenses --write-notices --help || true
test ! -e THIRD_PARTY_NOTICES.md || note_fail "Li05" "THIRD_PARTY_NOTICES.md was written on --help"
# Li06: licenses --write-notices out.md extra (and D5 space form)
expect_refused "Li06" "out.md" "$qpk" licenses --write-notices out.md extra || true
test ! -e out.md && test ! -e THIRD_PARTY_NOTICES.md || note_fail "Li06" "notices file written"
# D5 space form hint on licenses
expect_refused "D5-lic" "--write-notices=custom.md" "$qpk" licenses --write-notices custom.md || true
test ! -e custom.md && test ! -e THIRD_PARTY_NOTICES.md || note_fail "D5-lic" "notices file written on space form"
# Li07: repeated --write-notices
expect_refused "Li07" "--write-notices" "$qpk" licenses --write-notices=a.md --write-notices=b.md || true
test ! -e a.md && test ! -e b.md || note_fail "Li07" "notices file written on repeat"
# Li08: licenses -- --write-notices
expect_refused "Li08" "--" "$qpk" licenses -- --write-notices || true
test ! -e THIRD_PARTY_NOTICES.md || note_fail "Li08" "THIRD_PARTY_NOTICES.md written"
# Li09: typo --write-notice
expect_refused "Li09" "--write-notice" "$qpk" licenses --write-notice || true
# Li04 positive control (bare --write-notices writes default) and D5 --write-notices=custom.md
if run_expect_code "Li04" 0 "$qpk" licenses --endpoint cpu --write-notices && [ -f THIRD_PARTY_NOTICES.md ]; then
    note_pass
    rm -f THIRD_PARTY_NOTICES.md
else
    note_fail "Li04" "bare --write-notices failed"
fi
if run_expect_code "D5-lic-eq" 0 "$qpk" licenses --endpoint cpu --write-notices=custom.md && [ -f custom.md ]; then
    note_pass
    rm -f custom.md
else
    note_fail "D5-lic-eq" "--write-notices=custom.md failed"
fi

# No01: notices --bogus
expect_refused "No01" "--bogus" "$qpk" notices --bogus || true
# No02: notices --help / -h
expect_help "No02" "$qpk" notices --help || true
expect_help "No02-h" "$qpk" notices -h || true
# No03: notices out.md
expect_refused "No03" "out.md" "$qpk" notices out.md || true
# No05: notices --write --help must NOT write file
expect_help "No05" "$qpk" notices --write --help || true
test ! -e THIRD_PARTY_NOTICES.md || note_fail "No05" "THIRD_PARTY_NOTICES.md written on --help"
# No06: notices --write a.md extra
expect_refused "No06" "a.md" "$qpk" notices --write a.md extra || true
test ! -e a.md && test ! -e THIRD_PARTY_NOTICES.md || note_fail "No06" "notices file written"
# D5 space form hint on notices
expect_refused "D5-not" "--write=custom2.md" "$qpk" notices --write custom2.md || true
test ! -e custom2.md && test ! -e THIRD_PARTY_NOTICES.md || note_fail "D5-not" "notices file written on space form"
# No07: repeated --write
expect_refused "No07" "--write" "$qpk" notices --write=a.md --write=b.md || true
test ! -e a.md && test ! -e b.md || note_fail "No07" "notices file written on repeat"
# No08: notices -- --write
expect_refused "No08" "--" "$qpk" notices -- --write || true
test ! -e THIRD_PARTY_NOTICES.md || note_fail "No08" "THIRD_PARTY_NOTICES.md written"
# No04 positive control & D5 --write=custom2.md
if run_expect_code "No04" 0 "$qpk" notices --endpoint cpu --write && [ -f THIRD_PARTY_NOTICES.md ]; then
    note_pass
    rm -f THIRD_PARTY_NOTICES.md
else
    note_fail "No04" "bare --write failed"
fi
if run_expect_code "D5-not-eq" 0 "$qpk" notices --endpoint cpu --write=custom2.md && [ -f custom2.md ]; then
    note_pass
    rm -f custom2.md
else
    note_fail "D5-not-eq" "--write=custom2.md failed"
fi

# Ci01: citations --bogus
expect_refused "Ci01" "--bogus" "$qpk" citations --bogus || true
# Ci02: citations --help / -h
expect_help "Ci02" "$qpk" citations --help || true
expect_help "Ci02-h" "$qpk" citations -h || true
# Ci03: citations out.md
expect_refused "Ci03" "out.md" "$qpk" citations out.md || true
# Ci05: citations --write --help must NOT write file
expect_help "Ci05" "$qpk" citations --write --help || true
test ! -e CITATIONS.md || note_fail "Ci05" "CITATIONS.md written on --help"
# Ci06: citations --write a.md extra
expect_refused "Ci06" "a.md" "$qpk" citations --write a.md extra || true
test ! -e a.md && test ! -e CITATIONS.md || note_fail "Ci06" "citations file written"
# D5 space form hint on citations
expect_refused "D5-cit" "--write=custom3.md" "$qpk" citations --write custom3.md || true
test ! -e custom3.md && test ! -e CITATIONS.md || note_fail "D5-cit" "citations file written on space form"
# Ci07: repeated --write
expect_refused "Ci07" "--write" "$qpk" citations --write=a.md --write=b.md || true
test ! -e a.md && test ! -e b.md || note_fail "Ci07" "citations file written on repeat"
# Ci08: citations -- --write
expect_refused "Ci08" "--" "$qpk" citations -- --write || true
test ! -e CITATIONS.md || note_fail "Ci08" "CITATIONS.md written"
# Ci04 positive control & D5 --write=custom3.md
if run_expect_code "Ci04" 0 "$qpk" citations --endpoint cpu --write && [ -f CITATIONS.md ]; then
    note_pass
    rm -f CITATIONS.md
else
    note_fail "Ci04" "bare --write failed"
fi
if run_expect_code "D5-cit-eq" 0 "$qpk" citations --endpoint cpu --write=custom3.md && [ -f custom3.md ]; then
    note_pass
    rm -f custom3.md
else
    note_fail "D5-cit-eq" "--write=custom3.md failed"
fi

# --- Sk05: skill install --local --global conflict ---
skill_proj="$work/skill-proj"
mkdir -p "$skill_proj"
cd "$skill_proj"
expect_refused "Sk05" "--global" "$qpk" skill install --local --global || true
test ! -e .agents/skills/quickpack/SKILL.md || note_fail "Sk05" "local SKILL.md written"
test ! -e "$HOME/.agents/skills/quickpack/SKILL.md" || note_fail "Sk05" "global SKILL.md written"

# --- Ru03, Ru06, Ru11, Sh01, Sh02, Sh03 + D2 / B1 pass-through tests ---
run_proj="$work/run-proj"
mkdir -p "$run_proj"
cat >"$run_proj/quickpack.yaml" <<'YAML'
package:
  name: run-app
  version: 0.1.0
scripts:
  serve: 'touch ran.marker; printf "ARGS"; printf " %s"'
YAML
cd "$run_proj"

# Ru03: run serve --endpoint (qpk flag after script name -> refused with D2 hint)
rm -f ran.marker
expect_refused "Ru03" "before the script name" "$qpk" run serve --endpoint || true
test ! -e ran.marker || note_fail "Ru03" "script executed despite trailing --endpoint"

# Ru06: run serve --device 0 (qpk flag after script name -> refused with D2 hint)
rm -f ran.marker
expect_refused "Ru06" "before the script name" "$qpk" run serve --device 0 || true
test ! -e ran.marker || note_fail "Ru06" "script executed despite --device 0 after script name"

# Ru11: run --endpoint cpu --endpoint cpu serve (repeated flag before script)
rm -f ran.marker
expect_refused "Ru11" "--endpoint" "$qpk" run --endpoint cpu --endpoint cpu serve || true
test ! -e ran.marker || note_fail "Ru11" "script executed despite repeated --endpoint"

# Sh01 (#705): shorthand `qpk serve --endpoint` refused with D2 hint
rm -f ran.marker
expect_refused "Sh01" "before the script name" "$qpk" serve --endpoint || true
test ! -e ran.marker || note_fail "Sh01" "script executed despite shorthand --endpoint"

# Sh02 (B1): shorthand `qpk serve --device 0` refused with D2 hint
rm -f ran.marker
expect_refused "Sh02" "before the script name" "$qpk" serve --device 0 || true
test ! -e ran.marker || note_fail "Sh02" "script executed despite shorthand --device 0"

# Sh03: shorthand `qpk serve --endpoint cpu --endpoint cpu` refused with D2 hint
rm -f ran.marker
expect_refused "Sh03" "before the script name" "$qpk" serve --endpoint cpu --endpoint cpu || true
test ! -e ran.marker || note_fail "Sh03" "script executed despite shorthand repeated --endpoint"

# B1 / D2 positive controls: `--` forwards qpk flag names to script verbatim
rm -f ran.marker
if run_expect_code "Sh06-B1" 0 "$qpk" serve -- --device 0 &&
    grep -Fq "ARGS --device 0" "$work/out.log"; then
    note_pass
else
    note_fail "Sh06-B1" "qpk serve -- --device 0 did not pass '--device 0' to script"
fi

rm -f ran.marker
if run_expect_code "Ru13-D2" 0 "$qpk" run --endpoint cpu serve -- --endpoint cuda &&
    grep -Fq "ARGS --endpoint cuda" "$work/out.log"; then
    note_pass
else
    note_fail "Ru13-D2" "qpk run --endpoint cpu serve -- --endpoint cuda failed"
fi

# Sh04/Sh05: non-qpk flags after script go straight to script
rm -f ran.marker
if run_expect_code "Sh04" 0 "$qpk" serve --port 8080 &&
    grep -Fq "ARGS --port 8080" "$work/out.log"; then
    note_pass
else
    note_fail "Sh04" "qpk serve --port 8080 did not forward --port 8080"
fi
rm -f ran.marker
if run_expect_code "Sh05" 0 "$qpk" serve --help &&
    grep -Fq "ARGS --help" "$work/out.log"; then
    note_pass
else
    note_fail "Sh05" "qpk serve --help did not forward --help to script"
fi

# Ru09: --help BEFORE script prints usage and does NOT run script
rm -f ran.marker
expect_help "Ru09" "$qpk" run --help || true
test ! -e ran.marker || note_fail "Ru09" "script ran on qpk run --help"

# ============================================================================
# GROUP 3: READ-ONLY FAIL ROWS (G04, C14, S04, V04, Ls01-Ls06, Sc01-Sc03)
# ============================================================================

ro_proj="$work/ro-proj"
mkdir -p "$ro_proj/dirA" "$ro_proj/dirB" "$ro_proj/-weird"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' >"$ro_proj/dirA/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' >"$ro_proj/dirB/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' >"$ro_proj/-weird/LICENSE"
printf 'ok\n' >"$ro_proj/dirA/a.txt"
printf 'ok\n' >"$ro_proj/dirB/b.txt"
printf 'ok\n' >"$ro_proj/-weird/w.txt"
make_pkg "$ro_proj/pkg_ro" pkg_ro
cat >"$ro_proj/quickpack.yaml" <<'YAML'
package:
  name: ro-app
  version: 0.1.0
entrypoints:
  default:
    library: libdemo.dylib
libs:
  pkg_ro:
    source: path
    path: pkg_ro
YAML
cd "$ro_proj"
"$qpk" install --endpoint cpu --no-build >/dev/null 2>&1

# G04: --version --bogus
expect_refused "G04" "--bogus" "$qpk" --version --bogus || true

# C14 (#823): removed `qpk recipe inspect` fails closed pointing to qsrv
expect_refused "C14" "qsrv" "$qpk" recipe inspect r1.yaml --endpoint cpu || true

# S04: resolve repeated --endpoint
expect_refused "S04" "--endpoint" "$qpk" resolve --endpoint cpu --endpoint cpu || true

# V04: verify repeated --endpoint
expect_refused "V04" "--endpoint" "$qpk" verify --endpoint cpu --endpoint cpu || true

# Ls01-Ls06 (S1 fixture: valid manifest)
expect_refused "Ls01" "--bogus" "$qpk" list --bogus || true
expect_help "Ls02" "$qpk" list --help || true
expect_help "Ls02-h" "$qpk" ls -h || true
expect_refused "Ls03" "foo" "$qpk" list foo || true
expect_refused "Ls04" "--endpoint" "$qpk" list --endpoint || true
expect_refused "Ls05" "--endpoint" "$qpk" list --endpoint cpu --endpoint cpu || true
expect_refused "Ls06" "--" "$qpk" list -- || true

# Sc01-Sc03: scan
expect_help "Sc01" "$qpk" scan --help || true
expect_refused "Sc02" "--bogus" "$qpk" scan --bogus || true
if grep -Fq "TargetNotFound" "$work/out.log"; then
    note_fail "Sc02" "qpk scan --bogus treated --bogus as a path (TargetNotFound)"
fi
if run_expect_code "Sc03" 0 "$qpk" scan dirA dirB; then
    note_pass
fi
if run_expect_code "Sc03-dash" 0 "$qpk" scan -- -weird; then
    note_pass
fi

# S4: global usage mentions --flag=-value
if run_expect_code "S4-usage" 0 "$qpk" --help &&
    grep -Fq -- "--flag=-value" "$work/out.log"; then
    note_pass
else
    note_fail "S4-usage" "global --help output missing --flag=-value hint"
fi

if [ "$fail_count" -ne 0 ]; then
    echo "FAIL test-qpk-argv: $pass_count passed, $fail_count failed" >&2
    exit 1
fi
echo "PASS test-qpk-argv: $pass_count checks passed"
