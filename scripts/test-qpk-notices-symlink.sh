#!/usr/bin/env bash
# qpk notices/licenses/publish must never write through a symlink at the output path or in a
# parent directory component. Uses only the CLI binary in $1 (absolute path) and local fixtures.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

mkdir -p "$work/proj/upstream/src" "$work/outside"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/proj/upstream/LICENSE"
echo 'x' > "$work/proj/upstream/src/a.c"
cat > "$work/proj/upstream/quickpack.yaml" <<'YAML'
package:
  name: demo
  version: 1.0.0
  kind: lib
  license: MIT
YAML
cat > "$work/proj/quickpack.yaml" <<'YAML'
package:
  name: consumer
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
YAML
cd "$work/proj"
"$qpk" install demo >/dev/null 2>&1

printf 'EXTERNAL-SECRET-1\n' > "$work/outside/outside1.md"
printf 'EXTERNAL-SECRET-2\n' > "$work/outside/outside2.md"
printf 'EXTERNAL-SECRET-3\n' > "$work/outside/outside3.md"
mkdir -p "$work/outside_dir"

expect_refused() {
    label=$1
    shift
    if "$@" >"$work/log" 2>&1; then
        echo "FAIL: $label unexpectedly succeeded" >&2
        cat "$work/log" >&2
        exit 1
    fi
}
expect_unchanged() {
    file=$1
    want=$2
    got=$(cat "$file")
    if [ "$got" != "$want" ]; then
        echo "FAIL: $file was overwritten ($got)" >&2
        exit 1
    fi
}

# 1. notices --write and citations --write through a symlink at the target path.
ln -s "$work/outside/outside1.md" THIRD_PARTY_NOTICES.md
expect_refused "notices --write (symlink target)" "$qpk" notices --write
expect_unchanged "$work/outside/outside1.md" 'EXTERNAL-SECRET-1'
ln -s "$work/outside/outside1.md" CITATIONS.md
expect_refused "citations --write (symlink target)" "$qpk" citations --write
expect_unchanged "$work/outside/outside1.md" 'EXTERNAL-SECRET-1'
rm -f CITATIONS.md

# 2. notices --write=<symlink> explicit path.
ln -s "$work/outside/outside3.md" link3.md
expect_refused "notices --write=link3.md (symlink target)" "$qpk" notices --write=link3.md
expect_unchanged "$work/outside/outside3.md" 'EXTERNAL-SECRET-3'

# 3. licenses --write-notices through a symlink at the target path.
ln -s "$work/outside/outside2.md" notices_link.md
expect_refused "licenses --write-notices (symlink target)" "$qpk" licenses --write-notices=notices_link.md
expect_unchanged "$work/outside/outside2.md" 'EXTERNAL-SECRET-2'

# 4. Symlinked parent directory component.
ln -s "$work/outside_dir" outlink
expect_refused "notices --write (symlinked parent dir)" "$qpk" notices --write=outlink/new_notices.md
if [ -e "$work/outside_dir/new_notices.md" ]; then
    echo "FAIL: wrote through symlinked parent directory" >&2
    exit 1
fi

# 5. publish --apply is ODB-only and never writes through a working-tree symlink at THIRD_PARTY_NOTICES.md.
mkdir -p "$work/pub"
printf 'Apache License\nVersion 2.0, January 2004\n' > "$work/pub/LICENSE"
echo 'x' > "$work/pub/src.c"
cat > "$work/pub/quickpack.yaml" <<'YAML'
package:
  name: pubdemo
  version: 1.0.0
  kind: lib
  license: Apache-2.0
YAML
(
    cd "$work/pub"
    git init -q .
    git config user.email test@example.invalid
    git config user.name Test
    git add -A
    git commit -q -m init
    printf 'EXTERNAL-SECRET-4\n' > "$work/outside/outside4.md"
    ln -s "$work/outside/outside4.md" THIRD_PARTY_NOTICES.md
    ln -s "$work/outside/outside4.md" CITATIONS.md
    "$qpk" publish --apply --tag-only >/dev/null 2>&1
    expect_unchanged "$work/outside/outside4.md" 'EXTERNAL-SECRET-4'
    if [ ! -L THIRD_PARTY_NOTICES.md ] || [ ! -L CITATIONS.md ]; then
        echo "FAIL: publish replaced working-tree symlink THIRD_PARTY_NOTICES.md or CITATIONS.md" >&2
        exit 1
    fi
    if [ "$(git tag -l)" != "v1.0.0" ]; then
        echo "FAIL: publish --apply did not create expected tag v1.0.0" >&2
        exit 1
    fi
)

# 6. Control: a regular file at the notices path is written normally.
rm -f THIRD_PARTY_NOTICES.md
"$qpk" notices --write >/dev/null 2>&1
grep -q '^# Third-Party Software Notices' THIRD_PARTY_NOTICES.md

# 7. Dangling symlink at the target path is refused and its outside target is not created.
printf 'EXTERNAL-SECRET-5\n' > "$work/outside/outside5.md"
ln -s "$work/outside/dangling_target.md" dangling_link.md
expect_refused "notices --write (dangling symlink target)" "$qpk" notices --write=dangling_link.md
if [ -e "$work/outside/dangling_target.md" ]; then
    echo "FAIL: dangling symlink target was created outside" >&2
    exit 1
fi

# 8. FIFO at the target path is refused without hanging.
if mkfifo trap.fifo; then
    expect_refused "notices --write (FIFO target)" "$qpk" notices --write=trap.fifo
    rm -f trap.fifo
fi

# 9. Absolute paths under $work (on macOS $TMPDIR is /var/folders/..., where /var is an OS
#    symlink): a regular output succeeds while a symlink target is refused.
"$qpk" notices --write="$work/abs_regular.md" >/dev/null 2>&1
grep -q '^# Third-Party Software Notices' "$work/abs_regular.md"
ln -s "$work/outside/outside5.md" "$work/abs_symlink.md"
expect_refused "notices --write (absolute symlink target)" "$qpk" notices --write="$work/abs_symlink.md"
expect_unchanged "$work/outside/outside5.md" 'EXTERNAL-SECRET-5'

# 10. publish --apply refuses a committed symlinked `.quickpack` store without creating any tag
#     or touching the outside target, and succeeds when the symlink is removed.
mkdir -p "$work/pubsym"
printf 'Apache License\nVersion 2.0, January 2004\n' > "$work/pubsym/LICENSE"
echo 'x' > "$work/pubsym/src.c"
cat > "$work/pubsym/quickpack.yaml" <<'YAML'
package:
  name: pubsym
  version: 1.0.0
  kind: lib
  license: Apache-2.0
YAML
printf 'EXTERNAL-SECRET-6\n' > "$work/outside/outside6.md"
ln -s "$work/outside" "$work/pubsym/.quickpack"
(
    cd "$work/pubsym"
    git init -q .
    git config user.email test@example.invalid
    git config user.name Test
    git add -A
    git commit -q -m init
    expect_refused "publish --apply (committed symlink store)" "$qpk" publish --apply --tag-only
    expect_unchanged "$work/outside/outside6.md" 'EXTERNAL-SECRET-6'
    if [ -n "$(git tag -l)" ]; then
        echo "FAIL: publish created a tag after refusing committed symlink store" >&2
        exit 1
    fi
    git rm -q .quickpack
    git commit -q -m remove-symlink
    "$qpk" publish --apply --tag-only >/dev/null 2>&1
    if [ "$(git tag -l)" != "v1.0.0" ]; then
        echo "FAIL: publish --apply created no tag after removing symlink store" >&2
        exit 1
    fi
)

# 11. In-project leaf symlink (target is inside the project root):
#     must still be refused, leaving the symlink and its in-project target untouched.
printf 'INSIDE-SECRET\n' > inside_target.md
ln -s inside_target.md inside_link.md
expect_refused "notices --write (in-project symlink target)" "$qpk" notices --write=inside_link.md
if [ ! -L inside_link.md ]; then
    echo "FAIL: in-project symlink was replaced or removed" >&2
    exit 1
fi
expect_unchanged inside_target.md 'INSIDE-SECRET'
echo "test-qpk-notices-symlink: ok"
