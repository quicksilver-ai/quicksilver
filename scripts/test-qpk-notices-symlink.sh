#!/usr/bin/env bash
# qpk notices/licenses/publish must never write through a symlink at the output path or in a
# parent directory component. Uses only the CLI binary in $1 (absolute path) and local fixtures.
set -euo pipefail
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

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

# 1. notices --write through a symlink at the target path.
ln -s "$work/outside/outside1.md" THIRD_PARTY_NOTICES.md
expect_refused "notices --write (symlink target)" "$qpk" notices --write
expect_unchanged "$work/outside/outside1.md" 'EXTERNAL-SECRET-1'

# 2. notices --write=<symlink> explicit path.
ln -s "$work/outside/outside3.md" link3.md
expect_refused "notices --write=link3.md (symlink target)" "$qpk" notices --write=link3.md
expect_unchanged "$work/outside/outside3.md" 'EXTERNAL-SECRET-3'

# 3. licenses --write-notices through a symlink at the target path.
ln -s "$work/outside/outside2.md" notices_link.md
expect_refused "licenses --write-notices (symlink target)" "$qpk" licenses --write-notices notices_link.md
expect_unchanged "$work/outside/outside2.md" 'EXTERNAL-SECRET-2'

# 4. Symlinked parent directory component.
ln -s "$work/outside_dir" outlink
expect_refused "notices --write (symlinked parent dir)" "$qpk" notices --write outlink/new_notices.md
if [ -e "$work/outside_dir/new_notices.md" ]; then
    echo "FAIL: wrote through symlinked parent directory" >&2
    exit 1
fi

# 5. publish --tag through a symlink at the default notices path in the package dir.
mkdir -p "$work/pub"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/pub/LICENSE"
echo 'x' > "$work/pub/src.c"
cat > "$work/pub/quickpack.yaml" <<'YAML'
package:
  name: pubdemo
  version: 1.0.0
  kind: lib
  license: MIT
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
    expect_refused "publish --tag (symlink target)" "$qpk" publish --tag
    expect_unchanged "$work/outside/outside4.md" 'EXTERNAL-SECRET-4'
    if git tag -l | grep -q .; then
        echo "FAIL: publish created a tag after refusing the notices write" >&2
        exit 1
    fi
)

# 6. Control: a regular file at the notices path is written normally.
rm -f THIRD_PARTY_NOTICES.md
"$qpk" notices --write >/dev/null 2>&1
grep -q '^# Third-Party Software Notices' THIRD_PARTY_NOTICES.md
echo "test-qpk-notices-symlink: ok"
