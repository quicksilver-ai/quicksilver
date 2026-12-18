#!/usr/bin/env bash
# Exercise `qpk licenses` and `qpk publish` against local fixtures. No network or builds.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
qpk=$repo/zig-out/bin/qpk
[[ -x $qpk ]] || { echo "Missing executable $qpk" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/logs"
logs=$work/logs
cd "$work"

fail() {
  cat "$1" >&2
  exit 1
}
git_fixture() {
  git -C "$1" -c user.name=fixture -c user.email=fixture@example.invalid "${@:2}"
}
publish_qpk() {
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
    GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid \
    "$qpk" "$@"
}

mkdir -p libs/mit libs/gpl
printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > libs/mit/LICENSE
printf 'pub const value = 1;\n' > libs/mit/lib.zig
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > libs/gpl/COPYING
printf 'pub const value = 1;\n' > libs/gpl/lib.zig

# --- qpk licenses: MIT passes and writes notices; GPL exits 2 ---
mkdir proj-mit
cd "$work/proj-mit"
cat > quickpack.yaml <<'YAML'
package:
  name: mit-app
  version: 0.1.0
  license: MIT
libs:
  mit:
    source: path
    path: ../libs/mit
YAML
"$qpk" install --endpoint metal --no-build >"$logs/install.log" 2>&1 || fail "$logs/install.log"
"$qpk" licenses >"$logs/licenses.log" 2>&1 || fail "$logs/licenses.log"
grep -Fq '[libs] mit (direct): spdx=MIT' "$logs/licenses.log" || fail "$logs/licenses.log"
grep -Fq -- '-> OK' "$logs/licenses.log" || fail "$logs/licenses.log"
test ! -e THIRD_PARTY_NOTICES.md
"$qpk" licenses --write-notices >"$logs/notices.log" 2>&1 || fail "$logs/notices.log"
grep -Fq "wrote attribution notices to 'THIRD_PARTY_NOTICES.md'" "$logs/notices.log" || fail "$logs/notices.log"
grep -Fq '# Third-Party Software Notices' THIRD_PARTY_NOTICES.md || fail THIRD_PARTY_NOTICES.md

cd "$work"
mkdir proj-gpl
cd "$work/proj-gpl"
cat > quickpack.yaml <<'YAML'
package:
  name: gpl-app
  version: 0.1.0
  license: MIT
licenses:
  check: false
libs:
  gpl:
    source: path
    path: ../libs/gpl
YAML
"$qpk" install --endpoint metal --no-build >"$logs/install.log" 2>&1 || fail "$logs/install.log"
grep -Fq 'license: GPL-3.0' quickpack.lock || fail quickpack.lock
cat > quickpack.yaml <<'YAML'
package:
  name: gpl-app
  version: 0.1.0
  license: MIT
libs:
  gpl:
    source: path
    path: ../libs/gpl
YAML
rc=0
"$qpk" licenses >"$logs/licenses.log" 2>&1 || rc=$?
test "$rc" -eq 2 || fail "$logs/licenses.log"
grep -Fq 'BLOCKED' "$logs/licenses.log" || fail "$logs/licenses.log"
grep -Fq 'FAIL (1 package(s) blocked by license policy)' "$logs/licenses.log" || fail "$logs/licenses.log"

# --- qpk publish: dry-run writes nothing; --tag names tags by layout and blocks GPL ---
mkdir "$work/publish"
cd "$work/publish"
git init -q root
cd root
cat > quickpack.yaml <<'YAML'
package:
  name: rootpkg
  version: 1.2.3
  license: MIT
YAML
printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > LICENSE
git_fixture . add quickpack.yaml LICENSE
git_fixture . commit -qm init
"$qpk" publish --dry-run >"$logs/dry.log" 2>&1 || fail "$logs/dry.log"
grep -Fq 'tag=v1.2.3 (repo-root)' "$logs/dry.log" || fail "$logs/dry.log"
grep -Fq 'dry-run complete' "$logs/dry.log" || fail "$logs/dry.log"
test ! -e THIRD_PARTY_NOTICES.md
test -z "$(git tag -l)"
test -z "$(git status --porcelain)"
publish_qpk publish --tag >"$logs/tag.log" 2>&1 || fail "$logs/tag.log"
grep -Fq "created annotated git tag 'v1.2.3'" "$logs/tag.log" || fail "$logs/tag.log"
grep -Fq 'rootpkg' THIRD_PARTY_NOTICES.md || fail THIRD_PARTY_NOTICES.md
test "$(git tag -l)" = 'v1.2.3'
test "$(git cat-file -t v1.2.3)" = 'tag'

cd "$work/publish"
git init -q mono
cd mono
mkdir -p pkg
cat > pkg/quickpack.yaml <<'YAML'
package:
  name: subpkg
  version: 0.2.5
  license: MIT
YAML
printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > pkg/LICENSE
git_fixture . add pkg
git_fixture . commit -qm init
publish_qpk publish pkg --tag >"$logs/sub.log" 2>&1 || fail "$logs/sub.log"
grep -Fq 'tag=subpkg@0.2.5 (monorepo-subdir)' "$logs/sub.log" || fail "$logs/sub.log"
grep -Fq 'subpkg' pkg/THIRD_PARTY_NOTICES.md || fail pkg/THIRD_PARTY_NOTICES.md
test "$(git tag -l)" = 'subpkg@0.2.5'
test "$(git cat-file -t 'subpkg@0.2.5')" = 'tag'

cd "$work/publish"
git init -q gplrepo
cd gplrepo
mkdir -p gpl
cat > gpl/quickpack.yaml <<'YAML'
package:
  name: gplpkg
  version: 0.1.0
  license: GPL-3.0
YAML
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > gpl/COPYING
git_fixture . add gpl
git_fixture . commit -qm init
rc=0
publish_qpk publish gpl --tag >"$logs/gpl.log" 2>&1 || rc=$?
test "$rc" -ne 0 || fail "$logs/gpl.log"
grep -Fq 'LICENSE BLOCKED' "$logs/gpl.log" || fail "$logs/gpl.log"
test ! -e gpl/THIRD_PARTY_NOTICES.md
test -z "$(git tag -l)"

# Publish fails closed on a GPL package that is a locked dependency of an MIT package.
cd "$work/publish"
git init -q lockedgpl
cd lockedgpl
mkdir -p deps/gpl
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > deps/gpl/COPYING
printf 'pub const value = 1;\n' > deps/gpl/lib.zig
cat > quickpack.yaml <<'YAML'
package:
  name: locked-app
  version: 1.0.0
  license: MIT
licenses:
  allow: [GPL-3.0]
libs:
  gpl:
    source: path
    path: deps/gpl
YAML
printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > LICENSE
"$qpk" install --endpoint metal --no-build >"$logs/locked-install.log" 2>&1 || fail "$logs/locked-install.log"
grep -Fq 'license: GPL-3.0' quickpack.lock || fail quickpack.lock
cat > quickpack.yaml <<'YAML'
package:
  name: locked-app
  version: 1.0.0
  license: MIT
libs:
  gpl:
    source: path
    path: deps/gpl
YAML
git_fixture . add quickpack.yaml LICENSE
git_fixture . commit -qm init
rc=0
publish_qpk publish --tag >"$logs/locked.log" 2>&1 || rc=$?
test "$rc" -ne 0 || fail "$logs/locked.log"
grep -Fq 'LICENSE BLOCKED' "$logs/locked.log" || fail "$logs/locked.log"
grep -Fq "gpl" "$logs/locked.log" || fail "$logs/locked.log"
test ! -e THIRD_PARTY_NOTICES.md
test -z "$(git tag -l)"

echo 'qpk licenses and publish checks passed'
