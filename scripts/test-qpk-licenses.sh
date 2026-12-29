#!/usr/bin/env bash
# Exercise `qpk licenses` and `qpk publish` against local fixtures. No network or builds.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo/scripts/ci/test-lib.sh"
qpk=$repo/zig-out/bin/qpk
[[ -x $qpk ]] || { echo "Missing executable $qpk" >&2; exit 1; }
work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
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
"$qpk" install --endpoint metal --device apple-m4 --no-build >"$logs/install.log" 2>&1 || fail "$logs/install.log"
"$qpk" licenses --endpoint metal --device apple-m4 >"$logs/licenses.log" 2>&1 || fail "$logs/licenses.log"
grep -Fq '[libs] mit (direct): spdx=MIT' "$logs/licenses.log" || fail "$logs/licenses.log"
grep -Fq -- '-> OK' "$logs/licenses.log" || fail "$logs/licenses.log"
test ! -e THIRD_PARTY_NOTICES.md
test ! -e CITATIONS.md
test ! -e .quickpack/CITATIONS.md
"$qpk" licenses --endpoint metal --device apple-m4 --write-notices >"$logs/notices.log" 2>&1 || fail "$logs/notices.log"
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
"$qpk" install --endpoint metal --device apple-m4 --no-build >"$logs/install.log" 2>&1 || fail "$logs/install.log"
if grep -Fq 'license:' quickpack.lock; then
  echo "Lock v4 unexpectedly recorded license:" >&2
  fail quickpack.lock
fi
test ! -e .quickpack/THIRD_PARTY_NOTICES.md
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
"$qpk" licenses --endpoint metal --device apple-m4 >"$logs/licenses.log" 2>&1 || rc=$?
test "$rc" -eq 2 || fail "$logs/licenses.log"
grep -Fq 'BLOCKED' "$logs/licenses.log" || fail "$logs/licenses.log"
grep -Fq 'FAIL (1 package(s) blocked by license policy)' "$logs/licenses.log" || fail "$logs/licenses.log"

# --- qpk publish: --check writes nothing; --apply names tags by layout and blocks GPL ---
mkdir "$work/publish"
cd "$work/publish"
git init -q root
cd root
cat > quickpack.yaml <<'YAML'
package:
  name: rootpkg
  version: 1.2.3
  license: Apache-2.0
YAML
printf 'Apache License\nVersion 2.0, January 2004\n' > LICENSE
git_fixture . add quickpack.yaml LICENSE
git_fixture . commit -qm init
"$qpk" publish --check >"$logs/dry.log" 2>&1 || fail "$logs/dry.log"
grep -Fq 'ok v1.2.3 (.)' "$logs/dry.log" || fail "$logs/dry.log"
test ! -e THIRD_PARTY_NOTICES.md
test -z "$(git tag -l)"
test -z "$(git status --porcelain)"
publish_qpk publish --apply --tag-only >"$logs/tag.log" 2>&1 || fail "$logs/tag.log"
grep -Fq 'created annotated tag v1.2.3' "$logs/tag.log" || fail "$logs/tag.log"
test "$(git tag -l)" = 'v1.2.3'
test "$(git cat-file -t v1.2.3)" = 'tag'

cd "$work/publish"
git init -q mono
cd mono
mkdir -p packages/pkg
cat > packages/pkg/quickpack.yaml <<'YAML'
package:
  name: subpkg
  version: 0.2.5
  license: Apache-2.0
YAML
printf 'Apache License\nVersion 2.0, January 2004\n' > packages/pkg/LICENSE
git_fixture . add packages/pkg
git_fixture . commit -qm init
publish_qpk publish --apply --tag-only >"$logs/sub.log" 2>&1 || fail "$logs/sub.log"
grep -Fq 'created annotated tag subpkg-v0.2.5' "$logs/sub.log" || fail "$logs/sub.log"
test "$(git tag -l)" = 'subpkg-v0.2.5'
test "$(git cat-file -t 'subpkg-v0.2.5')" = 'tag'

cd "$work/publish"
git init -q gplrepo
cd gplrepo
mkdir -p packages/gpl
cat > packages/gpl/quickpack.yaml <<'YAML'
package:
  name: gplpkg
  version: 0.1.0
  license: GPL-3.0
YAML
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > packages/gpl/COPYING
git_fixture . add packages/gpl
git_fixture . commit -qm init
rc=0
publish_qpk publish --apply --tag-only >"$logs/gpl.log" 2>&1 || rc=$?
test "$rc" -ne 0 || fail "$logs/gpl.log"
grep -Fq 'LICENSE BLOCKED' "$logs/gpl.log" || fail "$logs/gpl.log"
test -z "$(git tag -l)"

# Publish fails closed on a GPL package that is a locked dependency of an Apache-2.0 package.
cd "$work/publish"
git init -q lockedgpl
cd lockedgpl
mkdir -p .quickpack/libs/gpl
printf 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n' > .quickpack/libs/gpl/COPYING
printf 'pub const value = 1;\n' > .quickpack/libs/gpl/lib.zig
printf 'Apache License\nVersion 2.0, January 2004\n' > LICENSE
GPL_SHA="5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
RES_SHA="0000000000000000000000000000000000000000000000000000000000000000"
TREE_SHA=$(qs_run_python_block python3 - .quickpack/libs/gpl <<'PY'
import hashlib, os, stat, sys
root = sys.argv[1]
entries = []
for dp, dns, fns in os.walk(root):
    dns.sort()
    fns.sort()
    for d in dns:
        p = os.path.join(dp, d)
        rel = os.path.relpath(p, root).replace(os.sep, "/")
        entries.append((rel, "D", os.lstat(p).st_mode & 0o7757, p))
    for f in fns:
        p = os.path.join(dp, f)
        rel = os.path.relpath(p, root).replace(os.sep, "/")
        entries.append((rel, "F", os.lstat(p).st_mode & 0o7757, p))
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
cat > quickpack.yaml <<YAML
package:
  name: locked-app
  version: 1.0.0
  license: Apache-2.0
libs:
  gpl:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "${GPL_SHA}"
YAML
GPL_BASE_ID=$(qs_run_python_block python3 - <<'PY'
import hashlib, struct
h = hashlib.sha256()
for s in ("qpk-base-inputs-v1", "name", "gpl", "kind", "libs", "source", "github", "repo", "quicksilver-ai/quicksilver"):
    b = s.encode()
    h.update(struct.pack("<Q", len(b)) + b)
print("qpk-base-inputs-v1:" + h.hexdigest())
PY
)
cat > quickpack.lock <<YAML
version: 5
sections:
  metal/macos/arm64:
    backend: metal
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "${RES_SHA}"
    packages:
      gpl:
        kind: libs
        source: github
        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        base_identity_sha256: "${GPL_BASE_ID}"
        commit: ${GPL_SHA}
        install_path: .quickpack/libs/gpl
        prepared_sha256: ${TREE_SHA}
        edges:
          - from: "root:locked-app"
            want: "rev:${GPL_SHA}"
YAML
python3 "$repo/scripts/ci/seal-fixture-lock.py" .
git_fixture . add quickpack.yaml quickpack.lock LICENSE
cp quickpack.lock .quickpack/.qpk-lock
git_fixture . commit -qm init
rc=0
publish_qpk publish --apply --tag-only --endpoint metal --device apple-m4 >"$logs/locked.log" 2>&1 || rc=$?
test "$rc" -ne 0 || fail "$logs/locked.log"
grep -Fq 'LICENSE BLOCKED' "$logs/locked.log" || fail "$logs/locked.log"
grep -Fq "gpl" "$logs/locked.log" || fail "$logs/locked.log"
test -z "$(git tag -l)"

echo 'qpk licenses and publish checks passed'
