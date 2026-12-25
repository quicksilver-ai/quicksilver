#!/usr/bin/env bash
# Populated v1 lock migration fixture and partial-lock state checks.
# Run with the absolute path to a built qpk.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=${1:?absolute qpk executable}
root=$(mktemp -d)
trap 'chmod -R u+rwx "$root" 2>/dev/null || true; rm -rf "$root"' EXIT
cd "$root"
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.file://$root/.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/fixture/
reject() {
    if "$@" >log 2>&1; then
        echo "unexpected success $*" >&2
        exit 1
    fi
}

# Local path dependency with a locked patch.
mkdir -p migrate/upstream
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > migrate/upstream/LICENSE
cat > migrate/upstream/quickpack.yaml <<'YAML'
package:
  name: fixture
  version: 1.0.0
  license: MIT
YAML
echo original > migrate/upstream/data
echo patched > migrate/replacement

# Git dependency: initial commit is tagged v1.0.0; a newer matching tag is
# added only after the lock pins the older commit.
git init -q pin.git
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > pin.git/LICENSE
cat > pin.git/quickpack.yaml <<'YAML'
package:
  name: pinpkg
  version: 1.0.0
  license: MIT
YAML
echo pinned > pin.git/kernel.txt
git -C pin.git add .
git -C pin.git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm pinned
git -C pin.git tag v1.0.0
pin_commit=$(git -C pin.git rev-parse HEAD)

cd migrate
cat > quickpack.yaml <<'YAML'
package:
  name: migration
  version: 0.1.0
libs:
  fixture:
    source: path
    path: upstream
    patches:
      - replace: data
        path: replacement
kernels:
  pinpkg:
    source: github
    repo: fixture/pin
    version: "^1.0.0"
YAML
"$qpk" lock
"$qpk" install --frozen
cp quickpack.lock fresh.lock

# Rewrite the complete v5 lock into a genuine legacy v1 lock: version 1 header,
# no resolution digest, no v3/v4/v5 fields, legacy required_by and v1 sha256.
qs_run_python_block python3 - <<'PY'
import pathlib, re
path = pathlib.Path("quickpack.lock")
text = path.read_bytes().decode("ascii")
m = re.search(r'^    packages:\n((?:      .*\n)+)', text, flags=re.M)
assert m, text
pkgs = "\n".join(line[4:] for line in m.group(1).splitlines()) + "\n"
pkgs = re.sub(
    r"^    (?:base_identity_sha256|source_sha256): .*\n",
    "",
    pkgs,
    flags=re.M,
)
pkgs = re.sub(
    r"^    edges:\n(?:      .*\n)+",
    "    required_by:\n      - migration\n",
    pkgs,
    flags=re.M,
)
pkgs, n_sha = re.subn(
    r'^    prepared_sha256: "?sha256-tree-v2:([0-9a-f]{64})"?$',
    r"    sha256: \1",
    pkgs,
    flags=re.M,
)
assert n_sha == 2
path.write_bytes(("version: 1\npackages:\n" + pkgs).encode("ascii"))
PY
grep -q '^version: 1$' quickpack.lock
grep -q '^    patches:$' quickpack.lock
grep -q '^    required_by:$' quickpack.lock
grep -Fq "commit: $pin_commit" quickpack.lock
for field in resolution base_identity_sha256 source_sha256 prepared_sha256 edges; do
    if grep -q "^$(printf '%s' "$field")" quickpack.lock || grep -q "^    $field:" quickpack.lock; then
        echo "legacy fixture still contains $field" >&2
        exit 1
    fi
done
cp quickpack.lock v1.lock
ln quickpack.lock lock-inode

# Inspection works on the populated v1 lock without rewriting it, while
# verification and install modes refuse legacy locks fail-closed with LegacyLockfile.
"$qpk" tree > tree.out
grep -Fq 'migration -> fixture@1.0.0' tree.out || {
    echo "expected 'migration -> fixture@1.0.0' in qpk tree output:" >&2
    cat tree.out >&2
    exit 1
}
grep -Fq 'migration -> pinpkg@1.0.0' tree.out || {
    echo "expected 'migration -> pinpkg@1.0.0' in qpk tree output:" >&2
    cat tree.out >&2
    exit 1
}
reject "$qpk" verify
grep -q 'LegacyLockfile' log
grep -q 'qpk lock' log
test quickpack.lock -ef lock-inode
cmp v1.lock quickpack.lock

# All non-migrating commands refuse legacy v1 locks fail-closed and leave the lock untouched.
for cmd_args in "install" "install --frozen" "install --offline" "install pinpkg" "remove pinpkg"; do
    # shellcheck disable=SC2086
    reject "$qpk" $cmd_args
    grep -q 'LegacyLockfile' log
    grep -q 'qpk lock' log
    test quickpack.lock -ef lock-inode
    cmp v1.lock quickpack.lock
done
rm lock-inode

# Publish a newer compatible tag. `qpk lock` migrates the legacy v1 lock to v3
# with full commit SHA + sha256-tree-v2 digests; frozen/offline install and verify then pass.
echo newer > ../pin.git/kernel.txt
git -C ../pin.git add .
git -C ../pin.git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm newer
git -C ../pin.git tag v1.1.0
newer_commit=$(git -C ../pin.git rev-parse v1.1.0)
"$qpk" lock >migrate.log 2>&1 || {
    cat migrate.log >&2
    exit 1
}
grep -q '^version: 5$' quickpack.lock
grep -Eq '^    resolution: "[0-9a-f]{64}"$' quickpack.lock
grep -Eq '^        base_identity_sha256: "?qpk-base-inputs-v1:[0-9a-f]{64}"?$' quickpack.lock
grep -Eq '^        source_sha256: "?sha256-tree-v2:[0-9a-f]{64}"?$' quickpack.lock
grep -Eq '^        prepared_sha256: "?sha256-tree-v2:[0-9a-f]{64}"?$' quickpack.lock
grep -q '^        edges:$' quickpack.lock
grep -Fq "commit: $newer_commit" quickpack.lock
cp quickpack.lock migrated.lock
"$qpk" clean
"$qpk" install --frozen --offline
cmp migrated.lock quickpack.lock
ln -f quickpack.lock lock-inode
"$qpk" install --frozen --offline
test quickpack.lock -ef lock-inode
cmp migrated.lock quickpack.lock
rm -f lock-inode
"$qpk" verify > /dev/null 2>&1

# Legacy v2 lockfile: install, --frozen, --offline, add, remove, verify all fail closed
# with LegacyLockfile + hint `qpk lock`, while `qpk lock` migrates v2 -> v3 and preserves
# the v2 commit as a tier (b) candidate (staying on v1.0.0 even though v1.1.0 exists!).
cat > quickpack.lock <<YAML
version: 2
resolution: "0000000000000000000000000000000000000000000000000000000000000000"
packages:
  fixture:
    kind: libs
    source: path
    resolved: path:upstream
    version: 1.0.0
    install_path: .quickpack/libs/fixture
    sha256: sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    required_by:
      - migration
  pinpkg:
    kind: kernels
    source: github
    resolved: git+https://github.com/fixture/pin.git@$pin_commit
    version: 1.0.0
    commit: $pin_commit
    install_path: .quickpack/kernels/pinpkg
    sha256: sha256-tree-v2:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
    required_by:
      - migration
YAML
cp quickpack.lock v2.lock
cp quickpack.yaml yaml.before
ln quickpack.lock lock-inode
for cmd_args in "install" "install --frozen" "install --offline" "verify" "remove pinpkg" "add ./upstream --name extra"; do
    # shellcheck disable=SC2086
    reject "$qpk" $cmd_args
    grep -q 'LegacyLockfile' log
    grep -q 'qpk lock' log
    test quickpack.lock -ef lock-inode
    cmp v2.lock quickpack.lock
    cmp yaml.before quickpack.yaml
done
rm lock-inode
"$qpk" lock >migrate-v2.log 2>&1 || { cat migrate-v2.log >&2; exit 1; }
grep -q '^version: 5$' quickpack.lock
grep -Fq "commit: $pin_commit" quickpack.lock
"$qpk" clean
"$qpk" install --frozen --offline
"$qpk" verify > /dev/null 2>&1

# Legacy v3 lockfile: install, --frozen, --offline, add, remove, verify all fail closed
# with LegacyLockfile + hint `qpk lock`, while `qpk lock` migrates v3 -> v5 and preserves
# the v3 commit pin (`$pin_commit` instead of `$newer_commit`).
qs_run_python_block python3 - <<'PY'
import pathlib, re
text = pathlib.Path("quickpack.lock").read_text("ascii")
m = re.search(r'^    packages:\n((?:      .*\n)+)', text, flags=re.M)
assert m, text
pkgs = "\n".join(line[4:] for line in m.group(1).splitlines()) + "\n"
pkgs = re.sub(r'^    prepared_sha256:', '    sha256:', pkgs, flags=re.M)
pathlib.Path("quickpack.lock").write_text(
    'version: 3\nresolution: "0000000000000000000000000000000000000000000000000000000000000000"\npackages:\n' + pkgs,
    "ascii",
)
PY
cp quickpack.lock v3.lock
ln quickpack.lock lock-inode
for cmd_args in "install" "install --frozen" "install --offline" "verify" "remove pinpkg" "add ./upstream --name extra"; do
    # shellcheck disable=SC2086
    reject "$qpk" $cmd_args
    grep -q 'LegacyLockfile' log
    grep -q 'qpk lock' log
    test quickpack.lock -ef lock-inode
    cmp v3.lock quickpack.lock
    cmp yaml.before quickpack.yaml
done
rm lock-inode
"$qpk" lock >migrate-v3.log 2>&1 || { cat migrate-v3.log >&2; exit 1; }
grep -q '^version: 5$' quickpack.lock
grep -Fq "commit: $pin_commit" quickpack.lock
"$qpk" install --frozen --offline
"$qpk" verify > /dev/null 2>&1

# A named install of a fresh multi-root project emits an explicit partial v3
# lock. Locked modes report an incomplete resolution, not a legacy lock.
mkdir -p ../partial/one ../partial/two
cd ../partial
for name in one two; do
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$name/LICENSE"
    cat > "$name/quickpack.yaml" <<YAML
package:
  name: $name
  version: 1.0.0
  license: MIT
YAML
    echo "$name" > "$name/data"
done
cat > quickpack.yaml <<'YAML'
package:
  name: partial
  version: 0.1.0
libs:
  one:
    source: path
    path: one
  two:
    source: path
    path: two
YAML
"$qpk" install one
grep -q '^version: 5$' quickpack.lock
grep -q '^    resolution: null$' quickpack.lock
if grep -Eq '^    resolution: "[0-9a-f]{64}"$' quickpack.lock || grep -q '^version: 1$' quickpack.lock || grep -q '^version: 2$' quickpack.lock || grep -q '^version: 3$' quickpack.lock; then
    echo "partial install did not emit a partial v4 lock" >&2
    exit 1
fi
cp quickpack.lock partial.lock
ln quickpack.lock lock-inode
for mode in --frozen --offline; do
    reject "$qpk" install "$mode"
    grep -q 'IncompleteResolution' log
    grep -q 'incomplete resolution' log
    if grep -q 'LegacyLockfile' log; then
        echo "partial lock reported as legacy" >&2
        exit 1
    fi
    test quickpack.lock -ef lock-inode
    cmp partial.lock quickpack.lock
done
"$qpk" install
grep -q '^version: 5$' quickpack.lock
grep -Eq '^    resolution: "[0-9a-f]{64}"$' quickpack.lock
"$qpk" install --frozen --offline
"$qpk" verify > /dev/null 2>&1
echo "v1/v2/v3 lock migration and partial-resolution checks passed"
