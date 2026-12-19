#!/usr/bin/env bash
# Populated v1 lock migration fixture and partial-lock state checks.
# Run with the absolute path to a built qpk.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=${1:?absolute qpk executable}
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
cd "$root"
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.file://$root/.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/fixture/
unset QPK_RECIPES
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
cp quickpack.lock fresh.lock

# Rewrite the complete lock into a genuine legacy v1 lock: version 1 header,
# no resolution digest and no per-entry derived digests.
python3 - <<'PY'
import pathlib, re
path = pathlib.Path("quickpack.lock")
text = path.read_bytes().decode("ascii")
text, n = re.subn(r'^version: 2\nresolution: "[0-9a-f]{64}"\n', "version: 1\n", text, count=1, flags=re.M)
assert n == 1
text = re.sub(
    r"^    (?:identity_sha256|request_sha256|git_ref|source_sha256|prepared_sha256): .*\n",
    "",
    text,
    flags=re.M,
)
text, n_sha = re.subn(
    r'^    sha256: "?sha256-tree-v2:([0-9a-f]{64})"?$',
    r"    sha256: \1",
    text,
    flags=re.M,
)
assert n_sha == 2
path.write_bytes(text.encode("ascii"))
PY
grep -q '^version: 1$' quickpack.lock
grep -q '^    patches:$' quickpack.lock
grep -q '^    required_by:$' quickpack.lock
grep -Fq "commit: $pin_commit" quickpack.lock
for field in resolution identity_sha256 request_sha256 git_ref source_sha256 prepared_sha256; do
    if grep -q "^$(printf '%s' "$field")" quickpack.lock || grep -q "^    $field:" quickpack.lock; then
        echo "legacy fixture still contains $field" >&2
        exit 1
    fi
done
cp quickpack.lock v1.lock
ln quickpack.lock lock-inode

# Inspection works on the populated v1 lock without rewriting it, while
# verification refuses legacy v1 digests fail-closed and names the refresh command.
"$qpk" tree > tree.out
grep -Fq 'migration -> fixture@1.0.0' tree.out
grep -Fq 'migration -> pinpkg@1.0.0' tree.out
reject "$qpk" verify
grep -q 'LegacyDigest' log
grep -q 'qpk lock' log
test quickpack.lock -ef lock-inode
cmp v1.lock quickpack.lock

# All install modes (plain, frozen, offline, named) refuse legacy v1 locks fail-closed
# and leave the lock untouched; only `qpk lock` migrates v1 to v2.
reject "$qpk" install
grep -q 'LegacyLockfile' log
grep -q 'migrate the v1 lock' log
test quickpack.lock -ef lock-inode
cmp v1.lock quickpack.lock

for mode in --frozen --offline; do
    reject "$qpk" install "$mode"
    grep -q 'LegacyLockfile' log
    grep -q 'migrate the v1 lock' log
    test quickpack.lock -ef lock-inode
    cmp v1.lock quickpack.lock
done

reject "$qpk" install pinpkg
grep -q 'LegacyLockfile' log
grep -q 'migrate the v1 lock' log
test quickpack.lock -ef lock-inode
cmp v1.lock quickpack.lock
reject "$qpk" verify
grep -q 'LegacyDigest' log
rm lock-inode

# Publish a newer compatible tag. `qpk lock` migrates the legacy v1 lock to v2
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
grep -q '^version: 2$' quickpack.lock
grep -Eq '^resolution: "[0-9a-f]{64}"$' quickpack.lock
grep -Eq '^    identity_sha256: [0-9a-f]{64}$' quickpack.lock
grep -Eq '^    request_sha256: [0-9a-f]{64}$' quickpack.lock
grep -Eq '^    sha256: "?sha256-tree-v2:[0-9a-f]{64}"?$' quickpack.lock
grep -Eq '^    source_sha256: "?sha256-tree-v2:[0-9a-f]{64}"?$' quickpack.lock
grep -Eq '^    prepared_sha256: "?sha256-tree-v2:[0-9a-f]{64}"?$' quickpack.lock
grep -Fq "commit: $newer_commit" quickpack.lock
cp quickpack.lock migrated.lock
ln quickpack.lock lock-inode
"$qpk" install --frozen --offline
test quickpack.lock -ef lock-inode
cmp migrated.lock quickpack.lock
"$qpk" verify > /dev/null 2>&1

# A named install of a fresh multi-root project emits an explicit partial v2
# lock. Locked modes report an incomplete resolution, not a legacy v1 lock.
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
grep -q '^version: 2$' quickpack.lock
grep -q '^resolution: null$' quickpack.lock
if grep -Eq '^resolution: "[0-9a-f]{64}"$' quickpack.lock || grep -q '^version: 1$' quickpack.lock; then
    echo "partial install did not emit a partial v2 lock" >&2
    exit 1
fi
cp quickpack.lock partial.lock
ln quickpack.lock lock-inode
for mode in --frozen --offline; do
    reject "$qpk" install "$mode"
    grep -q 'IncompleteResolution' log
    grep -q 'incomplete resolution' log
    if grep -q 'LegacyLockfile\|migrate the v1 lock' log; then
        echo "partial lock reported as legacy v1" >&2
        exit 1
    fi
    test quickpack.lock -ef lock-inode
    cmp partial.lock quickpack.lock
done
"$qpk" install
grep -q '^version: 2$' quickpack.lock
grep -Eq '^resolution: "[0-9a-f]{64}"$' quickpack.lock
"$qpk" install --frozen --offline
"$qpk" verify > /dev/null 2>&1
echo "v1 lock migration and partial-resolution checks passed"
