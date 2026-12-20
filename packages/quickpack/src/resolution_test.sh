#!/usr/bin/env bash
# Pass the absolute path to qpk. All fixtures are local.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../../.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset QPK_RECIPES
reject() {
    if "$@" >log 2>&1; then
        echo "unexpected success $*" >&2
        exit 1
    fi
}
lock_inode() {
    python3 -c 'import os; print(os.stat("quickpack.lock").st_ino)'
}
# Every reader of quickpack.lock must fail closed with its own distinct
# diagnostic instead of falling back to an empty lock or "unlocked".
reject_reader() {
    fragment=$1
    for cmd in licenses notices list verify scan; do
        reject "$qpk" "$cmd"
        grep -Fq "qpk $cmd: $fragment" log
        if grep -Eq '0 locked package\(s\)|, unlocked' log; then
            echo "reader $cmd fell back to an empty lock after a bad lock" >&2
            exit 1
        fi
    done
    git -C "$work/publish" reset -q --hard "$publish_base_sha"
    rm -rf "$work/publish/quickpack.lock"
    if [ -d quickpack.lock ]; then
        mkdir "$work/publish/quickpack.lock"
        printf 'dir-entry\n' > "$work/publish/quickpack.lock/entry"
    elif [ ! -r quickpack.lock ]; then
        ln -s /nonexistent/lock "$work/publish/quickpack.lock"
    else
        cp quickpack.lock "$work/publish/quickpack.lock"
    fi
    git -C "$work/publish" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add -A
    git -C "$work/publish" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm badlock
    (cd "$work/publish" && reject "$qpk" publish --check)
    mv "$work/publish/log" log
    if [ ! -d quickpack.lock ] && [ ! -r quickpack.lock ]; then
        # Git ODB cannot represent mode 000; a committed dangling-symlink lock fails closed too.
        grep -Eiq 'symlink|unreadable|cannot read' log
    else
        frag_pre=${fragment%%quickpack.lock*}
        frag_post=${fragment#*quickpack.lock}
        grep -Fq "qpk publish: $frag_pre" log
        grep -Fq "quickpack.lock$frag_post" log
    fi
    if grep -Fq 'package manifest(s) valid' log; then
        echo "publish fell back to an empty lock after a bad lock" >&2
        exit 1
    fi
    git -C "$work/publish" reset -q --hard "$publish_base_sha"
}
mkdir "$work/publish"
printf 'Apache License\nVersion 2.0, January 2004\n' > "$work/publish/LICENSE"
cat > "$work/publish/quickpack.yaml" <<'YAML'
package:
  name: publisher
  version: 0.1.0
  license: Apache-2.0
YAML
git -C "$work/publish" init -q -b main
git -C "$work/publish" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add -A
git -C "$work/publish" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm init
publish_base_sha=$(git -C "$work/publish" rev-parse HEAD)
for dir in a b; do
    mkdir "$work/$dir"
    cd "$work/$dir"
    mkdir upstream
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo fixture > upstream/data
    cat > quickpack.yaml <<'YAML'
package:
  name: demo
libs:
  fixture:
    source: path
    path: upstream
YAML
    reject "$qpk" install --offline
    test ! -e quickpack.lock
    reject "$qpk" verify
    grep -Fq "qpk verify: 'quickpack.lock' not found (run \`qpk install\` first)" log
    "$qpk" list >log 2>&1
    grep -Fq ', unlocked' log
    printf 'version: 1\npackages: {}\n' > quickpack.lock
    reject "$qpk" install --frozen
    reject "$qpk" install
    "$qpk" lock
    cp quickpack.lock original
    "$qpk" tree > tree.out
    grep -Fq '[local snapshot]' tree.out
    if [ "$(id -u)" != 0 ]; then
        chmod 000 quickpack.lock
        for mode in install update; do
            reject "$qpk" "$mode"
            grep -q 'cannot read quickpack.lock' log
        done
        reject "$qpk" install --frozen
        grep -q 'cannot read quickpack.lock' log
        inode=$(lock_inode)
        reject_reader 'cannot read quickpack.lock (unreadable: '
        test "$(lock_inode)" = "$inode"
        chmod 600 quickpack.lock
        cmp original quickpack.lock
    fi
    mv quickpack.lock saved
    mkdir quickpack.lock
    reject "$qpk" install
    test -d quickpack.lock
    reject_reader 'cannot read quickpack.lock (is a directory'
    test -d quickpack.lock
    rmdir quickpack.lock
    mv saved quickpack.lock
    cmp original quickpack.lock
    "$qpk" install --offline --frozen
    reject "$qpk" install --frozen --allow-builds
    reject "$qpk" update --offline
    reject "$qpk" update --frozen
    reject "$qpk" install --frozen fixture
    reject "$qpk" install --offline path:upstream
    reject "$qpk" install --frozen --no-build --allow-builds
    cp quickpack.yaml project
    sed 's/name: demo/name: changed/' project > quickpack.yaml
    reject "$qpk" install --frozen
    mv project quickpack.yaml
    cmp original quickpack.lock
    mv .quickpack/libs/fixture missing
    reject "$qpk" install --offline --frozen
    test ! -e .quickpack/libs/fixture
    reject "$qpk" install --offline
    grep 'sha256=.*demo -> fixture' log
    cmp original quickpack.lock
    # A different staged tree must never replace the live generation.
    echo live > .quickpack/sentinel
    echo drift > upstream/data
    reject "$qpk" install --frozen
    test ! -e .quickpack/libs/fixture
    test "$(cat .quickpack/sentinel)" = live
    cmp original quickpack.lock
    echo fixture > upstream/data
    mv .quickpack old-store
    mv .qpk-history old-history
    # Fresh CI workspace with only the project, sources and portable lock.
    ln quickpack.lock lock-inode
    "$qpk" install --frozen
    test quickpack.lock -ef lock-inode
    cmp upstream/data .quickpack/libs/fixture/data
    cmp original quickpack.lock
    "$qpk" install --offline
    echo tampered > .quickpack/libs/fixture/data
    reject "$qpk" install --frozen
    test "$(cat .quickpack/libs/fixture/data)" = tampered
    cmp original quickpack.lock
    printf 'version: 99\npackages: {}\n' > quickpack.lock
    reject "$qpk" install
    grep '^version: 99$' quickpack.lock
    cp quickpack.lock version99
    inode=$(lock_inode)
    reject_reader 'malformed quickpack.lock (InvalidLockfile)'
    test "$(lock_inode)" = "$inode"
    cmp version99 quickpack.lock
    printf 'version: 2\nresolution: "truncated\n' > quickpack.lock
    reject "$qpk" install
    inode=$(lock_inode)
    reject_reader 'malformed quickpack.lock (UnterminatedString)'
    test "$(lock_inode)" = "$inode"
    grep -Fx 'resolution: "truncated' quickpack.lock
done
cmp "$work/a/original" "$work/b/original"

# Reordering deps, scripts, entrypoints, endpoints: and files: must produce
# byte-identical locks, including the resolution fingerprint.
mkdir "$work/order"
for variant in first second; do
    dir=$work/order/$variant
    mkdir -p "$dir/upstream/files"
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$dir/upstream/LICENSE"
    echo demo > "$dir/upstream/data"
    echo beta > "$dir/upstream/files/beta.txt"
    echo alpha > "$dir/upstream/files/alpha.txt"
    cd "$dir"
    if [ "$variant" = first ]; then
        cat > quickpack.yaml <<'YAML'
package:
  name: canonical
  version: 0.1.0
scripts:
  zeta: "echo z"
  alpha: "echo a"
entrypoints:
  zeta:
    library: libdemo.dylib
    symbol: init_zeta
  alpha:
    library: libdemo.dylib
    symbol: init_alpha
libs:
  zeta:
    source: path
    path: upstream
    endpoints:
      - metal
      - cpu
  alpha:
    source: path
    path: upstream
    files:
      - files/beta.txt
      - files/alpha.txt
kernels:
  selected:
    source: path
    path: upstream
    endpoints: [metal, cpu]
    entrypoints:
      metal:
        library: libsel.dylib
        symbol: init_metal
      default:
        library: libsel.dylib
        symbol: init_default
YAML
    else
        cat > quickpack.yaml <<'YAML'
package:
  name: canonical
  version: 0.1.0
kernels:
  selected:
    source: path
    path: upstream
    endpoints: [cpu, metal]
    entrypoints:
      default:
        library: libsel.dylib
        symbol: init_default
      metal:
        library: libsel.dylib
        symbol: init_metal
libs:
  alpha:
    source: path
    path: upstream
    files: [files/alpha.txt, files/beta.txt]
  zeta:
    source: path
    path: upstream
    endpoints: [cpu, metal]
scripts:
  alpha: "echo a"
  zeta: "echo z"
entrypoints:
  alpha:
    library: libdemo.dylib
    symbol: init_alpha
  zeta:
    library: libdemo.dylib
    symbol: init_zeta
YAML
    fi
    "$qpk" install
done
cmp "$work/order/first/quickpack.lock" "$work/order/second/quickpack.lock"

# Relocating a relative-path workspace preserves lock bytes and inode under
# frozen offline replay from the copied store.
mkdir -p "$work/relocated/nested"
cp -R "$work/order/first" "$work/relocated/nested/project"
cd "$work/relocated/nested/project"
ln quickpack.lock lock-inode
"$qpk" install --frozen --offline
test quickpack.lock -ef lock-inode
cmp "$work/order/first/quickpack.lock" quickpack.lock
"$qpk" verify

# Removing a locked patch file reports its digest and chain instead of IoFailed.
mkdir "$work/patched"
cd "$work/patched"
mkdir upstream
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo original > upstream/data
echo replacement > replacement
cat > quickpack.yaml <<'YAML'
package:
  name: patchapp
libs:
  patched:
    source: path
    path: upstream
    patches:
      - replace: data
        path: replacement
YAML
"$qpk" install
cp quickpack.lock original
patch_sha=$(grep -A1 '^          - path: replacement$' original | sed -n 's/^            sha256: //p' | tr -d '"')
test -n "$patch_sha"
rm replacement
reject "$qpk" install --offline --frozen
grep -Eq "sha256=$patch_sha for patchapp -> patched$" log
if grep -Eq '^error: IoFailed$' log; then
    echo "missing patch reported generic IoFailed" >&2
    exit 1
fi
cmp original quickpack.lock
test "$(cat .quickpack/libs/patched/data)" = replacement

# A lock written before unordered manifest lists were canonicalized must
# replay unchanged: same declaration order in the manifest, legacy resolution
# and derived digests in the lock, frozen install keeps bytes and inode.
mkdir -p "$work/legacy/upstream/files"
cd "$work/legacy"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo beta > upstream/files/beta.txt
echo alpha > upstream/files/alpha.txt
cat > quickpack.yaml <<'YAML'
package:
  name: legacyorder
  version: 0.1.0
libs:
  fixture:
    source: path
    path: upstream
    endpoints:
      - metal
      - cpu
    files:
      - files/beta.txt
      - files/alpha.txt
YAML
"$qpk" install --endpoint cpu --device apple-m1
cp quickpack.lock canonical.lock
python3 - <<'PY'
import hashlib, pathlib, re, struct

lock_path = pathlib.Path("quickpack.lock")
text = lock_path.read_bytes().decode("ascii")
endpoints = ["metal", "cpu"]
files = ["files/beta.txt", "files/alpha.txt"]

def manifest_bytes(name, version, sort_lists):
    eps = sorted(endpoints) if sort_lists else endpoints
    fls = sorted(files) if sort_lists else files
    out = "schema: 1\npackage:\n  name: %s\n  version: %s\n" % (name, version)
    out += "\nlibs:\n"
    out += "  fixture:\n    source: path\n    path: upstream\n"
    out += "    endpoints:\n"
    for ep in eps:
        out += "      - %s\n" % ep
    out += "    files:\n"
    for f in fls:
        out += "      - %s\n" % f
    return out.encode()

def identity_bytes(sort_lists):
    fls = sorted(files) if sort_lists else files
    out = "schema: 1\npackage:\n  name: fixture\n  version: fixture\n"
    out += "\nlibs:\n"
    out += "  fixture:\n    source: path\n    path: upstream\n"
    out += "    files:\n"
    for f in fls:
        out += "      - %s\n" % f
    return out.encode()

sec_m = re.search(r'^  ([^:\n]+):\n', text, flags=re.M)
assert sec_m, text
sec_key = sec_m.group(1).strip().strip('"').encode()

def fingerprint(project, packages):
    h = hashlib.sha256()
    recipes = hashlib.sha256(b"").digest()
    for field in (b"qpk-resolution-v4", project, sec_key, b"no-build", recipes, packages):
        h.update(struct.pack("<Q", len(field)))
        h.update(field)
    return h.hexdigest()

def lock_graph(lock_text):
    m = re.search(r'^    packages:\n((?:      .*\n)+)', lock_text, flags=re.M)
    assert m, lock_text
    return ("packages:\n" + "\n".join(line[4:] for line in m.group(1).splitlines()) + "\n").encode()

def line_digest(key):
    vals = re.findall(r"^            %s: ([0-9a-f]{64})$" % key, text, re.M)
    assert len(vals) == 1, (key, vals)
    return vals[0]

resolutions = re.findall(r'^    resolution: "([0-9a-f]{64})"$', text, re.M)
assert len(resolutions) == 1
canonical_res = resolutions[0]
canonical_request = line_digest("request_sha256")

empty_graph = b"packages: {}\n"
assert fingerprint(manifest_bytes("legacyorder", "0.1.0", True), lock_graph(text)) == canonical_res
assert fingerprint(manifest_bytes("fixture", "fixture", True), empty_graph) == canonical_request

legacy_request = fingerprint(manifest_bytes("fixture", "fixture", False), empty_graph)
assert legacy_request != canonical_request

def replace_digest(lock_text, key, old, new):
    pattern = re.compile(r"^(            %s: )%s$" % (key, old), re.M)
    replaced, n = pattern.subn(lambda m: m.group(1) + new, lock_text, count=1)
    assert n == 1, key
    return replaced

body = replace_digest(text, "request_sha256", canonical_request, legacy_request)
legacy_res = fingerprint(manifest_bytes("legacyorder", "0.1.0", False), lock_graph(body))
assert legacy_res != canonical_res
legacy_lock, n = re.subn(r'^    resolution: "[0-9a-f]{64}"$', lambda m: '    resolution: "%s"' % legacy_res, body, count=1, flags=re.M)
assert n == 1
lock_path.write_bytes(legacy_lock.encode("ascii"))
PY
if cmp -s canonical.lock quickpack.lock; then
    echo "legacy fixture did not change the lock" >&2
    exit 1
fi
cp quickpack.lock legacy.lock
ln quickpack.lock lock-inode
"$qpk" install --frozen --endpoint cpu --device apple-m1
test quickpack.lock -ef lock-inode
cmp legacy.lock quickpack.lock
"$qpk" install --frozen --offline --endpoint cpu --device apple-m1
test quickpack.lock -ef lock-inode
cmp legacy.lock quickpack.lock
# Cold frozen replay from sources rebuilds the same legacy lock bytes.
mv .quickpack old-store
mv .qpk-history old-history
"$qpk" install --frozen --endpoint cpu --device apple-m1
test quickpack.lock -ef lock-inode
cmp legacy.lock quickpack.lock
"$qpk" verify --endpoint cpu --device apple-m1

# R22: empty or missing lock must fail `qpk verify`, and `--device`/`--endpoint` must be enforced.
mkdir "$work/verify_gates"
cd "$work/verify_gates"
reject "$qpk" verify
printf 'version: 4\nsections: {}\n' > quickpack.lock
reject "$qpk" verify
if grep -Fq "all 0 package(s) verified" log; then
    echo "empty lockfile reported 0 packages verified" >&2
    exit 1
fi
reject "$qpk" verify --device apple-m5
if grep -Fq "all 0 package(s) verified" log; then
    echo "empty lockfile with --device reported 0 packages verified" >&2
    exit 1
fi

mkdir upstream
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo payload > upstream/data
cat > quickpack.yaml <<'YAML'
package:
  name: vgate
  version: 0.1.0
libs:
  fixture:
    source: path
    path: upstream
YAML
rm quickpack.lock
"$qpk" install --endpoint cpu --device apple-m4
"$qpk" verify --endpoint cpu --device apple-m4
reject "$qpk" verify --endpoint metal
grep -q ResolutionDrift log

# R23: nested .git, planted symlink, and mode change inside installed package fail verify and frozen preflight.
mkdir -p .quickpack/libs/fixture/vendor/.git/hooks
printf '#!/bin/sh\necho tampered\n' > .quickpack/libs/fixture/vendor/.git/hooks/post-checkout
reject "$qpk" verify --endpoint cpu --device apple-m4
reject "$qpk" install --frozen --offline --endpoint cpu --device apple-m4
rm -rf .quickpack/libs/fixture/vendor
"$qpk" verify --endpoint cpu --device apple-m4

mkdir -p .quickpack/libs/fixture/lib
ln -s /tmp/evil.dylib .quickpack/libs/fixture/lib/libx.dylib
reject "$qpk" verify --endpoint cpu --device apple-m4
reject "$qpk" install --frozen --offline --endpoint cpu --device apple-m4
rm -rf .quickpack/libs/fixture/lib
"$qpk" verify --endpoint cpu --device apple-m4

chmod +x .quickpack/libs/fixture/data
reject "$qpk" verify --endpoint cpu --device apple-m4
reject "$qpk" install --frozen --offline --endpoint cpu --device apple-m4
chmod -x .quickpack/libs/fixture/data
"$qpk" verify --endpoint cpu --device apple-m4

# R23: versioned digest algorithm — unknown algorithm and legacy bare v1 digest fail closed.
cp quickpack.lock valid.lock
sed 's/sha256-tree-v2:/sha256-tree-v9:/g' valid.lock > quickpack.lock
reject "$qpk" verify --endpoint cpu --device apple-m4
grep -q UnsupportedDigestAlgorithm log
grep -Fq 'rm quickpack.lock && qpk lock' log
rm quickpack.lock && "$qpk" lock --endpoint cpu --device apple-m4
"$qpk" verify --endpoint cpu --device apple-m4
sed 's/sha256-tree-v2://g' valid.lock > quickpack.lock
reject "$qpk" verify --endpoint cpu --device apple-m4
grep -q LegacyDigest log
grep -q 'qpk lock' log
cp valid.lock quickpack.lock
"$qpk" verify --endpoint cpu --device apple-m4

# P11: resolving commands refuse --allow-builds; inline moving-ref shorthand on install fails closed.
reject "$qpk" lock --allow-builds --endpoint cpu --device apple-m4
reject "$qpk" update --allow-builds --endpoint cpu --device apple-m4
reject "$qpk" add github:fixture/moving@main --allow-builds
reject "$qpk" install github:fixture/moving@main --endpoint cpu --device apple-m4
grep -q UnboundEdge log
"$qpk" verify --endpoint cpu --device apple-m4

# #412, #413, #439: shared resolution-fingerprint owner across verify, run, and install --frozen,
# env-only QPK_RECIPES/QPK_DEVICE_FILE/QPK_DEVICE enforcement in verify, and order-independent recipe hashing.
mkdir "$work/fp_owner"
cd "$work/fp_owner"
mkdir -p upstream profiles recipes
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo payload > upstream/data
cat > profiles/dev-a.yaml <<'YAML'
schema_version: 1
device_id: dev-a
vendor: apple
endpoints: [cpu, metal]
features: [feat_a]
YAML
cat > profiles/dev-b.yaml <<'YAML'
schema_version: 1
device_id: dev-b
vendor: nvidia
os: linux
arch: x86_64
endpoints: [cpu]
features: [feat_a]
YAML
cat > recipes/base.yaml <<'YAML'
schema: 1
recipe:
  name: base
  version: 1
target:
  endpoint: cpu
env:
  BASE_FLAG: "1"
YAML
cat > recipes/child.yaml <<'YAML'
schema: 1
recipe:
  name: child
  version: 1
  fallback: base
target:
  endpoint: cpu
  features: [feat_a]
env:
  CHILD_FLAG: "1"
YAML
cat > quickpack.yaml <<'YAML'
package:
  name: fpowner
  version: 0.1.0
scripts:
  probe: 'echo RAN > ran.marker'
libs:
  fixture:
    source: path
    path: upstream
YAML

"$qpk" install --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/base.yaml --recipe recipes/child.yaml

# #439: reordered CLI / env recipes for the same sealed chain must match in verify, install --frozen, and run.
"$qpk" verify --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/child.yaml --recipe recipes/base.yaml
"$qpk" install --frozen --no-build --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/child.yaml --recipe recipes/base.yaml
QPK_RECIPES="recipes/child.yaml:recipes/base.yaml" "$qpk" verify --endpoint cpu --device profiles/dev-a.yaml
rm -f ran.marker
"$qpk" run --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/child.yaml --recipe recipes/base.yaml probe
test -f ran.marker
rm -f ran.marker
QUICKSILVER_ENDPOINT="cpu" QPK_DEVICE_FILE="profiles/dev-a.yaml" QPK_RECIPES="recipes/child.yaml:recipes/base.yaml" "$qpk" probe
test -f ran.marker

# #412: env-only QPK_RECIPES / QPK_DEVICE_FILE / QUICKSILVER_ENDPOINT (no CLI flags) must be enforced by verify.
QPK_DEVICE_FILE="profiles/dev-a.yaml" QPK_RECIPES="recipes/child.yaml:recipes/base.yaml" "$qpk" verify
reject env QPK_RECIPES="recipes/base.yaml" "$qpk" verify
grep -q ResolutionDrift log
reject env QPK_DEVICE_FILE="profiles/dev-b.yaml" QPK_RECIPES="recipes/base.yaml:recipes/child.yaml" "$qpk" verify
grep -q ResolutionDrift log
reject env QPK_DEVICE="apple-m5" "$qpk" verify
grep -q ResolutionDrift log
reject env QUICKSILVER_ENDPOINT="metal" QPK_DEVICE_FILE="profiles/dev-a.yaml" "$qpk" verify
grep -q ResolutionDrift log

# #413: qpk run and qpk <script> must refuse resolution drift before running any script.
rm -f ran.marker
reject "$qpk" run --endpoint cpu --device profiles/dev-b.yaml --recipe recipes/base.yaml --recipe recipes/child.yaml probe
grep -q ResolutionDrift log
test ! -e ran.marker
reject "$qpk" run --endpoint cpu --device profiles/dev-a.yaml --recipe recipes/base.yaml probe
grep -q ResolutionDrift log
test ! -e ran.marker
reject "$qpk" probe
grep -q ResolutionDrift log
test ! -e ran.marker
