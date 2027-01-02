#!/usr/bin/env bash
# Pass the absolute path to qpk. All fixtures are local.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../../.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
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
    grep -Fq 'qpk install: --frozen installs exactly what quickpack.lock has and takes no package names' log
    reject "$qpk" install --offline path:upstream
    grep -Fq 'qpk install: --offline installs exactly what quickpack.lock has and takes no package names' log
    reject "$qpk" install --frozen --no-build --allow-builds
    cp quickpack.yaml project
    sed 's/name: demo/name: changed/' project > quickpack.yaml
    reject "$qpk" install --frozen
    mv project quickpack.yaml
    cmp original quickpack.lock
    mv .quickpack/libs/fixture missing
    # #1398: with the per-user shared store populated, --offline restores from it.
    "$qpk" install --offline --frozen
    test -d .quickpack/libs/fixture
    rm -rf .quickpack/libs/fixture
    # Once the shared store is cleared (or bypassed via --local), --offline fails with StoreMiss.
    "$qpk" store gc --all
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
    # A package folder that the lock does not name (#2078). A plain install removes it.
    mkdir .quickpack/libs/stray
    for args in 'install --frozen' 'install --offline' verify; do
        # shellcheck disable=SC2086
        reject "$qpk" $args
        grep -Fq "unexpected store entry 'libs/stray' outside locked section" log
        grep -Fq ".quickpack holds files that the lock does not name; run \`qpk install\`" log
    done
    "$qpk" install
    test ! -e .quickpack/libs/stray
    "$qpk" install --frozen
    cmp original quickpack.lock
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

# A lock that cannot be read: the message names the line, the key and the package, and says what to do (#2076).
lock_says() {
    for cmd in install lock verify; do
        reject "$qpk" "$cmd"
        grep -Fq "qpk $cmd: malformed quickpack.lock ($1" log || { echo "qpk $cmd does not say: $1" >&2; cat log >&2; exit 1; }
    done
}
remedy="; restore an earlier version of the file, or remove it and run \`qpk lock\`, which selects all versions again"
line_of() { grep -n "$1" quickpack.lock | head -n 1 | cut -d: -f1; }
sed 's/^\( *\)resolved:/\1resolvd:/' original > quickpack.lock
lock_says "InvalidLockfile): line $(line_of resolvd:), key 'resolvd', package 'fixture': unknown key$remedy"
sed 's/^\( *\)kind: .*/\1kind: nonsense/' original > quickpack.lock
lock_says "InvalidLockfile): line $(line_of nonsense), key 'kind', package 'fixture': this value is not allowed$remedy"
{ head -n 2 original; echo '<<<<<<< HEAD'; tail -n +3 original; } > quickpack.lock
lock_says "InvalidYaml): line 3 is a conflict marker of Git; resolve the conflict and try again"
printf 'version: 99\npackages: {}\n' > quickpack.lock
reject "$qpk" lock
grep -Fxq 'qpk lock: malformed quickpack.lock (InvalidLockfile)' log
cp original quickpack.lock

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
qs_run_python_block python3 - <<'PY'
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
    for field in (b"qpk-resolution-v5", project, sec_key, b"no-build", recipes, packages):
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
printf 'version: 5\nsections: {}\n' > quickpack.lock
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
reject "$qpk" verify --endpoint metal --device apple-m4
grep -q NoSectionForBackend log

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
# The lock that the remedy names is for the target of the command (#2090).
grep -Fq "this qpk does not know this kind of digest; if a newer qpk wrote it, update qpk; restore an earlier version of the file, or remove it and run \`qpk lock --endpoint cpu --device apple-m4\`, which selects all versions again" log
rm quickpack.lock && "$qpk" lock --endpoint cpu --device apple-m4
"$qpk" verify --endpoint cpu --device apple-m4
sed 's/sha256-tree-v2://g' valid.lock > quickpack.lock
reject "$qpk" verify --endpoint cpu --device apple-m4
grep -q LegacyDigest log
grep -q 'qpk lock' log
cp valid.lock quickpack.lock
"$qpk" verify --endpoint cpu --device apple-m4

# P11: resolving commands refuse --allow-builds; a plain install refuses a branch that is not in the lock.
reject "$qpk" lock --allow-builds --endpoint cpu --device apple-m4
reject "$qpk" update --allow-builds --endpoint cpu --device apple-m4
reject "$qpk" add github:fixture/moving@main --allow-builds
cp quickpack.yaml declared.yaml
printf '  moving:\n    source: github\n    repo: fixture/moving\n    rev: main\n' >> quickpack.yaml
reject "$qpk" install --endpoint cpu --device apple-m4
grep -q UnboundEdge log || { echo "expected UnboundEdge before any download, got:" >&2; cat log >&2; exit 1; }
mv declared.yaml quickpack.yaml
"$qpk" verify --endpoint cpu --device apple-m4

# #412, #413: shared resolution-fingerprint owner across verify, run, and install --frozen,
# and env-only QPK_DEVICE / QUICKSILVER_ENDPOINT enforcement in verify and run.
mkdir "$work/fp_owner"
cd "$work/fp_owner"
mkdir -p upstream profiles
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo payload > upstream/data
cat > profiles/dev-a.yaml <<'YAML'
schema_version: 1
device_id: dev-a
vendor: apple
os: macos
arch: arm64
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

"$qpk" install --endpoint cpu --device profiles/dev-a.yaml

"$qpk" verify --endpoint cpu --device profiles/dev-a.yaml
"$qpk" install --frozen --no-build --endpoint cpu --device profiles/dev-a.yaml
rm -f ran.marker
"$qpk" run --endpoint cpu --device profiles/dev-a.yaml probe
test -f ran.marker
rm -f ran.marker
QUICKSILVER_ENDPOINT="cpu" QPK_DEVICE="profiles/dev-a.yaml" "$qpk" probe
test -f ran.marker

# #412/#953: env-only QPK_DEVICE / QUICKSILVER_ENDPOINT (no CLI flags) must be enforced by verify.
QPK_DEVICE="profiles/dev-a.yaml" "$qpk" verify
reject env QPK_DEVICE="profiles/dev-b.yaml" "$qpk" verify
grep -q NoSectionForBackend log
reject env QPK_DEVICE="apple-m5" "$qpk" verify
grep -q NoSectionForBackend log
reject env QUICKSILVER_ENDPOINT="metal" QPK_DEVICE="profiles/dev-a.yaml" "$qpk" verify
grep -q NoSectionForBackend log

# #413/#953: qpk run and qpk <script> must refuse missing section for triple before running any script.
rm -f ran.marker
reject "$qpk" run --endpoint cpu --device profiles/dev-b.yaml probe
grep -q NoSectionForBackend log
test ! -e ran.marker
reject env QUICKSILVER_ENDPOINT="metal" QPK_DEVICE="profiles/dev-a.yaml" "$qpk" probe
grep -q NoSectionForBackend log
test ! -e ran.marker

# ── lockreader-class matrix: all 14 lock-reading commands x all 9 inputs + R18 recovery ──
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

check_lock_err() {
    case_label=$1
    want_err=$2
    want_prefix=$3
    want_frag=$4
    shift 4
    REJECT_FAST_CASE="$case_label" reject_fast "$@"
    if grep -Fq "$want_err" log; then
        :
    else
        echo "FAIL [$case_label]: missing error $want_err" >&2
        cat log >&2
        exit 1
    fi
    if grep -Fq "$want_prefix" log; then
        :
    else
        echo "FAIL [$case_label]: missing command prefix '$want_prefix'" >&2
        cat log >&2
        exit 1
    fi
    if grep -Fq "$want_frag" log; then
        :
    else
        echo "FAIL [$case_label]: missing diagnostic '$want_frag'" >&2
        cat log >&2
        exit 1
    fi
}

mkdir -p "$work/lrmatrix/upstream" "$work/lrmatrix/pub"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/lrmatrix/upstream/LICENSE"
printf 'payload\n' > "$work/lrmatrix/upstream/data"
cat > "$work/lrmatrix/quickpack.yaml" <<'YAML'
package:
  name: lrmatrix
  version: 0.1.0
  license: MIT
scripts:
  probe: "echo RAN-PROBE"
libs:
  fixture:
    source: path
    path: upstream
YAML
cd "$work/lrmatrix"
"$qpk" install --endpoint cpu --device apple-m4
cp quickpack.yaml good.yaml
cp quickpack.lock good.lock

# Build a genuine version-1 lock carrying a v2-format digest (sha256-tree-v2:...) so
# refusal MUST come from the reader's legacy version gate, not LegacyDigest.
qs_run_python_block python3 - <<'PY'
import pathlib, re
text = pathlib.Path("good.lock").read_text("ascii")
m = re.search(r"^    packages:\n((?:      .*\n)+)", text, flags=re.M)
assert m, text
pkgs = "\n".join(line[4:] for line in m.group(1).splitlines()) + "\n"
pkgs = re.sub(r"^    (?:base_identity_sha256|source_sha256): .*\n", "", pkgs, flags=re.M)
pkgs = re.sub(r"^    prepared_sha256: ", "    sha256: ", pkgs, flags=re.M)
pkgs = re.sub(r"^    edges:\n(?:      .*\n)+", "    required_by:\n      - lrmatrix\n", pkgs, flags=re.M)
pathlib.Path("v1_v2entries.lock").write_text("version: 1\npackages:\n" + pkgs, "ascii")
PY

# Separate git worktree for `qpk publish --check` matrix rows.
printf 'Apache License\nVersion 2.0, January 2004\n' > "$work/lrmatrix/pub/LICENSE"
cat > "$work/lrmatrix/pub/quickpack.yaml" <<'YAML'
package:
  name: lrpub
  version: 0.1.0
  license: Apache-2.0
YAML
git -C "$work/lrmatrix/pub" init -q -b main
git -C "$work/lrmatrix/pub" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add -A
git -C "$work/lrmatrix/pub" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm init
lrmatrix_pub_base=$(git -C "$work/lrmatrix/pub" rev-parse HEAD)

run_publish_matrix_case() {
    case_kind=$1
    want_err=$2
    want_frag=$3
    git -C "$work/lrmatrix/pub" reset -q --hard "$lrmatrix_pub_base"
    rm -rf "$work/lrmatrix/pub/quickpack.lock"
    case "$case_kind" in
        missing)
            (cd "$work/lrmatrix/pub" && "$qpk" publish --check >log 2>&1)
            return
            ;;
        directory)
            mkdir "$work/lrmatrix/pub/quickpack.lock"
            printf 'dir-entry\n' > "$work/lrmatrix/pub/quickpack.lock/entry"
            ;;
        dangling_symlink|chmod_000)
            ln -s /nonexistent/lock "$work/lrmatrix/pub/quickpack.lock"
            ;;
        oversize)
            cp "$work/lrmatrix/oversize.lock" "$work/lrmatrix/pub/quickpack.lock"
            ;;
        version_99)
            printf 'version: 99\npackages: {}\n' > "$work/lrmatrix/pub/quickpack.lock"
            ;;
        unterminated)
            printf 'version: 2\nresolution: "truncated\n' > "$work/lrmatrix/pub/quickpack.lock"
            ;;
        v1_v2entries)
            cp "$work/lrmatrix/v1_v2entries.lock" "$work/lrmatrix/pub/quickpack.lock"
            ;;
    esac
    git -C "$work/lrmatrix/pub" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture add -A
    git -C "$work/lrmatrix/pub" -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture commit -qm "case-$case_kind"
    (cd "$work/lrmatrix/pub" && REJECT_FAST_CASE="publish:$case_kind" reject_fast "$qpk" publish --check)
    mv "$work/lrmatrix/pub/log" log
    if [ "$case_kind" = dangling_symlink ] || [ "$case_kind" = chmod_000 ]; then
        if grep -Eiq 'symlink|unreadable|cannot read' log; then
            :
        else
            echo "FAIL [publish:$case_kind]: missing symlink/unreadable diagnostic" >&2
            cat log >&2
            exit 1
        fi
    else
        frag_pre=${want_frag%%quickpack.lock*}
        frag_post=${want_frag#*quickpack.lock}
        if grep -Fq "$want_err" log && grep -Fq "qpk publish: $frag_pre" log && grep -Fq "quickpack.lock$frag_post" log; then
            :
        else
            echo "FAIL [publish:$case_kind]: expected $want_err + qpk publish: $frag_pre ... quickpack.lock$frag_post" >&2
            cat log >&2
            exit 1
        fi
        if [ "$case_kind" = v1_v2entries ]; then
            if grep -Fq "migrate the v1 lock" log && grep -Fq "qpk lock" log; then
                :
            else
                echo "FAIL [publish:v1_v2entries]: missing migration hint" >&2
                cat log >&2
                exit 1
            fi
        fi
    fi
    git -C "$work/lrmatrix/pub" reset -q --hard "$lrmatrix_pub_base"
}

# Pre-build a 4 MiB + 1 byte file (valid UTF-8 text so publish paranoid scan does not fail on NULs).
qs_run_python_block python3 - <<'PY'
import pathlib
pathlib.Path("oversize.lock").write_bytes(b"# " + b"a" * (4 * 1024 * 1024 - 1))
assert pathlib.Path("oversize.lock").stat().st_size == 4 * 1024 * 1024 + 1
PY

# 1. Input: missing lock (each command's declared missing-lock policy).
rm -f quickpack.lock
"$qpk" list >log 2>&1
grep -Fq ", unlocked" log
"$qpk" licenses >log 2>&1
grep -Fq "0 locked package(s)" log
"$qpk" notices >log 2>&1
"$qpk" tree >log 2>&1
test ! -s log
REJECT_FAST_CASE="why:missing" reject_fast "$qpk" why fixture
grep -Fq "UnknownDependency" log
REJECT_FAST_CASE="path:missing" reject_fast "$qpk" path fixture
grep -Fq "UnknownDependency" log
"$qpk" scan .quickpack >log 2>&1
grep -Fq "no lockfile" log
"$qpk" run --endpoint cpu --device apple-m4 probe >log 2>&1
grep -Fq "RAN-PROBE" log
check_lock_err "verify:missing" "LockfileNotFound" "qpk verify: " "'quickpack.lock' not found (run" "$qpk" verify
check_lock_err "patch-edit:missing" "LockfileNotFound" "qpk patch edit: " "(install the dependency first)" "$qpk" patch edit fixture data
check_lock_err "install-frozen:missing" "LockfileNotFound" "qpk install: " "'quickpack.lock' not found" "$qpk" install --frozen --endpoint cpu --device apple-m4
run_publish_matrix_case missing "" ""
"$qpk" remove fixture >log 2>&1
cp good.yaml quickpack.yaml
"$qpk" install --endpoint cpu --device apple-m4 >log 2>&1
cp good.lock quickpack.lock

# Helper: run all 13 local commands + publish against one non-missing bad lock input.
run_bad_input_matrix() {
    kind=$1
    want_err=$2
    want_frag=$3
    for spec in \
        "list|qpk list: |list" \
        "licenses|qpk licenses: |licenses" \
        "notices|qpk notices: |notices" \
        "verify|qpk verify: |verify" \
        "scan|qpk scan: |scan .quickpack" \
        "run|qpk run: |run --endpoint cpu --device apple-m4 probe" \
        "remove|qpk remove: |remove fixture" \
        "tree|qpk tree: |tree" \
        "why|qpk why: |why fixture" \
        "path|qpk path: |path fixture" \
        "patch-edit|qpk patch edit: |patch edit fixture data" \
        "install|qpk install: |install --endpoint cpu --device apple-m4" \
        "install-frozen|qpk install: |install --frozen --endpoint cpu --device apple-m4"; do
        IFS='|' read -r label prefix args_str <<< "$spec"
        # shellcheck disable=SC2086
        check_lock_err "$label:$kind" "$want_err" "$prefix" "$want_frag" "$qpk" $args_str
    done
    if [ "$kind" != fifo ]; then
        run_publish_matrix_case "$kind" "$want_err" "$want_frag"
    fi
}

# 2. Input: directory
rm -rf quickpack.lock
mkdir quickpack.lock
run_bad_input_matrix directory LockfileIsDirectory "cannot read quickpack.lock (is a directory, expected a lockfile)"
rmdir quickpack.lock

# 3. Input: FIFO
mkfifo quickpack.lock
run_bad_input_matrix fifo LockfileUnreadable "cannot read quickpack.lock (unreadable: unexpected file type)"
rm -f quickpack.lock

# 4. Input: dangling symlink
ln -s /nonexistent/lock quickpack.lock
run_bad_input_matrix dangling_symlink LockfileUnreadable "cannot read quickpack.lock (unreadable: IsSymlink)"
rm -f quickpack.lock

# 5. Input: chmod 000
if [ "$(id -u)" != 0 ]; then
    cp good.lock quickpack.lock
    chmod 000 quickpack.lock
    run_bad_input_matrix chmod_000 LockfileUnreadable "cannot read quickpack.lock (unreadable: AccessDenied)"
    chmod 644 quickpack.lock
    rm -f quickpack.lock
fi

# 6. Input: 4 MiB + 1 byte
cp oversize.lock quickpack.lock
run_bad_input_matrix oversize LockfileUnreadable "cannot read quickpack.lock (unreadable: TooLarge)"
rm -f quickpack.lock

# 7. Input: version: 99
printf 'version: 99\npackages: {}\n' > quickpack.lock
run_bad_input_matrix version_99 LockfileMalformed "malformed quickpack.lock (InvalidLockfile)"

# 8. Input: unterminated string
printf 'version: 2\nresolution: "truncated\n' > quickpack.lock
run_bad_input_matrix unterminated LockfileMalformed "malformed quickpack.lock (UnterminatedString)"

# 9. Input: version: 1 with v2 entries
cp v1_v2entries.lock quickpack.lock
for spec in \
    "verify|qpk verify: |verify" \
    "scan|qpk scan: |scan .quickpack" \
    "run|qpk run: |run --endpoint cpu --device apple-m4 probe" \
    "remove|qpk remove: |remove fixture" \
    "patch-edit|qpk patch edit: |patch edit fixture data" \
    "install|qpk install: |install --endpoint cpu --device apple-m4" \
    "install-frozen|qpk install: |install --frozen --endpoint cpu --device apple-m4"; do
    IFS='|' read -r label prefix args_str <<< "$spec"
    # shellcheck disable=SC2086
    check_lock_err "$label:v1_v2entries" LegacyLockfile "$prefix" "quickpack.lock" "$qpk" $args_str
    if grep -Fq "migrate the v1 lock" log && grep -Fq "qpk lock" log; then
        :
    else
        echo "FAIL [$label:v1_v2entries]: missing v1 migration hint" >&2
        cat log >&2
        exit 1
    fi
done
run_publish_matrix_case v1_v2entries LegacyLockfile "quickpack.lock"
# Read-only inspection commands still allow version: 1 locks.
"$qpk" list >log 2>&1
"$qpk" licenses >log 2>&1
"$qpk" tree >log 2>&1
grep -Fq "lrmatrix -> fixture" log
"$qpk" why fixture >log 2>&1
grep -Fq "lrmatrix -> fixture" log
"$qpk" path fixture >log 2>&1
grep -Fq ".quickpack/libs/fixture" log
# Notices are published, so `qpk notices` refuses a lock that nothing confirms (#2077).
check_lock_err "notices:v1_v2entries" UnconfirmedLockEntries "qpk notices: " "qpk cannot confirm the entries of quickpack.lock" "$qpk" notices
# Migration pin: `qpk update` and `qpk lock` still read and migrate a v1 lock.
cp v1_v2entries.lock quickpack.lock
"$qpk" update --endpoint cpu --device apple-m4 >log 2>&1
grep -q '^version: 5$' quickpack.lock
cp v1_v2entries.lock quickpack.lock
"$qpk" lock --endpoint cpu --device apple-m4 >log 2>&1
grep -q '^version: 5$' quickpack.lock

# R18: interrupted publish + quickpack.lock replaced by a directory:
# - read-only commands refuse with RecoveryRequired naming `qpk recover` without mutating state;
# - mutating commands and `qpk recover` attempt recovery and fail with PublishFailed;
# both leave quickpack.lock/, .qpk-history/pending, and .qpk-history/journal untouched.
mkdir -p "$work/lrrec/upstream"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$work/lrrec/upstream/LICENSE"
printf 'rec-data\n' > "$work/lrrec/upstream/data"
cat > "$work/lrrec/quickpack.yaml" <<'YAML'
package:
  name: lrrec
  version: 0.1.0
  license: MIT
libs:
  fixture:
    source: path
    path: upstream
YAML
cd "$work/lrrec"
"$qpk" install --endpoint cpu --device apple-m4
mkdir -p .qpk-history/qpk-stage0/store
cp .quickpack/.qpk-lock .qpk-history/pending
live_ino=$(python3 -c 'import os; print(os.lstat(".quickpack").st_ino)')
printf 'v1\nstage=.qpk-history/qpk-stage0/store\ninode=%s\nprior=\n' "$live_ino" > .qpk-history/journal
rm -f quickpack.lock
mkdir quickpack.lock
for cmd_args in "list" "verify" "tree"; do
    # shellcheck disable=SC2086
    REJECT_FAST_CASE="R18:$cmd_args" reject_fast "$qpk" $cmd_args
    if grep -Fq "RecoveryRequired" log && grep -Fq "qpk recover" log; then
        :
    else
        echo "FAIL [R18:$cmd_args]: expected RecoveryRequired naming qpk recover" >&2
        cat log >&2
        exit 1
    fi
    test -d quickpack.lock
    test -f .qpk-history/pending
    test -f .qpk-history/journal
done
for cmd_args in "install --frozen --endpoint cpu --device apple-m4" "install --endpoint cpu --device apple-m4" "install fixture --endpoint cpu --device apple-m4" "update fixture" "remove fixture" "patch edit fixture data" "recover"; do
    # shellcheck disable=SC2086
    REJECT_FAST_CASE="R18:$cmd_args" reject_fast "$qpk" $cmd_args
    if grep -Fq "PublishFailed" log && grep -Fq "pending publish cannot complete: quickpack.lock is a directory" log; then
        :
    else
        echo "FAIL [R18:$cmd_args]: expected consistent recovery error" >&2
        cat log >&2
        exit 1
    fi
    test -d quickpack.lock
    test -f .qpk-history/pending
    test -f .qpk-history/journal
done
