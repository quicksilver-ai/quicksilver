#!/usr/bin/env bash
# Q4. Default mode exercises synthetic + deterministic local Git mirror fixtures,
# checks docs/evidence/qpk-adapters.json for drift, and never executes package builds.
# Regenerate evidence: scripts/ci/run-test scripts/test-adapters.sh --write-evidence
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
export LC_ALL=C
external=false
write_evidence=false
pin_only=false
evidence_path="$root/docs/evidence/qpk-adapters.json"
mlx_sha=f988e354617dee7682d27f78a4eb4d4155428f89
# The mlx-serve example lives only in adapters/; the root manifest must not drift from it.
if grep -Eq 'mlx_serve_primitives|ddalcu/mlx-serve' "$root/quickpack.yaml"; then
  echo "Root quickpack.yaml must not duplicate the adapters/ mlx-serve example" >&2
  exit 1
fi
case ${1:-} in
  --checkout)
    if [[ $# == 3 ]]; then
      case $2 in
        metal) set -- "$@" "$mlx_sha" ;;
      esac
    fi
    if [[ $# != 4 || ! $2 =~ ^(metal)$ || ! $4 =~ ^[0-9a-f]{40}$ ]]; then
      echo "usage: $0 --checkout metal LOCAL_REPO [FULL_COMMIT]" >&2
      exit 2
    fi
    external=true
    checkout=$(cd "$3" && pwd)
    commit=$4
    export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
    test "$(git -C "$checkout" rev-parse --verify "$commit^{commit}")" = "$commit"
    set -- "$2" ;;
  --write-evidence)
    if [[ $# -gt 2 ]]; then
      echo "usage: $0 --write-evidence [EVIDENCE_JSON_PATH]" >&2
      exit 2
    fi
    write_evidence=true
    if [[ $# == 2 ]]; then
      evidence_path=$2
    fi
    set -- metal ;;
  --pin)
    if [[ $# == 1 ]]; then set -- --pin "$mlx_sha"; fi
    if [[ $# != 2 || ! $2 =~ ^[0-9a-f]{40}$ ]]; then
      echo "usage: $0 --pin [MLX_SERVE_COMMIT] (40 lowercase hex each)" >&2
      exit 2
    fi
    cat <<YAML
package:
  name: external-adapters
  version: 0.1.0
  license: MIT
libs:
  mlx_serve_primitives:
    source: github
    repo: ddalcu/mlx-serve
    files: [src/mlx, src/kernels]
    rev: "$2"
    endpoints: [metal]
    adapter: adapters/mlx-serve-primitives.yaml
YAML
    pin_only=true ;;
  ''|metal) ;;
  *) echo "Unsupported adapter endpoint '$1'. Choose metal." >&2; exit 2 ;;
esac
if ! "$pin_only"; then
if [[ -z ${QPK:-} && -x $root/zig-out/bin/qpk ]]; then QPK=$root/zig-out/bin/qpk; fi
qpk=$(command -v "${QPK:-qpk}") || { echo "Set QPK to the qpk binary" >&2; exit 2; }
[[ $qpk = /* ]] || qpk="$PWD/$qpk"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/qpk-adapters.XXXXXXXX")
tmp=$(cd "$tmp" && pwd)
if [[ -z ${QPK_KEEP_EVIDENCE:-} ]]; then
  trap 'chmod -R u+rwx "$tmp" 2>/dev/null || true; rm -rf "$tmp"' EXIT
else
  echo "Evidence directory $tmp"
fi

"$root/scripts/ci/run-test" "$root/scripts/test-adapters.sh" --pin | cmp - "$root/adapters/pinned-example.yaml"

# Single target owner for adapter exercise, snapshot, and GPU verify calls (macOS and CPU-only Linux).
qpk_for_endpoint() {
  local ep=$1
  shift
  "$qpk" "$@" --endpoint "$ep" --device apple-m4
}

snapshot() {
  qpk_for_endpoint "$endpoint" verify
  qpk_for_endpoint "$endpoint" notices --write
  grep -q "$name" THIRD_PARTY_NOTICES.md
  if ! "$external"; then
    grep -q "$(shasum -a 256 replacement.txt | cut -d ' ' -f1)" quickpack.lock
    cmp replacement.txt "$installed/tune.txt"
  fi
  cmp preview.yaml "$installed/.quickpack-adapted.yaml"
  # Compare symlinks as entries. Some upstream trees contain directory cycles.
  git diff --no-index --exit-code --no-ext-diff --no-textconv --quiet original upstream
  qs_run_python_block python3 - "$installed" > inventory.txt <<'PYTHON'
import hashlib, json, os, sys
for root, dirs, files in os.walk(sys.argv[1], followlinks=False):
    dirs.sort()
    for name in sorted(files + [d for d in dirs if os.path.islink(os.path.join(root, d))]):
        path = os.path.join(root, name)
        if os.path.islink(path):
            digest = 'link:' + os.readlink(path)
        else:
            h = hashlib.sha256()
            with open(path, 'rb') as stream:
                for block in iter(lambda: stream.read(1048576), b''):
                    h.update(block)
            digest = h.hexdigest()
        print(json.dumps([path, digest]))
PYTHON
  mkdir "$1"
  cp quickpack.yaml preview.yaml quickpack.lock THIRD_PARTY_NOTICES.md inventory.txt "$1/"
}

exercise() (
  endpoint=$1
  mkdir "$tmp/$endpoint $2"
  cd "$tmp/$endpoint $2"
  mkdir -p upstream
  cp -R "$root/adapters" adapters
  name=mlx_serve_primitives
  selection="src/mlx, src/kernels"
  section=libs
  overlay=adapters/mlx-serve-primitives.yaml
  if "$external"; then
    git -C "$checkout" archive --format=tar "$commit" | tar -xf - -C upstream
    echo "$commit" > revision.txt
    if [[ $endpoint = metal && ! -d upstream/src ]]; then
      echo "Metal primitives adapter requires src/" >&2; exit 1
    fi
  else
    mkdir -p upstream/src/mlx upstream/src/kernels upstream/include
    printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo original > upstream/tune.txt
    echo patched > replacement.txt
    echo 'pub const fixture = true;' > upstream/src/mlx/primitive.zig
    "$qpk" adapt upstream --name "$name" > raw.yaml
    grep -q 'adapter=raw_asset' raw.yaml
    echo '# unrelated developer target' > upstream/Makefile
  fi
  cp -R upstream original
  cat > quickpack.yaml <<YAML
package:
  name: adapter-fixture
  version: 0.1.0
  license: MIT
$section:
  $name:
    source: path
    path: upstream
    files: [$selection]
    endpoints: [$endpoint]
    adapter: $overlay
YAML
  if ! "$external"; then
    cat >> quickpack.yaml <<'YAML'
    patches:
      - replace: tune.txt
        path: replacement.txt
YAML
  fi
  "$qpk" adapt upstream --name "$name" --overlay "$overlay" > preview.yaml
  grep -q 'include=src' preview.yaml
  if grep -Eq 'entrypoints:|build:' preview.yaml; then
    echo "Unexpected plugin or build inferred for $endpoint sources" >&2
    exit 1
  fi
  installed=".quickpack/$section/$name"
  qpk_for_endpoint "$endpoint" install --no-build
  test ! -e "$installed/Makefile"
  cmp upstream/LICENSE "$installed/LICENSE"
  snapshot first
  qpk_for_endpoint "$endpoint" install --no-build
  snapshot repeat
  diff -r first repeat
  if "$external"; then exit 0; fi
  echo changed > replacement.txt
  if qpk_for_endpoint "$endpoint" verify; then echo "Changed patch passed verification" >&2; exit 1; fi
  echo patched > replacement.txt
  qpk_for_endpoint "$endpoint" verify
)

for endpoint in ${1:-metal}; do
  exercise "$endpoint" one
  exercise "$endpoint" two
  diff -r "$tmp/$endpoint one/first" "$tmp/$endpoint two/first"
done

if ! "$external"; then
  # Exercise the --checkout archive path against a deterministic local Git mirror
  # and validate (or regenerate) docs/evidence/qpk-adapters.json.
  mirror="$tmp/mirror"
  mkdir -p "$mirror/src/mlx" "$mirror/src/kernels/mlp" "$mirror/docs"
  printf 'MIT License\nCopyright (c) 2026 Mirror Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > "$mirror/LICENSE"
  printf 'pub const mirror_primitive = true;\n' > "$mirror/src/mlx/primitive.zig"
  printf '// Deterministic Metal fixture kernel\nkernel void noop() {}\n' > "$mirror/src/kernels/mlp/swiglu.metal"
  printf '# Unselected upstream note\n' > "$mirror/docs/README.md"
  printf '# unrelated developer target\n' > "$mirror/Makefile"
  chmod 0644 "$mirror/LICENSE" "$mirror/Makefile" "$mirror/docs/README.md" "$mirror/src/mlx/primitive.zig" "$mirror/src/kernels/mlp/swiglu.metal"
  (
    export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
    export GIT_AUTHOR_NAME="Quickpack Fixture" GIT_AUTHOR_EMAIL="fixture@example.invalid" GIT_AUTHOR_DATE="2026-01-01T00:00:00Z"
    export GIT_COMMITTER_NAME="Quickpack Fixture" GIT_COMMITTER_EMAIL="fixture@example.invalid" GIT_COMMITTER_DATE="2026-01-01T00:00:00Z"
    git -C "$mirror" init -q -b main
    git -C "$mirror" add LICENSE Makefile docs/README.md src/mlx/primitive.zig src/kernels/mlp/swiglu.metal
    git -C "$mirror" -c commit.gpgsign=false -c core.autocrlf=false commit -q -m "fixture: deterministic metal primitives mirror"
  )
  mirror_commit=$(GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -C "$mirror" rev-parse HEAD)
  # shellcheck disable=SC2030
  (
    export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
    external=true
    checkout=$mirror
    commit=$mirror_commit
    exercise metal mirror-one
    exercise metal mirror-two
  )
  diff -r "$tmp/metal mirror-one/first" "$tmp/metal mirror-two/first"
  test ! -e "$tmp/metal mirror-one/.quickpack/libs/mlx_serve_primitives/docs"

  qs_run_python_block python3 - "$tmp/metal one/first" "$tmp/metal mirror-one/first" "$tmp/metal mirror-one/revision.txt" "$mlx_sha" "$evidence_path" "$write_evidence" <<'PYTHON'
import copy, difflib, hashlib, json, sys
from pathlib import Path

syn_dir, mir_dir, rev_path, mlx_sha, evidence_file, write_mode = sys.argv[1:7]

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def unquote_yaml(raw):
    raw = raw.strip()
    if raw.startswith('"'):
        return json.loads(raw)
    if raw.startswith("'") and raw.endswith("'") and len(raw) >= 2:
        return raw[1:-1].replace("''", "'")
    return raw

def parse_lock_package(lock_text, pkg_name):
    in_packages = False
    pkg_indent = 0
    in_pkg = False
    in_patches = False
    pkg = {}
    patches = []
    for line in lock_text.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        indent = len(line) - len(line.lstrip(' '))
        stripped = line.strip()
        if stripped == 'packages:' and indent in (0, 4):
            in_packages = True
            pkg_indent = indent + 2
            in_pkg = False
            in_patches = False
            continue
        if in_packages and indent <= pkg_indent - 2:
            in_packages = False
            in_pkg = False
            in_patches = False
            continue
        if not in_packages:
            continue
        if indent == pkg_indent:
            key = unquote_yaml(stripped[:-1] if stripped.endswith(':') else stripped)
            in_pkg = key == pkg_name
            in_patches = False
            continue
        if not in_pkg:
            continue
        field_indent = pkg_indent + 2
        if indent == field_indent:
            in_patches = False
            k, _, v = stripped.partition(':')
            if k == 'patches':
                in_patches = True
            else:
                pkg[k] = unquote_yaml(v)
        elif in_patches and indent == field_indent + 2 and stripped.startswith('- '):
            k, _, v = stripped[2:].partition(':')
            patches.append({k.strip(): unquote_yaml(v)})
        elif in_patches and indent >= field_indent + 4:
            k, _, v = stripped.partition(':')
            patches[-1][k.strip()] = unquote_yaml(v)
    if not pkg:
        raise SystemExit(f'package {pkg_name!r} not found in quickpack.lock')
    if 'license' in pkg:
        raise SystemExit(f'Lock v4 package {pkg_name!r} must not carry license: (D2(a))')
    return {
        'adapter': pkg.get('adapter'),
        'install_path': pkg.get('install_path'),
        'patches': patches,
        'prepared_sha256': pkg.get('prepared_sha256'),
        'sha256': pkg.get('sha256'),
        'source_sha256': pkg.get('source_sha256'),
    }

def collect_fixture(snap_dir, mirror_commit=None):
    inv_path = snap_dir / 'inventory.txt'
    inv_lines = [l for l in inv_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    entry = {
        'adapter_overlay': 'adapters/mlx-serve-primitives.yaml',
        'endpoint': 'metal',
        'inventory_entries': len(inv_lines),
        'inventory_sha256': sha256_file(inv_path),
        'lock': parse_lock_package((snap_dir / 'quickpack.lock').read_text(encoding='utf-8'), 'mlx_serve_primitives'),
        'notices_sha256': sha256_file(snap_dir / 'THIRD_PARTY_NOTICES.md'),
        'package': 'mlx_serve_primitives',
        'preview_sha256': sha256_file(snap_dir / 'preview.yaml'),
    }
    if mirror_commit is not None:
        entry['mirror_commit'] = mirror_commit
    return entry

mirror_rev = Path(rev_path).read_text(encoding='utf-8').strip()
actual = {
    'schema_version': 1,
    'regeneration_command': 'scripts/ci/run-test scripts/test-adapters.sh --write-evidence',
    'manual_gpu_command': 'RUN_METAL_GPU=1 QPK_KEEP_EVIDENCE=1 scripts/ci/run-test scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"',
    'pinned_upstream': {
        'adapter': 'adapters/mlx-serve-primitives.yaml',
        'commit': mlx_sha,
        'repository': 'ddalcu/mlx-serve',
        'selection': ['src/mlx', 'src/kernels'],
    },
    'fixtures': {
        'mirrored_checkout_metal': collect_fixture(Path(mir_dir), mirror_commit=mirror_rev),
        'synthetic_metal': collect_fixture(Path(syn_dir)),
    },
}

rendered = json.dumps(actual, indent=2, sort_keys=True) + '\n'
evidence_path = Path(evidence_file)
if write_mode == 'true':
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(rendered, encoding='utf-8')
    print(f'Wrote Q4 adapter evidence to {evidence_path}')
else:
    if not evidence_path.is_file():
        raise SystemExit(
            f'Missing Q4 adapter evidence file: {evidence_path}\n'
            'Regenerate with: scripts/ci/run-test scripts/test-adapters.sh --write-evidence'
        )

    def assert_matches(expected_obj, actual_obj, label):
        if expected_obj == actual_obj:
            return
        exp_text = json.dumps(expected_obj, indent=2, sort_keys=True).splitlines(keepends=True)
        act_text = json.dumps(actual_obj, indent=2, sort_keys=True).splitlines(keepends=True)
        diff = ''.join(difflib.unified_diff(exp_text, act_text, fromfile=label, tofile='actual'))
        raise SystemExit(
            f'Q4 adapter evidence drift detected against {label}:\n{diff}\n'
            'If this change is intentional, regenerate with: scripts/ci/run-test scripts/test-adapters.sh --write-evidence'
        )

    expected = json.loads(evidence_path.read_text(encoding='utf-8'))
    assert_matches(expected, actual, str(evidence_path))

    # Negative self-check: confirm drift in inventory, notices, or lock patches fails validation.
    for mut_name, mutator in [
        ('inventory_sha256', lambda d: d['fixtures']['mirrored_checkout_metal'].__setitem__('inventory_sha256', '0' * 64)),
        ('notices_sha256', lambda d: d['fixtures']['synthetic_metal'].__setitem__('notices_sha256', '0' * 64)),
        ('patch_sha256', lambda d: d['fixtures']['synthetic_metal']['lock']['patches'][0].__setitem__('sha256', '0' * 64)),
    ]:
        drifted = copy.deepcopy(expected)
        mutator(drifted)
        try:
            assert_matches(drifted, actual, f'drifted-{mut_name}')
        except SystemExit:
            pass
        else:
            raise SystemExit(f'Drift check unexpectedly accepted mutated {mut_name}')
PYTHON

  if ! "$write_evidence"; then
    QPK="$qpk" "$root/scripts/ci/run-test" "$root/scripts/test-adapters.sh" --write-evidence "$tmp/regen.json"
    cmp "$tmp/regen.json" "$root/docs/evidence/qpk-adapters.json"
  fi

  # Adapter CLI checks with the shipped device profiles. A raw_asset adapter
  # resolves no entrypoint or symbol on either profile, and a device recipe
  # placed in an adapter slot is rejected before installation.
  profile_fixture() (
    endpoint=$1
    profile=$2
    dir="$tmp/profile-$endpoint"
    mkdir -p "$dir/upstream/src/mlx"
    cd "$dir"
    cp -R "$root/adapters" adapters
    printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo 'pub const fixture = true;' > upstream/src/mlx/primitive.zig
    echo '# unrelated developer target' > upstream/Makefile
    overlay=adapters/mlx-serve-primitives.yaml
    cat > quickpack.yaml <<YAML
package:
  name: profile-fixture
  version: 0.1.0
  license: MIT
libs:
  mlx_serve_primitives:
    source: path
    path: upstream
    files: [src/mlx]
    endpoints: [$endpoint]
    adapter: $overlay
YAML
    "$qpk" adapt upstream --name mlx_serve_primitives --overlay "$overlay" > adapter.yaml
    grep -q 'adapter=raw_asset' adapter.yaml
    if grep -Eq '^entrypoints:|^    library:|^    symbol:|^    build:' adapter.yaml; then
      echo "raw_asset adapter emitted an entrypoint, symbol, or build on $endpoint" >&2
      exit 1
    fi
    "$qpk" install --endpoint "$endpoint" --device "$profile" --no-build
    grep -q 'adapter: raw_asset' quickpack.lock
    adapted=.quickpack/libs/mlx_serve_primitives/.quickpack-adapted.yaml
    grep -q 'adapter=raw_asset' "$adapted"
    if grep -Eq 'entrypoints:|library:|symbol:|build:' "$adapted"; then
      echo "raw_asset installed manifest emitted an entrypoint or build on $endpoint" >&2
      exit 1
    fi
    if "$qpk" resolve mlx_serve_primitives --endpoint "$endpoint" --device "$profile" >resolve.log 2>&1; then
      echo "raw_asset resolved an entrypoint on $endpoint" >&2
      exit 1
    fi
    grep -Fq "no matching entrypoint for dependency 'mlx_serve_primitives' on endpoint '$endpoint'" resolve.log
    "$qpk" verify --endpoint "$endpoint" --device "$profile"
  )
  profile_fixture metal "$root/packages/quickdevice/src/fixtures/apple10.yaml"
  profile_fixture rdna4 "$root/packages/quickdevice/src/fixtures/gfx1201.yaml"

  # Device recipes cannot be used as adapter overlays or adapter files.
  reject_device_recipe() (
    label=$1
    recipe_file=$2
    dir="$tmp/reject-$label"
    mkdir -p "$dir/upstream/src" "$dir/recipes"
    cd "$dir"
    printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo 'int fixture(void) { return 0; }' > upstream/src/primitive.c
    cp "$recipe_file" recipes/device.yaml
    if "$qpk" adapt upstream --name fixture --overlay recipes/device.yaml > adapt.log 2>&1; then
      echo "qpk adapt accepted device recipe $label in adapter slot" >&2
      exit 1
    fi
    grep -Fq InvalidAdapter adapt.log
    cat > quickpack.yaml <<YAML
package:
  name: reject-fixture
  version: 0.1.0
  license: MIT
libs:
  fixture:
    source: path
    path: upstream
    adapter: recipes/device.yaml
YAML
    if "$qpk" install --endpoint metal --device "$root/packages/quickdevice/src/fixtures/apple10.yaml" --no-build > install.log 2>&1; then
      echo "qpk install accepted device recipe $label in adapter slot" >&2
      exit 1
    fi
    grep -Fq InvalidAdapter install.log
    test ! -e quickpack.lock
    test ! -e .quickpack/libs/fixture
  )
  reject_device_recipe apple-nax "$root/packages/quickserve/recipes/metal/apple10.yaml"
  reject_device_recipe rdna4-gfx1201 "$root/packages/quickserve/recipes/rdna4/gfx1201.yaml"
fi

# Endpoint-filtered dependencies: one manifest serves several endpoints.
mkdir "$tmp/endpoint-mismatch"
cd "$tmp/endpoint-mismatch"
mkdir -p upstream metal_only
for dir in upstream metal_only; do
  printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > "$dir/LICENSE"
  echo fixture > "$dir/data"
done
cat > quickpack.yaml <<'YAML'
package:
  name: endpoint-fixture
  version: 0.1.0
  license: MIT
libs:
  rdna_only:
    source: path
    path: upstream
    endpoints: [rdna4, hip]
  metal_only:
    source: path
    path: metal_only
    endpoints: [metal]
YAML
# 1. Plain install skips a dependency whose endpoints exclude the active
# endpoint with an actionable message and still exits 0.
"$qpk" install --endpoint metal --device apple-m4 >plain.log 2>&1
grep -Fq 'rdna_only' plain.log
grep -Fq 'allowed endpoints: rdna4, hip' plain.log
grep -Fq "active endpoint 'metal'" plain.log
test ! -e .quickpack/libs/rdna_only
test -f .quickpack/libs/metal_only/data
# 2. An explicit request for that dependency fails with the hint.
if "$qpk" install --endpoint metal --device apple-m4 rdna_only >explicit.log 2>&1; then
  echo "Explicit unsupported endpoint install succeeded" >&2
  exit 1
fi
grep -Fq 'rdna_only' explicit.log
grep -Fq 'allowed endpoints: rdna4, hip' explicit.log
grep -Fq "active endpoint 'metal'" explicit.log
grep -Fq -- '--endpoint' explicit.log
# 3. When every dependency excludes the active endpoint, the install fails.
mkdir "$tmp/endpoint-none"
cd "$tmp/endpoint-none"
mkdir upstream
cp "../endpoint-mismatch/upstream/LICENSE" "../endpoint-mismatch/upstream/data" upstream/
cat > quickpack.yaml <<'YAML'
package:
  name: all-rdna
  version: 0.1.0
  license: MIT
libs:
  rdna_only:
    source: path
    path: upstream
    endpoints: [rdna4, hip]
YAML
if "$qpk" install --endpoint metal --device apple-m4 >none.log 2>&1; then
  echo "Install with no supported dependency succeeded" >&2
  exit 1
fi
grep -Fq 'no dependency in this project supports active endpoint' none.log
grep -Fq 'rdna_only' none.log
grep -Fq 'allowed endpoints: rdna4, hip' none.log
grep -Fq -- '--endpoint' none.log
test ! -e .quickpack/libs/rdna_only
"$qpk" install --endpoint rdna4 --device "$root/packages/quickdevice/src/fixtures/gfx1201.yaml" --no-build
test -f .quickpack/libs/rdna_only/data

# Under license-gate rev 3 (D1), `qpk adapt` does NOT run the license gate or read `licenses:` policy.
# shellcheck disable=SC2031
if ! "$external"; then
  mkdir "$tmp/adapt-deny"
  cd "$tmp/adapt-deny"
  mkdir -p upstream
  printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
  echo 'pub const denied = true;' > upstream/lib.zig
  cat > quickpack.yaml <<'YAML'
package:
  name: adapter-policy
  version: 0.1.0
  license: MIT
licenses:
  deny: [MIT]
YAML
  "$qpk" adapt upstream --name denied_dep --write >deny.log 2>&1 || { cat deny.log; exit 1; }
  if grep -Fq 'LICENSE BLOCKED' deny.log; then
    cat deny.log
    exit 1
  fi
  test -f upstream/quickpack.yaml

  # `qpk adapt --overlay` and `qpk install` overlay field policy:
  # - Operator-typed `--overlay` path opens via `.typed` (`/abs`, `../`, and symlinks allowed).
  # - `header:` and `include:` are package-relative and enforce `.field` against `pkg_dir`.
  # - `shim:` has one anchor (the project dir, read through `patchsrc` `.field` at install time):
  #   unread symlinks at `shim:` inside the overlay dir or upstream package tree do NOT falsely
  #   refuse `qpk adapt` or `qpk install`, while symlinks or FIFOs at the project-dir `shim:`
  #   path that `qpk install` actually reads fail closed with `PathEscape`.
  mkdir -p "$tmp/adapt-overlay/ext-overlays/shims" "$tmp/adapt-overlay/outside" \
           "$tmp/adapt-overlay/proj/shims" \
           "$tmp/adapt-overlay/proj/upstream/include" "$tmp/adapt-overlay/proj/upstream/shims" \
           "$tmp/adapt-overlay/proj/upstream-install/include" "$tmp/adapt-overlay/proj/upstream-install/shims/s.c"
  printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > "$tmp/adapt-overlay/proj/upstream/LICENSE"
  printf 'int ok(void);\n' > "$tmp/adapt-overlay/proj/upstream/include/ok.h"
  printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > "$tmp/adapt-overlay/proj/upstream-install/LICENSE"
  printf 'int ok(void);\n' > "$tmp/adapt-overlay/proj/upstream-install/include/ok.h"
  printf 'int lib_fn(void) { return 1; }\n' > "$tmp/adapt-overlay/proj/upstream-install/lib.c"
  printf 'unrelated upstream dir\n' > "$tmp/adapt-overlay/proj/upstream-install/shims/s.c/note.txt"
  printf 'int secret(void) { return 0; }\n' > "$tmp/adapt-overlay/outside/secret.c"
  printf 'int secret(void);\n' > "$tmp/adapt-overlay/outside/secret.h"
  printf 'int good_shim(void) { return 0; }\n' > "$tmp/adapt-overlay/proj/shims/s.c"
  # Unread symlinks at `shims/s.c` inside overlay dir (Case C) and upstream pkg tree (Case B).
  ln -s ../../outside/secret.c "$tmp/adapt-overlay/ext-overlays/shims/s.c"
  ln -s ../../../outside/secret.c "$tmp/adapt-overlay/proj/upstream/shims/s.c"
  # Package-tree symlinked header/include (must fail on `qpk adapt`).
  ln -s ../../outside/secret.h "$tmp/adapt-overlay/proj/upstream/include/sym.h"
  ln -s ../outside "$tmp/adapt-overlay/proj/upstream/sym-inc"
  # Project-dir symlinked shim targets (must fail on `qpk install`).
  ln -s ../../outside/secret.c "$tmp/adapt-overlay/proj/shims/sym-leaf.c"
  ln -s ../outside "$tmp/adapt-overlay/proj/sym-shims"
  cat > "$tmp/adapt-overlay/ext-overlays/good.yaml" <<'YAML'
adapter:
  kind: overlay
  language: c
  include: include
  header: include/ok.h
  shim: shims/s.c
YAML
  cat > "$tmp/adapt-overlay/ext-overlays/sym-header.yaml" <<'YAML'
adapter:
  kind: raw_asset
  header: include/sym.h
YAML
  cat > "$tmp/adapt-overlay/ext-overlays/sym-include.yaml" <<'YAML'
adapter:
  kind: raw_asset
  include: sym-inc
YAML
  cat > "$tmp/adapt-overlay/ext-overlays/bad-escape-shim.yaml" <<'YAML'
adapter:
  kind: overlay
  language: c
  shim: ../outside/secret.c
YAML
  cd "$tmp/adapt-overlay/proj"
  ln -s ../ext-overlays/good.yaml linked-overlay.yaml
  ln -s ../ext-overlays linked-ov-dir
  for ovspec in \
    "$tmp/adapt-overlay/ext-overlays/good.yaml" \
    "../ext-overlays/good.yaml" \
    "linked-overlay.yaml" \
    "linked-ov-dir/good.yaml"
  do
    "$qpk" adapt upstream --name typed_ov --overlay "$ovspec" > typed-ov.yaml
    grep -q 'include=include, header=include/ok.h' typed-ov.yaml
  done
  # An overlay does not replace a manifest, which may have entries that the overlay does not (#2090).
  mkdir written
  cp upstream/LICENSE written/
  cp -R upstream/include written/
  rm written/include/sym.h
  "$qpk" adapt written --name written --overlay ../ext-overlays/good.yaml --write
  cp written/quickpack.yaml written.before
  rc=0
  "$qpk" adapt written --name again --overlay ../ext-overlays/good.yaml --write > written.log 2>&1 || rc=$?
  test "$rc" -ne 0 || { echo "qpk adapt --overlay --write did not refuse an existing quickpack.yaml" >&2; cat written.log; exit 1; }
  grep -Fq "already has a 'quickpack.yaml'" written.log || { cat written.log; exit 1; }
  cmp written.before written/quickpack.yaml
  printf 'entrypoints:\n  cpu:\n    library: l.so\n    target: linux\n    arch: arm64\n' > ../ext-overlays/target.yaml
  "$qpk" adapt upstream --name target_ov --overlay ../ext-overlays/target.yaml > target-ov.yaml
  if ! grep -Fq 'target: linux' target-ov.yaml || ! grep -Fq 'arch: arm64' target-ov.yaml; then
    echo "qpk adapt left out the target and arch of an entrypoint" >&2
    cat target-ov.yaml
    exit 1
  fi
  for bad_ov in \
    "$tmp/adapt-overlay/ext-overlays/sym-header.yaml" \
    "$tmp/adapt-overlay/ext-overlays/sym-include.yaml"
  do
    rc=0
    "$qpk" adapt upstream --name bad_ov --overlay "$bad_ov" > bad-ov.log 2>&1 || rc=$?
    test "$rc" -ne 0 || { echo "qpk adapt accepted symlinked pkg content path in $bad_ov" >&2; cat bad-ov.log; exit 1; }
    grep -Fq PathEscape bad-ov.log || { echo "Expected PathEscape for $bad_ov" >&2; cat bad-ov.log; exit 1; }
  done
  rc=0
  "$qpk" adapt upstream --name esc_ov --overlay "$tmp/adapt-overlay/ext-overlays/bad-escape-shim.yaml" > esc-ov.log 2>&1 || rc=$?
  test "$rc" -ne 0 || { echo "qpk adapt accepted escaping shim path" >&2; cat esc-ov.log; exit 1; }
  grep -Fq InvalidAdapter esc-ov.log || { echo "Expected InvalidAdapter for escaping shim" >&2; cat esc-ov.log; exit 1; }
  mkfifo "$tmp/adapt-overlay/ext-overlays/trap.fifo"
  rc=0
  "$qpk" adapt upstream --name fifo_ov --overlay "$tmp/adapt-overlay/ext-overlays/trap.fifo" > fifo-ov.log 2>&1 || rc=$?
  test "$rc" -ne 0 || { echo "qpk adapt accepted FIFO overlay" >&2; cat fifo-ov.log; exit 1; }
  grep -Fq NotRegular fifo-ov.log || { echo "Expected NotRegular for FIFO overlay" >&2; cat fifo-ov.log; exit 1; }
  rm "$tmp/adapt-overlay/ext-overlays/trap.fifo"

  # Case B on `qpk install`: unread non-regular path `upstream-install/shims/s.c/` must NOT block
  # installing a project whose own `shims/s.c` is a regular file.
  cat > quickpack.yaml <<'YAML'
package:
  name: shim-anchor-test
  version: 0.1.0
  license: MIT
libs:
  shim_ok:
    source: path
    path: upstream-install
    adapter:
      kind: overlay
      language: c
      include: include
      header: include/ok.h
      shim: shims/s.c
YAML
  "$qpk" install --no-build
  grep -Fq 'int good_shim(void)' .quickpack/libs/shim_ok/.quickpack-shim/s.c

  # Positive security checks on `qpk install`: a leaf symlink, symlinked dir, or FIFO at the
  # project-dir `shim:` path that install actually reads must fail closed with `PathEscape`.
  mkfifo shims/trap.fifo
  for bad_shim in "shims/sym-leaf.c" "sym-shims/secret.c" "shims/trap.fifo"; do
    rm -rf .quickpack quickpack.lock
    cat > quickpack.yaml <<YAML
package:
  name: shim-anchor-test
  version: 0.1.0
  license: MIT
libs:
  shim_bad:
    source: path
    path: upstream-install
    adapter:
      kind: overlay
      language: c
      shim: $bad_shim
YAML
    rc=0
    "$qpk" install --no-build > bad-shim.log 2>&1 || rc=$?
    test "$rc" -ne 0 || { echo "qpk install accepted unsafe project shim $bad_shim" >&2; cat bad-shim.log; exit 1; }
    grep -Fq PathEscape bad-shim.log || { echo "Expected PathEscape for project shim $bad_shim" >&2; cat bad-shim.log; exit 1; }
  done
  rm shims/trap.fifo

  # #466 P20: adapter overlay over a package with its own `quickpack.yaml` wins in
  # both `qpk run` and `qpk resolve`.
  mkdir -p "$tmp/p20-overlay/upstream" "$tmp/p20-overlay/home"
  cd "$tmp/p20-overlay"
  printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
  cat > upstream/quickpack.yaml <<'YAML'
package:
  name: dual_pkg
  version: 1.0.0
  license: MIT
entrypoints:
  default:
    library: native.dylib
YAML
  cat > quickpack.yaml <<'YAML'
package:
  name: overlayapp
  version: 0.1.0
  license: MIT
scripts:
  show_entry: 'printf "%s\n" "$QPK_ENTRY_DUAL_PKG_LIB"'
libs:
  dual_pkg:
    source: path
    path: upstream
    adapter:
      kind: overlay
      library: overlay.dylib
YAML
  QUICKPACK_HOME="$tmp/p20-overlay/home" "$qpk" install --endpoint cpu --device apple-m4
  QUICKPACK_HOME="$tmp/p20-overlay/home" "$qpk" run --endpoint cpu --device apple-m4 show_entry >p20-run.log 2>&1 || { echo "FAIL [#466 P20 qpk run]: command failed" >&2; cat p20-run.log >&2; exit 1; }
  grep -Fq ".quickpack/libs/dual_pkg/overlay.dylib" p20-run.log || { echo "FAIL [#466 P20 qpk run]: expected overlay.dylib" >&2; cat p20-run.log >&2; exit 1; }
  QUICKPACK_HOME="$tmp/p20-overlay/home" "$qpk" resolve dual_pkg --endpoint cpu --device apple-m4 >p20-resolve.log 2>&1 || { echo "FAIL [#466 P20 qpk resolve]: command failed" >&2; cat p20-resolve.log >&2; exit 1; }
  grep -Fq "library: overlay.dylib" p20-resolve.log || { echo "FAIL [#466 P20 qpk resolve]: expected overlay.dylib" >&2; cat p20-resolve.log >&2; exit 1; }
fi


# Only execute the reviewed, installed primitive when explicitly requested.
if [[ ${RUN_METAL_GPU:-0} == 1 ]]; then
  # shellcheck disable=SC2031
  if ! "$external" || [[ $1 != metal || $commit != "$mlx_sha" ]]; then
    echo "Metal execution requires --checkout metal at the reviewed pin" >&2
    exit 2
  fi
  cd "$tmp/metal two"
  qpk_for_endpoint metal verify
  body=.quickpack/libs/mlx_serve_primitives/src/kernels/mlp/swiglu.metal
  echo "f8e34292bc187540af7d2262d981e581de1bfea52bddfcb4323115c3eec20d72  $body" | shasum -a 256 -c -
  xcrun clang -fobjc-arc -Wall -Werror -framework Foundation -framework Metal \
    "$root/scripts/qpk-metal-probe.m" -o "$tmp/probe"
  "$tmp/probe" "$body" >metal-result.txt
  cat metal-result.txt
  qpk_for_endpoint metal verify
fi
fi
