#!/usr/bin/env bash
# Run against an already built qpk. Builds quickdevice on demand when neither the packaged
# binary nor a local build is present.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo/scripts/ci/test-lib.sh"
qpk=$repo/zig-out/bin/qpk
if [[ $# -gt 0 ]]; then
  qpk=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
fi
[[ -x $qpk ]] || { echo "Missing executable $qpk" >&2; exit 1; }
qd=$repo/packages/quickdevice
fixtures=$qd/src/fixtures
work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
if [[ -n ${QUICKDEVICE:-} ]]; then
  quickdevice_bin=$QUICKDEVICE
elif [[ -x $repo/zig-out/bin/quickdevice ]]; then
  quickdevice_bin=$repo/zig-out/bin/quickdevice
elif [[ -x $qd/zig-out/bin/quickdevice ]]; then
  quickdevice_bin=$qd/zig-out/bin/quickdevice
else
  (cd "$repo" && zig build quickdevice --prefix "$work/qd-out")
  quickdevice_bin=$work/qd-out/bin/quickdevice
fi
[[ -x $quickdevice_bin ]] || { echo "Missing executable $quickdevice_bin" >&2; exit 1; }
cd "$work"
mkdir home shipped-bin
ln -sf "$qpk" "$work/shipped-bin/qpk"

# Probe live host facts via quickdevice once so attested-feature assertions match
# both NAX Apple Silicon hosts (live_has_nax=1) and non-NAX hosts (live_has_nax=0).
probe_facts=$(env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" probe --no-overlay --json | python3 -c '
import json, sys
d = json.load(sys.stdin)
vendor = str(d.get("vendor", "unknown")).lower()
prov = d.get("provenance", {})
feats = d.get("features", [])
fprov = prov.get("features", [])
def has_obs(name):
    for idx, feat in enumerate(feats):
        if feat.lower() == name.lower():
            return idx < len(fprov) and fprov[idx] in ("metal", "host", "derived")
    return False
has_nax = (
    prov.get("gpu_family") == "metal"
    and str(d.get("gpu_family", "")).lower() == "apple10"
    and has_obs("metal4")
    and has_obs("nax_int8")
    and has_obs("nax_bf16")
)
print(f"{vendor} {1 if has_nax else 0}")
')
read -r live_vendor live_has_nax <<< "$probe_facts"

# #442 + #826 S1c B1: `quickdevice check` loads schema-2 recipes via `recipes.zig` (path-derived
# identity `<backend>/<stem>`, `extends:`, refusing `recipe.name`). Passing a lone inheriting recipe
# refuses with a clear missing-fallback diagnostic (not "conflicts with"), and passing the full chain succeeds.
v2_recipes="$fixtures/recipes"
if env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --file "$fixtures/apple10.yaml" --recipe "$v2_recipes/metal/apple-nax.yaml" >qd-mf.log 2>&1; then
  echo "Unexpected success for quickdevice check with missing fallback" >&2
  exit 1
fi
grep -Fq "MissingFallback: 'metal/apple-nax' requires fallback 'metal/apple-metal', which is missing from the recipe set" qd-mf.log || { cat qd-mf.log >&2; exit 1; }
if grep -Fq "conflicts with" qd-mf.log; then
  echo "quickdevice MissingFallback still says 'conflicts with'" >&2
  cat qd-mf.log >&2
  exit 1
fi
env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --file "$fixtures/apple10.yaml" --recipe "$v2_recipes/metal/apple-metal.yaml" --recipe "$v2_recipes/metal/apple-nax.yaml" >qd-chain.log 2>&1 || { cat qd-chain.log >&2; exit 1; }
grep -Fq "SELECTED MATCH" qd-chain.log || { cat qd-chain.log >&2; exit 1; }
if [[ "$live_has_nax" = "1" ]]; then
  grep -Fq "name=metal/apple-nax" qd-chain.log || { cat qd-chain.log >&2; exit 1; }
  # #826 Acceptance: on a NAX Mac with NO flags, a NAX recipe chain matches.
  env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --recipe "$v2_recipes/metal/apple-metal.yaml" --recipe "$v2_recipes/metal/apple-nax.yaml" >qd-live-nax.log 2>&1 || { cat qd-live-nax.log >&2; exit 1; }
  grep -Fq "SELECTED MATCH" qd-live-nax.log || { cat qd-live-nax.log >&2; exit 1; }
  grep -Fq "name=metal/apple-nax" qd-live-nax.log || { cat qd-live-nax.log >&2; exit 1; }
else
  if ! grep -Fq "SELECTED MATCH" qd-chain.log || ! grep -Fq "name=metal/apple-metal" qd-chain.log; then
    cat qd-chain.log >&2
    exit 1
  fi
  if grep -Eq "SELECTED MATCH.*name=metal/apple-nax" qd-chain.log; then
    echo "apple10.yaml unexpectedly selected metal/apple-nax on non-NAX hardware" >&2
    exit 1
  fi
fi
# #826 Acceptance: with --no-metal (no live NAX attestation), declared apple10.yaml NEVER selects metal/apple-nax.
env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --no-metal --file "$fixtures/apple10.yaml" --recipe "$v2_recipes/metal/apple-metal.yaml" --recipe "$v2_recipes/metal/apple-nax.yaml" >qd-nomtl.log 2>&1 || { cat qd-nomtl.log >&2; exit 1; }
grep -Fq "SELECTED MATCH device=apple-m5 recipe=$v2_recipes/metal/apple-metal.yaml name=metal/apple-metal" qd-nomtl.log || { cat qd-nomtl.log >&2; exit 1; }
grep -Fq "MISMATCH device=apple-m5 recipe=$v2_recipes/metal/apple-nax.yaml" qd-nomtl.log || { cat qd-nomtl.log >&2; exit 1; }

case "$(uname -s)" in
  Darwin) default_ep=metal ;;
  *) default_ep=cpu ;;
esac

# Proof Test 1 (#826 R9): saved choices under $HOME/.quickdevice/choices/ survive `qpk install` and `qpk clean`.
if [[ "$live_vendor" = "apple" ]]; then
  mkdir -p obs-t1/dep-orig "$work/home/.quickdevice/choices"
  echo "orig" > obs-t1/dep-orig/file.txt
  printf 'schema_version: 1\ndevice_id: sentinel\nbackend: metal\n' > "$work/home/.quickdevice/choices/sentinel.yaml"
  cat > obs-t1/quickpack.yaml <<'YAML'
package:
  name: obs-t1-app
  version: 0.1.0
licenses:
  check: false
libs:
  demo:
    source: path
    path: dep-orig
YAML
  (cd obs-t1 && env -i HOME="$work/home" PATH="$PATH" "$qpk" lock >t1-lock.log 2>&1) || { cat obs-t1/t1-lock.log >&2; exit 1; }
  (cd obs-t1 && env -i HOME="$work/home" PATH="$PATH" "$qpk" install --no-build >t1-inst.log 2>&1) || { cat obs-t1/t1-inst.log >&2; exit 1; }
  test -f "$work/home/.quickdevice/choices/sentinel.yaml"
  (cd obs-t1 && env -i HOME="$work/home" PATH="$PATH" "$qpk" clean >t1-clean.log 2>&1) || { cat obs-t1/t1-clean.log >&2; exit 1; }
  test -f "$work/home/.quickdevice/choices/sentinel.yaml"
fi

# Proof Test 2 (#826 R9): qpk run exports QPK_ENDPOINT from quickdevice.resolveDevice.
mkdir -p obs-t2
cat > obs-t2/quickpack.yaml <<'YAML'
package:
  name: obs-t2-app
  version: 0.1.0
scripts:
  envcheck: 'printf "%s %s\n" "${QPK_DEVICE-unset}" "$QPK_ENDPOINT" > out.txt'
YAML
(cd obs-t2 && env -i HOME="$work/home" PATH="$PATH" "$qpk" run envcheck >t2.log 2>&1) || { cat obs-t2/t2.log >&2; exit 1; }
read -r t2_dev t2_ep < obs-t2/out.txt
test "$t2_ep" = "$default_ep" || {
  echo "Test 2 failed: expected endpoint '$default_ep', got '$t2_ep'" >&2
  exit 1
}
test "$t2_dev" = "unset" || { echo "Test 2 failed: expected QPK_DEVICE=unset, got '$t2_dev'" >&2; exit 1; }

# Proof Test 3 (R09/R11/R13): top-level `qpk lock`, then `qpk run ci` running nested `qpk install --frozen` passes.
mkdir -p obs-t3/dep
echo "payload" > obs-t3/dep/data.txt
cat > obs-t3/quickpack.yaml <<'YAML'
package:
  name: obs-t3-app
  version: 0.1.0
licenses:
  check: false
libs:
  demo:
    source: path
    path: dep
scripts:
  ci: 'qpk install --frozen'
YAML
(cd obs-t3 && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" "$qpk" lock >t3-lock.log 2>&1) || { cat obs-t3/t3-lock.log >&2; exit 1; }
(cd obs-t3 && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" "$qpk" install --frozen >t3-inst.log 2>&1) || { cat obs-t3/t3-inst.log >&2; exit 1; }
(cd obs-t3 && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" "$qpk" run ci >t3-ci.log 2>&1) || { cat obs-t3/t3-ci.log >&2; exit 1; }

# Parity & validation checks across quickdevice CLI and qpk device profile loader (#620, #503, #532, #415, #826).
qs_run_python_block python3 - "$qpk" "$quickdevice_bin" "$work" "$qd" "$repo" "$live_has_nax" <<'PY'
import json, os, re, subprocess, sys

qpk, qd_bin, work, qd, repo, live_has_nax = sys.argv[1:7]
HANG_LIMIT_S = 300
fixtures = os.path.join(qd, 'src', 'fixtures')
profile_apple10 = os.path.join(fixtures, 'apple10.yaml')
env = {'HOME': os.path.join(work, 'home'), 'PATH': os.environ['PATH']}


def write(name, text):
    path = os.path.join(work, name)
    with open(path, 'w') as f:
        f.write(text)
    return path


def run_quickdevice(profile, endpoint, recipes):
    args = [qd_bin, 'check', '--file', profile, '--json']
    if endpoint:
        args += ['--endpoint', endpoint]
    for r in recipes:
        args += ['--recipe', r]
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    decisions = None
    if p.stdout.strip():
        try:
            decisions = json.loads(p.stdout)
        except Exception:
            decisions = None
    if isinstance(decisions, dict):
        decisions = [decisions]
    return p.returncode, decisions, p.stderr.decode()


profile_m5u = os.path.join(fixtures, 'apple-m5-ultra-512.yaml')
v2_dir = os.path.join(fixtures, 'recipes', 'metal')
apple_chain_v2 = [os.path.join(v2_dir, 'apple-metal.yaml'),
                  os.path.join(v2_dir, 'apple-nax.yaml'),
                  os.path.join(v2_dir, 'm5-ultra-512.yaml')]
import itertools
for order in itertools.permutations(apple_chain_v2):
    q_rc, decisions, q_err = run_quickdevice(profile_m5u, None, list(order))
    assert q_rc == 0, ('chain_order_v2', q_rc, q_err)
    qd_chain = [(d['name'], d['recipe']) for d in decisions if d['matched']]
    if live_has_nax == '1':
        assert qd_chain == [('metal/apple-metal', apple_chain_v2[0]),
                            ('metal/apple-nax', apple_chain_v2[1]),
                            ('metal/m5-ultra-512', apple_chain_v2[2])], qd_chain
    else:
        assert qd_chain == [('metal/apple-metal', apple_chain_v2[0])], qd_chain

profile_apple10 = os.path.join(fixtures, 'apple10.yaml')

# #826 S1c B1: quickdevice check uses single schema-2 grammar (path-derived identity, refuses
# recipe.name, top-level name, and fallback).
s2_metal = os.path.join(work, 'recipes', 'metal')
os.makedirs(s2_metal, exist_ok=True)
s2_root = os.path.join(s2_metal, 'default.yaml')
with open(s2_root, 'w') as f:
    f.write('recipe:\n  schema: 2\ntarget:\n  vendor: apple\n')
s2_child = os.path.join(s2_metal, 'apple10.yaml')
with open(s2_child, 'w') as f:
    f.write('recipe:\n  schema: 2\n  extends: default\ntarget:\n  vendor: apple\n  gpu_family: apple10\n')
q_rc, decisions, q_err = run_quickdevice(profile_apple10, None, [s2_child, s2_root])
assert q_rc == 0, (q_rc, q_err)
assert [(d['name'], d['recipe']) for d in decisions if d['matched']] == [
    ('metal/default', s2_root), ('metal/apple10', s2_child)
], decisions

bad_named_v2 = write('s2-has-name.yaml', 'recipe:\n  name: bad\n  schema: 2\ntarget:\n  vendor: apple\n  endpoint: metal\n')
q_rc, _, q_err = run_quickdevice(profile_apple10, None, [bad_named_v2])
assert q_rc != 0 and 'UnexpectedRecipeName' in q_err, (q_rc, q_err)

targetless_v2 = write('s2-targetless.yaml', 'recipe:\n  schema: 2\n')
q_rc, _, q_err = run_quickdevice(profile_apple10, None, [targetless_v2])
assert q_rc != 0 and 'MissingTarget' in q_err, (q_rc, q_err)

# YAML-class R03/R04/R08: inline `recipe:` flow map or scalar refused, `recipe: # comment`
# accepted, inline `target: {...}` refused with the inline-target message.
flow_recipe = write('s2-recipe-flow.yaml', 'recipe: {schema: 2}\ntarget:\n  vendor: apple\n  endpoint: metal\n')
q_rc, _, q_err = run_quickdevice(profile_apple10, None, [flow_recipe])
assert q_rc != 0 and 'InvalidYaml' in q_err, (q_rc, q_err)
scalar_recipe = write('s2-recipe-scalar.yaml', 'recipe: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n')
q_rc, _, q_err = run_quickdevice(profile_apple10, None, [scalar_recipe])
assert q_rc != 0 and 'InvalidYaml' in q_err, (q_rc, q_err)
comment_recipe = write('s2-recipe-comment.yaml', 'recipe: # comment\n  schema: 2\ntarget:\n  vendor: apple\n  endpoint: metal\n')
q_rc, decisions, q_err = run_quickdevice(profile_apple10, None, [comment_recipe])
assert q_rc == 0, (q_rc, q_err)
assert [(d['name'], d['recipe']) for d in decisions if d['matched']] == [('metal/s2-recipe-comment', comment_recipe)], decisions
flow_target = write('s2-target-flow.yaml', 'recipe:\n  schema: 2\ntarget: {vendor: apple, gpu_family: apple10}\n')
q_rc, _, q_err = run_quickdevice(profile_apple10, None, [flow_target])
assert q_rc != 0 and 'MissingTarget' in q_err and 'inline target maps are not supported' in q_err, (q_rc, q_err)

for idx, cap in enumerate(('capabilities: [nax_int8]\n',
                           'capabilities: {nax_int8: true}\n',
                           'capabilities:\n  nax_int8: true\n')):
    cap_profile = write(f'parity-capabilities-{idx}.yaml',
                        'schema_version: 1\nvendor: apple\nendpoints: [metal]\nfeatures: [nax_int8]\n' + cap)
    q_rc, _, _ = run_quickdevice(cap_profile, None, [apple_chain_v2[0]])
    kp = subprocess.run([qpk, 'list', '--device', cap_profile], stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=work, env=env)
    assert q_rc != 0 and kp.returncode != 0, (idx, q_rc, kp.returncode)

agree_a = write('s2-agree-a.yaml', 'recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  os: macos\n')
agree_b = write('s2-agree-b.yaml', 'recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  arch: arm64\n')
q_rc, _, q_err = run_quickdevice(profile_apple10, None, [agree_a, agree_b])
assert q_rc != 0 and 'AmbiguousOffChain' in q_err and 's2-agree-a' in q_err and 's2-agree-b' in q_err, (q_rc, q_err)

dup_d1 = os.path.join(work, 'dup1', 'metal')
dup_d2 = os.path.join(work, 'dup2', 'metal')
os.makedirs(dup_d1, exist_ok=True)
os.makedirs(dup_d2, exist_ok=True)
dup_a = os.path.join(dup_d1, 'same.yaml')
dup_b = os.path.join(dup_d2, 'same.yaml')
with open(dup_a, 'w') as f:
    f.write('recipe:\n  schema: 2\ntarget:\n  vendor: apple\n')
with open(dup_b, 'w') as f:
    f.write('recipe:\n  schema: 2\ntarget:\n  vendor: amd\n')
q_rc, _, q_err = run_quickdevice(profile_apple10, None, [dup_a, dup_b])
assert q_rc != 0 and 'DuplicateEntry' in q_err and 'metal/same' in q_err, (q_rc, q_err)

metal_only = write('s2-metal-only.yaml', 'recipe:\n  schema: 2\ntarget:\n  endpoint: metal\n')
q_rc, decisions, q_err = run_quickdevice(profile_apple10, 'cpu', [metal_only])
assert q_rc == 0 and [d for d in decisions if d['matched']] == [], (q_rc, decisions, q_err)
# fsopen (#368, #425, D03-D06): quickdevice CLI refuses FIFOs without hanging,
# refuses symlinked ./quickdevice.yaml, and declare never overwrites an oversize file.
fs_dir = os.path.join(work, 'qd-fsopen')
os.makedirs(fs_dir, exist_ok=True)
fifo_file = os.path.join(fs_dir, 'trap.yaml')
os.mkfifo(fifo_file)
clean_env = {k: v for k, v in os.environ.items() if k not in ('QUICKDEVICE_FILE', 'QPK_DEVICE')}
clean_env['HOME'] = fs_dir

# D04: show --file <fifo>
p = subprocess.run([qd_bin, 'show', '--file', fifo_file, '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)

# D05: check --recipe <fifo>
p = subprocess.run([qd_bin, 'check', '--file', profile_apple10, '--recipe', fifo_file, '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)

# D03: implicit ./quickdevice.yaml FIFO and symlink refused by probe
proj_fifo = os.path.join(fs_dir, 'quickdevice.yaml')
os.mkfifo(proj_fifo)
p = subprocess.run([qd_bin, 'probe', '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)
os.unlink(proj_fifo)

outside_ov = os.path.join(work, 'outside-ov.yaml')
with open(outside_ov, 'w') as fh:
    fh.write('name: outside-ov\n')
os.symlink(outside_ov, proj_fifo)
p = subprocess.run([qd_bin, 'probe', '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'IsSymlink' in p.stderr, (p.returncode, p.stderr)
os.unlink(proj_fifo)

# D06: declare on >2 MiB file fails closed with TooLarge and does NOT overwrite the user's file
big_decl = os.path.join(fs_dir, 'big-declare.yaml')
big_len = 2 * 1024 * 1024 + 64
with open(big_decl, 'wb') as fh:
    fh.write(b'# ' + b'x' * (big_len - 2))
p = subprocess.run([qd_bin, 'declare', '--file', big_decl, '--no-metal', '--tag', 'x'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'TooLarge' in p.stderr, (p.returncode, p.stderr)
assert os.path.getsize(big_decl) == big_len, os.path.getsize(big_decl)

# #503: quickdevice emits scalars through qsyaml's writer so number-like strings ("26.2",
# "1e3", "0x10"), indicator starts ("-x"), and control bytes round-trip into qpk's loader.
rt_dir = os.path.join(work, 'qd-yaml-503')
os.makedirs(rt_dir, exist_ok=True)
with open(os.path.join(rt_dir, 'quickpack.yaml'), 'w') as fh:
    fh.write('package:\n  name: rt503\n  version: 0.1.0\n')
seed_profile = os.path.join(rt_dir, 'seed.yaml')
with open(seed_profile, 'w') as fh:
    fh.write(
        'schema_version: 1\n'
        'name: "seed"\n'
        'device_id: "?q"\n'
        'chip: "- x"\n'
        'vendor: apple\n'
        'arch: arm64\n'
        'os: macos\n'
        'gpu_family: "-x"\n'
        'endpoints:\n'
        '  - metal\n'
        'runtime_abi: "0x10"\n'
        'driver_version: "1e3"\n'
        'os_version: "26.2"\n'
        'features: []\n'
        'tags: []\n'
        'overrides:\n'
        '  NUM_VER: "26.2"\n'
    )
p = subprocess.run(
    [qd_bin, 'declare', '--file', seed_profile, '--no-metal', '--name', 'ctrl\x08\x0cname'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

with open(seed_profile, 'rb') as fh:
    emitted_bytes = fh.read()
assert b'os_version: "26.2"\n' in emitted_bytes, emitted_bytes
assert b'driver_version: "1e3"\n' in emitted_bytes, emitted_bytes
assert b'runtime_abi: "0x10"\n' in emitted_bytes, emitted_bytes
assert b'device_id: "?q"\n' in emitted_bytes, emitted_bytes
assert b'chip: "- x"\n' in emitted_bytes, emitted_bytes
assert b'\x08' not in emitted_bytes and b'\x0c' not in emitted_bytes, emitted_bytes
assert b'name: "ctrl\\b\\fname"\n' in emitted_bytes, emitted_bytes

p = subprocess.run(
    [qpk, 'list', '--device', seed_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# Live `quickdevice probe --yaml --no-overlay --no-metal` is accepted by qpk.
probed_profile = os.path.join(rt_dir, 'probed.yaml')
p = subprocess.run(
    [qd_bin, 'probe', '--yaml', '--no-overlay', '--no-metal'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stderr)
with open(probed_profile, 'w') as fh:
    fh.write(p.stdout)
p = subprocess.run(
    [qpk, 'list', '--device', probed_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# #532: second `quickdevice declare` on a profile with \b/\f stays byte-stable (no \\b drift),
# and `quickdevice` + `qpk` decode \b and \f identically.
esc_profile = os.path.join(rt_dir, 'esc-532.yaml')
p = subprocess.run(
    [qd_bin, 'declare', '--file', esc_profile, '--no-metal', '--os', 'linux', '--arch', 'x86_64', '--name', 'a\x08b\x0cc'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(esc_profile, 'rb') as fh:
    first_bytes = fh.read()
assert b'name: "a\\bb\\fc"\n' in first_bytes, first_bytes

p = subprocess.run(
    [qd_bin, 'declare', '--file', esc_profile, '--no-metal', '--tag', 't9'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(esc_profile, 'rb') as fh:
    second_bytes = fh.read()
assert b'name: "a\\bb\\fc"\n' in second_bytes, second_bytes
assert b'\\\\b' not in second_bytes and b'\\\\f' not in second_bytes, second_bytes

p = subprocess.run(
    [qpk, 'list', '--device', esc_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# #530: `quickdevice declare` refuses unrepresentable control bytes (0x01) with
# UnrepresentableScalar and writes no file.
unrep_profile = os.path.join(rt_dir, 'unrep-530.yaml')
p = subprocess.run(
    [qd_bin, 'declare', '--file', unrep_profile, '--no-metal', '--name', 'a\x01b'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode != 0 and 'UnrepresentableScalar' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)
assert not os.path.exists(unrep_profile), 'unrepresentable declare must not create output file'

# ── #620: Single complete-profile reader parity (`quickdevice` vs `qpk`) ──────
p620_dir = os.path.join(rt_dir, 'p620')
os.makedirs(p620_dir, exist_ok=True)
with open(os.path.join(p620_dir, 'quickpack.yaml'), 'w') as fh:
    fh.write('package:\n  name: p620\n  version: 0.1.0\n')
key_re = re.compile(r"\(key '([^']+)'\):\s*([^\n]+)")

# #866: derive retired-alias refusal cases directly from yaml.zig's single RETIRED_ALIASES table.
yaml_src_path = os.path.join(repo, 'packages', 'quickdevice', 'src', 'yaml.zig')
with open(yaml_src_path, 'r') as fh:
    yaml_src = fh.read()
retired_block = re.search(r'const RETIRED_ALIASES = \[_\]RetiredAlias\{(.*?)\n\};', yaml_src, re.S)
assert retired_block is not None, 'RETIRED_ALIASES table not found in packages/quickdevice/src/yaml.zig'
retired_entries = re.findall(r'\.alias\s*=\s*"([^"]+)"\s*,\s*\.guidance\s*=\s*"([^"]+)"', retired_block.group(1))
assert len(retired_entries) >= 11, ('unexpected RETIRED_ALIASES count', retired_entries)
retired_alias_cases = [
    (f'alias_{alias}', f'{alias}: x\nendpoints: [metal]\n', alias, [guidance])
    for alias, guidance in retired_entries
]

refusal_cases = retired_alias_cases + [
    ('map_endpoints', 'endpoints:\n  metal: true\n', 'endpoints', ['list']),
    ('map_features', 'endpoints: [metal]\nfeatures:\n  nax: true\n', 'features', ['list']),
    ('map_tags', 'endpoints: [metal]\ntags:\n  fast: true\n', 'tags', ['list']),
    ('sec_host', 'host:\n  os: macos\n', 'host', ['flat']),
    ('sec_hardware', 'hardware:\n  vram_gb: 64\n', 'hardware', ['flat']),
    ('sec_gpu', 'gpu:\n  gpu_cores: 40\n', 'gpu', ['flat']),
    ('sec_memory', 'memory:\n  vram_gb: 64\n', 'memory', ['flat']),
    ('device_siblings', 'device:\n  vendor: apple\nvendor: apple\n', 'device', ['sibling']),
    ('device_scalar', 'device: apple-m5\n', 'device', ['device_id']),
    ('bad_vendor', 'vendor: bogus\nendpoints: [metal]\n', 'vendor', ['vendor']),
    ('bad_arch', 'arch: riscv64\nendpoints: [metal]\n', 'arch', ['arch']),
    ('bad_os', 'os: plan9\nendpoints: [metal]\n', 'os', ['os']),
    ('bad_ep_dash', 'endpoints: ["-metal"]\n', 'endpoints', ['endpoint']),
    ('bad_ep_default', 'endpoints: [default]\n', 'endpoints', ['default']),
    ('bad_ep_unknown', 'endpoints: [unknown]\n', 'endpoints', ['unknown']),
    ('bad_ov_key', 'endpoints: [metal]\noverrides:\n  BAD-KEY: "1"\n', 'BAD-KEY', ['C identifier']),
    ('bad_ov_val_nl', 'endpoints: [metal]\noverrides:\n  GOOD_KEY: "a\\nb"\n', 'GOOD_KEY', ['override']),
    ('ov_add_ep', 'add_endpoints: [metal]\n', 'add_endpoints', ['overlay']),
    ('ov_rem_ep', 'remove_endpoints: [metal]\n', 'remove_endpoints', ['overlay']),
    ('ov_add_feat', 'add_features: [metal4]\n', 'add_features', ['overlay']),
    ('ov_rem_feat', 'remove_features: [metal4]\n', 'remove_features', ['overlay']),
    ('ov_add_tags', 'add_tags: [t1]\n', 'add_tags', ['overlay']),
    ('ov_rem_tags', 'remove_tags: [t1]\n', 'remove_tags', ['overlay']),
    ('empty_doc', '# only a comment\n', '<document>', ['empty']),
    ('quoted_int', 'vram_gb: "64"\nendpoints: [metal]\n', 'vram_gb', ['integer']),
    ('bad_schema', 'schema_version: 2\nendpoints: [metal]\n', 'schema_version', ['schema_version']),
    ('capabilities', 'capabilities: [metal4]\nendpoints: [metal]\n', 'capabilities', ['features']),
    ('unknown_scalar', 'recommended_working_set_byte: 68719476736\nendpoints: [metal]\n', 'recommended_working_set_byte', ['unknown key']),
]

for idx, (slug, text, want_key, want_msg_tokens) in enumerate(refusal_cases):
    fpath = os.path.join(p620_dir, f'r{idx:02d}.yaml')
    with open(fpath, 'w') as fh:
        fh.write(text)
    p_qd = subprocess.run([qd_bin, 'show', '--file', fpath], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    p_qpk = subprocess.run([qpk, 'list', '--device', fpath], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    out_qd = p_qd.stdout + p_qd.stderr
    out_qpk = p_qpk.stdout + p_qpk.stderr
    assert p_qd.returncode != 0, (slug, 'quickdevice accepted', out_qd)
    assert p_qpk.returncode != 0, (slug, 'qpk accepted', out_qpk)
    m_qd = key_re.search(out_qd)
    m_qpk = key_re.search(out_qpk)
    assert m_qd is not None, (slug, 'quickdevice missing (key ...)', out_qd)
    assert m_qpk is not None, (slug, 'qpk missing (key ...)', out_qpk)
    assert m_qd.group(1) == m_qpk.group(1) == want_key, (slug, m_qd.group(1), m_qpk.group(1), want_key)
    for tok in want_msg_tokens:
        assert tok in m_qd.group(2), (slug, 'quickdevice msg missing token', tok, m_qd.group(2))
        assert tok in m_qpk.group(2), (slug, 'qpk msg missing token', tok, m_qpk.group(2))

# Cross-tool acceptance parity: overrides: null, optional scalar key, sole device: wrapper.
for idx, (slug, text) in enumerate([
    ('overrides_null', 'schema_version: 1\ndevice_id: parity-dev\nvendor: apple\nos: macos\narch: arm64\nendpoints: [metal]\noverrides: null\n'),
    ('optional_scalar', 'schema_version: 1\ndevice_id: parity-dev\nvendor: apple\nos: macos\narch: arm64\nendpoints: [metal]\nslc_exclusive_bytes: 67108864\n'),
    ('device_wrapper', 'device:\n  schema_version: 1\n  device_id: parity-dev\n  vendor: apple\n  os: macos\n  arch: arm64\n  endpoints: [metal]\n'),
]):
    fpath = os.path.join(p620_dir, f'a{idx:02d}.yaml')
    with open(fpath, 'w') as fh:
        fh.write(text)
    p_qd = subprocess.run([qd_bin, 'show', '--file', fpath, '--json'], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    p_qpk = subprocess.run([qpk, 'list', '--device', fpath], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    assert p_qd.returncode == 0, (slug, 'quickdevice failed', p_qd.stdout, p_qd.stderr)
    assert p_qpk.returncode == 0, (slug, 'qpk failed', p_qpk.stdout, p_qpk.stderr)
    qd_obj = json.loads(p_qd.stdout)
    assert qd_obj['device_id'] == 'parity-dev' and qd_obj['vendor'] == 'apple' and qd_obj['endpoints'] == ['metal'], (slug, qd_obj)

# #866: `quickdevice declare --file` refuses overlay keys and retired aliases with the exact
# same `(key '...')` diagnostic as `show --file` and leaves the existing file untouched.
for slug, bad_text, want_key, want_tok in [
    ('decl_overlay_key', 'schema_version: 1\nendpoints: [metal]\nadd_features: [nax_int8]\n', 'add_features', 'overlay'),
    ('decl_retired_alias', 'schema_version: 1\nid: apple-m5\nendpoints: [metal]\n', 'id', 'device_id'),
]:
    fpath = os.path.join(p620_dir, f'{slug}.yaml')
    with open(fpath, 'w') as fh:
        fh.write(bad_text)
    p_show = subprocess.run([qd_bin, 'show', '--file', fpath], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    p_decl = subprocess.run([qd_bin, 'declare', '--file', fpath, '--no-metal', '--tag', 'extra'], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    out_show = p_show.stdout + p_show.stderr
    out_decl = p_decl.stdout + p_decl.stderr
    assert p_show.returncode != 0 and p_decl.returncode != 0, (slug, p_show.returncode, p_decl.returncode, out_decl)
    m_show = key_re.search(out_show)
    m_decl = key_re.search(out_decl)
    assert m_show is not None and m_decl is not None, (slug, out_show, out_decl)
    assert m_show.group(1) == m_decl.group(1) == want_key, (slug, m_show.group(1), m_decl.group(1))
    assert m_show.group(2) == m_decl.group(2) and want_tok in m_decl.group(2), (slug, m_show.group(2), m_decl.group(2))
    with open(fpath, 'r') as fh:
        assert fh.read() == bad_text, (slug, 'declare modified refused file')

# #620 Test 5: `quickdevice declare` refuses invalid endpoints/override keys before writing.
for slug, extra_args in [
    ('decl_bad_ep_slash', ['--endpoint', 'bad/ep']),
    ('decl_bad_ep_default', ['--endpoint', 'default']),
    ('decl_bad_ep_unknown', ['--endpoint', 'unknown']),
    ('decl_bad_ov_key', ['--override', '123BAD=1']),
]:
    out_p = os.path.join(p620_dir, f'{slug}.yaml')
    p = subprocess.run(
        [qd_bin, 'declare', '--file', out_p, '--no-metal'] + extra_args,
        cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
    )
    assert p.returncode != 0, (slug, p.stdout, p.stderr)
    assert not os.path.exists(out_p), (slug, 'declare wrote invalid profile')

existing_bad = os.path.join(p620_dir, 'existing-bad.yaml')
orig_bad_bytes = 'schema_version: 1\nvendor: apple\nendpoints: ["-bad"]\n'
with open(existing_bad, 'w') as fh:
    fh.write(orig_bad_bytes)
p = subprocess.run(
    [qd_bin, 'declare', '--file', existing_bad, '--no-metal', '--tag', 't1'],
    cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode != 0, ('existing_bad declare succeeded', p.stdout, p.stderr)
with open(existing_bad) as fh:
    assert fh.read() == orig_bad_bytes, 'existing_bad was modified'

# #415 (Guard Test 8): `quickdevice declare --file <existing>` never flips missing -> declared.
prov_profile = os.path.join(rt_dir, 'prov-415.yaml')
with open(prov_profile, 'w') as fh:
    fh.write(
        'schema_version: 1\n'
        'name: Prov Test\n'
        'device_id: prov-test\n'
        'chip: Test Chip\n'
        'vendor: apple\n'
        'arch: arm64\n'
        'os: macos\n'
        'gpu_family: apple10\n'
        'endpoints: [metal]\n'
    )
p = subprocess.run(
    [qd_bin, 'show', '--file', prov_profile, '--json'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stderr)
before = json.loads(p.stdout)
missing_before = {k for k, v in before['provenance'].items() if v == 'missing'}
assert {'os_version', 'driver_version', 'runtime_abi', 'gpu_cores', 'vram_gb', 'unified_memory'}.issubset(missing_before), before['provenance']

p = subprocess.run(
    [qd_bin, 'declare', '--file', prov_profile, '--no-metal'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(prov_profile, 'r') as fh:
    prov_yaml = fh.read()
for absent_key in ('os_version:', 'driver_version:', 'runtime_abi:', 'gpu_cores:', 'vram_gb:', 'unified_memory:', 'features:', 'tags:', 'overrides:'):
    assert absent_key not in prov_yaml, (absent_key, prov_yaml)

p = subprocess.run(
    [qd_bin, 'show', '--file', prov_profile, '--json'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p.returncode == 0, (p.returncode, p.stderr)
after = json.loads(p.stdout)
for k in missing_before:
    assert after['provenance'][k] == 'missing', (k, after['provenance'])

# #415 (D5): `quickdevice declare` refuses unset flag values naming the flag.
for flag_args, flag_name in [
    (['--gpu-cores', '0'], '--gpu-cores'),
    (['--vram-gb', '0'], '--vram-gb'),
    (['--chip', ''], '--chip'),
    (['--chip', 'unknown'], '--chip'),
]:
    p = subprocess.run(
        [qd_bin, 'declare', '--file', prov_profile, '--no-metal'] + flag_args,
        cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
    )
    assert p.returncode != 0 and flag_name in (p.stdout + p.stderr), (flag_args, p.returncode, p.stdout, p.stderr)

# #826 S1: `qpk resolve --endpoint <foreign>` without --device fails closed and names --device <profile.yaml>.
foreign_ep = 'rdna4' if os.uname().sysname == 'Darwin' else 'metal'
p = subprocess.run(
    [qpk, 'resolve', '--endpoint', foreign_ep],
    cwd=repo, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
err_text = p.stdout + p.stderr
assert p.returncode != 0, (p.returncode, err_text)
assert f"endpoint '{foreign_ep}' is not supported by this host's devices" in err_text, err_text
assert '--device <profile.yaml>' in err_text, err_text
assert 'Specify --endpoint' not in err_text, err_text

# #826 S1: packages/backends/quickcuda (`default:` + `cuda:`) provides ONLY `cuda`.
quickcuda_dir = os.path.join(repo, 'packages', 'backends', 'quickcuda')
cuda_fixture = write('cuda_rtx3090.yaml', 'schema_version: 1\ndevice_id: nvidia-rtx-3090\nvendor: nvidia\nos: linux\narch: x86_64\nendpoints: [cuda]\n')
p_cuda_ok = subprocess.run(
    [qpk, 'resolve', '--device', cuda_fixture],
    cwd=quickcuda_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p_cuda_ok.returncode == 0, (p_cuda_ok.returncode, p_cuda_ok.stdout, p_cuda_ok.stderr)
assert 'endpoint: cuda' in p_cuda_ok.stdout, p_cuda_ok.stdout

if os.uname().sysname == 'Darwin':
    p_cuda_refuse = subprocess.run(
        [qpk, 'resolve'],
        cwd=quickcuda_dir, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
    )
    refuse_out = p_cuda_refuse.stdout + p_cuda_refuse.stderr
    assert p_cuda_refuse.returncode != 0, (p_cuda_refuse.returncode, refuse_out)
    assert '--device <profile.yaml>' in refuse_out, refuse_out

# #826 S1: CPU fallback prints "no usable GPU backend; using cpu" in both qpk and quickdevice check.
cpu_app = os.path.join(work, 'cpu-fallback-app')
os.makedirs(cpu_app, exist_ok=True)
with open(os.path.join(cpu_app, 'quickpack.yaml'), 'w') as fh:
    fh.write(
        'package:\n  name: cpu-only\n  version: 0.1.0\n'
        'entrypoints:\n  cpu:\n    library: libcpu.so\n    symbol: cpu_init\n'
    )
p_cpu_qpk = subprocess.run(
    [qpk, 'resolve'],
    cwd=cpu_app, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p_cpu_qpk.returncode == 0, (p_cpu_qpk.returncode, p_cpu_qpk.stdout, p_cpu_qpk.stderr)
assert 'endpoint: cpu' in p_cpu_qpk.stdout, p_cpu_qpk.stdout
assert 'no usable GPU backend; using cpu' in p_cpu_qpk.stderr, p_cpu_qpk.stderr
# #1400: CPU fallback must emit a single `qpk: device` summary line (never doubled)
# and must stay silent on stderr for quiet inspection commands (`path`, `tree`, `why`).
assert p_cpu_qpk.stderr.count('qpk: device ') == 1, p_cpu_qpk.stderr

cpu_dep = os.path.join(work, 'cpu-dep-1400')
os.makedirs(cpu_dep, exist_ok=True)
with open(os.path.join(cpu_dep, 'LICENSE'), 'w') as fh:
    fh.write('MIT License\nPermission is hereby granted, free of charge, without restriction.\n')
with open(os.path.join(cpu_dep, 'hello.txt'), 'w') as fh:
    fh.write('hello\n')
cpu_app2 = os.path.join(work, 'cpu-fallback-inspect-1400')
os.makedirs(cpu_app2, exist_ok=True)
with open(os.path.join(cpu_app2, 'quickpack.yaml'), 'w') as fh:
    fh.write(
        'package:\n  name: cpu-inspect\n  version: 0.1.0\n'
        'entrypoints:\n  cpu:\n    library: libcpu.so\n    symbol: cpu_init\n'
        f'libs:\n  cdep:\n    source: path\n    path: {cpu_dep}\n'
    )
p_cpu_inst = subprocess.run(
    [qpk, 'install'],
    cwd=cpu_app2, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p_cpu_inst.returncode == 0, (p_cpu_inst.returncode, p_cpu_inst.stdout, p_cpu_inst.stderr)
assert p_cpu_inst.stderr.count('qpk: device ') == 1, p_cpu_inst.stderr
assert 'no usable GPU backend; using cpu' in p_cpu_inst.stderr, p_cpu_inst.stderr
for quiet_cmd in (['path', 'cdep'], ['tree'], ['why', 'cdep']):
    p_q = subprocess.run(
        [qpk] + quiet_cmd,
        cwd=cpu_app2, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
    )
    assert p_q.returncode == 0, (quiet_cmd, p_q.returncode, p_q.stderr)
    assert 'qpk: device ' not in p_q.stderr, (quiet_cmd, p_q.stderr)
    assert 'no usable GPU backend' not in p_q.stderr, (quiet_cmd, p_q.stderr)

# #1400 (`--device <file>` path via loadDeviceProfileFile): CPU fallback from a profile
# with `endpoints: []` must emit the fallback notice once, inline on the `qpk: device ` line.
cpu_dev_prof = write(
    'cpu_only_profile_1400.yaml',
    'schema_version: 1\ndevice_id: cpu-box-1400\nos: linux\narch: arm64\nendpoints: []\n',
)
p_cpu_dev = subprocess.run(
    [qpk, 'resolve', '--device', cpu_dev_prof],
    cwd=cpu_app, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p_cpu_dev.returncode == 0, (p_cpu_dev.returncode, p_cpu_dev.stdout, p_cpu_dev.stderr)
assert 'endpoint: cpu' in p_cpu_dev.stdout, p_cpu_dev.stdout
assert p_cpu_dev.stderr.count('no usable GPU backend; using cpu') == 1, p_cpu_dev.stderr
dev_lines = [ln for ln in p_cpu_dev.stderr.splitlines() if ln.startswith('qpk: device ')]
assert len(dev_lines) == 1, p_cpu_dev.stderr
assert 'no usable GPU backend; using cpu' in dev_lines[0], p_cpu_dev.stderr

cpu_rec = write('cpu_fallback_recipe.yaml', 'recipe:\n  schema: 2\ntarget:\n  endpoint: cpu\n')
p_cpu_qd = subprocess.run(
    [qd_bin, 'check', '--recipe', cpu_rec],
    cwd=cpu_app, env=clean_env, capture_output=True, text=True, timeout=HANG_LIMIT_S,
)
assert p_cpu_qd.returncode == 0, (p_cpu_qd.returncode, p_cpu_qd.stdout, p_cpu_qd.stderr)
assert 'no usable GPU backend; using cpu' in p_cpu_qd.stderr, p_cpu_qd.stderr

# ── #366 / #687 / #826 S1c Proof Tests 1-8, 10 & README quickstart ──────────
ov_base = os.path.join(work, 's1c-overlay-tests')
ov_home = os.path.join(ov_base, 'home')
os.makedirs(ov_home, exist_ok=True)
ov_env = {'HOME': ov_home, 'PATH': os.environ['PATH']}

# Proof Test 1 (W11): init --out nope/../quickdevice.yaml writes template; probe exits 0.
t1_dir = os.path.join(ov_base, 't1')
os.makedirs(t1_dir, exist_ok=True)
p = subprocess.run([qd_bin, 'init', '--no-metal', '--out', 'nope/../quickdevice.yaml'], cwd=t1_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
p = subprocess.run([qd_bin, 'probe', '--no-metal'], cwd=t1_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# Proof Test 2 (W12 & W05): symlink leaf refused with "symlink" and target unchanged.
t2_dir = os.path.join(ov_base, 't2')
os.makedirs(t2_dir, exist_ok=True)
t2_target = os.path.join(t2_dir, 'quickdevice.yaml')
with open(t2_target, 'w') as fh:
    fh.write('schema_version: 1\noverrides: {}\n')
os.symlink('quickdevice.yaml', os.path.join(t2_dir, 'alias.yaml'))
p = subprocess.run([qd_bin, 'init', '--no-metal', '--out', 'alias.yaml'], cwd=t2_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'symlink' in (p.stdout + p.stderr).lower(), (p.returncode, p.stdout, p.stderr)
assert open(t2_target).read() == 'schema_version: 1\noverrides: {}\n'

t2_home = os.path.join(ov_base, 't2-home')
os.makedirs(os.path.join(t2_home, '.quickdevice'), exist_ok=True)
os.symlink(t2_target, os.path.join(t2_home, '.quickdevice', 'device.yaml'))
p = subprocess.run([qd_bin, 'init', '--no-metal', '--force'], cwd=t2_dir, env={'HOME': t2_home, 'PATH': os.environ['PATH']}, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'symlink' in (p.stdout + p.stderr).lower(), (p.returncode, p.stdout, p.stderr)
assert open(t2_target).read() == 'schema_version: 1\noverrides: {}\n'

# Proof Test 3 (W20): init --out other/quickdevice.yaml writes template; probe in other/ exits 0.
t3_dir = os.path.join(ov_base, 't3')
os.makedirs(t3_dir, exist_ok=True)
p = subprocess.run([qd_bin, 'init', '--no-metal', '--out', 'other/quickdevice.yaml'], cwd=t3_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
p = subprocess.run([qd_bin, 'probe', '--no-metal'], cwd=os.path.join(t3_dir, 'other'), env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# Proof Test 4 (W09): init --out "$PWD/quickdevice.yaml" writes template; probe exits 0.
t4_dir = os.path.join(ov_base, 't4')
os.makedirs(t4_dir, exist_ok=True)
p = subprocess.run([qd_bin, 'init', '--no-metal', '--out', os.path.join(t4_dir, 'quickdevice.yaml')], cwd=t4_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
p = subprocess.run([qd_bin, 'probe', '--no-metal'], cwd=t4_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# Proof Test 5 (D01): declare without --file writes $HOME/.quickdevice/device.yaml, leaves ./quickdevice.yaml absent.
t5_dir = os.path.join(ov_base, 't5')
t5_home = os.path.join(ov_base, 't5-home')
os.makedirs(t5_dir, exist_ok=True)
os.makedirs(t5_home, exist_ok=True)
p = subprocess.run([qd_bin, 'declare', '--no-metal', '--tag', 'custom-box'], cwd=t5_dir, env={'HOME': t5_home, 'PATH': os.environ['PATH']}, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
assert os.path.isfile(os.path.join(t5_home, '.quickdevice', 'device.yaml'))
assert not os.path.exists(os.path.join(t5_dir, 'quickdevice.yaml'))

# #2362: the user's file holds only what was declared, every program takes it, and a value that this
# computer refuses leaves it as it was.
t5_env = {'HOME': t5_home, 'PATH': os.environ['PATH']}
t5_file = os.path.join(t5_home, '.quickdevice', 'device.yaml')
with open(t5_file) as fh:
    t5_text = fh.read()
assert [l for l in t5_text.splitlines() if not l.startswith('#')] == ['schema_version: 1', 'add_tags:', '  - custom-box'], t5_text
p = subprocess.run([qd_bin, 'probe', '--no-metal', '--json'], cwd=t5_dir, env=t5_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0 and json.loads(p.stdout)['tags'] == ['custom-box'], (p.returncode, p.stdout, p.stderr)
t5_has_memory = json.loads(p.stdout)['provenance']['total_memory_bytes'] != 'missing'  # not on a computer without a GPU
p =subprocess.run([qpk, 'list'], cwd=rt_dir, env=t5_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
for flag_args, want_key in [(['--feature', 'metal4'], 'features')] + ([(['--vram-gb', '7777'], 'vram_gb')] if t5_has_memory else []):
    p = subprocess.run([qd_bin, 'declare', '--no-metal'] + flag_args, cwd=t5_dir, env=t5_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    m = key_re.search(p.stderr)
    assert p.returncode != 0 and m is not None and m.group(1) == want_key, (flag_args, p.returncode, p.stderr)
    with open(t5_file) as fh:
        assert fh.read() == t5_text, flag_args
# #2090: an empty, blank or spaced override key gets the same refusal for the user's file and a complete
# profile, and neither file changes.
t5_complete = os.path.join(t5_dir, 'complete-2090.yaml')
t5_complete_text = 'schema_version: 1\ndevice_id: parity-dev\nvendor: apple\nos: macos\narch: arm64\nendpoints: [metal]\n'
with open(t5_complete, 'w') as fh:
    fh.write(t5_complete_text)
for ov_arg in ['=1', '  =1', ' TILE=1']:
    want_key = ov_arg.split('=', 1)[0]
    for path, text in [(t5_file, t5_text), (t5_complete, t5_complete_text)]:
        p = subprocess.run([qd_bin, 'declare', '--no-metal', '--file', path, '--override', ov_arg], cwd=t5_dir, env=t5_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
        want = f"quickdevice declare: '{path}' was not changed (key '{want_key}'): invalid override key (must be a C identifier [A-Za-z_][A-Za-z0-9_]*)"
        assert p.returncode == 1 and want in p.stderr.splitlines(), (ov_arg, path, p.returncode, p.stdout, p.stderr)
        with open(path) as fh:
            assert fh.read() == text, (ov_arg, path)
# The same file under another path gets the same check, before and after it exists.
t5_link = os.path.join(ov_base, 't5-link')
os.symlink(t5_home, t5_link)
t5_new_home = os.path.join(ov_base, 't5-new-home')
os.makedirs(t5_new_home)
for home, cwd, spelling in (
    (t5_home, os.path.dirname(t5_file), './device.yaml'),
    (t5_home, t5_dir, f'{t5_home}//.quickdevice/../.quickdevice/device.yaml'),
    (t5_home, t5_dir, os.path.join(t5_link, '.quickdevice', 'device.yaml')),
    (t5_new_home, t5_new_home, '.quickdevice/device.yaml'),
):
    env = {'HOME': home, 'PATH': os.environ['PATH']}
    p = subprocess.run([qd_bin, 'declare', '--no-metal', '--file', spelling, '--feature', 'metal4'], cwd=cwd, env=env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    m = key_re.search(p.stderr)
    assert p.returncode != 0 and m is not None and m.group(1) == 'features', (spelling, p.returncode, p.stderr)
with open(t5_file) as fh:
    assert fh.read() == t5_text
assert not os.path.exists(os.path.join(t5_new_home, '.quickdevice', 'device.yaml'))
p = subprocess.run([qd_bin, 'init', '--no-metal', '--out', 'QuickDevice.yaml'], cwd=t5_dir, env=t5_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'lower case' in p.stderr, (p.returncode, p.stderr)

# Proof Test 6 (D05): declare --file quickdevice.yaml and QuickDevice.yaml both refused.
for bad_name in ('quickdevice.yaml', 'QuickDevice.yaml'):
    p = subprocess.run([qd_bin, 'declare', '--no-metal', '--file', bad_name, '--tag', 'x'], cwd=t5_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    assert p.returncode != 0 and 'project overlay' in (p.stdout + p.stderr).lower(), (bad_name, p.returncode, p.stdout, p.stderr)

# Proof Test 7 (W04): relative HOME=. -> init refuses and asks for --out; probe ignores ./.quickdevice/device.yaml.
t7_dir = os.path.join(ov_base, 't7')
os.makedirs(os.path.join(t7_dir, '.quickdevice'), exist_ok=True)
with open(os.path.join(t7_dir, '.quickdevice', 'device.yaml'), 'w') as fh:
    fh.write('schema_version: 1\nadd_tags: [smuggled-rel-home]\n')
rel_env = {'HOME': '.', 'PATH': os.environ['PATH']}
p = subprocess.run([qd_bin, 'init', '--no-metal'], cwd=t7_dir, env=rel_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and '--out' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)
p = subprocess.run([qd_bin, 'probe', '--no-metal', '--json'], cwd=t7_dir, env=rel_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0 and 'smuggled-rel-home' not in p.stdout, (p.returncode, p.stdout, p.stderr)

# Proof Test 8 (L10 & Q01) & Proof Test 10 (show --file / check --file):
# template in ./quickdevice.yaml refused by QUICKDEVICE_FILE, qpk --device, QPK_DEVICE, show --file, check --file.
t8_dir = os.path.join(ov_base, 't8')
os.makedirs(t8_dir, exist_ok=True)
with open(os.path.join(t8_dir, 'quickpack.yaml'), 'w') as fh:
    fh.write('package:\n  name: t8\n  version: 0.1.0\n')
p = subprocess.run([qd_bin, 'init', '--no-metal', '--out', 'quickdevice.yaml'], cwd=t8_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

env_l10 = dict(ov_env, QUICKDEVICE_FILE='quickdevice.yaml')
p = subprocess.run([qd_bin, 'probe', '--no-metal'], cwd=t8_dir, env=env_l10, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'narrowing project overlay' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)

p = subprocess.run([qpk, 'list', '--device', 'quickdevice.yaml'], cwd=t8_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'narrowing project overlay' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)

env_q01 = dict(ov_env, QPK_DEVICE='./quickdevice.yaml')
p = subprocess.run([qpk, 'list'], cwd=t8_dir, env=env_q01, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'narrowing project overlay' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)

p = subprocess.run([qd_bin, 'show', '--no-metal', '--file', 'quickdevice.yaml'], cwd=t8_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'narrowing project overlay' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)

p = subprocess.run([qd_bin, 'check', '--no-metal', '--file', 'quickdevice.yaml', '--recipe', cpu_rec], cwd=t8_dir, env=ov_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode != 0 and 'narrowing project overlay' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)

# A misspelled key is refused in every kind of device file, and the message names the file and the key (#2021).
t9_dir = os.path.join(ov_base, 't9')
t9_home = os.path.join(ov_base, 't9-home')
os.makedirs(os.path.join(t9_home, '.quickdevice'), exist_ok=True)
os.makedirs(t9_dir, exist_ok=True)
with open(os.path.join(t9_dir, 'quickpack.yaml'), 'w') as fh:
    fh.write('package:\n  name: t9\n  version: 0.1.0\n')
t9_env = {'HOME': t9_home, 'PATH': os.environ['PATH']}
t9_user = os.path.join(t9_home, '.quickdevice', 'device.yaml')
t9_file = os.path.join(t9_dir, 'env.yaml')
t9_probe = [[qd_bin, 'probe', '--no-metal'], [qd_bin, 'show', '--no-metal'], [qd_bin, 'check', '--no-metal', '--recipe', cpu_rec]]
t9_cases = (
    (t9_user, {}, t9_probe + [[qpk, 'list']]),
    (os.path.join(t9_dir, 'quickdevice.yaml'), {}, t9_probe + [[qpk, 'list']]),
    (t9_file, {'QUICKDEVICE_FILE': t9_file}, t9_probe),
    (t9_file, {}, [[qd_bin, 'show', '--file', t9_file], [qpk, 'list', '--device', t9_file]]),
)
for path, extra, commands in t9_cases:
    with open(path, 'w') as fh:
        fh.write('recommended_working_set_byte: 68719476736\n')
    for command in commands:
        p = subprocess.run(command, cwd=t9_dir, env=dict(t9_env, **extra), capture_output=True, text=True, timeout=HANG_LIMIT_S)
        assert p.returncode != 0, (command, path, p.stdout, p.stderr)
        for want in (os.path.basename(path), "'recommended_working_set_byte'", 'unknown key'):
            assert want in p.stderr, (command, path, want, p.stderr)
    os.unlink(path)

# README quickstart + qpk overlay note (#826 S1c F3):
qs_dir = os.path.join(ov_base, 'quickstart')
qs_home = os.path.join(ov_base, 'quickstart-home')
os.makedirs(qs_dir, exist_ok=True)
os.makedirs(qs_home, exist_ok=True)
qs_env = {'HOME': qs_home, 'PATH': os.environ['PATH']}
p = subprocess.run([qd_bin, 'init'], cwd=qs_dir, env=qs_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
p = subprocess.run([qpk, 'init', 'my-llm-app'], cwd=qs_dir, env=qs_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
p = subprocess.run([qpk, 'install'], cwd=qs_dir, env=qs_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# Narrowing ./quickdevice.yaml overlay causes qpk status line to name the overlay.
with open(os.path.join(qs_dir, 'quickdevice.yaml'), 'w') as fh:
    fh.write('schema_version: 1\nremove_features: [metal4]\noverrides:\n  CUSTOM_OV_NOTE: "1"\n')
p = subprocess.run([qpk, 'install'], cwd=qs_dir, env=qs_env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
assert 'project overlay ./quickdevice.yaml' in p.stderr, (p.stdout, p.stderr)

print('qpk/quickdevice parity checks passed')
PY
echo 'qpk device profile checks passed'
