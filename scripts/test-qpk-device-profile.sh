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
trap 'rm -rf "$work"' EXIT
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
mkdir home
run_qpk() {
  env -i HOME="$work/home" PATH="$PATH" "$qpk" "$@"
}
inspect() {
  local expected=$1
  shift
  run_qpk recipe inspect "$@" >inspect.log 2>&1 || { cat inspect.log >&2; exit 1; }
  grep -Fq "Matches current host: $expected" inspect.log || { cat inspect.log >&2; exit 1; }
}
reject() {
  if run_qpk "$@" >reject.log 2>&1; then
    echo "Unexpected success for $*" >&2
    exit 1
  fi
}
inspect YES "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml"
inspect NO "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple9.yaml"
inspect YES "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple9.yaml"
inspect NO "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple10.yaml" --endpoint cpu
inspect YES "$repo/recipes/rdna4-gfx1201.yaml" --device "$fixtures/gfx1201.yaml" --endpoint rdna4
inspect NO "$repo/recipes/rdna4-gfx1201.yaml" --device "$fixtures/gfx1201.yaml" --endpoint hip
inspect YES "$repo/recipes/m5-ultra-512.yaml" --device "$fixtures/apple-m5-ultra-512.yaml"
inspect NO "$repo/recipes/m5-ultra-512.yaml" --device "$fixtures/apple10.yaml"
reject recipe inspect "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml" --endpoint cuda

cat > target.yaml <<'YAML'
recipe:
  name: rocm
target:
  runtime_abi: qs-1
  driver_version: "ROCm 6.10"
  unified_memory: false
YAML
inspect YES target.yaml --device "$fixtures/gfx1201.yaml"
sed 's/qs-1/qs-2/' target.yaml > abi.yaml
sed 's/6.10/6.11/' target.yaml > driver.yaml
inspect NO abi.yaml --device "$fixtures/gfx1201.yaml"
inspect NO driver.yaml --device "$fixtures/gfx1201.yaml"
for predicate in 'unified_memory: false' 'endpoint: cpu' 'vendor: apple' 'arch: arm64'; do
  printf 'target:\n  %s\n' "$predicate" > unknown.yaml
  inspect NO unknown.yaml --device "$fixtures/unknown.yaml"
done
for predicate in 'arch: "*"' 'os: "*"' 'vendor: "*"' 'device_id: "*"' 'gpu_family: "apple10*"' 'chip: "Apple M5?"' 'max_vram_gb: 16' 'min_gpu_cores: 64' 'min_driver_version: "ROCm 6.9"' 'devices_any: [m5]'; do
  printf 'target:\n  %s\n' "$predicate" > glob.yaml
  reject recipe inspect glob.yaml --device "$fixtures/gfx1201.yaml"
done
printf 'schema_version: 2\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'schema_version: 1\nvram_gb: 8\nmemory_gib: 16\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'overrides:\n  TILE: 8\n  TILE: 16\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'target:\n  runtime_abii: qs-1\n' > typo.yaml
reject recipe inspect typo.yaml --device "$fixtures/gfx1201.yaml"

cat > quickpack.yaml <<'YAML'
package:
  name: profile-consumer
  version: 1.0.0
scripts:
  report: 'echo "$QPK_ENDPOINT/$TILE/$BASE" > result'
YAML
cat > profile.yaml <<'YAML'
device:
  schema_version: 1
  endpoints: [cpu, metal]
  features: [tuned]
  overrides:
    QUICKSILVER_ENDPOINT: metal
    TILE: 8
    BASE: stable
YAML
for n in 16 32; do
  echo "$n" > "$n.txt"
done
cat > 16.yaml <<'YAML'
recipe:
  name: tune-16
target:
  endpoint: metal
env:
  TILE: "16"
YAML
cat > 32.yaml <<'YAML'
recipe:
  name: tune-32
  fallback: tune-16
target:
  endpoint: metal
  required_features: [tuned]
env:
  TILE: "32"
YAML
cat > patch-16.yaml <<'YAML'
recipe:
  name: patch-16
target:
  endpoint: metal
overrides:
  libs:
    example:
      patches:
        - path: 16.txt
          replace: src/value.txt
YAML
cat > patch-32.yaml <<'YAML'
recipe:
  name: patch-32
  fallback: patch-16
target:
  endpoint: metal
overrides:
  libs:
    example:
      patches:
        - path: 32.txt
          replace: src/value.txt
YAML
report() {
  local expected=$1
  shift
  rm -f result
  run_qpk run --device profile.yaml "$@" report
  grep -Fxq "$expected" result
}
report metal/32/stable --recipe 16.yaml --recipe 32.yaml
report metal/32/stable --recipe 32.yaml --recipe 16.yaml
report cpu/8/stable --endpoint cpu --recipe 16.yaml --recipe 32.yaml
report metal/8/stable
rm -f result
reject run --device profile.yaml --recipe patch-16.yaml --recipe patch-32.yaml report
grep -Fq ConflictingPatchReplacement reject.log
test ! -e result
cat > offchain.yaml <<'YAML'
recipe:
  name: offchain
target:
  endpoint: metal
env:
  TILE: "99"
YAML
reject run --device profile.yaml --recipe offchain.yaml --recipe 16.yaml report
grep -Fq AmbiguousOffChain reject.log
mkdir -p nax
cat > nax/quickpack.yaml <<'YAML'
package:
  name: nax-consumer
  version: 1.0.0
scripts:
  show: 'echo "$QPK_SETTING_NAX" > nax.out'
YAML
for order in "$qd/recipes/apple-nax.yaml,$qd/recipes/apple-metal.yaml" "$qd/recipes/apple-metal.yaml,$qd/recipes/apple-nax.yaml"; do
  rm -f nax/nax.out
  (cd nax && env -i HOME="$work/home" PATH="$PATH" QPK_RECIPES="$order" "$qpk" run --device "$fixtures/apple10.yaml" show)
  test "$(cat nax/nax.out)" = "1"
done
# Parity: qpk and quickdevice check must agree on the same profile + recipe set.
python3 - "$qpk" "$quickdevice_bin" "$work" "$qd" "$repo" <<'PY'
import json, os, subprocess, sys

qpk, qd_bin, work, qd, repo = sys.argv[1:6]
fixtures = os.path.join(qd, 'src', 'fixtures')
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


def run_qpk(profile, endpoint, recipes):
    args = [qpk, 'run', '--device', profile]
    if endpoint:
        args += ['--endpoint', endpoint]
    for r in recipes:
        args += ['--recipe', r]
    args += ['report']
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=work, env=env)
    err = p.stderr.decode()
    applied = []
    skipped = []
    for line in err.splitlines():
        if line.startswith("qpk: applied recipe '"):
            rest = line[len("qpk: applied recipe '"):]
            name, _, tail = rest.partition("' (")
            path = tail.split(') for endpoint=', 1)[0]
            applied.append((name, path))
        elif line.startswith('qpk: skipping recipe '):
            skipped.append(line)
    return p.returncode, applied, skipped, err


def assert_parity(label, profile, endpoint, recipes, expect_rc, expect_refused=False):
    q_rc, decisions, q_err = run_quickdevice(profile, endpoint, recipes)
    k_rc, applied, skipped, k_err = run_qpk(profile, endpoint, recipes)
    assert q_rc == expect_rc, (label, 'quickdevice rc', q_rc, q_err)
    if expect_refused:
        assert k_rc != 0, (label, 'qpk accepted; quickdevice refused', k_err)
        assert q_rc != 0, (label, q_rc, q_err)
        return q_err, k_err
    assert k_rc == 0, (label, 'qpk rc', k_rc, k_err)
    assert decisions is not None, (label, 'no quickdevice decisions', q_err)
    qd_chain = [(d['name'], d['recipe']) for d in decisions if d['matched']]
    assert qd_chain == applied, (label, 'chain mismatch', qd_chain, applied)
    qd_selected = [(d['name'], d['recipe']) for d in decisions if d['selected']]
    k_selected = applied[-1:]
    assert qd_selected == k_selected, (label, 'selected mismatch', qd_selected, k_selected)
    return qd_chain, skipped


profile_m5u = os.path.join(fixtures, 'apple-m5-ultra-512.yaml')
apple_chain = [os.path.join(qd, 'recipes', 'apple-metal.yaml'),
               os.path.join(qd, 'recipes', 'apple-nax.yaml'),
               os.path.join(repo, 'recipes', 'm5-ultra-512.yaml')]
import itertools
for order in itertools.permutations(apple_chain):
    chain, _ = assert_parity('chain_order', profile_m5u, None, list(order), 0)
    assert chain == [('apple-metal', apple_chain[0]),
                     ('apple-nax', apple_chain[1]),
                     ('m5-ultra-512', apple_chain[2])], chain

profile_apple10 = os.path.join(fixtures, 'apple10.yaml')
root = write('parity-nroot.yaml', 'name: nroot\ntarget:\n  vendor: apple\n  endpoint: metal\n')
child = write('parity-nchild.yaml',
              'recipe:\n  name: nchild\n  fallback: nroot\ntarget:\n'
              '  vendor: apple\n  endpoint: metal\n  gpu_family: apple10\n')
chain, _ = assert_parity('top_level_name', profile_apple10, None, [child, root], 0)
assert chain == [('nroot', root), ('nchild', child)], chain

unnamed_apple = write('parity-unnamed-apple.yaml', 'target:\n  vendor: apple\n  endpoint: metal\n')
unnamed_amd = write('parity-unnamed-amd.yaml', 'target:\n  vendor: amd\n  endpoint: rdna4\n')
chain, _ = assert_parity('unnamed_recipes', profile_apple10, None, [unnamed_amd, unnamed_apple], 0)
assert [(n, p) for n, p in chain] == [(chain[0][0], unnamed_apple)], chain
assert chain[0][0].startswith('unnamed-') and len(chain[0][0]) == len('unnamed-') + 8, chain

targetless = write('parity-targetless.yaml', 'recipe:\n  name: targetless\nenv:\n  TILE: "16"\n')
assert_parity('targetless_refusal', profile_apple10, None, [targetless], 1, expect_refused=True)

# YAML-class R03/R04/R08: inline `recipe:` flow map or scalar refused, `recipe: # comment`
# accepted, inline `target: {...}` refused with the inline-target message, in both tools.
flow_recipe = write('parity-recipe-flow.yaml',
                    'recipe: {name: kid, fallback: apple-metal}\ntarget:\n  vendor: apple\n  endpoint: metal\n')
assert_parity('recipe_flow_refusal', profile_apple10, None, [flow_recipe], 1, expect_refused=True)
scalar_recipe = write('parity-recipe-scalar.yaml',
                      'recipe: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n')
assert_parity('recipe_scalar_refusal', profile_apple10, None, [scalar_recipe], 1, expect_refused=True)
comment_recipe = write('parity-recipe-comment.yaml',
                       'recipe: # comment\n  name: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n')
chain, _ = assert_parity('recipe_comment_accept', profile_apple10, None, [comment_recipe], 0)
assert chain == [('kid', comment_recipe)], chain
flow_target = write('parity-target-flow.yaml',
                    'recipe:\n  name: kid\ntarget: {vendor: apple, gpu_family: apple10}\n')
q_err, k_err = assert_parity('target_flow_refusal', profile_apple10, None, [flow_target], 1, expect_refused=True)
for text in (q_err, k_err):
    assert 'MissingTarget' in text and 'inline target maps are not supported' in text, text

for idx, cap in enumerate(('capabilities: [nax_int8]\n',
                           'capabilities: {nax_int8: true}\n',
                           'capabilities:\n  nax_int8: true\n')):
    cap_profile = write(f'parity-capabilities-{idx}.yaml',
                        'schema_version: 1\nvendor: apple\nendpoints: [metal]\nfeatures: [nax_int8]\n' + cap)
    assert_parity(f'capabilities_refusal_{idx}', cap_profile, None, [apple_chain[0]], 1, expect_refused=True)

agree_a = write('parity-agree-a.yaml', 'recipe:\n  name: agree-a\ntarget:\n  vendor: apple\n  os: macos\n')
agree_b = write('parity-agree-b.yaml', 'recipe:\n  name: agree-b\ntarget:\n  vendor: apple\n  arch: arm64\n')
q_err, k_err = assert_parity('agreeing_offchain_refusal', profile_apple10, None, [agree_a, agree_b], 1, expect_refused=True)
for text in (q_err, k_err):
    assert 'AmbiguousOffChain' in text and 'agree-a' in text and 'agree-b' in text, text

dup_a = write('parity-dup-a.yaml', 'recipe:\n  name: dup\ntarget:\n  vendor: apple\n')
dup_b = write('parity-dup-b.yaml', 'recipe:\n  name: dup\ntarget:\n  vendor: amd\n')
q_err, k_err = assert_parity('duplicate_name_refusal', profile_apple10, None, [dup_a, dup_b], 1, expect_refused=True)
for text in (q_err, k_err):
    assert 'DuplicateEntry' in text and 'dup' in text, text

metal_only = write('parity-metal-only.yaml', 'recipe:\n  name: metal-only\ntarget:\n  endpoint: metal\n')
chain, _ = assert_parity('endpoint_miss', profile_apple10, 'cpu', [metal_only], 2)
assert chain == [], chain

# fsopen (#368, #425, D03-D06): quickdevice CLI refuses FIFOs without hanging,
# refuses symlinked ./quickdevice.yaml, and declare never overwrites an oversize file.
fs_dir = os.path.join(work, 'qd-fsopen')
os.makedirs(fs_dir, exist_ok=True)
fifo_file = os.path.join(fs_dir, 'trap.yaml')
os.mkfifo(fifo_file)
clean_env = {k: v for k, v in os.environ.items() if k not in ('QUICKDEVICE_FILE', 'QPK_DEVICE', 'QPK_DEVICE_FILE')}
clean_env['HOME'] = fs_dir

# D04: show --file <fifo>
p = subprocess.run([qd_bin, 'show', '--file', fifo_file, '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)

# D05: check --recipe <fifo>
p = subprocess.run([qd_bin, 'check', '--file', profile_apple10, '--recipe', fifo_file, '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)

# D03: implicit ./quickdevice.yaml FIFO and symlink refused by probe
proj_fifo = os.path.join(fs_dir, 'quickdevice.yaml')
os.mkfifo(proj_fifo)
p = subprocess.run([qd_bin, 'probe', '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)
os.unlink(proj_fifo)

outside_ov = os.path.join(work, 'outside-ov.yaml')
with open(outside_ov, 'w') as fh:
    fh.write('name: outside-ov\n')
os.symlink(outside_ov, proj_fifo)
p = subprocess.run([qd_bin, 'probe', '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'IsSymlink' in p.stderr, (p.returncode, p.stderr)
os.unlink(proj_fifo)

# D06: declare on >2 MiB file fails closed with TooLarge and does NOT overwrite the user's file
big_decl = os.path.join(fs_dir, 'big-declare.yaml')
big_len = 2 * 1024 * 1024 + 64
with open(big_decl, 'wb') as fh:
    fh.write(b'# ' + b'x' * (big_len - 2))
p = subprocess.run([qd_bin, 'declare', '--file', big_decl, '--no-metal', '--tag', 'x'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'TooLarge' in p.stderr, (p.returncode, p.stderr)
assert os.path.getsize(big_decl) == big_len, os.path.getsize(big_decl)

# #503: quickdevice emits scalars through qsyaml's writer so number-like strings ("26.2",
# "1e3", "0x10"), indicator starts ("-x"), and control bytes round-trip into qpk's loader.
rt_dir = os.path.join(work, 'qd-yaml-503')
os.makedirs(rt_dir, exist_ok=True)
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
# Use `quickdevice declare` on seed.yaml to also inject control bytes (\x08/\x0c) into `name`
# and emit the profile through quickdevice's YAML writer.
p = subprocess.run(
    [qd_bin, 'declare', '--file', seed_profile, '--no-metal', '--name', 'ctrl\x08\x0cname'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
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

match_recipe = os.path.join(rt_dir, 'match-503.yaml')
with open(match_recipe, 'w') as fh:
    fh.write(
        'recipe:\n'
        '  name: match-503\n'
        'target:\n'
        '  endpoint: metal\n'
        '  chip: "- x"\n'
        '  gpu_family: "-x"\n'
        '  driver_version: "1e3"\n'
        '  runtime_abi: "0x10"\n'
    )
p = subprocess.run(
    [qpk, 'recipe', 'inspect', match_recipe, '--device', seed_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
combined = p.stdout + p.stderr
assert p.returncode == 0 and 'Matches current host: YES' in combined, (p.returncode, p.stdout, p.stderr)
assert 'device=?q, chip=- x, vendor=apple, gpu_family=-x' in combined, combined

# Also check live `quickdevice probe --yaml --no-overlay --no-metal` is accepted by qpk.
probed_profile = os.path.join(rt_dir, 'probed.yaml')
p = subprocess.run(
    [qd_bin, 'probe', '--yaml', '--no-overlay', '--no-metal'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stderr)
with open(probed_profile, 'w') as fh:
    fh.write(p.stdout)
any_recipe = os.path.join(rt_dir, 'any-503.yaml')
with open(any_recipe, 'w') as fh:
    fh.write('recipe:\n  name: any-503\ntarget:\n  endpoint: cpu\n')
p = subprocess.run(
    [qpk, 'recipe', 'inspect', any_recipe, '--device', probed_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# #561: QPK_ENDPOINT and QPK_DEVICE are reserved qpk run outputs; refused in both
# device profile `overrides:` and recipe `env:` naming both key and file.
for rkey in ('QPK_ENDPOINT', 'QPK_DEVICE'):
    bad_prof = os.path.join(rt_dir, f'reserved-profile-{rkey}.yaml')
    with open(bad_prof, 'w') as fh:
        fh.write(f'schema_version: 1\nendpoints: [metal, cuda]\noverrides:\n  {rkey}: cuda\n')
    p = subprocess.run(
        [qpk, 'recipe', 'inspect', any_recipe, '--device', bad_prof],
        cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
    )
    out = p.stdout + p.stderr
    assert p.returncode != 0 and 'ReservedOutputKey' in out and rkey in out and bad_prof in out, (rkey, p.returncode, out)

    bad_rec = os.path.join(rt_dir, f'reserved-recipe-{rkey}.yaml')
    with open(bad_rec, 'w') as fh:
        fh.write(f'recipe:\n  name: bad-{rkey.lower()}\ntarget:\n  endpoint: metal\nenv:\n  {rkey}: cuda\n')
    p = subprocess.run(
        [qpk, 'recipe', 'inspect', bad_rec, '--device', probed_profile],
        cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
    )
    out = p.stdout + p.stderr
    assert p.returncode != 0 and 'ReservedOutputKey' in out and rkey in out and bad_rec in out, (rkey, p.returncode, out)

# #532: second `quickdevice declare` on a profile with \b/\f stays byte-stable (no \\b drift),
# and `quickdevice` + `qpk` decode \b, \f, and \uXXXX identically.
esc_profile = os.path.join(rt_dir, 'esc-532.yaml')
p = subprocess.run(
    [qd_bin, 'declare', '--file', esc_profile, '--no-metal', '--name', 'a\x08b\x0cc'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(esc_profile, 'rb') as fh:
    first_bytes = fh.read()
assert b'name: "a\\bb\\fc"\n' in first_bytes, first_bytes

p = subprocess.run(
    [qd_bin, 'declare', '--file', esc_profile, '--no-metal', '--tag', 't9'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(esc_profile, 'rb') as fh:
    second_bytes = fh.read()
assert b'name: "a\\bb\\fc"\n' in second_bytes, second_bytes
assert b'\\\\b' not in second_bytes and b'\\\\f' not in second_bytes, second_bytes

p = subprocess.run(
    [qpk, 'recipe', 'inspect', any_recipe, '--device', esc_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# #530: `quickdevice declare` refuses unrepresentable control bytes (0x01) with
# UnrepresentableScalar and writes no file.
unrep_profile = os.path.join(rt_dir, 'unrep-530.yaml')
p = subprocess.run(
    [qd_bin, 'declare', '--file', unrep_profile, '--no-metal', '--name', 'a\x01b'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode != 0 and 'UnrepresentableScalar' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)
assert not os.path.exists(unrep_profile), 'unrepresentable declare must not create output file'

# #366: `quickdevice init` defaults to ~/.quickdevice/device.yaml (accepted by probeHost/check),
# `--out ./quickdevice.yaml` writes a narrowing-only template accepted by probeHost (with a note
# pointing to ~/.quickdevice), and `--out <other>` writes a standalone profile anywhere.
init_dir = os.path.join(rt_dir, 'init-366')
init_home = os.path.join(rt_dir, 'home-366')
os.makedirs(init_dir, exist_ok=True)
os.makedirs(init_home, exist_ok=True)
init_env = dict(clean_env)
init_env['HOME'] = init_home

p = subprocess.run(
    [qd_bin, 'init', '--no-metal'],
    cwd=init_dir, env=init_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
default_user_file = os.path.join(init_home, '.quickdevice', 'device.yaml')
assert os.path.isfile(default_user_file), f'expected default init at {default_user_file}'
assert not os.path.exists(os.path.join(init_dir, 'quickdevice.yaml')), 'default init must not write ./quickdevice.yaml'

p = subprocess.run(
    [qd_bin, 'probe', '--no-metal', '--json'],
    cwd=init_dir, env=init_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
probed_after_default = json.loads(p.stdout)
assert probed_after_default['device_id'], probed_after_default

# `--out ./quickdevice.yaml` writes a narrowing-only template accepted by probeHost/check
# with a note pointing to ~/.quickdevice.
p = subprocess.run(
    [qd_bin, 'init', '--out', './quickdevice.yaml', '--no-metal'],
    cwd=init_dir, env=init_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
proj_file = os.path.join(init_dir, 'quickdevice.yaml')
assert os.path.isfile(proj_file), 'expected ./quickdevice.yaml'
with open(proj_file, 'r') as fh:
    proj_text = fh.read()
assert '~/.quickdevice' in proj_text, proj_text

p = subprocess.run(
    [qd_bin, 'probe', '--no-metal', '--json'],
    cwd=init_dir, env=init_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# Explicit `--out <other>` still writes a full standalone profile anywhere.
standalone_out = os.path.join(init_dir, 'standalone.yaml')
p = subprocess.run(
    [qd_bin, 'init', '--out', standalone_out, '--no-metal'],
    cwd=init_dir, env=init_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(standalone_out, 'r') as fh:
    standalone_text = fh.read()
assert 'device_id:' in standalone_text and 'vendor:' in standalone_text, standalone_text
p = subprocess.run(
    [qd_bin, 'show', '--file', standalone_out, '--json'],
    cwd=init_dir, env=init_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

print('qpk/quickdevice parity checks passed')
PY
echo 'qpk device profile checks passed'
