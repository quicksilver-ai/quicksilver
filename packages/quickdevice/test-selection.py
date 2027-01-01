import itertools, json, os, subprocess, tempfile
cli = os.path.abspath('./zig-out/bin/quickdevice')
recipes = [
    'src/fixtures/recipes/metal/apple-metal.yaml',
    'src/fixtures/recipes/metal/apple-nax.yaml',
    'src/fixtures/recipes/rdna4/rdna4-gfx1201.yaml',
    'src/fixtures/recipes/metal/m5-ultra-512.yaml',
]

live_prof = json.loads(subprocess.check_output([cli, 'probe', '--no-overlay', '--json']))
live_prov = live_prof.get('provenance', {})
live_feats = live_prof.get('features', [])
live_fprov = live_prov.get('features', [])
def _has_obs(name):
    for idx, feat in enumerate(live_feats):
        if feat.lower() == name.lower():
            return idx < len(live_fprov) and live_fprov[idx] in ('metal', 'host', 'derived')
    return False
live_has_nax = (
    live_prov.get('gpu_family') == 'metal'
    and str(live_prof.get('gpu_family', '')).lower() == 'apple10'
    and _has_obs('metal4')
    and _has_obs('nax_int8')
    and _has_obs('nax_bf16')
)

expected_chain = {
    'apple10': ['src/fixtures/recipes/metal/apple-metal.yaml', 'src/fixtures/recipes/metal/apple-nax.yaml'] if live_has_nax else ['src/fixtures/recipes/metal/apple-metal.yaml'],
    'apple9': ['src/fixtures/recipes/metal/apple-metal.yaml'],
    'apple-m5-ultra-512': ['src/fixtures/recipes/metal/apple-metal.yaml', 'src/fixtures/recipes/metal/apple-nax.yaml', 'src/fixtures/recipes/metal/m5-ultra-512.yaml'] if live_has_nax else ['src/fixtures/recipes/metal/apple-metal.yaml'],
    'gfx1201': ['src/fixtures/recipes/rdna4/rdna4-gfx1201.yaml'],
    'unknown': [],
}
ref_output = {}
for fixture, expected in expected_chain.items():
    args = ['--file', f'src/fixtures/{fixture}.yaml', '--json']
    profile = json.loads(subprocess.check_output([cli, 'show', *args]))
    expected_prov = 'missing' if fixture == 'unknown' else 'declared'
    assert profile['provenance']['device_id'] == expected_prov, (fixture, profile['provenance']['device_id'])
    for order in itertools.permutations(recipes):
        result = subprocess.run([cli, 'check', *args, *[v for r in order for v in ('--recipe', r)]],
                                stdout=subprocess.PIPE)
        # #826 Acceptance: `quickdevice check` exits 0 even on no-match (reports it on stderr).
        assert result.returncode == 0, result
        # Byte-identical output for every input permutation.
        if fixture in ref_output:
            assert result.stdout == ref_output[fixture], (fixture, order, result.stdout, ref_output[fixture])
        else:
            ref_output[fixture] = result.stdout
        decisions = json.loads(result.stdout)
        matched = [d['recipe'] for d in decisions if d['matched']]
        assert matched == expected, (fixture, decisions)
        selected = [d['recipe'] for d in decisions if d['selected']]
        assert selected == (expected[-1:] if expected else []), (fixture, selected)
        assert all(d['matched'] or d['mismatch_reason'] for d in decisions)
        assert len(decisions) == len(recipes)

with tempfile.TemporaryDirectory() as work:
    def path(name):
        return os.path.join(work, name)

    with open(path('floor.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\ntarget:\n  memory_gb: 32\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/gfx1201.yaml', '--json',
                             '--recipe', path('floor.yaml')], stdout=subprocess.PIPE)
    assert result.returncode == 0, result
    decision = json.loads(result.stdout)
    assert decision['matched'] is False
    assert decision['mismatch_reason'] == 'memory_gb mismatch', decision
    assert decision['mismatch_detail'] == 'memory_gb', decision
    text = subprocess.check_output([cli, 'check', '--file', 'src/fixtures/gfx1201.yaml',
                                    '--recipe', path('floor.yaml')])
    assert b'reason="memory_gb mismatch" detail="recipe wants 32, device has 16"' in text, text

    # #826 Acceptance: with --no-metal, declared apple10.yaml never matches attested apple-nax.
    nomtl = subprocess.run([cli, 'check', '--no-metal', '--file', 'src/fixtures/apple10.yaml', '--json',
                            '--recipe', 'src/fixtures/recipes/metal/apple-metal.yaml',
                            '--recipe', 'src/fixtures/recipes/metal/apple-nax.yaml'],
                           stdout=subprocess.PIPE)
    assert nomtl.returncode == 0, nomtl
    nomtl_dec = json.loads(nomtl.stdout)
    assert [d['recipe'] for d in nomtl_dec if d['matched']] == ['src/fixtures/recipes/metal/apple-metal.yaml'], nomtl_dec

    # #826 S1c B1: name-free recipes/metal/{default,apple10,apple10-m5-ultra-512}.yaml layout
    # resolves path-derived identity and extends:, while recipe.name is refused with UnexpectedRecipeName.
    metal_dir = path('recipes/metal')
    os.makedirs(metal_dir, exist_ok=True)
    with open(os.path.join(metal_dir, 'default.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  os: macos\n  arch: arm64\n')
    with open(os.path.join(metal_dir, 'apple10.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\n  extends: default\ntarget:\n  vendor: apple\n  os: macos\n  arch: arm64\n  gpu_family: apple10\n')
    with open(os.path.join(metal_dir, 'apple10-m5-ultra-512.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\n  extends: apple10\ntarget:\n  vendor: apple\n  os: macos\n  arch: arm64\n  gpu_family: apple10\n  memory_gb: 512\n')
    s5_res = subprocess.run([
        cli, 'check', '--no-metal', '--file', 'src/fixtures/apple-m5-ultra-512.yaml', '--json',
        '--recipe', os.path.join(metal_dir, 'apple10-m5-ultra-512.yaml'),
        '--recipe', os.path.join(metal_dir, 'default.yaml'),
        '--recipe', os.path.join(metal_dir, 'apple10.yaml'),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert s5_res.returncode == 0, (s5_res.returncode, s5_res.stdout, s5_res.stderr)
    s5_dec = json.loads(s5_res.stdout)
    assert [d['name'] for d in s5_dec if d['matched']] == [
        'metal/default', 'metal/apple10', 'metal/apple10-m5-ultra-512'
    ], s5_dec

    with open(path('has-name.yaml'), 'w') as f:
        f.write('recipe:\n  name: bad\n  schema: 2\ntarget:\n  vendor: apple\n  endpoint: metal\n')
    bad_name_res = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                                   '--recipe', path('has-name.yaml')],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert bad_name_res.returncode == 1 and b'UnexpectedRecipeName' in bad_name_res.stderr, bad_name_res.stderr

    with open(path('glob.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\ntarget:\n  gpu_family: "gfx120*"\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/gfx1201.yaml',
                             '--recipe', path('glob.yaml')], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1, result

    # M15: two off-chain recipes that can accept the same device are refused with exit 1
    # naming both (kills a check that ignores seal errors).
    with open(path('agree-a.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  os: macos\n')
    with open(path('agree-b.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  arch: arm64\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--recipe', path('agree-a.yaml'), '--recipe', path('agree-b.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1, result
    err = result.stderr.decode()
    assert 'AmbiguousOffChain' in err and 'agree-a' in err and 'agree-b' in err, err

    # M16: `check --endpoint cpu` on apple10 (endpoints [metal, metal4, cpu]) is a no match
    # (kills a check that ignores --endpoint).
    with open(path('metal-only.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\ntarget:\n  endpoint: metal\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--endpoint', 'cpu', '--recipe', path('metal-only.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 0, result
    assert b'no recipe matches detected profile' in result.stderr, result.stderr
    assert b'endpoint=cpu' in result.stderr, result.stderr
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--endpoint', 'cpu', '--json', '--recipe', path('metal-only.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 0, result
    decision = json.loads(result.stdout)
    assert decision['matched'] is False and decision['mismatch_reason'] == 'endpoint mismatch', decision

    # A target-less recipe is refused with exit 1.
    with open(path('targetless.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--recipe', path('targetless.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1 and b'MissingTarget' in result.stderr, result.stderr

    # Inline `recipe:` flow maps/scalars are refused; a comment after `recipe:` stays accepted.
    with open(path('recipe-flow.yaml'), 'w') as f:
        f.write('recipe: {schema: 2}\ntarget:\n  vendor: apple\n  endpoint: metal\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--recipe', path('recipe-flow.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1 and b'InvalidYaml' in result.stderr, result.stderr
    with open(path('recipe-scalar.yaml'), 'w') as f:
        f.write('recipe: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--recipe', path('recipe-scalar.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1 and b'InvalidYaml' in result.stderr, result.stderr
    with open(path('recipe-comment.yaml'), 'w') as f:
        f.write('recipe: # comment\n  schema: 2\ntarget:\n  vendor: apple\n  endpoint: metal\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--json', '--recipe', path('recipe-comment.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 0, result.stderr
    decision = json.loads(result.stdout)
    assert decision['name'] == 'metal/recipe-comment' and decision['matched'] is True and decision['selected'] is True, decision
    # R08: an inline `target: {...}` map is refused with the inline-target message.
    with open(path('target-flow.yaml'), 'w') as f:
        f.write('recipe:\n  schema: 2\ntarget: {vendor: apple, gpu_family: apple10}\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/apple10.yaml',
                             '--recipe', path('target-flow.yaml')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1 and b'MissingTarget' in result.stderr, result.stderr
    assert b'inline target maps are not supported' in result.stderr, result.stderr

    # A `capabilities:` profile key is refused for list, flow-map and block-map forms.
    for body in ('vendor: apple\nendpoints: [metal]\ncapabilities: [nax_int8]\n',
                 'vendor: apple\nendpoints: [metal]\ncapabilities: {nax_int8: true}\n',
                 'vendor: apple\nendpoints: [metal]\ncapabilities:\n  nax_int8: true\n'):
        with open(path('cap-profile.yaml'), 'w') as f:
            f.write('schema_version: 1\n' + body)
        result = subprocess.run([cli, 'show', '--file', path('cap-profile.yaml')],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert result.returncode == 1 and b'InvalidValue' in result.stderr, result.stderr

    init_args = ['init', '--out', 'profile.yaml', '--no-metal']
    init = subprocess.run([cli, *init_args], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert init.returncode == 0, init
    written = open(path('profile.yaml'), 'rb').read()
    # The file holds nothing that the probe finds: everything but the version is a comment (#2362).
    assert [l for l in written.decode().splitlines() if not l.startswith('#')] == ['schema_version: 1'], written

    again = subprocess.run([cli, *init_args], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert again.returncode != 0, again
    assert open(path('profile.yaml'), 'rb').read() == written

    with open(path('profile.yaml'), 'wb') as f:
        f.write(b'stale: content\n')
    forced = subprocess.run([cli, *init_args, '--force'], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert forced.returncode == 0, forced
    assert open(path('profile.yaml'), 'rb').read() == written

    nested = ['init', '--out', 'nested/dir/device.yaml', '--no-metal']
    nested_run = subprocess.run([cli, *nested], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert nested_run.returncode == 0, nested_run
    assert open(path('nested/dir/device.yaml'), 'rb').read() == written
