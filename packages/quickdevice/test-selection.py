import itertools, json, os, subprocess, tempfile
cli = os.path.abspath('./zig-out/bin/quickdevice')
recipes = ['recipes/apple-metal.yaml', 'recipes/apple-nax.yaml',
           '../../recipes/rdna4-gfx1201.yaml', '../../recipes/m5-ultra-512.yaml']
expected_chain = {
    'apple10': ['recipes/apple-metal.yaml', 'recipes/apple-nax.yaml'],
    'apple9': ['recipes/apple-metal.yaml'],
    'apple-m5-ultra-512': ['recipes/apple-metal.yaml', 'recipes/apple-nax.yaml', '../../recipes/m5-ultra-512.yaml'],
    'gfx1201': ['../../recipes/rdna4-gfx1201.yaml'],
    'unknown': [],
}
ref_output = {}
for fixture, expected in expected_chain.items():
    args = ['--file', f'src/fixtures/{fixture}.yaml', '--json']
    profile = json.loads(subprocess.check_output([cli, 'show', *args]))
    assert profile['provenance']['device_id'] == 'declared'
    for order in itertools.permutations(recipes):
        result = subprocess.run([cli, 'check', *args, *[v for r in order for v in ('--recipe', r)]],
                                stdout=subprocess.PIPE)
        assert result.returncode == (2 if not expected else 0), result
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
        f.write('target:\n  memory_gb: 32\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/gfx1201.yaml', '--json',
                             '--recipe', path('floor.yaml')], stdout=subprocess.PIPE)
    assert result.returncode == 2, result
    decision = json.loads(result.stdout)
    assert decision['matched'] is False
    assert decision['mismatch_reason'] == 'memory_gb mismatch', decision
    assert decision['mismatch_detail'] == 'memory_gb', decision

    with open(path('glob.yaml'), 'w') as f:
        f.write('target:\n  gpu_family: "gfx120*"\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/gfx1201.yaml',
                             '--recipe', path('glob.yaml')], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1, result

    init_args = ['init', '--out', 'profile.yaml', '--no-metal']
    init = subprocess.run([cli, *init_args], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert init.returncode == 0, init
    written = open(path('profile.yaml'), 'rb').read()
    profile = json.loads(subprocess.check_output([cli, 'show', '--file', 'profile.yaml', '--json'], cwd=work))
    assert profile['schema_version'] == 1 and profile['device_id'], profile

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
