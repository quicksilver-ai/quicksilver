"""Bit-exact parity of libquicksilver's mlx_* exports against stock MLX.

scripts/abi/parity-cases.tsv is the one case table. Each row is one compared output. This script
renders the table into cases.inc for parity.c, compiles parity.c once per provider against that
provider's headers, runs each in its own process and compares every row's bytes.

  parity.py <mlx-c checkout> <oracle stage>  run both providers (scripts/abi/oracle.sh) and compare
  parity.py --compile <mlx-c checkout>       syntax-check parity.c with the rendered table
  parity.py --check                          check the table and the test map (no GPU)
  parity.py --write                          rewrite docs/METAL-TESTS.tsv
"""
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[1]
native = set(re.findall(r'"(mlx_\w+)"',(root/'src/mlx_compat/exports.zig').read_text()))
TABLE = here/'parity-cases.tsv'
COLUMNS = ['id','exports','form','param','dtype','shape','input_set','seeds']
# mlx_dtype in enum order (mlx/c/array.h) and the bytes per element of each.
DTYPES = ['bool','uint8','uint16','uint32','uint64','int8','int16','int32','int64',
          'float16','float32','float64','bfloat16','complex64']
ITEM_BYTES = [1, 1, 2, 4, 8, 1, 2, 4, 8, 2, 4, 8, 2, 8]
# Forms parity.py writes as a direct call: (ramp inputs, arguments after them). Every other form is
# a function f_<form> in parity.c that takes the row.
GENERIC = {'unary': (1,''), 'binary': (2,''), 'axis': (1,'1,'), 'flag': (1,'true,'),
           'axis_keepdims': (1,'1,true,')}
# Input sets in parity.c's SET_* order. The seeded sets are table inputs (in() in parity.c); key and
# fixed rows take none. An `edge` input k takes digit k of its element index in base 16, so a
# generic edge row needs 16^inputs | elements.
INPUT_SETS = ['ramp', 'normal', 'wide', 'edge', 'nonzero', 'key', 'fixed']
SEEDED = {'ramp', 'normal', 'wide', 'edge', 'nonzero'}
FLOATS = {'float16', 'float32', 'bfloat16'}
# Exports no row can call on both providers, each with its reason. Every other export must run.
UNCALLABLE = {'mlx_detail_compile_clear_cache': 'its only consumer input, the empty handle, is a '
              'refusal; the refusal row waits for #546'}
# Input construction and emit() reach these in every row; a row lists everything else it reaches.
SCAFFOLD = {'mlx_array_new','mlx_array_new_data','mlx_array_free','mlx_array_eval','mlx_contiguous',
            'mlx_array_dtype','mlx_array_ndim','mlx_array_dim','mlx_array_nbytes'}


def scaffold(name):
    return name in SCAFFOLD or name.startswith('mlx_array_data_')


def load_table():
    lines = [l for l in TABLE.read_text().splitlines() if l and not l.startswith('#')]
    fail = lambda msg: sys.exit(f'{TABLE.name}: {msg}')
    if not lines or lines[0].split('\t') != COLUMNS:
        fail('the header must be: ' + '\t'.join(COLUMNS))
    forms = set(re.findall(r'^static void f_(\w+)\(const row \*r\)', (here/'parity.c').read_text(), re.M))
    forms |= set(re.findall(r'^X?B?_FORM\(f_(\w+),', (here/'parity.c').read_text(), re.M))
    rows = []
    for line in lines[1:]:
        row = dict(zip(COLUMNS, line.split('\t')))
        if len(line.split('\t')) != len(COLUMNS) or not all(row.values()):
            fail(f'expected {len(COLUMNS)} non-empty columns: {line!r}')
        rid, form = row['id'], row['form']
        exports = row['exports'].split('+')
        seeds = [] if row['seeds'] == '-' else row['seeds'].split(',')
        dims = [] if row['shape'] == '-' else row['shape'].split('x')
        if not set(exports) <= native:
            fail(f'{rid}: not native exports: {sorted(set(exports) - native)}')
        if form not in GENERIC and form not in forms:
            fail(f'{rid}: no form {form} (generic, or f_{form} in parity.c)')
        if row['param'] != '-' and row['param'] not in DTYPES and not row['param'].isdigit():
            fail(f'{rid}: param is -, an integer or a dtype')
        if not all(d.isdigit() and int(d) > 0 for d in dims) or len(dims) > 6:
            fail(f'{rid}: shape is - or up to 6 positive dims joined by x')
        if (row['dtype'] == '-') != (not dims):
            fail(f'{rid}: dtype and shape are both - or both set')
        if not all(s.isdigit() for s in seeds) or len(seeds) > 4:
            fail(f'{rid}: seeds are - or up to 4 integers')
        # A row with several dtypes or input sets is one case per pair, id <id>.<dtype>.<set>.
        # `wide` only differs from `normal` for floats, so other dtypes skip it.
        dtypes, sets = row['dtype'].split(','), row['input_set'].split(',')
        expand = len(dtypes) > 1 or len(sets) > 1
        for dtype in dtypes:
            for input_set in sets:
                case = f'{rid}.{dtype}.{input_set}' if expand else rid
                if dtype != '-' and dtype not in DTYPES or input_set not in INPUT_SETS:
                    fail(f'{case}: dtype is - or one of {DTYPES}, input_set one of {INPUT_SETS}')
                if input_set == 'wide' and dtype not in FLOATS:
                    if expand:
                        continue
                    fail(f'{case}: wide is for float dtypes')
                if not re.fullmatch(r'[\w.]+', case) or any(r['id'] == case for r in rows):
                    fail(f'{case}: ids are unique words')
                if form in GENERIC:
                    count = GENERIC[form][0]
                    elements = math.prod(int(d) for d in dims)
                    if (len(exports) != 1 or input_set not in SEEDED or len(seeds) != count or not dims
                            or input_set == 'edge' and elements % 16**count):
                        fail(f'{case}: a {form} row calls one export on {count} seeded input(s)')
                rows.append(dict(row, id=case, dtype=dtype, input_set=input_set,
                                 exports=exports, seeds=seeds, dims=dims))
    if not rows:
        fail('no cases')
    return rows


def c_value(token):
    return f'MLX_{token.upper()}' if token in DTYPES else '0' if token == '-' else token


def render(rows):
    out = []
    for r in rows:
        head = (f'BEGIN("{r["id"]}",{c_value(r["dtype"])},SET_{r["input_set"].upper()},{len(r["dims"])},'
                f'{{{",".join(r["dims"]) or "0"}}},{{{",".join(r["seeds"]) or "0"}}},{c_value(r["param"])})')
        if r['form'] in GENERIC:
            count, extra = GENERIC[r['form']]
            inputs = [f'a{k}' for k in range(count)]
            body = (f'mlx_array {",".join(f"{a}=in(r,{k})" for k,a in enumerate(inputs))}; '
                    f'RUN({r["exports"][0]}(&y,{",".join(inputs)},{extra}s)); '
                    + ' '.join(f'release({a});' for a in inputs))
        else:
            body = f'f_{r["form"]}(r);'
        out.append(f'{head} {body} END')
    return '\n'.join(out)+'\n'


def require_coverage(covered, total):
    # Keep both the validated baseline and the ratio as the ABI grows.
    if covered < 244 or covered * 100 < total * 95:
        sys.exit(f'Need at least 244 shared exports and >=95% coverage, got {covered}/{total}')


def inventory(rows):
    shared = (here/'values.h').read_text()
    sources = {'stock comparison': shared+(here/'parity.c').read_text()+'\n'+render(rows),
               'ABI smoke': shared+(here.parent/'mlx-abi-smoke.c').read_text(),
               'Metal checks': (here.parent/'metal-inference.c').read_text()}
    lines = ['symbol\ttest_sources\tparity_cases']
    missing = []
    covered = 0
    for name in sorted(native | {'mlx_slice_update_inplace', 'mlx_empty'}):
        tests = [label for label,text in sources.items() if re.search(r'\b'+name+r'\s*\(',text)]
        for suffix in re.findall(r'^    SCALAR\(\w+,(\w+),',sources['ABI smoke'],re.M):
            if name in ('mlx_array_item_'+suffix,'mlx_array_data_'+suffix):
                tests.extend(['stock comparison','ABI smoke'])
        if not tests:
            missing.append(name)
        covered += name in native and 'stock comparison' in tests
        cases = [r['id'] for r in rows if name in r['exports']]
        lines.append(name+'\t'+', '.join(dict.fromkeys(tests))+'\t'+(','.join(cases) or '-'))
    if missing:
        sys.exit('Missing test calls: '+', '.join(missing))
    require_coverage(covered, len(native))
    return '\n'.join(lines)+'\n'


rows = load_table()
ids = [r['id'] for r in rows]
test_map = root/'docs/METAL-TESTS.tsv'
if sys.argv[1:] == ['--write']:
    test_map.write_text(inventory(rows))
    sys.exit(0)
if test_map.read_text() != inventory(rows):
    sys.exit('Stale test map. Review new cases and run scripts/abi/parity.py --write')
if sys.argv[1:] == ['--check']:
    # Exercise boundary conditions even in jobs without a GPU.
    require_coverage(244, 256)
    require_coverage(247, 260)
    for count, total in [(243, 256), (243, 250), (246, 260)]:
        try:
            require_coverage(count, total)
        except SystemExit:
            continue
        sys.exit(f'Coverage gate accepted regression {count}/{total}')
    print(f'{len(rows)} parity cases. All native exports have test call sites. Coverage guard passed.')
    sys.exit(0)


def run(tmp,inc,lib,provider):
    binary=tmp/provider
    old='window_size' not in (inc/'mlx/c/fast.h').read_text()
    subprocess.run(['clang','-std=c11',*(['-DOLD_SDPA'] if old else []),'-I'+str(inc),'-I'+str(tmp),
                    str(here/'parity.c'),'-L'+str(lib),'-l'+provider,'-Wl,-rpath,'+str(lib),'-o',str(binary)],check=True)
    p=subprocess.run([binary],env=child_env,capture_output=True,text=True)
    if p.returncode:
        sys.exit(provider+' failed: '+p.stderr[-700:])
    outputs={}
    for line in p.stdout.splitlines():
        name,meta,*data=line.split()
        if name in outputs:
            sys.exit(f'{provider}: {name} has two outputs')
        outputs[name]=(meta,data)
    # Each traced export and input belongs to the CASE line before it.
    traced, inputs, devices, current = {}, {}, [], None
    for line in p.stderr.splitlines():
        if line == 'CASES END':
            current = None
        elif line.startswith('CASE '):
            current = line[5:]
            traced[current], inputs[current] = set(), []
        elif line.startswith('TRACE ') and current:
            traced[current].add(line[6:])
        elif line.startswith('INPUT ') and current:
            inputs[current].append(line[6:])
        elif line.startswith('DEVICE '):
            devices.append(line[7:])
    reached = {line[6:] for line in p.stderr.splitlines() if line.startswith('TRACE ')}
    if len(devices) != 1:
        sys.exit(f'{provider} reported {len(devices)} devices')
    print(f'{provider} device: {devices[0]}')
    if list(traced) != ids or list(outputs) != ids:
        missing = [i for i in ids if i not in outputs]
        sys.exit(f'{provider}: rows without output {missing}, outputs not in the table '
                 f'{sorted(set(outputs) - set(ids))}, case order {list(traced) == ids}')
    for r in rows:
        got = traced[r['id']] & native
        listed = set(r['exports'])
        if not listed <= got or {n for n in got - listed if not scaffold(n)}:
            sys.exit(f'{provider}: {r["id"]} lists {"+".join(r["exports"])} but reaches '
                     f'{"+".join(sorted(n for n in got if not scaffold(n)))}')
        # The dtype, shape and input_set cells name the row's first table input, or for a form
        # that takes none (key and fixed rows) the dtype and shape of its output; dtype '-' means
        # the form uses neither.
        first = inputs[r['id']][0].split() if inputs[r['id']] else None
        listed = '-' if r['dtype'] == '-' else ','.join([str(DTYPES.index(r['dtype']))] + r['dims'])
        used_set, used = first if first else ('none', outputs[r['id']][0])
        if (listed != '-' and listed != used or listed == '-' and first
                or (r['input_set'] in SEEDED) != bool(first) or first and used_set != r['input_set']):
            sys.exit(f'{provider}: {r["id"]} lists {r["input_set"]} {listed} but uses {used_set} {used}')
    return outputs, reached & native, devices[0]


def first_diff(meta, ref, got):
    """The first differing element: its flat index and both bit patterns (little-endian bytes as
    one hex word), so a reader can decode the two values."""
    size = ITEM_BYTES[int(meta.split(',')[0])]
    i = next(k for k,(a,b) in enumerate(zip(ref,got)) if a!=b) // size
    word = lambda data: ''.join(reversed(data[i*size:(i+1)*size]))
    return f'element {i}: mlx 0x{word(ref)} quicksilver 0x{word(got)}'

with tempfile.TemporaryDirectory() as path:
    tmp=Path(path)
    # Wrap the real calls after including the provider headers. Record even
    # macro-expanded scalar accessors, but never count unexecuted branches.
    (tmp/'trace.inc').write_text('\n'.join(
        f'#define {name}(...) (fprintf(stderr,"TRACE {name}\\n"), {name}(__VA_ARGS__))'
        for name in sorted(native))+'\n')
    (tmp/'cases.inc').write_text(render(rows))
    if sys.argv[1]=='--compile':
        subprocess.run(['clang','-std=c11','-Wall','-Werror','-fsyntax-only','-I'+sys.argv[2],
                        '-I'+str(tmp),str(here/'parity.c')],check=True)
        sys.exit(0)
    stock=Path(sys.argv[2]).resolve()
    # The stock side is a stage from scripts/abi/oracle.sh; its record names the wheel, the mlx-c
    # profile and commit, and every applied patch.
    if not (stock/'oracle.txt').is_file():
        sys.exit(f'{stock} has no oracle.txt: build it with scripts/abi/oracle.sh')
    print((stock/'oracle.txt').read_text(), end='')
    # The providers run with no tuning variables, so a local run tests what CI tests.
    tuning = sorted(k for k in os.environ if re.match(r'(QUICKSILVER|QS|MLX)_', k))
    print('Stripped from the provider env:', ', '.join(tuning) or 'nothing')
    child_env = dict({k: v for k, v in os.environ.items() if k not in tuning}, QUICKSILVER_MATH_ORDER='mlx')
    ref,stock_calls,stock_device=run(tmp,stock/'include',stock/'lib','mlxc')
    actual,native_calls,native_device=run(tmp,Path(sys.argv[1]).resolve(),root/'zig-out/lib','quicksilver')
    if stock_device != native_device:
        sys.exit('The providers ran on different devices, so their bytes are not comparable')
    both = stock_calls & native_calls
    print(f'Executed on both providers: {len(both)}/{len(native)} ({len(both)/len(native):.2%})')
    print('Unreached:', ', '.join(f'{n} ({UNCALLABLE[n]})' for n in sorted(native - both)) or 'none')
    if native - both != set(UNCALLABLE):
        sys.exit(f'Every export runs on both providers except {sorted(UNCALLABLE)}; '
                 f'unreached: {sorted(native - both)}')
    mapped = {line.split('\t')[0] for line in test_map.read_text().splitlines()
              if 'stock comparison' in line.split('\t')[1]} & native
    if mapped != both:
        sys.exit(f'Execution and coverage map disagree: {sorted(mapped ^ both)}')
    failed=[]
    for name in ids:
        (meta,data),(shape,values)=ref[name],actual[name]
        if meta!=shape or len(values)!=len(data) or not data:
            failed.append(name)
            print(name,'metadata mismatch',meta,shape)
        elif data!=values:
            failed.append(name)
            delta=[i for i,(a,b) in enumerate(zip(data,values)) if a!=b]
            print(name,len(delta),'of',len(data),'bytes differ, first at',first_diff(meta,data,values))
    print(len(ids)-len(failed),'of',len(ids),'identical cases')
    sys.exit(bool(failed))
