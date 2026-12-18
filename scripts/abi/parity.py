"""Bit-exact parity of libquicksilver's mlx_* exports against stock MLX.

scripts/abi/parity-cases.tsv is the one case table. Each row is one compared output. This script
renders the table into cases.inc for parity.c, compiles parity.c once per provider against that
provider's headers, runs each in its own process and compares every row's bytes.

  parity.py <mlx-c checkout> <oracle stage>  run both providers (scripts/abi/oracle.sh) and compare
  parity.py --compile <mlx-c checkout>       syntax-check parity.c with the rendered table
  parity.py --check                          check the table and the test map (no GPU)
  parity.py --write                          rewrite docs/METAL-TESTS.tsv
"""
import itertools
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
COLUMNS = ['id','exports','form','param','dtype','shape','seeds']
# mlx_dtype in enum order (mlx/c/array.h) and the bytes per element of each.
DTYPES = ['bool','uint8','uint16','uint32','uint64','int8','int16','int32','int64',
          'float16','float32','float64','bfloat16','complex64']
ITEM_BYTES = [1, 1, 2, 4, 8, 1, 2, 4, 8, 2, 4, 8, 2, 8]
# Forms parity.py writes as a direct call: (ramp inputs, arguments after them). Every other form is
# a function f_<form> in parity.c that takes the row.
GENERIC = {'unary': (1,''), 'binary': (2,''), 'axis': (1,'1,'), 'flag': (1,'true,'),
           'axis_keepdims': (1,'1,true,')}
# Exports no row can call on both providers, each with its reason. Every other export must run.
UNCALLABLE = {'mlx_detail_compile_clear_cache': 'its only consumer input, the empty handle, is a '
              'refusal; the refusal row waits for #546'}
# Input construction and emit() reach these in every row; a row lists everything else it reaches.
SCAFFOLD = {'mlx_array_new','mlx_array_new_data','mlx_array_free','mlx_array_eval','mlx_contiguous',
            'mlx_array_dtype','mlx_array_ndim','mlx_array_dim','mlx_array_nbytes'}


def scaffold(name):
    return name in SCAFFOLD or name.startswith('mlx_array_data_')


# What each form reads from its row: (seeds, (min rank, max rank), param). param is None for '-',
# 'dtype' for a dtype make() builds, 'int' for a decimal int below 2^31, or the tuple of integers
# the form accepts. Rows with dtype '-' have rank 0.
ANY = (1, 6)
FORMS = {
    'unary': (1, ANY, None), 'binary': (2, ANY, None), 'flag': (1, ANY, None),
    'axis': (1, (2, 6), None), 'axis_keepdims': (1, (2, 6), None),
    'device': (0, (0, 0), None), 'nax': (0, (0, 0), None), 'limits': (0, (0, 0), None),
    'error_handler': (1, ANY, None), 'compile_closure': (1, ANY, None), 'custom_kernel': (0, (1, 1), None),
    'from_fp8': (1, ANY, None), 'clip': (1, ANY, None), 'array_equal': (2, ANY, None),
    'any_axes': (2, (2, 2), None), 'mean_axes': (1, (2, 2), None), 'where': (2, (2, 2), None),
    'take': (2, (2, 2), None), 'take_axis': (2, (2, 2), None), 'take_along_axis': (2, (2, 2), None),
    'swapaxes': (1, (2, 2), None), 'transpose_axes': (1, (2, 2), None), 'expand_dims': (1, ANY, None),
    'reshape': (1, (2, 2), None), 'broadcast_to': (0, ANY, None), 'as_strided': (1, (2, 2), None),
    'slice': (1, (2, 2), None), 'slice_update': (2, (2, 2), None), 'repeat_axis': (1, ANY, None),
    'tile': (1, (2, 2), None), 'arange': (0, (1, 1), None), 'full': (0, ANY, None),
    'ones': (0, ANY, None), 'zeros': (0, ANY, None), 'cummax_axis': (1, (2, 2), None),
    'cumsum_axis': (1, (2, 2), None), 'softmax_axes': (1, (2, 2), None),
    'transpose_add': (1, (2, 2), None), 'transpose_contiguous': (1, (2, 2), None),
    'astype': (1, ANY, 'dtype'), 'layer_norm': (1, ANY, None), 'topk': (1, ANY, None),
    'topk_axis': (1, (2, 2), None), 'split_concat': (1, ANY, None), 'split_stack': (1, ANY, None),
    'view': (1, ANY, None), 'pad': (1, (2, 2), None), 'argpartition_axis': (1, ANY, None),
    'put_along_axis': (2, (2, 2), None), 'scatter_add_axis': (2, (2, 2), None),
    'slice_update_dynamic': (2, (2, 2), None),
    'random_bits_default': (1, ANY, (1, 2, 4)), 'random_split': (1, (1, 1), (0, 1)),
    'random_bits': (1, ANY, (1, 2, 4)), 'random_uniform': (1, ANY, None), 'random_normal': (1, ANY, None),
    'random_randint': (1, ANY, None), 'random_categorical': (2, (2, 2), None),
    'random_categorical_shape': (2, (2, 2), None), 'random_categorical_num_samples': (2, (2, 2), None),
    'gather_mm': (2, (3, 3), None), 'conv1d': (2, (3, 3), None), 'gated_delta': (4, (4, 4), (0, 1)),
    'segmented_mm': (2, (2, 2), None), 'block_masked_mm': (2, (2, 2), 'int'), 'qqmm': (2, (2, 2), None),
    'gather_qqmm': (2, (3, 3), None), 'gemv': (2, (2, 2), None), 'addmm': (2, (2, 2), None),
    'rms_norm': (2, (4, 4), None), 'rope': (1, (4, 4), None), 'rope_dynamic': (1, (4, 4), 'int'),
    'softmax_last': (1, ANY, None), 'sdpa': (3, (4, 4), None), 'quantize': (1, (2, 2), (0, 1, 2)),
    'qmm': (2, (2, 2), None), 'gather_qmm': (2, (2, 2), None), 'dequantize': (1, (2, 2), None),
}
# make() builds host bits for these dtypes, so a dtype cell or an astype target is one of them.
BUILT = [d for d in DTYPES if d not in ('float64', 'complex64')]
DECIMAL = re.compile(r'0|[1-9][0-9]*')  # ASCII only, no leading zero: C would read 023 as octal
MAX_SEED, MAX_ELEMENTS = 2**31 - 1, 2**26


def load_table():
    text = TABLE.read_bytes().decode()  # not read_text(), which turns \r\n into \n
    fail = lambda msg: sys.exit(f'{TABLE.name}: {msg}')
    if '\r' in text or not text.endswith('\n') or '\n\n' in text:
        fail('lines end in \\n, with no \\r and no blank line')
    lines = text[:-1].split('\n')
    if lines[0].split('\t') != COLUMNS:
        fail('the header must be: ' + '\t'.join(COLUMNS))
    source = (here/'parity.c').read_text()
    defined = set(re.findall(r'^static void f_(\w+)\(const row \*r\)', source, re.M))
    defined |= set(re.findall(r'^X?B?_FORM\(f_(\w+),', source, re.M))
    if defined | set(GENERIC) != set(FORMS):
        fail(f'FORMS and the forms of parity.c differ: {sorted(set(FORMS) ^ (defined | set(GENERIC)))}')
    rows = []
    for line in lines[1:]:
        row = dict(zip(COLUMNS, line.split('\t')))
        if len(line.split('\t')) != len(COLUMNS) or not all(row.values()):
            fail(f'expected {len(COLUMNS)} non-empty columns: {line!r}')
        rid, form, param = row['id'], row['form'], row['param']
        exports = row['exports'].split('+')
        seeds = [] if row['seeds'] == '-' else row['seeds'].split(',')
        dims = [] if row['shape'] == '-' else row['shape'].split('x')
        if not re.fullmatch(r'[a-z][a-z0-9_]*(\.[a-z0-9_]+)*', rid) or any(r['id'] == rid for r in rows):
            fail(f'{rid}: ids are unique, lowercase, dot-separated words')
        if not set(exports) <= native or len(set(exports)) != len(exports):
            fail(f'{rid}: exports are distinct native exports')
        if form not in FORMS:
            fail(f'{rid}: no form {form} (generic, or f_{form} in parity.c)')
        if not all(DECIMAL.fullmatch(n) for n in seeds + dims) or any(int(s) > MAX_SEED for s in seeds):
            fail(f'{rid}: seeds and dims are decimal integers, seeds at most {MAX_SEED}')
        if row['dtype'] != '-' and row['dtype'] not in BUILT or (row['dtype'] == '-') != (not dims):
            fail(f'{rid}: dtype is one of {BUILT}, and dtype and shape are both - or both set')
        if 0 in map(int, dims) or math.prod(map(int, dims)) > MAX_ELEMENTS:
            fail(f'{rid}: dims are positive, at most {MAX_ELEMENTS} elements')
        count, (low, high), kind = FORMS[form]
        if len(seeds) != count or not low <= len(dims) <= high:
            fail(f'{rid}: form {form} takes {count} seeds and rank {low} to {high}')
        if not (param == '-' if kind is None else param in BUILT if kind == 'dtype'
                else DECIMAL.fullmatch(param) and int(param) <= MAX_SEED if kind == 'int'
                else DECIMAL.fullmatch(param) and int(param) in kind):
            fail(f'{rid}: form {form} takes param {kind or "-"}')
        if form in GENERIC and len(exports) != 1:
            fail(f'{rid}: a {form} row calls one export')
        rows.append(dict(row, exports=exports, seeds=seeds, dims=dims))
    if not rows:
        fail('no cases')
    return rows


def c_value(token):
    return f'MLX_{token.upper()}' if token in DTYPES else '0' if token == '-' else token


def render(rows):
    out = []
    for r in rows:
        head = (f'BEGIN("{r["id"]}",{c_value(r["dtype"])},{len(r["dims"])},'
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


def parse(provider, stdout, stderr):
    """One provider's run: its output per row, the exports it reached and its device. Exits on a
    broken run: other than one device, rows missing, extra or out of table order, a row that
    reaches other exports than it lists, or a row whose cells differ from what it used."""
    outputs={}
    for line in stdout.splitlines():
        name,meta,*data=line.split()
        if name in outputs:
            sys.exit(f'{provider}: {name} has two outputs')
        outputs[name]=(meta,data)
    # Each traced export and input belongs to the CASE line before it.
    traced, inputs, devices, current = {}, {}, [], None
    for line in stderr.splitlines():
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
    reached = {line[6:] for line in stderr.splitlines() if line.startswith('TRACE ')}
    if len(devices) != 1:
        sys.exit(f'{provider} reported {len(devices)} devices')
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
        # The dtype and shape cells name the row's first table input, or the output of a form
        # that takes none; '-' means the form uses neither.
        listed = '-' if r['dtype'] == '-' else ','.join([str(DTYPES.index(r['dtype']))] + r['dims'])
        used = inputs[r['id']][0] if inputs[r['id']] else outputs[r['id']][0]
        if listed != '-' and listed != used or listed == '-' and inputs[r['id']]:
            sys.exit(f'{provider}: {r["id"]} lists dtype,shape {listed} but uses {used}')
    return outputs, reached & native, devices[0]


def build(tmp,inc,lib,provider,defines=()):
    binary=tmp/(provider+''.join(defines))
    old='window_size' not in (inc/'mlx/c/fast.h').read_text()
    subprocess.run(['clang','-std=c11',*(['-DOLD_SDPA'] if old else []),*defines,'-I'+str(inc),'-I'+str(tmp),
                    str(here/'parity.c'),'-L'+str(lib),'-l'+provider,'-Wl,-rpath,'+str(lib),'-o',str(binary)],check=True)
    return binary


def run(binary, provider, env):
    p=subprocess.run([binary],env=env,capture_output=True,text=True)
    if p.returncode:
        sys.exit(provider+' failed: '+p.stderr[-700:])
    return parse(provider, p.stdout, p.stderr)


def first_diff(meta, ref, got):
    """The first differing element: its flat index and both bit patterns (little-endian bytes as
    one hex word), so a reader can decode the two values."""
    size = ITEM_BYTES[int(meta.split(',')[0])]
    i = next(k for k,(a,b) in enumerate(zip(ref,got)) if a!=b) // size
    word = lambda data: ''.join(reversed(data[i*size:(i+1)*size]))
    return f'element {i}: mlx 0x{word(ref)} quicksilver 0x{word(got)}'


def compare(ref, actual, stock_device, native_device):
    """The rows that differ, as (id, message). Dtype, shape and every byte must match."""
    if stock_device != native_device:
        sys.exit('The providers ran on different devices, so their bytes are not comparable')
    failed=[]
    for name in ids:
        (meta,data),(shape,values)=ref[name],actual[name]
        if meta!=shape or len(values)!=len(data) or not data:
            failed.append((name,f'metadata mismatch {meta} {shape}, {len(data)} and {len(values)} bytes'))
        elif data!=values:
            delta=[i for i,(a,b) in enumerate(zip(data,values)) if a!=b]
            failed.append((name,f'{len(delta)} of {len(data)} bytes differ, first at {first_diff(meta,data,values)}'))
    return failed


def selftest():
    """Every guard of parse() and compare() on fabricated provider output, so each one is tested
    without a GPU: each broken run must fail with that guard's message."""
    def fake(order=rows, device='Fake GPU'):
        out, err = [], [f'DEVICE {device}']
        for r in order:
            meta = ','.join([str(DTYPES.index(r['dtype']))] + r['dims']) if r['dtype'] != '-' else '7,1'
            err += [f'CASE {r["id"]}'] + ([f'INPUT {meta}'] if r['dtype'] != '-' else [])
            err += [f'TRACE {e}' for e in r['exports']]
            out.append(f'{r["id"]} {meta} 00 01')
        return out, err + ['CASES END']
    good = fake()
    def verdict(native):
        try:
            ref, _, ref_device = parse('mlxc', '\n'.join(good[0]), '\n'.join(good[1]))
            got, _, got_device = parse('quicksilver', '\n'.join(native[0]), '\n'.join(native[1]))
            return ' '.join(message for _, message in compare(ref, got, ref_device, got_device))
        except SystemExit as exit:
            return str(exit)
        except Exception as error:  # a guard that crashes instead of failing with its message
            return f'{type(error).__name__}: {error}'
    if rows[0]['dtype'] == '-':
        sys.exit('selftest: the first table row must take a table input')
    first, line0 = rows[0]['id'], good[0][0]
    meta0 = line0.split()[1]
    swap = lambda lines, old, new: [new if line == old else line for line in lines]
    extra = next(n for n in sorted(native) if not scaffold(n) and n not in rows[0]['exports'])
    for name, native_run, message in [
        ('identical runs', good, ''),
        ('two DEVICE lines', (good[0], good[1] + ['DEVICE Fake GPU']), 'reported 2 devices'),
        ('devices that differ', fake(device='Other GPU'), 'different devices'),
        ('reordered cases', fake([rows[1], rows[0]] + rows[2:]), 'case order False'),
        ('an extra output', (good[0] + ['extra.row 7,1 00'], good[1]), 'outputs not in the table'),
        ('a missing output', (good[0][1:], good[1]), f"rows without output ['{first}']"),
        ('two outputs for a row', (good[0] + [line0], good[1]), 'has two outputs'),
        ('a metadata mismatch with equal bytes', (swap(good[0], line0, f'{first} {meta0},9 00 01'), good[1]),
         'metadata mismatch'),
        ('a length mismatch', (swap(good[0], line0, line0 + ' 02'), good[1]), 'metadata mismatch'),
        ('a byte mismatch', (swap(good[0], line0, f'{first} {meta0} 00 02'), good[1]), '1 of 2 bytes differ'),
        ('an export-list mismatch', (good[0], swap(good[1], f'CASE {first}', f'CASE {first}\nTRACE {extra}')),
         'but reaches'),
        ('a cell mismatch', (good[0], swap(good[1], f'INPUT {meta0}', 'INPUT 10,99')), 'lists dtype,shape'),
    ]:
        result = verdict(native_run)
        if message not in result or not message and result:
            sys.exit(f'selftest {name}: expected {message!r}, got {result!r}')
        print(f'selftest {name}: ' + (f'caught: {result}' if message else 'pass'))


if sys.argv[1:] == ['--selftest']:
    selftest()
    sys.exit(0)

with tempfile.TemporaryDirectory() as path:
    tmp=Path(path)
    # Wrap the real calls after including the provider headers. Record even
    # macro-expanded scalar accessors, but never count unexecuted branches.
    (tmp/'trace.inc').write_text('\n'.join(
        f'#define {name}(...) (fprintf(stderr,"TRACE {name}\\n"), {name}(__VA_ARGS__))'
        for name in sorted(native))+'\n')
    (tmp/'cases.inc').write_text(render(rows))
    if sys.argv[1]=='--compile':
        for defines in ((), ('-DQS_NATIVE_ORDER=0',)):
            subprocess.run(['clang','-std=c11','-Wall','-Werror','-fsyntax-only',*defines,'-I'+sys.argv[2],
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
    clean = {k: v for k, v in os.environ.items() if k not in tuning}
    ref,stock_calls,stock_device=run(build(tmp,stock/'include',stock/'lib','mlxc'),'mlxc',clean)
    print(f'mlxc device: {stock_device}')
    headers = Path(sys.argv[1]).resolve()
    plain = build(tmp,headers,root/'zig-out/lib','quicksilver')
    native_set = build(tmp,headers,root/'zig-out/lib','quicksilver',('-DQS_NATIVE_ORDER=0',))
    # The mlx_* ABI always runs MLX's order, whatever the process default: quicksilver runs once
    # per way to set that default (the environment, or the native qs_ext_set_math_order), each with
    # the AOT metallibs on and off, and every run must equal MLX.
    arms = [('QUICKSILVER_MATH_ORDER=unset', plain, {}),
            ('QUICKSILVER_MATH_ORDER=mlx', plain, {'QUICKSILVER_MATH_ORDER': 'mlx'}),
            ('QUICKSILVER_MATH_ORDER=fast_lossless', plain, {'QUICKSILVER_MATH_ORDER': 'fast_lossless'}),
            ('qs_ext_set_math_order(0)', native_set, {})]
    any_failed = False
    for (name, binary, order_env), aot in itertools.product(arms, ('on', 'off')):
        env = dict(clean, **order_env, **({} if aot == 'on' else {'QUICKSILVER_PRECOMPILED': '0'}))
        actual,native_calls,native_device=run(binary,'quicksilver',env)
        label = f'{name}, AOT {aot}'
        print(f'{label}: quicksilver device: {native_device}')
        failed = compare(ref, actual, stock_device, native_device)
        both = stock_calls & native_calls
        print(f'{label}: executed on both providers: {len(both)}/{len(native)} ({len(both)/len(native):.2%})')
        print(f'{label}: unreached:', ', '.join(f'{n} ({UNCALLABLE[n]})' for n in sorted(native - both)) or 'none')
        if native - both != set(UNCALLABLE):
            sys.exit(f'Every export runs on both providers except {sorted(UNCALLABLE)}; '
                     f'unreached: {sorted(native - both)}')
        mapped = {line.split('\t')[0] for line in test_map.read_text().splitlines()
                  if 'stock comparison' in line.split('\t')[1]} & native
        if mapped != both:
            sys.exit(f'Execution and coverage map disagree: {sorted(mapped ^ both)}')
        for name, message in failed:
            print(f'{label}: {name} {message}')
        print(f'{label}: {len(ids)-len(failed)} of {len(ids)} identical cases')
        any_failed |= bool(failed)
    sys.exit(any_failed)
