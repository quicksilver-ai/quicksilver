"""Bit-exact parity of libquicksilver's mlx_* exports against stock MLX.

scripts/abi/parity-cases.tsv is the one case table. Each row is one compared output. This script
renders the table into cases.inc for parity.c, compiles parity.c once per provider against that
provider's headers, runs each in its own process and compares every row's bytes.
scripts/abi/parity-known-red.tsv lists the rows known red on main, each with its owning issue and
quicksilver's output digest: the run fails if any other row differs, or if a listed row passes or
changes bytes.

  parity.py <mlx-c checkout> <oracle stage>  run both providers (scripts/abi/oracle.sh) and compare
  parity.py --compile <mlx-c checkout>       syntax-check parity.c with the rendered table
  parity.py --check                          check the table and the test map (no GPU)
  parity.py --write                          rewrite docs/METAL-TESTS.tsv
"""
import hashlib
import io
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
UNCALLABLE = {}
# Input construction and emit() reach these in every row; a row lists everything else it reaches.
SCAFFOLD = {'mlx_array_new','mlx_array_new_data','mlx_array_free','mlx_array_eval','mlx_contiguous',
            'mlx_array_dtype','mlx_array_ndim','mlx_array_dim','mlx_array_nbytes'}


def scaffold(name):
    return name in SCAFFOLD or name.startswith('mlx_array_data_')


# What each form reads from its row: (seeds, (min rank, max rank), param). param is None for '-',
# 'dtype' for a dtype make() builds, or the tuple of integers the form accepts. Rows with dtype '-'
# have rank 0.
ANY = (1, 6)
FORMS = {
    'unary': (1, ANY, None), 'binary': (2, ANY, None), 'flag': (1, ANY, None),
    'axis': (1, (2, 6), None), 'axis_keepdims': (1, (2, 6), None),
    'device': (0, (0, 0), None), 'nax': (0, (0, 0), None), 'limits': (0, (0, 0), None),
    'error_handler': (1, ANY, None), 'compile_closure': (1, ANY, None), 'custom_kernel': (0, (1, 1), None),
    'compile_clear_cache_refusal': (0, (0, 0), None),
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
    'concat_mixed': (2, ANY, 'dtype'),
    'view': (1, ANY, None), 'pad': (1, (2, 2), None), 'argpartition_axis': (1, ANY, None),
    'put_along_axis': (2, (2, 2), None), 'scatter_add_axis': (2, (2, 2), None),
    'slice_update_dynamic': (2, (2, 2), None),
    'random_bits_default': (1, ANY, (1, 2, 4)), 'random_split': (1, (1, 1), (0, 1)),
    'random_bits': (1, ANY, (1, 2, 4)), 'random_uniform': (1, ANY, None), 'random_normal': (1, ANY, None),
    'random_randint': (1, ANY, None), 'random_categorical': (2, (2, 2), None),
    'random_categorical_shape': (2, (2, 2), None), 'random_categorical_num_samples': (2, (2, 2), None),
    'gather_mm': (2, (3, 3), None), 'conv1d': (2, (3, 3), None), 'gated_delta': (4, (4, 4), (0, 1)),
    'segmented_mm': (2, (2, 2), None), 'block_masked_mm': (2, (2, 2), None), 'qqmm': (2, (2, 2), None),
    'gather_qqmm': (2, (3, 3), None), 'gemv': (2, (2, 2), None),
    'matmul_mlx_nt': (2, (2, 2), (3, 7, 17, 37, 64, 128, 256, 4103)),
    'matmul_mlx_nn': (2, (2, 2), (1, 3, 37, 67, 515, 2048, 2051, 4096)),
    'addmm': (2, (2, 2), None),
    'rms_norm': (2, (4, 4), None), 'rms_norm_mlx_w': (2, (2, 4), (5, 6)),
    'rms_norm_mlx_nw': (1, (2, 4), (5, 6)), 'rms_norm_w32': (2, (2, 4), (5, 6)),
    'compile_hc_act': (1, (2, 2), None), 'compile_hc_tail': (2, (2, 2), None),
    'compile_gdn_g': (3, (3, 3), None), 'compile_gdn_g_beta': (4, (3, 3), (0, 1)),
    'compile_swiglu': (2, ANY, None), 'compile_silu': (1, ANY, None), 'compile_softplus': (1, ANY, None),
    'rope': (1, (4, 4), None), 'rope_dynamic': (1, (4, 4), None),
    'rope_partial': (1, (4, 4), (0, 1)), 'rope_dynamic_partial': (1, (4, 4), (0, 1, 2, 3)),
    'reduce_mlx_bf16': (0, (2, 3), (0, 1, 2, 3)),
    'softmax_last': (1, ANY, None), 'softmax_shifted': (1, (2, 4), (0, 1)),
    'sdpa': (3, (4, 4), None), 'quantize': (1, (2, 2), (0, 1, 2)),
    'qmm': (2, (2, 2), None), 'gather_qmm': (2, (2, 2), None), 'dequantize': (1, (2, 2), None),
}
# The oMLX path's quantized projections: x (M,K) is the row, param is the weight's N.
QMM_N = (1, 32, 64, 256, 512, 640, 2048, 4096, 8192, 12352, 248320)
FORMS.update({f'qmm_{layout}': (2, (2, 2), QMM_N) for layout in ('b8g64', 'b8g128', 'b6g64', 'b3g128')})
FORMS.update({f'dequantize_{layout}': (1, (2, 2), None) for layout in ('b8g64', 'b4g32', 'b6g64')})
FORMS.update({
    'quantize_b3g128': (1, (2, 2), (0, 1, 2)), 'qmm_b4g64': (2, (2, 2), QMM_N),
    'qlinear_b8g64': (3, (2, 2), (8,)), 'linear_bias': (3, (2, 2), (8,)),
    'gather_qmm_canary': (2, (3, 3), (128,)), 'gather_qmm_routes': (2, (3, 3), (1024, 2048)),
    'sdpa_gqa8_causal': (3, (4, 4), (1, 2051)), 'conv1d_dw_k4': (2, (3, 3), (1, 3)),
    'sdpa_gqa8_fused': (3, (4, 4), (17, 8192)), 'sdpa_gqa8_fused_sinks': (4, (4, 4), (17, 8192)),
    'sdpa_gqa8_fused_refusal': (3, (4, 4), (32,)),
    'argpartition_last': (1, ANY, (8, 512)), 'put_along_axis_perm': (1, (1, 1), None),
    'take_along_axis_k8': (2, (2, 2), None), 'take_rows': (2, (2, 2), (1, 4, 8192)),
    'subtract_rows': (2, (2, 2), None), 'tile_reps': (1, ANY, (4,)),
    # param: the op, in parity.c's PLE_* order.
    'ple_i64': (0, (1, 3), tuple(range(11))), 'argsort_ties': (1, (1, 1), None),
})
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


LEDGER = here/'parity-known-red.tsv'
LEDGER_COLUMNS = ['id', 'issue', 'quicksilver_sha256']


def parse_ledger(lines, ids):
    """The rows known red on main: id -> (owning issue, quicksilver's output digest). Exactly one
    digest per row: a row whose quicksilver bytes differ by host is not deterministic, so it stays
    a real failure and cannot be listed. Lines starting with '#' are comments."""
    lines = [line for line in lines if not line.startswith('#')]
    if not lines or lines[0].split('\t') != LEDGER_COLUMNS:
        sys.exit(f'{LEDGER.name}: the header must be: ' + '\t'.join(LEDGER_COLUMNS))
    ledger = {}
    for line in lines[1:]:
        cols = line.split('\t')
        if len(cols) == 3 and ',' in cols[2]:
            sys.exit(f'{LEDGER.name}: one digest per row; a host-dependent row cannot be listed: {line!r}')
        if (len(cols) != 3 or cols[0] in ledger or not re.fullmatch(r'#[1-9][0-9]*', cols[1])
                or not re.fullmatch(r'[0-9a-f]{64}', cols[2])):
            sys.exit(f'{LEDGER.name}: expected a new id, an issue #N and one sha256 digest: {line!r}')
        ledger[cols[0]] = (cols[1], cols[2])
    if set(ledger) - set(ids):
        sys.exit(f'{LEDGER.name}: ids not in the table: {sorted(set(ledger) - set(ids))}')
    return ledger


def digest(output):
    """A provider's output for one row, metadata included, as a sha256 hex digest."""
    meta, data = output
    return hashlib.sha256(meta.encode() + b'\0' + data).hexdigest()


def apply_ledger(failed, actual, ledger):
    """The run's verdict after the ledger: (known red rows, problems). A ledger row must fail with
    its recorded quicksilver digest; it may not pass or change bytes, and no other row may fail.
    The fix that turns a row green deletes its entry in the same PR."""
    known, problems = [], []
    failing = dict(failed)
    for name, message in failed:
        got = digest(actual[name])
        if name not in ledger:
            problems.append((name, f'{message} (quicksilver sha256 {got})'))
        elif got != ledger[name][1]:
            problems.append((name, f'known red ({ledger[name][0]}) but its bytes changed: {message} '
                                   f'(quicksilver sha256 {got})'))
        else:
            known.append((name, ledger[name][0]))
    for name, (issue, _) in ledger.items():
        if name not in failing:
            problems.append((name, f'known red ({issue}) but identical now: delete its ledger entry'))
    return known, problems


rows = load_table()
ids = [r['id'] for r in rows]
ledger = parse_ledger(LEDGER.read_text().splitlines(), ids)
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


def records(stream):
    """Each output on a provider's binary stdout as (row id, dtype and shape, bytes): a line
    'id meta count' and then count raw bytes. meta is 'error' for a call the provider refused."""
    while header := stream.readline():
        name, meta, count = header.decode().split()  # a ValueError marks a broken stream
        data = stream.read(int(count))
        if len(data) != int(count):
            raise ValueError(f'{name}: {len(data)} of {count} output bytes')
        yield name, meta, data


def parse(provider, stdout, stderr):
    """One provider's run: its output per row, the exports it reached and its device. stdout is
    its records(). Exits on a broken run: other than one device, rows missing, extra or out of
    table order, a row that reaches other exports than it lists, or a row whose cells differ from
    what it used."""
    outputs={}
    for name,meta,data in stdout:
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
        # A refused call ends its row early, so the row may not reach every export it lists.
        refused = outputs[r['id']][0] == 'error'
        if not (listed <= got or refused) or {n for n in got - listed if not scaffold(n)}:
            sys.exit(f'{provider}: {r["id"]} lists {"+".join(r["exports"])} but reaches '
                     f'{"+".join(sorted(n for n in got if not scaffold(n)))}')
        # The dtype and shape cells name the row's first table input, or the output of a form
        # that takes none; '-' means the form uses neither. A refused row has no output to check,
        # so only its INPUT lines are.
        listed = '-' if r['dtype'] == '-' else ','.join([str(DTYPES.index(r['dtype']))] + r['dims'])
        used = inputs[r['id']][0] if inputs[r['id']] else outputs[r['id']][0]
        if refused and not inputs[r['id']]:
            continue
        if listed != '-' and listed != used or listed == '-' and inputs[r['id']]:
            sys.exit(f'{provider}: {r["id"]} lists dtype,shape {listed} but uses {used}')
    return outputs, reached & native, devices[0]


def run(tmp,inc,lib,provider):
    binary=tmp/provider
    old='window_size' not in (inc/'mlx/c/fast.h').read_text()
    subprocess.run(['clang','-std=c11',*(['-DOLD_SDPA'] if old else []),'-I'+str(inc),'-I'+str(tmp),
                    str(here/'parity.c'),'-L'+str(lib),'-l'+provider,'-Wl,-rpath,'+str(lib),'-o',str(binary)],check=True)
    # Outputs at served shapes reach 128 MB per row: read them as they arrive. stderr goes to a
    # file so neither pipe blocks the other.
    with tempfile.TemporaryFile('w+') as err:
        with subprocess.Popen([binary],env=child_env,stdout=subprocess.PIPE,stderr=err) as p:
            try:
                out, broken = list(records(p.stdout)), False
            except ValueError:
                out, broken = None, True
                p.stdout.read()
        err.seek(0)
        stderr = err.read()
    if p.returncode or broken:
        sys.exit(provider+' failed: '+stderr[-700:])
    return parse(provider, out, stderr)


def first_diff(meta, ref, got):
    """The first differing element: its flat index and both bit patterns (little-endian bytes as
    one hex word), so a reader can decode the two values."""
    size = ITEM_BYTES[int(meta.split(',')[0])]
    i = next(k for k,(a,b) in enumerate(zip(ref,got)) if a!=b) // size
    word = lambda data: data[i*size:(i+1)*size][::-1].hex()
    return f'element {i}: mlx 0x{word(ref)} quicksilver 0x{word(got)}'


def compare(ref, actual, stock_device, native_device):
    """The rows that differ, as (id, message). Dtype, shape and every byte must match."""
    if stock_device != native_device:
        sys.exit('The providers ran on different devices, so their bytes are not comparable')
    failed=[]
    for name in ids:
        (meta,data),(shape,values)=ref[name],actual[name]
        if 'error' in (meta, shape):
            who = ' and '.join(p for p, m in (('mlx', meta), ('quicksilver', shape)) if m == 'error')
            failed.append((name, f'{who} refused the call'))
        elif meta!=shape or len(values)!=len(data) or not data:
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
    def stream(lines):
        """The binary stdout records() reads, from 'id meta hex...' lines."""
        out = b''
        for line in lines:
            name, meta, *data = line.split()
            body = bytes.fromhex(''.join(data))
            out += f'{name} {meta} {len(body)}\n'.encode() + body
        return io.BytesIO(out)
    def verdict(native):
        try:
            ref, _, ref_device = parse('mlxc', records(stream(good[0])), '\n'.join(good[1]))
            got, _, got_device = parse('quicksilver', records(stream(native[0])), '\n'.join(native[1]))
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
    # The first row refused before it reached its exports: no TRACE lines before the second row.
    second = good[1].index(f'CASE {rows[1]["id"]}')
    untraced = [line for k, line in enumerate(good[1]) if k >= second or not line.startswith('TRACE ')]
    # ... and before it read a table input, as a form that takes none would.
    bare = [line for k, line in enumerate(good[1]) if k >= second or not line.startswith(('TRACE ', 'INPUT '))]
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
        ('a refused call', (swap(good[0], line0, f'{first} error'), untraced), 'quicksilver refused the call'),
        ('a refused call before any input', (swap(good[0], line0, f'{first} error'), bare),
         'quicksilver refused the call'),
    ]:
        result = verdict(native_run)
        if message not in result or not message and result:
            sys.exit(f'selftest {name}: expected {message!r}, got {result!r}')
        print(f'selftest {name}: ' + (f'caught: {result}' if message else 'pass'))


def ledger_selftest():
    """Each ledger failure mode on fabricated results, without a GPU."""
    a, b = ids[0], ids[1]
    actual = {a: ('10,2', b'\x01\x02'), b: ('10,2', b'\x03\x04')}
    red, other = digest(actual[a]), digest(('10,2', b'\x09\x09'))
    entry = {a: ('#1', red)}
    for name, failed, book, known, message in [
        ('a known red row as recorded', [(a, 'differs')], entry, 1, ''),
        ('a known red row turned green', [], entry, 0, 'identical now: delete its ledger entry'),
        ('a known red row whose bytes changed', [(a, 'differs')], {a: ('#1', other)}, 0, 'its bytes changed'),
        ('a new red row', [(a, 'differs'), (b, 'differs')], entry, 1, f'quicksilver sha256 {digest(actual[b])}'),
    ]:
        got_known, problems = apply_ledger(failed, actual, book)
        result = ' '.join(message for _, message in problems)
        if len(got_known) != known or message not in result or not message and result:
            sys.exit(f'selftest {name}: expected {message!r} and {known} known, got {result!r} and {len(got_known)}')
        print(f'selftest {name}: ' + (f'caught: {result}' if message else 'pass'))
    header = '\t'.join(LEDGER_COLUMNS)
    try:
        parse_ledger([header, f'{a}\t#1\t{red},{other}'], ids)
        sys.exit('selftest a host-dependent row: two digests were accepted')
    except SystemExit as exit:
        if 'one digest per row' not in str(exit):
            sys.exit(f'selftest a host-dependent row: expected the one-digest refusal, got {exit}')
        print(f'selftest a host-dependent row: caught: {exit}')


if sys.argv[1:] == ['--selftest']:
    selftest()
    ledger_selftest()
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
    print(f'mlxc device: {stock_device}\nquicksilver device: {native_device}')
    failed = compare(ref, actual, stock_device, native_device)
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
    known, problems = apply_ledger(failed, actual, ledger)
    for name, issue in known:
        print(name, f'known red ({issue}), bytes as recorded')
    for name, message in problems:
        print(name, message)
    print(len(ids)-len(failed),'of',len(ids),'identical cases;',len(known),'known red;',len(problems),'problems')
    sys.exit(bool(problems))
