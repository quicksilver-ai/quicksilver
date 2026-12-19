"""Bit-exact parity of libquicksilver's mlx_* exports against stock MLX.

scripts/abi/parity-cases.tsv is the one case table. Each case is one compared output. SIGNATURES
below declares every operand of each form. This script renders the table into cases.inc, which
builds each case's operands from that declaration and passes them to the form, and its dtype,
input-set and edge constants into constants.inc for parity.c. It compiles parity.c once per
provider against that provider's headers, runs each in its own process, checks that every case
built exactly the operands it declares and returned a whole output, and compares every case's
bytes.

  parity.py <mlx-c checkout> <oracle stage>  run both providers (scripts/abi/oracle.sh) and compare
  parity.py --compile <mlx-c checkout>       syntax-check parity.c with the rendered table
  parity.py --check                          check the table, the edge patterns and the test map (no GPU)
  parity.py --selftest                       check every table and run guard on fabricated input (no GPU)
  parity.py --write                          rewrite docs/METAL-TESTS.tsv
"""
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from typing import NamedTuple

here = Path(__file__).resolve().parent
root = here.parents[1]
native = set(re.findall(r'"(mlx_\w+)"',(root/'src/mlx_compat/exports.zig').read_text()))
TABLE = here/'parity-cases.tsv'
COLUMNS = ['id','exports','form','param','dtype','shape','input_set','seeds']
# mlx_dtype in enum order (mlx/c/array.h) and the bytes per element of each. This file owns the
# dtype, input-set and edge constants; render_constants() writes them into constants.inc for
# parity.c.
DTYPES = ['bool','uint8','uint16','uint32','uint64','int8','int16','int32','int64',
          'float16','float32','float64','bfloat16','complex64']
ITEM_BYTES = [1, 1, 2, 4, 8, 1, 2, 4, 8, 2, 4, 8, 2, 8]
FLOATS = ('float16', 'float32', 'bfloat16')
SIGNED = ('int8', 'int16', 'int32', 'int64')
# Input sets, in parity.c's SET_* order. set_kind() says which ones a form's rows take.
INPUT_SETS = ['ramp', 'normal', 'wide', 'edge', 'nonzero', 'key', 'fixed']
SEEDED = ('ramp', 'normal', 'wide', 'edge', 'nonzero')
# The `edge` set: 16 bit patterns per dtype. Element i of table input k takes entry (i/16^k)%16, so
# a binary op on 256 elements meets every pair. EDGE_MEANING names each float entry; --check
# decodes every entry and checks it against its meaning.
EDGE_MEANING = ['+0', '-0', 'smallest denormal', 'largest denormal', 'smallest normal', '+1', '-1',
                'max finite', '+inf', '-inf', 'quiet NaN', 'negative NaN with a payload',
                'ln(max), the exp overflow boundary', '-ln(max)', 'large finite',
                'float32: 1+2^-8, a bfloat16 tie; otherwise the next value above 1']
EDGE_FLOAT = {
    'float32': [0x00000000, 0x80000000, 0x00000001, 0x007fffff, 0x00800000, 0x3f800000, 0xbf800000,
                0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00123, 0x42b17218, 0xc2b17218,
                0x7149f2ca, 0x3f808000],
    'float16': [0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e00,
                0xfe01, 0x498c, 0xc98c, 0x7b53, 0x3c01],
    'bfloat16': [0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f, 0x7f80, 0xff80, 0x7fc0,
                 0xffc1, 0x42b1, 0xc2b1, 0x714a, 0x3f81],
}


def int_edge(dtype):
    """0, 1, -1, 2, MIN, MAX, MIN+1, MAX-1, the bit width -1, +0 and +1 (shift amounts), 3, -3, 7,
    64 and 0x55, as the dtype's bit patterns. Bool alternates 0 and 1."""
    if dtype == 'bool':
        return [e & 1 for e in range(16)]
    width = 8 * ITEM_BYTES[DTYPES.index(dtype)]
    mask = (1 << width) - 1
    low, high = (-(1 << width - 1), (1 << width - 1) - 1) if dtype in SIGNED else (0, mask)
    return [v & mask for v in (0, 1, -1, 2, low, high, low + 1, high - 1, width - 1, width, width + 1,
                               3, -3, 7, 64, 0x55)]


def edge_bits(dtype):
    return EDGE_FLOAT[dtype] if dtype in FLOATS else int_edge(dtype)


def check_edges():
    """Decode every float edge entry and check it against EDGE_MEANING; check the integer entries
    against fixed values."""
    def decode(dtype, bits):
        if dtype == 'float16':
            return struct.unpack('<e', struct.pack('<H', bits))[0]
        return struct.unpack('<f', struct.pack('<I', bits << 16 if dtype == 'bfloat16' else bits))[0]
    def nearest(dtype, value):  # round to nearest even in the dtype
        if dtype == 'float16':
            return struct.unpack('<e', struct.pack('<e', value))[0]
        u = struct.unpack('<I', struct.pack('<f', value))[0]
        return decode('float32', u if dtype == 'float32' else (u + 0x7fff + ((u >> 16) & 1)) >> 16 << 16)
    for dtype, (mantissa, low_exp, max_finite, large) in {
            'float32': (23, -126, 0x7f7fffff, 1e30), 'float16': (10, -14, 0x7bff, 60000.0),
            'bfloat16': (7, -126, 0x7f7f, 1e30)}.items():
        tiny = 2.0 ** (low_exp - mantissa)
        top = decode(dtype, max_finite)
        above_one = 1 + 2.0 ** -8 if dtype == 'float32' else 1 + 2.0 ** -mantissa
        want = [0.0, -0.0, tiny, (2 ** mantissa - 1) * tiny, 2.0 ** low_exp, 1.0, -1.0, top, math.inf,
                -math.inf, None, None, nearest(dtype, math.log(top)), -nearest(dtype, math.log(top)),
                nearest(dtype, large), above_one]
        bits = EDGE_FLOAT[dtype]
        width = 8 * ITEM_BYTES[DTYPES.index(dtype)]
        quiet = 1 << (mantissa - 1)
        for e, (b, w) in enumerate(zip(bits, want)):
            got = decode(dtype, b)
            sign = b >> (width - 1)
            payload = b & (quiet - 1)
            ok = (math.isnan(got) and (sign, payload > 0) == ((0, False) if e == 10 else (1, True))
                  if w is None else got == w and math.copysign(1, got) == math.copysign(1, w))
            if not ok or len(bits) != 16:
                sys.exit(f'edge {dtype}[{e}] 0x{b:x} is {got}, not {EDGE_MEANING[e]}')
    fixed = {'int8': [0, 1, 0xff, 2, 0x80, 0x7f, 0x81, 0x7e, 7, 8, 9, 3, 0xfd, 7, 64, 0x55],
             'uint64': [0, 1, 2**64 - 1, 2, 0, 2**64 - 1, 1, 2**64 - 2, 63, 64, 65, 3, 2**64 - 3, 7, 64, 0x55]}
    for dtype, want in fixed.items():
        if int_edge(dtype) != want:
            sys.exit(f'edge {dtype} is {int_edge(dtype)}, not {want}')


def render_constants():
    """The dtype, input-set and edge constants as C, for parity.c's constants.inc."""
    lines = ['enum { ' + ', '.join(f'SET_{s.upper()}' for s in INPUT_SETS) + ' };',
             'static const char *const set_names[]={' + ','.join(f'"{s}"' for s in INPUT_SETS) + '};',
             'static const char *const dtype_names[]={' + ','.join(f'"{d}"' for d in DTYPES) + '};',
             'static const int dtype_bytes[]={' + ','.join(map(str, ITEM_BYTES)) + '};',
             'static const bool dtype_float[]={' + ','.join(str(int(d in FLOATS)) for d in DTYPES) + '};',
             'static const uint64_t edge[][16]={']
    for d in DTYPES:
        bits = edge_bits(d) if d in BUILT else [0] * 16
        lines.append(f'    [MLX_{d.upper()}]={{' + ','.join(f'0x{b:x}ull' for b in bits) + '},')
    return '\n'.join(lines + ['};']) + '\n'
# Exports no row can call on both providers, each with its reason. Every other export must run.
UNCALLABLE = {'mlx_detail_compile_clear_cache': 'its only consumer input, the empty handle, is a '
              'refusal; the refusal row waits for #546'}
# Input construction and emit() reach these in every row; a row lists everything else it reaches.
SCAFFOLD = {'mlx_array_new','mlx_array_new_data','mlx_array_free','mlx_array_eval','mlx_contiguous',
            'mlx_array_dtype','mlx_array_ndim','mlx_array_dim','mlx_array_nbytes'}


def scaffold(name):
    return name in SCAFFOLD or name.startswith('mlx_array_data_')


class Table(NamedTuple):
    """Host bits from parity.c's generators. A dtype or set other than 'row' needs a why; a fixed
    set is one of FIXED_SETS, which don't depend on the edge digit. A shape is 'row', or
    comma-separated sizes where dN is dimension N of the row's shape."""
    role: str
    dtype: str = 'row'
    set: str = 'row'
    shape: str = 'row'
    why: str = ''


class Key(NamedTuple):
    """A key array from mlx_random_key(seed): KEY_SHAPE, 2 uint32 words."""
    role: str


class GlobalSeed(NamedTuple):
    """mlx_random_seed(seed): no array, so no role and no parameter."""
    role: str = '-'


class Const(NamedTuple):
    """A literal operand. shape '' is a 0-d scalar from the constructor CONST_TYPES names, the
    one stock call sites use. data is a tuple, or a function of the row's dims that returns one."""
    role: str
    dtype: str
    shape: str
    data: object
    why: str


class Form(NamedTuple):
    """The operands of a form, in report and parameter order. The seeded ops (Table, Key,
    GlobalSeed) take the row's seeds in list order. A Table op whose set is 'row' follows the row:
    its edge digit is its ordinal among those ops. RESERVED names can't be roles: parity.c's
    globals and the names of the rendered case code.

    rank: (lowest, highest) rank of the row's shape. param: None for '-', 'dtype', or the integers
    the form accepts. dtypes: the row dtypes the form allows, None for every built dtype. call: the
    arguments after the operands when the row's one export is called directly; None when parity.c
    has a body f_<form> that takes the row and the operands."""
    rank: tuple
    ops: tuple
    param: object = None
    dtypes: tuple = None
    call: str = None


KIND = {Table: 'table', Key: 'key', GlobalSeed: 'global', Const: 'const'}
FIXED_SETS = ('ramp', 'normal', 'wide')
CONST_TYPES = {'float32': ('float', 'mlx_array_new_float'), 'int32': ('int32_t', 'mlx_array_new_int'),
               'bool': ('bool', None)}
RESERVED = {'r', 's', 'y', 'none', 'row_', 'table_op', 'key_op', 'seed_op', 'const_op', 'release',
            'emit', 'dim'}
KEY_SHAPE = [2]
ANY = (1, 6)
R2 = (2, 2)
X = (Table('x'),)
XB = (Table('x'), Table('b'))
LOW = Const('low', 'float32', '', (.25,), 'the float32 scalar stock call sites pass')
HIGH = Const('high', 'float32', '', (1.,), 'the float32 scalar stock call sites pass')
IDS = Const('ids', 'int32', '2', (0, 1), 'experts 0 and 1, passed as both lhs and rhs indices')
INDICES = Table('i', dtype='int32', set='ramp', why='int32 ramp values are 0 or 1, valid indices on any row')
UPDATES = Table('updates', shape='2,2')
SCATTER = Const('idx', 'int32', '2,2', (0, 1, 1, 0), 'unique indices per row, so the result does not '
                'depend on the GPU atomic order')
F32 = ('float32',)
SIGNATURES = {
    'unary': Form(ANY, X, call=''), 'binary': Form(ANY, XB, call=''), 'flag': Form(ANY, X, call='true,'),
    'axis': Form((2, 6), X, call='1,'), 'axis_keepdims': Form((2, 6), X, call='1,true,'),
    'device': Form((0, 0), ()), 'nax': Form((0, 0), ()), 'limits': Form((0, 0), ()),
    'error_handler': Form(ANY, X), 'compile_closure': Form(ANY, X),
    'custom_kernel': Form((1, 1), (Const('x', 'float32', '2', (1., 2.), 'the kernel adds K to a fixed '
                                         'input; the row cells name the output'),)),
    'from_fp8': Form(ANY, X), 'clip': Form(ANY, X + (LOW, HIGH), dtypes=F32),
    'array_equal': Form(ANY, XB), 'any_axes': Form(R2, X), 'mean_axes': Form(R2, X),
    'where': Form(R2, XB + (Table('mask', dtype='bool', why='mlx_where takes a bool condition'),)),
    'take': Form(R2, X + (INDICES,)), 'take_axis': Form(R2, X + (INDICES,)),
    'take_along_axis': Form(R2, X + (INDICES,)),
    'swapaxes': Form(R2, X), 'transpose_axes': Form(R2, X), 'expand_dims': Form(ANY, X),
    'reshape': Form(R2, X), 'broadcast_to': Form(ANY, (LOW,)), 'as_strided': Form(R2, X),
    'slice': Form(R2, X), 'slice_update': Form(R2, XB), 'repeat_axis': Form(ANY, X), 'tile': Form(R2, X),
    'arange': Form((1, 1), ()), 'full': Form(ANY, (LOW,)), 'ones': Form(ANY, ()), 'zeros': Form(ANY, ()),
    'cummax_axis': Form(R2, X), 'cumsum_axis': Form(R2, X), 'softmax_axes': Form(R2, X),
    'transpose_add': Form(R2, X + (LOW,), dtypes=F32), 'transpose_contiguous': Form(R2, X),
    'astype': Form(ANY, X, param='dtype'), 'layer_norm': Form(ANY, X), 'topk': Form(ANY, X),
    'topk_axis': Form(R2, X), 'split_concat': Form(ANY, X), 'split_stack': Form(ANY, X),
    'view': Form(ANY, X), 'pad': Form(R2, X + (LOW,), dtypes=F32), 'argpartition_axis': Form(ANY, X),
    'put_along_axis': Form(R2, X + (UPDATES, SCATTER)), 'scatter_add_axis': Form(R2, X + (UPDATES, SCATTER)),
    'slice_update_dynamic': Form(R2, X + (UPDATES, Const('start', 'int32', '1', (0,), 'the update '
                                                         'starts at column 0'))),
    'random_bits_default': Form(ANY, (GlobalSeed(),), param=(1, 2, 4)),
    'random_split': Form((1, 1), (Key('key'),), param=(0, 1)),
    'random_bits': Form(ANY, (Key('key'),), param=(1, 2, 4)),
    'random_uniform': Form(ANY, (Key('key'), LOW, HIGH)), 'random_normal': Form(ANY, (Key('key'),)),
    'random_randint': Form(ANY, (Key('key'), Const('low', 'int32', '', (0,), 'the int32 bounds stock '
                                                   'call sites pass'),
                                 Const('high', 'int32', '', (13,), 'the int32 bounds stock call sites pass'))),
    'random_categorical': Form(R2, X + (Key('key'),)), 'random_categorical_shape': Form(R2, X + (Key('key'),)),
    'random_categorical_num_samples': Form(R2, X + (Key('key'),)),
    'gather_mm': Form((3, 3), (Table('a'), Table('b', shape='d0,d2,32'), IDS)),
    'conv1d': Form((3, 3), (Table('x'), Table('w', shape='d2,3,1'))),
    'gated_delta': Form((4, 4), (Table('k'), Table('v', shape='d0,d1,d2,32'), Table('gate', shape='d0,d1,d2'),
                                 Table('beta', shape='d0,d1,d2')), param=(0, 1)),
    'segmented_mm': Form(R2, (Table('x'), Table('w', shape='32,d1'),
                              Const('segments', 'int32', '2,2', lambda d: (0, d[1] // 2, d[1] // 2, d[1]),
                                    'two segments that split K in half'))),
    'block_masked_mm': Form(R2, (Table('x'), Table('w', shape='32,d1'),
                                 Const('mask', 'bool', '1,1', (1,), 'one block, kept'))),
    'qqmm': Form(R2, (Table('x'), Table('w', shape='32,d1'))),
    'gather_qqmm': Form((3, 3), (Table('a'), Table('w', shape='d0,32,d2'), IDS)),
    'gemv': Form(R2, (Table('a'), Table('w', shape='32,d1'))),
    'addmm': Form(R2, (Table('a'), Table('b', shape='d1,d1'))),
    'rms_norm': Form((4, 4), (Table('x'), Table('w', shape='d3'))),
    'rope': Form((4, 4), X),
    'rope_dynamic': Form((4, 4), X + (Const('offset', 'int32', '', (13,), 'the position offset'),)),
    'softmax_last': Form(ANY, X),
    'sdpa': Form((4, 4), (Table('k'), Table('q', shape='d0,d1,1,d3'), Table('v'))),
    'quantize': Form(R2, (Table('w'),), param=(0, 1, 2)),
    'qmm': Form(R2, (Table('w'), Table('x', shape='1,d1'))),
    'gather_qmm': Form(R2, (Table('w'), Table('a', shape='2,1,d1'), IDS)),
    'dequantize': Form(R2, (Table('w'),)),
}
BANNED = [r'\b(in|make|make_set|RAMP|host_mask|key_of|table_op|key_op|seed_op|const_op|host_floats)\(',
          r'\bmlx_random_(seed|key)\b', r'\bmlx_array_new_(data|float|int|bool)\b', r'r->(seeds|dims)\[',
          r'\(void\)\s*\w+\s*;']
BUILDER_CALLS = r'\b(host_bits|make_set|mlx_array_new_(data|float|int|bool)|mlx_random_(seed|key))\b'
CFLAGS = ['-std=c11', '-Wall', '-Wunused-parameter', '-Werror']
SHORTHANDS ={'f32': 'float32', 'f16': 'float16', 'bf16': 'bfloat16'}
# make() builds host bits for these dtypes, so a dtype cell or an astype target is one of them.
BUILT = [d for d in DTYPES if d not in ('float64', 'complex64')]
DECIMAL = re.compile(r'0|[1-9][0-9]*')  # ASCII only, no leading zero: C would read 023 as octal
MAX_SEED, MAX_ELEMENTS = 2**31 - 1, 2**26


def seeded(op):
    return not isinstance(op, Const)


def follows(op):
    return isinstance(op, Table) and op.set == 'row'


def set_kind(form):
    """'fixed' with no seeded op, 'seeded' with a Table op that follows the row, 'key' otherwise."""
    if not any(map(seeded, form.ops)):
        return 'fixed'
    return 'seeded' if any(map(follows, form.ops)) else 'key'


def effective_set(row_set, dtype, digit):
    """The set an operand's bytes actually have, which is the set it is built and reported with:
    wide is normal on a non-float, nonzero is normal at digit 0 or on a float, and None (refused) on
    bool, whose only nonzero value is 1."""
    if row_set == 'wide':
        return 'wide' if dtype in FLOATS else 'normal'
    if row_set == 'nonzero':
        return None if dtype == 'bool' else 'nonzero' if digit > 0 and dtype not in FLOATS else 'normal'
    return row_set


def op_dims(shape, dims):
    """An op's shape for a row of shape dims: 'row' is the row's shape, '' a 0-d scalar."""
    if shape == 'row':
        return [int(d) for d in dims]
    return [int(dims[int(t[1:])]) if t[0] == 'd' else int(t) for t in shape.split(',')] if shape else []


def check_signatures(sigs):
    """Every SIGNATURES entry is well formed; exits naming the first one that isn't."""
    for name, form in sigs.items():
        fail = lambda msg: sys.exit(f'SIGNATURES {name}: {msg}')
        low, high = form.rank
        if not 0 <= low <= high <= 6:
            fail('rank is (low, high) with 0 <= low <= high <= 6')
        roles = [op.role for op in form.ops if not isinstance(op, GlobalSeed)]
        if len(set(roles)) != len(roles) or not all(re.fullmatch(r'[a-z][a-z0-9_]*', role) and
                                                     role not in RESERVED for role in roles):
            fail(f'roles are distinct lowercase C names, none of {sorted(RESERVED)}')
        if not (form.param in (None, 'dtype') or isinstance(form.param, tuple) and form.param
                and all(isinstance(p, int) for p in form.param)):
            fail('param is None, "dtype" or a tuple of integers')
        if form.dtypes is not None and not set(form.dtypes) <= set(BUILT):
            fail(f'dtypes are from {BUILT}')
        for op in form.ops:
            shape = op.shape if isinstance(op, (Table, Const)) else 'row'
            for token in [] if shape in ('row', '') else shape.split(','):
                if not (DECIMAL.fullmatch(token) and token != '0' or re.fullmatch(r'd[0-5]', token)):
                    fail(f'{op.role}: shape {shape!r} is sizes or dN')
                if token[0] == 'd' and int(token[1:]) >= low:
                    fail(f'{op.role}: {token} is beyond the lowest rank {low}')
            if isinstance(op, Table):
                if op.dtype not in ('row', *BUILT) or op.set not in ('row', *FIXED_SETS) or not shape:
                    fail(f'{op.role}: dtype is row or from BUILT, set is row or from {FIXED_SETS}, '
                         'and the shape is not a scalar')
                if (op.dtype != 'row' or op.set != 'row') and not op.why:
                    fail(f'{op.role}: a fixed set or dtype needs a why')
            elif isinstance(op, Const):
                if op.dtype not in CONST_TYPES or not shape and not CONST_TYPES[op.dtype][1] or not op.why:
                    fail(f'{op.role}: a constant is {sorted(CONST_TYPES)} (bool not 0-d) with a why')
        tables = [op for op in form.ops if isinstance(op, Table)]
        if tables and not any(op.dtype == op.set == op.shape == 'row' for op in tables):
            fail('the row cells name a table operand: one has dtype, set and shape row')


def check_source(source, sigs):
    """parity.c's case bodies match SIGNATURES: a body per form without a call, its parameters the
    form's roles in order, and no body that builds, seeds or indexes an operand or discards one
    with a (void) cast (BANNED), since render() builds every operand from SIGNATURES. Arrays are
    made from host data, or keys and seeds drawn, only in the builders region (BUILDER_CALLS);
    -Wunused-parameter makes the compiler refuse a body that leaves an operand unused."""
    fail = lambda msg: sys.exit(f'parity.c: {msg}')
    bodies = {name: re.findall(r'mlx_array (\w+)', params) for name, params in
              re.findall(r'^static void f_(\w+)\(const row \*r((?:,mlx_array \w+)*)\)', source, re.M)}
    for macro, params in (('X_FORM', ['x']), ('XB_FORM', ['x', 'b'])):
        bodies.update({name: params for name in re.findall(rf'^{macro}\(f_(\w+),', source, re.M)})
    called = {name for name, form in sigs.items() if form.call is not None}
    if called & set(bodies):
        fail(f'a call form has an f_ body too: {sorted(called & set(bodies))}')
    if set(bodies) != set(sigs) - called:
        fail(f'forms without an f_ body, or bodies without a form: {sorted(set(bodies) ^ (set(sigs) - called))}')
    for name, params in sorted(bodies.items()):
        roles = [op.role for op in sigs[name].ops if not isinstance(op, GlobalSeed)]
        if params != roles:
            fail(f'f_{name} takes ({", ".join(params)}), but SIGNATURES lists ({", ".join(roles)})')
    def region(name, end_name):
        start, end = source.find(f'// {name}'), source.find(f'// {end_name}')
        if not 0 <= start < end:
            fail(f'no "// {name}" ... "// {end_name}" region')
        return start, end
    def line_of(offset):
        return source[:offset].count('\n') + 1
    start, end = region('Builders:', 'End of builders.')
    for hit in re.finditer(BUILDER_CALLS, source):
        if not start <= hit.start() < end:
            fail(f'line {line_of(hit.start())}: {hit.group(0)!r} outside the builders region; only '
                 'builders make arrays from host data')
    builders_end = end
    start, end = region('Case bodies.', 'End of case bodies.')
    if builders_end > start:
        fail('the builders region must end before the case bodies begin')
    for pattern in BANNED:
        hit = re.search(pattern, source[start:end])
        if hit:
            fail(f'line {line_of(start + hit.start())}: a case body uses {hit.group(0)!r}; '
                 'render() builds every operand, and the body uses each one')


def load_table(text, sigs=None, source=None):
    """The table's cases. A row may list several dtypes and input sets; it is then one case per
    pair, id <id>.<dtype>.<set>, and `wide` (which only differs from `normal` for floats) skips its
    non-float dtypes. sigs and source replace SIGNATURES and parity.c in the selftest."""
    sigs = SIGNATURES if sigs is None else sigs
    fail = lambda msg: sys.exit(f'{TABLE.name}: {msg}')
    if '\r' in text or not text.endswith('\n') or '\n\n' in text:
        fail('lines end in \\n, with no \\r and no blank line')
    lines = text[:-1].split('\n')
    if lines[0].split('\t') != COLUMNS:
        fail('the header must be: ' + '\t'.join(COLUMNS))
    check_signatures(sigs)
    check_source((here/'parity.c').read_text() if source is None else source, sigs)
    suffix = re.compile(rf'\.({"|".join(DTYPES)})\.({"|".join(INPUT_SETS)})$')
    rows = []
    for line in lines[1:]:
        row = dict(zip(COLUMNS, line.split('\t')))
        if len(line.split('\t')) != len(COLUMNS) or not all(row.values()):
            fail(f'expected {len(COLUMNS)} non-empty columns: {line!r}')
        rid, form_name, param = row['id'], row['form'], row['param']
        exports = row['exports'].split('+')
        seeds = [] if row['seeds'] == '-' else row['seeds'].split(',')
        dims = [] if row['shape'] == '-' else row['shape'].split('x')
        dtypes, sets = row['dtype'].split(','), row['input_set'].split(',')
        if not set(exports) <= native or len(set(exports)) != len(exports):
            fail(f'{rid}: exports are distinct native exports')
        if form_name not in sigs:
            fail(f'{rid}: no form {form_name} in SIGNATURES')
        form = sigs[form_name]
        if not all(DECIMAL.fullmatch(n) for n in seeds + dims) or any(int(s) > MAX_SEED for s in seeds):
            fail(f'{rid}: seeds and dims are decimal integers, seeds at most {MAX_SEED}')
        if (len(set(dtypes)) != len(dtypes) or dtypes != ['-'] and not set(dtypes) <= set(BUILT)
                or (dtypes == ['-']) != (not dims)):
            fail(f'{rid}: dtypes are distinct, from {BUILT}, and dtype and shape are both - or both set')
        if form.dtypes is not None and not set(dtypes) <= set(form.dtypes):
            fail(f'{rid}: form {form_name} takes dtypes {",".join(form.dtypes)}')
        if 0 in map(int, dims) or math.prod(map(int, dims)) > MAX_ELEMENTS:
            fail(f'{rid}: dims are positive, at most {MAX_ELEMENTS} elements')
        count, (low, high) = sum(map(seeded, form.ops)), form.rank
        if len(seeds) != count or not low <= len(dims) <= high:
            fail(f'{rid}: form {form_name} takes {count} seeds and rank {low} to {high}')
        takes = form.param
        if not (param == '-' if takes is None else param in BUILT if takes == 'dtype'
                else DECIMAL.fullmatch(param) and int(param) in takes):
            fail(f'{rid}: form {form_name} takes param {takes or "-"}')
        if form.call is not None and len(exports) != 1:
            fail(f'{rid}: a {form_name} row calls one export')
        if len(set(sets)) != len(sets) or not set(sets) <= set(INPUT_SETS):
            fail(f'{rid}: input sets are distinct, from {INPUT_SETS}')
        kind = set_kind(form)
        if not (set(sets) <= set(SEEDED) if kind == 'seeded' else sets == [kind]):
            fail(f'{rid}: form {form_name} takes ' +
                 ('seeded input sets' if kind == 'seeded' else f'input set {kind} alone'))
        following = [op for op in form.ops if follows(op)]
        for j, op in enumerate(following if 'edge' in sets else []):
            n = math.prod(op_dims(op.shape, dims))
            if n % 16 ** (j + 1):
                fail(f'{rid}: an edge row gives row-set operand {j} a multiple of 16^{j + 1} elements, one '
                     f'per pattern tuple; {op.role} has {n}')
        if suffix.search(rid):
            fail(f'{rid}: only expansion writes the .<dtype>.<set> suffix')
        for word in rid.split('.')[1:]:
            if word in SHORTHANDS and dtypes != [SHORTHANDS[word]]:
                fail(f'{rid}: .{word} names {SHORTHANDS[word]}, but the row lists {",".join(dtypes)}')
        expand = len(dtypes) > 1 or len(sets) > 1
        wide_cases = 0
        for dtype in dtypes:
            for input_set in sets:
                built = [(op, effective_set(input_set, dtype if op.dtype == 'row' else op.dtype, j))
                         for j, op in enumerate(following)]
                refused = [op.role for op, got in built if got is None]
                if refused:
                    fail(f'{rid}: {input_set} is refused on operand {refused[0]} of the {dtype} case: '
                         f'its bytes would not be {input_set}')
                if input_set == 'wide' and 'wide' not in (got for _, got in built):
                    continue  # every operand would be normal: the normal case covers it
                if input_set == 'nonzero' and 'nonzero' not in (got for _, got in built):
                    fail(f'{rid}: nonzero needs an int operand at edge digit > 0, and the {dtype} case '
                         'has none')
                wide_cases += input_set == 'wide'
                case = f'{rid}.{dtype}.{input_set}' if expand else rid
                if not re.fullmatch(r'[a-z][a-z0-9_]*(\.[a-z0-9_]+)*', case) or any(r['id'] == case for r in rows):
                    fail(f'{case}: ids are unique, lowercase, dot-separated words')
                rows.append(dict(row, id=case, dtype=dtype, input_set=input_set, exports=exports,
                                 seeds=seeds, dims=dims))
        if 'wide' in sets and not wide_cases:
            fail(f'{rid}: wide needs a float operand')
    if not rows:
        fail('no cases')
    return rows


def operands(r):
    """Each operand of case r in its form's order: what render() builds and the INPUT line parity.c
    must print for it (<pos> <role> <kind> <set> <digit> <dtype> <shape> <seed>)."""
    out, seeds, digit = [], iter(r['seeds']), 0
    for pos, op in enumerate(SIGNATURES[r['form']].ops):
        e = dict(pos=pos, role=op.role, kind=KIND[type(op)], set='-', digit='-', dtype='-', dims=None,
                 seed=next(seeds) if seeded(op) else '-')
        if isinstance(op, Table):
            e.update(dtype=r['dtype'] if op.dtype == 'row' else op.dtype, dims=op_dims(op.shape, r['dims']))
            if follows(op):
                e['digit'], digit = digit, digit + 1
            e['set'] = effective_set(r['input_set'] if follows(op) else op.set, e['dtype'],
                                     0 if e['digit'] == '-' else e['digit'])
        elif isinstance(op, Key):
            e['dims'] = KEY_SHAPE
        elif isinstance(op, Const):
            e.update(dtype=op.dtype, dims=op_dims(op.shape, r['dims']))
            e['data'] = op.data([int(d) for d in r['dims']]) if callable(op.data) else op.data
            if len(e['data']) != math.prod(e['dims']):
                sys.exit(f'{r["id"]}: constant {op.role} has {len(e["data"])} values for shape {e["dims"]}')
        shape = '-' if e['dims'] is None else 'x'.join(map(str, e['dims'])) or 'scalar'
        e['line'] = f'{pos} {e["role"]} {e["kind"]} {e["set"]} {e["digit"]} {e["dtype"]} {shape} {e["seed"]}'
        out.append(e)
    return out


def c_value(token):
    return f'MLX_{token.upper()}' if token in DTYPES else '0' if token == '-' else token


def c_operand(e):
    """The C statement that builds operand e and prints its INPUT line."""
    pos, role, dims = e['pos'], e['role'], ','.join(map(str, e['dims'] or []))
    if e['kind'] == 'table':
        digit = -1 if e['digit'] == '-' else e['digit']
        return (f'mlx_array {role}=table_op({pos},"{role}",{c_value(e["dtype"])},{len(e["dims"])},'
                f'(int[]){{{dims}}},SET_{e["set"].upper()},{e["seed"]},{digit});')
    if e['kind'] == 'key':
        return f'mlx_array {role}=key_op({pos},"{role}",{e["seed"]});'
    if e['kind'] == 'global':
        return f'seed_op({pos},{e["seed"]});'
    ctype, scalar = CONST_TYPES[e['dtype']]
    values = [f'{float(v)!r}f' if ctype == 'float' else str(int(v)) for v in e['data']]
    value = (f'{scalar}({values[0]})' if not e['dims'] else
             f'mlx_array_new_data(({ctype}[]){{{",".join(values)}}},(int[]){{{dims}}},{len(e["dims"])},'
             f'{c_value(e["dtype"])})')
    return f'mlx_array {role}=const_op({pos},"{role}",{value});'


def render(rows):
    out = []
    for r in rows:
        head = (f'BEGIN("{r["id"]}",{c_value(r["dtype"])},{len(r["dims"])},'
                f'{{{",".join(r["dims"]) or "0"}}},{c_value(r["param"])})')
        ops = operands(r)
        arrays = [e['role'] for e in ops if e['kind'] != 'global']
        form = SIGNATURES[r['form']]
        call = (f'RUN({r["exports"][0]}(&y,{",".join(arrays)},{form.call}s));' if form.call is not None
                else f'f_{r["form"]}({",".join(["r"] + arrays)});')
        body = [c_operand(e) for e in ops] + [call] + [f'release({a});' for a in arrays]
        out.append(f'{head} {" ".join(body)} END')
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


rows = load_table(TABLE.read_bytes().decode())  # not read_text(), which turns \r\n into \n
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
    check_edges()
    print(f'{len(rows)} parity cases. All native exports have test call sites. Coverage guard passed. '
          'Edge patterns match their meanings. Every form matches its parity.c body.')
    sys.exit(0)


def output_bytes(provider, name, meta):
    """The byte count an output's own dtype and dims imply."""
    fields = meta.split(',')
    if not all(DECIMAL.fullmatch(f) for f in fields) or int(fields[0]) >= len(DTYPES):
        sys.exit(f'{provider}: {name} has unreadable metadata {meta}')
    return math.prod(map(int, fields[1:])) * ITEM_BYTES[int(fields[0])]


def parse(provider, stdout, stderr):
    """One provider's run: its output per row, the exports it reached and its device. Exits on a
    broken run: other than one device, rows missing, extra or out of table order, an output whose
    byte count is not what its dtype and dims imply, a row that reaches other exports than it lists,
    a row whose built operands differ from what it declares, or a row without a table operand whose
    output differs from its cells."""
    outputs={}
    for line in stdout.splitlines():
        name,meta,*data=line.split()
        if name in outputs:
            sys.exit(f'{provider}: {name} has two outputs')
        if len(data) != output_bytes(provider, name, meta):
            sys.exit(f'{provider}: {name} has {len(data)} bytes, not the {output_bytes(provider, name, meta)} '
                     f'its metadata {meta} implies')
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
        built, declared = inputs[r['id']], [e['line'] for e in operands(r)]
        if built != declared:
            k = next(k for k in range(max(len(built), len(declared)))
                     if built[k:k + 1] != declared[k:k + 1])
            sys.exit(f'{provider}: {r["id"]} operand {k}: built {built[k] if k < len(built) else "nothing"!r}, '
                     f'declared {declared[k] if k < len(declared) else "nothing"!r}')
        meta = outputs[r['id']][0]
        cells = ','.join([str(DTYPES.index(r['dtype']))] + r['dims']) if r['dtype'] != '-' else meta
        if not any(isinstance(op, Table) for op in SIGNATURES[r['form']].ops) and meta != cells:
            sys.exit(f'{provider}: {r["id"]} lists output {cells} but returns {meta}')
    return outputs, reached & native, devices[0]


def run(tmp,inc,lib,provider):
    binary=tmp/provider
    old='window_size' not in (inc/'mlx/c/fast.h').read_text()
    subprocess.run(['clang',*CFLAGS,*(['-DOLD_SDPA'] if old else []),'-I'+str(inc),'-I'+str(tmp),
                    str(here/'parity.c'),'-L'+str(lib),'-l'+provider,'-Wl,-rpath,'+str(lib),'-o',str(binary)],check=True)
    p=subprocess.run([binary],env=child_env,capture_output=True,text=True)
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


OPERAND_CALL = re.compile(
    r'table_op\((\d+),"(\w+)",MLX_(\w+),\d+,\(int\[\]\)\{([\d,]+)\},SET_(\w+),(\d+),(-?\d+)\)'
    r'|key_op\((\d+),"(\w+)",(\d+)\)'
    r'|seed_op\((\d+),(\d+)\)'
    r'|const_op\((\d+),"(\w+)",mlx_array_new_(float|int)\('
    r'|const_op\((\d+),"(\w+)",mlx_array_new_data\(\(\w+\[\]\)\{[^}]*\},\(int\[\]\)\{([\d,]+)\},\d+,MLX_(\w+)\)')


def printed_inputs(case):
    """A model of the INPUT lines parity.c prints for the operand calls of one rendered case. The
    selftest's fake provider run takes its INPUT lines from render()'s output through this, so a
    change to render() shows in the selftest as well as on the GPU."""
    lines = []
    for g in (m.groups() for m in OPERAND_CALL.finditer(case)):
        if g[0] is not None:
            digit = '-' if g[6] == '-1' else g[6]
            lines.append(f'{g[0]} {g[1]} table {g[4].lower()} {digit} {g[2].lower()} {g[3].replace(",", "x")} {g[5]}')
        elif g[7] is not None:
            lines.append(f'{g[7]} {g[8]} key - - - {"x".join(map(str, KEY_SHAPE))} {g[9]}')
        elif g[10] is not None:
            lines.append(f'{g[10]} - global - - - - {g[11]}')
        elif g[12] is not None:
            lines.append(f'{g[12]} {g[13]} const - - {"float32" if g[14] == "float" else "int32"} scalar -')
        else:
            lines.append(f'{g[15]} {g[16]} const - - {g[18].lower()} {g[17].replace(",", "x")} -')
    return lines


def selftest():
    """Every guard of check_signatures(), check_source(), load_table(), parse() and compare() on a
    fabricated table, declaration, source or provider output, so each one is tested without a GPU:
    each broken input must fail with that guard's message."""
    def verdict_of(call):
        try:
            call()
            return ''
        except SystemExit as exit:
            return str(exit)
        except Exception as error:  # a guard that crashes instead of failing with its message
            return f'{type(error).__name__}: {error}'
    def expect(label, result, message):
        if message not in result or not message and result:
            sys.exit(f'selftest {label}: expected {message!r}, got {result!r}')
        print(f'selftest {label}: ' + (f'caught: {result}' if message else 'pass'))
    header = '\t'.join(COLUMNS)
    source = (here/'parity.c').read_text()
    for label, table, message in [
        ('wide with no float dtype', ['x\tmlx_abs\tunary\t-\tint32,uint8\t16x16\tnormal,wide\t1'],
         'wide needs a float operand'),
        ('wide on a bool-only row (rev 2.3)', ['x\tmlx_abs\tunary\t-\tbool\t2x17\twide\t1'], 'wide needs a float operand'),
        ('nonzero on where, whose bool mask would be all 1 (rev 2.3)',
         ['x\tmlx_where\twhere\t-\tint32\t2x17\tnonzero\t1,2,3'], 'nonzero is refused on operand mask'),
        ('nonzero on a bool row (rev 2.3)', ['x\tmlx_divide\tbinary\t-\tbool\t16x16\tnonzero\t1,2'],
         'nonzero is refused on operand x'),
        ('nonzero on a float-only row (rev 2.3)', ['x\tmlx_divide\tbinary\t-\tfloat32\t16x16\tnonzero\t1,2'],
         'nonzero needs an int operand at edge digit > 0'),
        ('edge on too few elements', ['x\tmlx_add\tbinary\t-\tfloat32\t2x17\tedge\t1,2'], 'multiple of 16^1'),
        ('edge on too few elements for a later operand (P38, P55)',
         ['x\tmlx_fast_scaled_dot_product_attention\tsdpa\t-\tfloat32\t1x1x256x16\tedge\t1,2,3'],
         'operand 1 a multiple of 16^2 elements, one per pattern tuple; q has 16'),
        ('an unknown input set', ['x\tmlx_abs\tunary\t-\tfloat32\t2x17\tsmall\t1'], 'input sets are distinct'),
        ('a repeated input set', ['x\tmlx_abs\tunary\t-\tfloat32\t2x17\tedge,edge\t1'], 'input sets are distinct'),
        ('fixed on a seeded form', ['x\tmlx_abs\tunary\t-\tfloat32\t2x17\tfixed\t1'], 'takes seeded input sets'),
        ('a seeded set on a form with no seeds', ['x\tmlx_ones\tones\t-\tfloat32\t17x2\tramp\t-'],
         'takes input set fixed alone'),
        ('a seeded set on a key form', ['x\tmlx_random_key+mlx_random_bits\trandom_bits\t1\tuint8\t17x2\tnormal\t1'],
         'takes input set key alone'),
        ('a repeated dtype', ['x\tmlx_abs\tunary\t-\tfloat32,float32\t2x17\tramp\t1'], 'dtypes are distinct'),
        ('a dtype make() cannot build', ['x\tmlx_abs\tunary\t-\tfloat64\t2x17\tramp\t1'], 'dtypes are distinct'),
        ('a repeated id', ['x\tmlx_abs\tunary\t-\tfloat32\t2x17\tramp\t1',
                           'x\tmlx_abs\tunary\t-\tint32\t2x17\tramp\t1'], 'ids are unique'),
        ('a row seed count that differs from SIGNATURES', ['x\tmlx_abs\tunary\t-\tfloat32\t2x17\tramp\t1,2'],
         'takes 1 seeds'),
        ('where with the 2 seeds it took before its mask had one',
         ['x\tmlx_where\twhere\t-\tfloat32\t2x17\tramp\t23,13'], 'takes 3 seeds'),
        ('a rank outside the range (P09)', ['x\tmlx_reshape\treshape\t-\tfloat32\t2x17x1\tramp\t1'], 'rank 2 to 2'),
        ('a wrong param kind', ['x\tmlx_astype\tastype\t7\tfloat32\t2x17\tramp\t1'], 'takes param dtype'),
        ('nonzero on a form with one row-set operand (P39)', ['x\tmlx_abs\tunary\t-\tint32\t16x16\tnonzero\t1'],
         'nonzero needs an int operand at edge digit > 0'),
        ('a bf16 row of a float32-only form (P33)', ['x\tmlx_array_new_float+mlx_clip\tclip\t-\tbfloat16\t2x17\tramp\t1'],
         'takes dtypes float32'),
        ('a hand-written .<dtype>.<set> suffix (P48)', ['x.float32.edge\tmlx_abs\tunary\t-\tfloat32\t16x16\tedge\t1'],
         'only expansion writes'),
        ('a wrong .bf16 shorthand (P48)', ['x.bf16\tmlx_abs\tunary\t-\tfloat32\t2x17\tramp\t1'],
         '.bf16 names bfloat16'),
    ]:
        expect(label, verdict_of(lambda: load_table('\n'.join([header] + table) + '\n')), message)

    plain = header + '\nx\tmlx_abs\tunary\t-\tfloat32\t2x17\tramp\t1\n'
    gemv = SIGNATURES['gemv']
    take = SIGNATURES['take']
    for label, sigs, src, message in [
        ('a dN beyond the lowest rank (P09)',
         dict(SIGNATURES, gemv=gemv._replace(ops=(gemv.ops[0], gemv.ops[1]._replace(shape='32,d2')))), source,
         'd2 is beyond the lowest rank 2'),
        ('a fixed set without a why', dict(SIGNATURES, take=take._replace(ops=(take.ops[0], INDICES._replace(why='')))),
         source, 'a fixed set or dtype needs a why'),
        ('a fixed set that depends on the edge digit',
         dict(SIGNATURES, take=take._replace(ops=(take.ops[0], INDICES._replace(set='edge')))), source,
         'set is row or from'),
        ('a constant without a why', dict(SIGNATURES, clip=SIGNATURES['clip']._replace(
            ops=(Table('x'), LOW._replace(why=''), HIGH))), source, 'a constant is'),
        ('a role that shadows a parity.c name', dict(SIGNATURES, unary=SIGNATURES['unary']._replace(ops=(Table('y'),))),
         source, 'roles are distinct'),
        ('a form whose table operands all have fixed cells',
         dict(SIGNATURES, view=SIGNATURES['view']._replace(ops=(INDICES,))), source, 'the row cells name'),
        ('a dropped Table op', dict(SIGNATURES, gemv=gemv._replace(ops=gemv.ops[:1])), source,
         'f_gemv takes (a, w), but SIGNATURES lists (a)'),
        ('a call form with an f_ body too (P05)', SIGNATURES,
         source.replace('// End of case bodies.', 'static void f_unary(const row *r,mlx_array x) { (void)r; (void)x; }\n'
                        '// End of case bodies.'), 'a call form has an f_ body too'),
        ('a form without a body', SIGNATURES, source.replace('static void f_gemv(', 'static void gemv_body('),
         'forms without an f_ body'),
        ('a body prototype whose parameters are swapped', SIGNATURES,
         source.replace('f_sdpa(const row *r,mlx_array k,mlx_array q,', 'f_sdpa(const row *r,mlx_array q,mlx_array k,'),
         'f_sdpa takes (q, k, v), but SIGNATURES lists (k, q, v)'),
        ('a body that builds an operand (P14)', SIGNATURES,
         source.replace('mlx_clip(&y,x,low,high,s)', 'mlx_clip(&y,x,mlx_array_new_float(.5f),high,s)'),
         "'mlx_array_new_float' outside the builders region"),
        ('a body that discards an operand with a (void) cast (rev 2.3)', SIGNATURES,
         source.replace('RUN(mlx_where(&y,mask,x,b,s));', '(void)b; RUN(mlx_where(&y,mask,x,x,s));'),
         "a case body uses '(void)b;'"),
        ('an operand built by a helper outside the builders region (rev 2.3)', SIGNATURES,
         source.replace('// Case bodies.', 'static mlx_array helper(void) { return mlx_array_new_data((float[]){1},'
                        '(int[]){1},1,MLX_FLOAT32); }\n// Case bodies.'),
         "'mlx_array_new_data' outside the builders region"),
        ('the builders region stretched over the case bodies', SIGNATURES,
         source.replace('// End of builders.\n', '').replace('// End of case bodies.',
                                                             '// End of builders.\n// End of case bodies.'),
         'the builders region must end before the case bodies begin'),
        ('a body that indexes the row shape', SIGNATURES, source.replace('D(2),s)); }', 'r->dims[2],s)); }'),
         "a case body uses 'r->dims['"),
        ('a body that seeds the generator', SIGNATURES,
         source.replace('{ RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,none,s)); }',
                        '{ OK(mlx_random_seed(1)); RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,none,s)); }'),
         "'mlx_random_seed' outside the builders region"),
    ]:
        expect(label, verdict_of(lambda: load_table(plain, sigs, src)), message)

    def first(test):
        return next(r for r in rows if test(r))
    def fake(order=rows, device='Fake GPU'):
        out, err = [], [f'DEVICE {device}']
        for r, case in zip(order, render(order).splitlines()):
            err += [f'CASE {r["id"]}'] + [f'INPUT {line}' for line in printed_inputs(case)]
            err += [f'TRACE {e}' for e in r['exports']]
            if any(isinstance(op, Table) for op in SIGNATURES[r['form']].ops) or r['dtype'] == '-':
                out.append(f'{r["id"]} 0,2 00 01')
            else:
                meta = ','.join([str(DTYPES.index(r['dtype']))] + r['dims'])
                out.append(f'{r["id"]} {meta} ' + ' '.join(['00'] * output_bytes('fake', r['id'], meta)))
        return out, err + ['CASES END']
    good = fake()
    def verdict(native):
        def both():
            ref, _, ref_device = parse('mlxc', '\n'.join(good[0]), '\n'.join(good[1]))
            got, _, got_device = parse('quicksilver', '\n'.join(native[0]), '\n'.join(native[1]))
            return ' '.join(message for _, message in compare(ref, got, ref_device, got_device))
        try:
            return both()
        except SystemExit as exit:
            return str(exit)
        except Exception as error:
            return f'{type(error).__name__}: {error}'
    expect('identical runs', verdict(good), '')
    def swap(lines, old, *new):  # replace the first line equal to old with the lines new
        i = lines.index(old)
        return lines[:i] + list(new) + lines[i + 1:]
    def lines(case):
        return [f'INPUT {e["line"]}' for e in operands(case)]
    def replace_inputs(case, new):  # the INPUT lines of one case, replaced by new
        i = good[1].index(f'CASE {case["id"]}') + 1
        if good[1][i:i + len(lines(case))] != lines(case):
            sys.exit(f'selftest: {case["id"]} does not print its INPUT lines after its CASE line')
        return (good[0], good[1][:i] + new + good[1][i + len(lines(case)):])
    def edit(case, pos, field, value):  # one field of one INPUT line of a case
        new = lines(case)
        fields = new[pos].split(' ')
        fields[field + 1] = value
        new[pos] = ' '.join(fields)
        return replace_inputs(case, new)
    head = rows[0]
    line0 = good[0][0]
    binary = first(lambda r: r['form'] == 'binary' and r['input_set'] == 'ramp')
    where = first(lambda r: r['form'] == 'where')
    clip = first(lambda r: r['form'] == 'clip')
    keyed = first(lambda r: r['form'] == 'random_bits')
    nonzero = first(lambda r: r['input_set'] == 'nonzero')
    seeded_global = first(lambda r: r['form'] == 'random_bits_default')
    fixed = first(lambda r: r['form'] == 'ones')
    fixed_line = next(line for line in good[0] if line.startswith(fixed['id'] + ' '))
    pair = lines(binary)
    extra = next(n for n in sorted(native) if not scaffold(n) and n not in head['exports'])
    if [line.split(' ')[4] for line in pair] != ['ramp', 'ramp'] or len(lines(where)) != 3:
        sys.exit('selftest: expected a binary ramp row and a 3-operand where row')
    for label, native_run, message in [
        ('two DEVICE lines', (good[0], good[1] + ['DEVICE Fake GPU']), 'reported 2 devices'),
        ('devices that differ', fake(device='Other GPU'), 'different devices'),
        ('reordered cases', fake([rows[1], rows[0]] + rows[2:]), 'case order False'),
        ('an extra output', (good[0] + ['extra.row 7,1 00 00 00 00'], good[1]), 'outputs not in the table'),
        ('a missing output', (good[0][1:], good[1]), f"rows without output ['{head['id']}']"),
        ('two outputs for a row', (good[0] + [line0], good[1]), 'has two outputs'),
        ('a metadata mismatch with equal bytes', (swap(good[0], line0, f'{head["id"]} 2,1 00 01'), good[1]),
         'metadata mismatch'),
        ('a byte mismatch', (swap(good[0], line0, f'{head["id"]} 0,2 00 02'), good[1]), '1 of 2 bytes differ'),
        ('a long output', (swap(good[0], line0, line0 + ' 02'), good[1]), 'has 3 bytes, not the 2'),
        ('an output cut to its first byte (#634 L1)', (swap(good[0], line0, f'{head["id"]} 0,2 00'), good[1]),
         'has 1 bytes, not the 2'),
        ('an export-list mismatch', (good[0], swap(good[1], f'CASE {head["id"]}', f'CASE {head["id"]}', f'TRACE {extra}')),
         'but reaches'),
        ('operand 0 with the wrong dtype', edit(head, 0, 5, 'int32'), f'{head["id"]} operand 0: built'),
        ('a later operand with the wrong set (R1, P12, P14-P27)', edit(binary, 1, 3, 'normal'),
         f'{binary["id"]} operand 1: built'),
        ('a later operand with the wrong shape (P11)', edit(binary, 1, 6, '17x2'), f'{binary["id"]} operand 1'),
        ('a later operand with the wrong dtype (P11)', edit(binary, 1, 5, 'int32'), f'{binary["id"]} operand 1'),
        ('a later operand with the wrong edge digit (P38)', edit(binary, 1, 4, '0'), f'{binary["id"]} operand 1'),
        ('swapped seeds (P53)', replace_inputs(binary, [pair[0].rsplit(' ', 1)[0] + ' ' + pair[1].rsplit(' ', 1)[1],
                                                        pair[1].rsplit(' ', 1)[0] + ' ' + pair[0].rsplit(' ', 1)[1]]),
         f'{binary["id"]} operand 0'),
        ('a missing later operand', replace_inputs(binary, pair[:1]), f"{binary['id']} operand 1: built 'nothing'"),
        ('an extra operand', replace_inputs(binary, pair + ['INPUT 2 c table ramp 2 float32 2x17 5']),
         f"{binary['id']} operand 2: built '2 c table"),
        ('reordered operands', replace_inputs(where, [lines(where)[i] for i in (0, 2, 1)]), f'{where["id"]} operand 1'),
        ('the where mask with the wrong set (P28)', edit(where, 2, 3, 'normal'), f'{where["id"]} operand 2'),
        ('the where mask with the wrong dtype (P28)', edit(where, 2, 5, 'float32'), f'{where["id"]} operand 2'),
        ('a constant with the wrong dtype (P33)', edit(clip, 1, 5, 'bfloat16'), f'{clip["id"]} operand 1'),
        ('a report whose set is the row set, not the effective set (rev 2.3)', edit(nonzero, 0, 3, 'nonzero'),
         f"{nonzero['id']} operand 0: built '0 x table nonzero 0"),
        ('a key with the wrong seed', edit(keyed, 0, 7, '1'), f'{keyed["id"]} operand 0'),
        ('a global seed with the wrong seed', edit(seeded_global, 0, 7, '1'), f'{seeded_global["id"]} operand 0'),
        ('a key row with a table input',
         replace_inputs(keyed, lines(keyed) + ['INPUT 1 x table ramp 0 uint8 17x2 1']), f'{keyed["id"]} operand 1'),
        ('a fixed row with an output its cells do not name',
         (swap(good[0], fixed_line, fixed_line.replace(' 10,17,2 ', ' 10,34 ', 1)), good[1]),
         f'{fixed["id"]} lists output 10,17,2 but returns 10,34'),
    ]:
        expect(label, verdict(native_run), message)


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
    (tmp/'constants.inc').write_text(render_constants())
    (tmp/'cases.inc').write_text(render(rows))
    if sys.argv[1]=='--compile':
        compile_c = lambda path: subprocess.run(['clang',*CFLAGS,'-fsyntax-only','-I'+sys.argv[2],'-I'+str(tmp),
                                                 '-I'+str(here),str(path)],capture_output=True,text=True)
        p = compile_c(here/'parity.c')
        if p.returncode:
            sys.exit(p.stderr)
        # The compiler owns "every operand reaches the case": a body that drops one must not build.
        dropped = tmp/'dropped.c'
        source = (here/'parity.c').read_text()
        dropped.write_text(source.replace('RUN(mlx_where(&y,mask,x,b,s));', 'RUN(mlx_where(&y,mask,x,x,s));', 1))
        p = compile_c(dropped)
        if dropped.read_text() == source or not p.returncode or 'unused parameter' not in p.stderr:
            sys.exit(f'f_where with b unused compiled: {p.stderr[-300:]}')
        print('compile: parity.c builds with', ' '.join(CFLAGS), "and f_where with b unused doesn't")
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
    for name, message in failed:
        print(name, message)
    print(len(ids)-len(failed),'of',len(ids),'identical cases')
    sys.exit(bool(failed))
