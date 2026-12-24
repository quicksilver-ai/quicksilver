"""Bit-exact parity of libquicksilver's mlx_* exports against stock MLX.

scripts/abi/cases/*.tsv is the case table (one file per op area). Each row is one compared output.
scripts/abi/forms/*.c holds the C form definitions and their `// FORM:` row-schema headers. This
script renders cases/*.tsv into cases.inc and forms/*.c into forms.inc for parity.c, compiles
parity.c once per provider against that provider's headers, runs each in its own process and
compares every row's bytes.
scripts/abi/known-red/*.tsv lists the rows known red on main, each with its owning issue and
quicksilver's output digest: the run fails if any other row differs, or if a listed row passes or
changes bytes.

  parity.py [--scoped [--smoke-file <tsv>] [--scope-exports <csv>] [--scope-rows <csv>]]
            <mlx-c checkout> <oracle stage> <jit lib>
                                             run both providers (scripts/abi/oracle.sh) and compare;
                                             <jit lib> holds a libquicksilver built with
                                             -Dprecompile-metal=false, for the AOT-off arms
  parity.py --compile <mlx-c checkout>       syntax-check parity.c with the rendered table
  parity.py --check                          check the table and the test map in memory (no GPU)
  parity.py --print                          print the per-symbol test map TSV to stdout
"""
import argparse
import ast
import ctypes
import hashlib
import io
import itertools
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[1]
native = set(re.findall(r'"(mlx_\w+)"',(root/'src/mlx_compat/exports.zig').read_text()))
CASES_DIR = here/'cases'
FORMS_DIR = here/'forms'
TABLE = CASES_DIR
SMOKE = here/'parity-smoke.tsv'
COLUMNS = ['id','exports','form','param','dtype','shape','seeds']
HOST_DEPENDENT = here/'parity-host-dependent.tsv'
HOST_DEPENDENT_COLUMNS = ['kind','id','device','remover']
ALLOWED_HOST_DEPENDENT_KINDS = frozenset({'parity', 'gpu_test'})
ALLOWED_GPU_TEST_FAMILIES = frozenset({'M1', 'M2', 'M3', 'M4', 'M5'})
# Closed set of the 9 temporary #1506 M1 host-dependent compiled random parity rows; #1506 removes them.
ALLOWED_HOST_DEPENDENT_IDS = frozenset({
    'glayout.random_normal_broadcast.transposed.compiled',
    'glayout.random_normal_broadcast.reversed.compiled',
    'glayout.random_normal_broadcast.offset.compiled',
    'glayout.random_normal_broadcast.broadcast.compiled',
    'glayout.random_truncated_normal.sliced.compiled',
    'glayout.random_truncated_normal.transposed.compiled',
    'glayout.random_truncated_normal.reversed.compiled',
    'glayout.random_truncated_normal.offset.compiled',
    'glayout.random_truncated_normal.broadcast.compiled',
})
HOST_DEPENDENT_REMOVER = '#1506'
# mlx_dtype in enum order (mlx/c/array.h) and the bytes per element of each.
DTYPES = ['bool','uint8','uint16','uint32','uint64','int8','int16','int32','int64',
          'float16','float32','float64','bfloat16','complex64']
ITEM_BYTES = [1, 1, 2, 4, 8, 1, 2, 4, 8, 2, 4, 8, 2, 8]
# Direct-call forms: (inputs, extra arguments, input builder); other forms call f_<form>(row).
GENERIC = {'unary': (1,'','in'), 'binary': (2,'','in'), 'axis': (1,'1,','in'), 'flag': (1,'true,','in'),
           'axis_keepdims': (1,'1,true,','in'),
           'unary_hashed': (1,'','in_hashed'), 'binary_hashed': (2,'','in_hashed'),
           'unary_special': (1,'','in_special'), 'binary_special': (2,'','in_special'),
           'unary_all16': (1,'','in_all16')}
# Exports no row can call on both providers, each with its reason. Every other export must run.
UNCALLABLE = {}
# Input construction and emit() reach these in every row; a row lists everything else it reaches.
SCAFFOLD = {'mlx_array_new','mlx_array_new_data','mlx_array_free','mlx_array_eval','mlx_contiguous',
            'mlx_array_dtype','mlx_array_ndim','mlx_array_dim','mlx_array_nbytes'}


def scaffold(name):
    return name in SCAFFOLD or name.startswith('mlx_array_data_')


# What each form reads from its row: (seeds, (min rank, max rank), param). param is None for '-',
# 'dtype' for a dtype make() builds, 'int' for a decimal int below 2^31, or the tuple of integers
# the form accepts. Rows with dtype '-' have rank 0. Non-generic forms declare this directly in
# scripts/abi/forms/*.c via `// FORM: <name> seeds=<n> rank=<lo>..<hi> param=<spec>`.
ANY = (1, 6)
GENERIC_FORMS = {
    'unary': (1, ANY, None), 'binary': (2, ANY, None), 'flag': (1, ANY, None),
    'axis': (1, (2, 6), None), 'axis_keepdims': (1, (2, 6), None),
    'unary_hashed': (1, ANY, None), 'binary_hashed': (2, ANY, None),
    'unary_special': (1, (1, 1), None), 'binary_special': (2, (1, 1), None),
    'unary_all16': (1, (1, 1), None),
}
FORM_TAG_RE = re.compile(r'^// FORM: ([a-z][a-z0-9_]*) seeds=(\d+) rank=(\d+)\.\.(\d+) param=(\S+)$')
FORM_DEF_FN_RE = re.compile(r'^static void f_(\w+)\(const row \*r\)', re.M)
FORM_DEF_MACRO_RE = re.compile(r'^(?:X?B?|MIXED|EDGE)_FORM\(f_(\w+),', re.M)
# make() builds host bits for these dtypes, so a dtype cell or an astype target is one of them.
BUILT = [d for d in DTYPES if d != 'complex64']
DECIMAL = re.compile(r'0|[1-9][0-9]*')  # ASCII only, no leading zero: C would read 023 as octal
SIGNED_INT = re.compile(r'-?(?:0|[1-9][0-9]*)')
MAX_SEED, MAX_ELEMENTS = 2**31 - 1, 2**26


def _parse_param_spec(spec, fail):
    if spec == '-':
        return None
    if spec in ('dtype', 'int'):
        return spec
    vals = []
    for tok in spec.split(','):
        if '..' in tok:
            parts = tok.split('..')
            if len(parts) != 2 or not all(SIGNED_INT.fullmatch(p) for p in parts):
                fail(f'invalid param range {tok!r} in {spec!r}')
            lo, hi = int(parts[0]), int(parts[1])
            if lo > hi:
                fail(f'reversed param range {tok!r} in {spec!r}')
            vals.extend(range(lo, hi + 1))
        else:
            if not SIGNED_INT.fullmatch(tok):
                fail(f'invalid param token {tok!r} in {spec!r}')
            vals.append(int(tok))
    if not vals:
        fail(f'empty param spec {spec!r}')
    return tuple(vals)


def _c_form_defs(text):
    return set(FORM_DEF_FN_RE.findall(text)) | set(FORM_DEF_MACRO_RE.findall(text))


def load_forms(forms_dir=FORMS_DIR):
    """Load form schemas from `// FORM:` headers across scripts/abi/forms/*.c (merged with GENERIC)."""
    forms_dir = Path(forms_dir)
    fail = lambda msg: sys.exit(f'{forms_dir.name}: {msg}')
    if forms_dir.is_symlink() or not forms_dir.is_dir():
        fail('must be a directory, not a symlink or missing')
    harness_defs = _c_form_defs((here/'parity.c').read_text(encoding='utf-8'))
    if harness_defs:
        fail(f'parity.c must not define f_<form> functions (move to scripts/abi/forms/*.c): {sorted(harness_defs)}')
    entries = sorted(forms_dir.iterdir())
    files = []
    for p in entries:
        if p.is_symlink() or not p.is_file() or p.suffix != '.c':
            fail(f'expected only regular .c files in {forms_dir.name}/, found {p.name!r}')
        files.append(p)
    if not files:
        fail('no .c form files found')
    forms = dict(GENERIC_FORMS)
    for p in files:
        text = p.read_text(encoding='utf-8')
        file_fail = lambda msg, _p=p: sys.exit(f'{_p.name}: {msg}')
        declared = set()
        for line in text.splitlines():
            if not line.startswith('// FORM:'):
                continue
            m = FORM_TAG_RE.fullmatch(line)
            if not m:
                file_fail(f'malformed FORM header: {line!r}')
            fname, seeds_s, lo_s, hi_s, spec = m.groups()
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi or hi > 6:
                file_fail(f'invalid rank range {lo}..{hi} for form {fname}')
            if fname in forms:
                file_fail(f'duplicate form declaration: {fname}')
            forms[fname] = (int(seeds_s), (lo, hi), _parse_param_spec(spec, file_fail))
            declared.add(fname)
        defined = _c_form_defs(text)
        if declared != defined:
            file_fail(f'// FORM: headers and C form definitions differ: {sorted(declared ^ defined)}')
    return forms


def render_forms_inc(forms_dir=FORMS_DIR):
    """Render forms.inc with one #include per sorted scripts/abi/forms/*.c file."""
    files = sorted(Path(forms_dir).glob('*.c'))
    return ''.join(f'#include "forms/{p.name}"\n' for p in files)


FORMS = load_forms()


def load_table(path=CASES_DIR):
    path = Path(path)
    if path == CASES_DIR and (here/'parity-cases.tsv').exists():
        sys.exit('parity-cases.tsv was replaced by scripts/abi/cases/*.tsv; delete the old file')
    fail = lambda msg: sys.exit(f'{path.name}: {msg}')
    if path.is_symlink():
        fail('must not be a symlink')
    if path.is_dir():
        files = []
        for p in sorted(path.iterdir()):
            if p.is_symlink() or not p.is_file() or p.suffix != '.tsv':
                fail(f'expected only regular .tsv files in {path.name}/, found {p.name!r}')
            files.append(p)
        if not files:
            fail('no .tsv case files found')
    elif path.is_file():
        files = [path]
    else:
        fail('must be a regular file or directory, not missing')
    rows = []
    seen_ids = set()
    for fpath in files:
        ffail = lambda msg, _p=fpath: sys.exit(f'{_p.name}: {msg}')
        text = fpath.read_bytes().decode()  # not read_text(), which turns \r\n into \n
        if '\r' in text or not text.endswith('\n') or '\n\n' in text:
            ffail('lines end in \\n, with no \\r and no blank line')
        lines = text[:-1].split('\n')
        if lines[0].split('\t') != COLUMNS:
            ffail('the header must be: ' + '\t'.join(COLUMNS))
        for line in lines[1:]:
            row = dict(zip(COLUMNS, line.split('\t')))
            if len(line.split('\t')) != len(COLUMNS) or not all(row.values()):
                ffail(f'expected {len(COLUMNS)} non-empty columns: {line!r}')
            rid, form, param = row['id'], row['form'], row['param']
            exports = row['exports'].split('+')
            seeds = [] if row['seeds'] == '-' else row['seeds'].split(',')
            dims = [] if row['shape'] == '-' else row['shape'].split('x')
            if not re.fullmatch(r'[a-z][a-z0-9_]*(\.[a-z0-9_]+)*', rid) or rid in seen_ids:
                ffail(f'{rid}: ids are unique, lowercase, dot-separated words')
            seen_ids.add(rid)
            if not set(exports) <= native or len(set(exports)) != len(exports):
                ffail(f'{rid}: exports are distinct native exports')
            if form not in FORMS:
                ffail(f'{rid}: no form {form} (generic, or f_{form} in scripts/abi/forms/*.c)')
            if not all(DECIMAL.fullmatch(n) for n in seeds + dims) or any(int(s) > MAX_SEED for s in seeds):
                ffail(f'{rid}: seeds and dims are decimal integers, seeds at most {MAX_SEED}')
            built = BUILT + ['complex64'] if form == 'fft_1369' else BUILT  # make_fft_input builds complex64 itself
            if row['dtype'] != '-' and row['dtype'] not in built or (row['dtype'] == '-') != (not dims):
                ffail(f'{rid}: dtype is one of {BUILT}, and dtype and shape are both - or both set')
            if 0 in map(int, dims) or math.prod(map(int, dims)) > MAX_ELEMENTS:
                ffail(f'{rid}: dims are positive, at most {MAX_ELEMENTS} elements')
            count, (low, high), kind = FORMS[form]
            if len(seeds) != count or not low <= len(dims) <= high:
                ffail(f'{rid}: form {form} takes {count} seeds and rank {low} to {high}')
            if not (param == '-' if kind is None else param in BUILT if kind == 'dtype'
                    else DECIMAL.fullmatch(param) and int(param) <= MAX_SEED if kind == 'int'
                    else SIGNED_INT.fullmatch(param) and int(param) in kind):
                ffail(f'{rid}: form {form} takes param {kind or "-"}')
            if form in GENERIC and len(exports) != 1:
                ffail(f'{rid}: a {form} row calls one export')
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
            count, extra, build = GENERIC[r['form']]
            inputs = [f'a{k}' for k in range(count)]
            body = (f'mlx_array {",".join(f"{a}={build}(r,{k})" for k,a in enumerate(inputs))}; '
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
    forms_text = '\n'.join(p.read_text(encoding='utf-8') for p in sorted(FORMS_DIR.glob('*.c')))
    sources = {'stock comparison': shared+(here/'parity.c').read_text()+'\n'+forms_text+'\n'+render(rows),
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


def host_chip_family(cpu_brand):
    """Extract the Apple Silicon chip family (M1..M5) from a CPU brand string, or ''."""
    m = re.search(r'\bApple (M[1-5])\b', cpu_brand or '')
    return m.group(1) if m else ''


def load_host_dependent(valid_ids=None, path=HOST_DEPENDENT, *, known_red_ids=(), stock_ref_ids=()):
    """Validate the single-owner host-dependent table (`scripts/abi/parity-host-dependent.tsv`).
    For `kind=parity`, refuses any row id outside `ALLOWED_HOST_DEPENDENT_IDS`, any device outside
    `M1..M5`, any remover other than `HOST_DEPENDENT_REMOVER`, and any overlap with the known-red
    or stock-reference tables. For `kind=gpu_test`, requires an explicit chip family (M1..M5), an
    issue remover (#N), and an exact `test "..."` match in src/gpu_tests/.
    Returns `(parity_entries, gpu_test_ids)`."""
    fail = lambda msg: sys.exit(f'{path.name}: {msg}')
    if path.is_symlink() or not path.is_file():
        fail('must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if '\r' in text or not text.endswith('\n') or '\n\n' in text:
        fail('lines end in \\n, with no \\r and no blank line')
    lines = [line for line in text[:-1].split('\n') if not line.startswith('#')]
    if not lines or lines[0].split('\t') != HOST_DEPENDENT_COLUMNS:
        fail('the header must be: ' + '\t'.join(HOST_DEPENDENT_COLUMNS))
    parity_entries = {}
    gpu_test_ids = set()
    for line in lines[1:]:
        parts = line.split('\t')
        if len(parts) != len(HOST_DEPENDENT_COLUMNS) or not all(parts):
            fail(f'expected {len(HOST_DEPENDENT_COLUMNS)} non-empty columns: {line!r}')
        kind, rid, device, remover = parts
        if kind not in ALLOWED_HOST_DEPENDENT_KINDS:
            fail(f'{rid}: unknown kind {kind!r} (expected one of {sorted(ALLOWED_HOST_DEPENDENT_KINDS)})')
        if device != device.strip() or any(c in device for c in '*?[]'):
            fail(f'{rid}: device must be an exact name without surrounding spaces or wildcards: {device!r}')
        if kind == 'parity':
            if valid_ids is not None and rid not in valid_ids:
                fail(f'{rid}: unknown parity case id')
            if rid not in ALLOWED_HOST_DEPENDENT_IDS:
                fail(f'{rid}: outside the 9 temporary {HOST_DEPENDENT_REMOVER} rows; no other PR may add kind=parity rows to {path.name}')
            if rid in known_red_ids:
                fail(f'{rid}: also listed in {LEDGER.name}; a row cannot appear in both tables')
            if rid in stock_ref_ids:
                fail(f'{rid}: also listed in {STOCK_REF.name}; a row cannot appear in both tables')
            if device not in ALLOWED_GPU_TEST_FAMILIES:
                fail(f'{rid}: parity device must name a chip family in {sorted(ALLOWED_GPU_TEST_FAMILIES)}, got {device!r}')
            if remover != HOST_DEPENDENT_REMOVER:
                fail(f'{rid}: parity remover must be {HOST_DEPENDENT_REMOVER}, got {remover!r}')
            if (rid, device) in parity_entries:
                fail(f'{rid}: duplicate parity entry for device {device!r}')
            parity_entries[(rid, device)] = remover
        else:
            if device not in ALLOWED_GPU_TEST_FAMILIES:
                fail(f'{rid}: gpu_test device must name a chip family in {sorted(ALLOWED_GPU_TEST_FAMILIES)}, got {device!r}')
            if not re.fullmatch(r'#[1-9][0-9]*', remover):
                fail(f'{rid}: gpu_test remover must be an issue #N, got {remover!r}')
            if rid in gpu_test_ids:
                fail(f'{rid}: duplicate gpu_test entry')
            module, sep, test_name = rid.partition('.test.')
            mod_parts = module.split('.')
            if not sep or mod_parts[0] != 'gpu_tests' or len(mod_parts) > 2:
                fail(f'{rid}: gpu_test id must start with gpu_tests[.<area>].test.')
            src_path = root / 'src' / ('/'.join(mod_parts) + '.zig')
            if not src_path.is_file() or f'test "{test_name}"' not in src_path.read_text(encoding='utf-8'):
                fail(f'{rid}: gpu_test id does not match a test in {src_path.relative_to(root)}')
            gpu_test_ids.add(rid)
    return parity_entries, gpu_test_ids


KNOWN_RED_DIR = here/'known-red'
LEDGER = KNOWN_RED_DIR
LEDGER_COLUMNS = ['id', 'issue', 'quicksilver_sha256']
STOCK_REF = here/'parity-stock-reference.tsv'
STOCK_REF_COLUMNS = ['id', 'issue', 'ref_sha256', 'host_ref']


def parse_ledger(lines, ids, label=None):
    """The rows known red on main: id -> (owning issue, quicksilver's output digest). Exactly one
    digest per row: a row whose quicksilver bytes differ by host is not deterministic, so it stays
    a real failure and cannot be listed. Lines starting with '#' are comments. This is the one
    parser of the ledger; load_ledger() adds the file/directory rules."""
    tag = label or LEDGER.name
    for line in lines:
        if '\r' in line or not line:
            sys.exit(f'{tag}: lines end in \\n, with no \\r and no blank line')
    lines = [line for line in lines if not line.startswith('#')]
    if not lines or lines[0].split('\t') != LEDGER_COLUMNS:
        sys.exit(f'{tag}: the header must be: ' + '\t'.join(LEDGER_COLUMNS))
    ledger = {}
    for line in lines[1:]:
        cols = line.split('\t')
        if len(cols) == 3 and ',' in cols[2]:
            sys.exit(f'{tag}: one digest per row; a host-dependent row cannot be listed: {line!r}')
        if (len(cols) != 3 or cols[0] in ledger or not re.fullmatch(r'#[1-9][0-9]*', cols[1])
                or not re.fullmatch(r'[0-9a-f]{64}', cols[2])):
            sys.exit(f'{tag}: expected a new id, an issue #N and one sha256 digest: {line!r}')
        ledger[cols[0]] = (cols[1], cols[2])
    if set(ledger) - set(ids):
        sys.exit(f'{tag}: ids not in the table: {sorted(set(ledger) - set(ids))}')
    return ledger


def load_ledger(ids, path=KNOWN_RED_DIR):
    """parse_ledger() on the known-red directory (or a single ledger file): regular files only,
    no symlinks, every line ending in \\n, unique row ids across all files."""
    path = Path(path)
    if path == KNOWN_RED_DIR and (here/'parity-known-red.tsv').exists():
        sys.exit('parity-known-red.tsv was replaced by scripts/abi/known-red/*.tsv; delete the old file')
    if path.is_symlink():
        sys.exit(f'{path.name}: must be a regular file or directory, not a symlink or missing')
    if path.is_dir():
        combined = {}
        for p in sorted(path.iterdir()):
            if p.name == '.gitkeep':
                continue
            if p.is_symlink() or not p.is_file() or p.suffix != '.tsv':
                sys.exit(f'{path.name}: expected only regular .tsv files, found {p.name!r}')
            text = p.read_bytes().decode()
            if not text.endswith('\n'):
                sys.exit(f'{p.name}: lines end in \\n, with no \\r and no blank line')
            part = parse_ledger(text[:-1].split('\n'), ids, label=p.name)
            dup = set(combined) & set(part)
            if dup:
                sys.exit(f'{p.name}: duplicate known-red ids across files: {sorted(dup)}')
            combined.update(part)
        return combined
    if not path.is_file():
        sys.exit(f'{path.name}: must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if not text.endswith('\n'):
        sys.exit(f'{path.name}: lines end in \\n, with no \\r and no blank line')
    return parse_ledger(text[:-1].split('\n'), ids, label=path.name)


def parse_stock_reference(lines, ids, ledger_ids=()):
    """Host-computed ground-truth sha256 digests for rows where stock MLX itself can be wrong on
    some chips: id -> (issue, ref_sha256, host_ref). No device list and no tolerance: if stock
    equals ref_sha256 the row is compared strictly as usual; if stock differs from ref_sha256,
    stock is broken on this chip and the row is reported as 'stock wrong here' (never as passed).
    Every entry must name a `host:...` computation and cannot overlap scripts/abi/known-red/*.tsv."""
    for line in lines:
        if '\r' in line or not line:
            sys.exit(f'{STOCK_REF.name}: lines end in \\n, with no \\r and no blank line')
    lines = [line for line in lines if not line.startswith('#')]
    if not lines or lines[0].split('\t') != STOCK_REF_COLUMNS:
        sys.exit(f'{STOCK_REF.name}: the header must be: ' + '\t'.join(STOCK_REF_COLUMNS))
    refs = {}
    for line in lines[1:]:
        cols = line.split('\t')
        if len(cols) == 4 and ',' in cols[2]:
            sys.exit(f'{STOCK_REF.name}: one host sha256 per row: {line!r}')
        if (len(cols) != 4 or cols[0] in refs or not re.fullmatch(r'#[1-9][0-9]*', cols[1])
                or not re.fullmatch(r'[0-9a-f]{64}', cols[2])
                or not cols[3].startswith('host:') or len(cols[3]) <= len('host:')):
            sys.exit(f'{STOCK_REF.name}: expected a new id, issue #N, one sha256 and host:<ref>: {line!r}')
        refs[cols[0]] = (cols[1], cols[2], cols[3])
    if set(refs) - set(ids):
        sys.exit(f'{STOCK_REF.name}: ids not in the table: {sorted(set(refs) - set(ids))}')
    overlap = sorted(set(refs) & set(ledger_ids))
    if overlap:
        sys.exit(f'{STOCK_REF.name}: ids overlap {LEDGER.name}: {overlap}')
    return refs


def load_stock_reference(ids, ledger_ids=(), path=STOCK_REF):
    """parse_stock_reference() on the stock-reference file: regular file, LF only, ends in \\n."""
    if path.is_symlink() or not path.is_file():
        sys.exit(f'{path.name}: must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if not text.endswith('\n'):
        sys.exit(f'{path.name}: lines end in \\n, with no \\r and no blank line')
    return parse_stock_reference(text[:-1].split('\n'), ids, ledger_ids=ledger_ids)


def digest(output):
    """A provider's output for one row, metadata included, as a sha256 hex digest."""
    meta, data = output
    return hashlib.sha256(meta.encode() + b'\0' + data).hexdigest()


def apply_stock_reference(failed, ref, actual, stock_ref):
    """Check listed rows against their host-computed ground-truth sha256.
    - Stock == ref_sha256: keep in strict comparison as today (differs -> problem).
    - Stock != ref_sha256: only when both providers returned matching non-empty metadata and byte
      length without refusal (i.e. a byte comparison, never a refusal or metadata/length mismatch),
      report the row as 'stock wrong here' (never counted as passed/identical) and exclude it from
      strict_failed. Any refusal, wrong shape/dtype, or wrong length stays a hard failure."""
    stock_wrong = []
    stock_wrong_ids = set()
    for name, (issue, want_sha, _host_ref) in stock_ref.items():
        if name not in ref or name not in actual:
            continue
        ref_meta, ref_data = ref[name]
        qs_meta, qs_data = actual[name]
        if 'error' in (ref_meta, qs_meta) or ref_meta != qs_meta or len(ref_data) != len(qs_data) or not ref_data:
            continue
        stock_sha = digest(ref[name])
        if stock_sha != want_sha:
            qs_sha = digest(actual[name])
            stock_wrong.append((name, issue, want_sha, stock_sha, qs_sha))
            stock_wrong_ids.add(name)
    strict_failed = [(name, msg) for name, msg in failed if name not in stock_wrong_ids]
    return stock_wrong, strict_failed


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


def load_smoke(ids, path=SMOKE):
    """Validate and return the fixed PR smoke row IDs (scripts/abi/parity-smoke.tsv)."""
    fail = lambda msg: sys.exit(f'{path.name}: {msg}')
    if path.is_symlink() or not path.is_file():
        fail('must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if '\r' in text or not text.endswith('\n') or '\n\n' in text:
        fail('lines end in \\n, with no \\r and no blank line')
    lines = [line for line in text[:-1].split('\n') if not line.startswith('#')]
    if not lines or lines[0] != 'id':
        fail('the header must be: id')
    id_set = set(ids)
    smoke = []
    seen = set()
    for line in lines[1:]:
        if '\t' in line or not line or line != line.strip():
            fail(f'expected one bare row id per line: {line!r}')
        if line in seen:
            fail(f'duplicate smoke row id: {line}')
        if line not in id_set:
            fail(f'smoke row id not in parity cases: {line}')
        seen.add(line)
        smoke.append(line)
    if not smoke:
        fail('smoke table has no rows')
    return smoke


def select_scoped_rows(all_rows, smoke_ids, scope_exports, scope_row_ids):
    """Filter parity rows to smoke union exports union explicit row IDs (preserving table order)."""
    all_id_set = {r['id'] for r in all_rows}
    bad_rows = sorted(set(scope_row_ids) - all_id_set)
    if bad_rows:
        sys.exit(f'scoped parity: unknown --scope-rows ids: {bad_rows}')
    bad_exports = sorted(set(scope_exports) - native)
    if bad_exports:
        sys.exit(f'scoped parity: unknown --scope-exports symbols: {bad_exports}')
    want_ids = set(smoke_ids) | set(scope_row_ids)
    want_exports = set(scope_exports)
    selected = [r for r in all_rows if r['id'] in want_ids or (want_exports and (set(r['exports']) & want_exports))]
    if not selected:
        sys.exit('scoped parity: selected 0 rows')
    return selected


def apply_host_dependent(failed, ref, actual, host_dep, chip_family):
    """Separate allowed host-dependent parity byte diffs on the named chip family from strict
    failures. Only byte-value diffs with matching non-empty metadata/length qualify; refusals
    and metadata/length mismatches stay strict failures, and rows on any other chip stay strict."""
    if not host_dep or not chip_family:
        return [], failed
    host_known, remaining = [], []
    for name, message in failed:
        remover = host_dep.get((name, chip_family))
        if remover is not None and name in ref and name in actual:
            ref_meta, ref_data = ref[name]
            qs_meta, qs_data = actual[name]
            if ('error' not in (ref_meta, qs_meta) and ref_meta == qs_meta
                    and len(ref_data) == len(qs_data) and ref_data and ref_data != qs_data):
                host_known.append((name, remover, message))
                continue
        remaining.append((name, message))
    return host_known, remaining


def run_verdict(failed, actual, ledger, total_cases=None, ref=None, stock_ref=None, chip='unknown',
                host_dep=None, chip_family=''):
    """The run's report lines and exit status. Stock-reference rows where stock differs from the
    host-computed ground truth are reported as 'stock wrong here' (never counted as identical).
    Allow-listed host-dependent parity byte diffs on the matching chip family are reported as
    'known host-dependent' (never counted as identical). All other rows stay strict."""
    stock_wrong, after_stock = apply_stock_reference(failed, ref or {}, actual, stock_ref or {})
    host_known, strict_failed = apply_host_dependent(after_stock, ref or {}, actual, host_dep or {}, chip_family)
    known, problems = apply_ledger(strict_failed, actual, ledger)
    lines = []
    for name, issue, want_sha, stock_sha, qs_sha in stock_wrong:
        tag = 'stock wrong here' if qs_sha == want_sha else 'stock wrong, ours wrong too'
        lines.append(
            f'{name} {tag} ({issue}, chip={chip}): expected host sha256 {want_sha}, '
            f'stock sha256 {stock_sha}, quicksilver sha256 {qs_sha}'
        )
    for name, issue, detail in host_known:
        lines.append(f'{name} known host-dependent ({issue}, chip={chip}): {detail}')
    lines += [f'{name} known red ({issue}), bytes as recorded' for name, issue in known]
    lines += [f'{name} {message}' for name, message in problems]
    wrong_part = f'{len(stock_wrong)} stock wrong here; ' if stock_wrong else ''
    host_part = f'{len(host_known)} known host-dependent; ' if host_known else ''
    counts = f'{wrong_part}{host_part}{len(known)} known red; {len(problems)} problems'
    n_cases = len(ids) if total_cases is None else total_cases
    identical = n_cases - len(stock_wrong) - len(host_known) - len(strict_failed)
    return lines + [f'{identical} of {n_cases} identical cases; {counts}'], bool(problems)


rows = load_table()
ids = [r['id'] for r in rows]
ledger = load_ledger(ids)
stock_reference = load_stock_reference(ids, ledger_ids=ledger)
smoke_ids = load_smoke(ids)
host_dependent_parity, _ = load_host_dependent(
    set(ids), known_red_ids=frozenset(ledger), stock_ref_ids=frozenset(stock_reference),
)


def _extract_zig_fn_body(src, start):
    """Extract the brace-balanced body of a Zig `pub fn` starting at `start` (skipping comments/strings)."""
    i, n, depth, in_body = start, len(src), 0, False
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            nl = src.find('\n', i)
            i = n if nl == -1 else nl + 1
            continue
        if c == '\\' and i + 1 < n and src[i + 1] == '\\':
            nl = src.find('\n', i)
            i = n if nl == -1 else nl + 1
            continue
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == '\\':
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == '{':
            depth += 1
            in_body = True
        elif c == '}':
            depth -= 1
            if in_body and depth == 0:
                return src[start:i + 1]
        i += 1
    return src[start:]


def _mlx_zig_exported_bodies(mlx_zig_path=None):
    src = (Path(mlx_zig_path) if mlx_zig_path is not None else (root/'src/mlx_compat/mlx.zig')).read_text()
    bodies = {}
    for m in re.finditer(r'(?m)^pub fn (mlx_\w+)\(', src):
        bodies[m.group(1)] = _extract_zig_fn_body(src, m.start())
    return bodies


_F64_CREATOR_MARKERS = (
    'allocHostF64Box(', 'allocHostF64BoxWithLayout(',
    'mlx_array_new_double(', 'mlx_linspace_endpoint(',
)


_VIEW_MARKERS = (
    'makeViewBox', 'mlx_transpose_axes(', 'mlx_transpose(', 'mlx_reshape(',
    'mlx_slice(', 'mlx_squeeze_axes(', 'mlx_expand_dims_axes(', 'mlx_broadcast_to(',
    'mlx_as_strided(', 'mlx_flatten(', 'mlx_swapaxes(', 'mlx_moveaxis(', 'mlx_unflatten(',
)
_COMPUTE_MARKERS = (
    'encode', 'ext.ops.', 'allocOutputBox', 'castBox', 'quantAdmit',
    'mlx_sort_', 'mlx_concatenate_', 'mlx_sum_', 'mlx_mean_', 'mlx_logsumexp',
    'mlx_cumprod_', 'mlx_cummin_', 'mlx_logcumsumexp_', 'mlx_softmax_', 'mlx_take_', 'mlx_gather', 'mlx_maximum',
    'mlx_minimum', 'mlx_fast_', 'mlx_random_', 'mlx_matmul', 'mlx_addmm',
    'mlx_topk', 'mlx_clip', 'mlx_median', 'mlx_repeat', 'mlx_tile',
    'mlx_scatter', 'mlx_put_along', 'mlx_where', 'mlx_block_masked',
    'mlx_quantized_matmul', 'mlx_dequantize', 'mlx_quantize', 'mlx_conv1d',
    'mlx_segmented_mm', 'mlx_qqmm', 'mlx_cumsum', 'mlx_cummax', 'runScan(', 'mlx_arg',
    'mlx_multiply(', 'mlx_roll_axes(',
    'mlx_subtract(',
    'LoadMapping', 'loadSafetensorsFrom', 'runStock', 'runArgReduce',
)


def check_host_f64_ops(table_rows, tsv_path=None, mlx_zig_path=None, check_class_completeness=True):
    """Cross-check `src/mlx_compat/host_f64_ops.tsv` against exports, view/meta/io classes, and `f64.*` parity rows."""
    tsv_path = Path(tsv_path) if tsv_path is not None else (root/'src/mlx_compat/host_f64_ops.tsv')
    if tsv_path.is_symlink() or not tsv_path.is_file():
        sys.exit(f'{tsv_path}: must exist as a regular file')
    raw = tsv_path.read_bytes()
    if b'\r' in raw or not raw.endswith(b'\n'):
        sys.exit(f'{tsv_path}: must use LF line endings and end with a newline')
    data_lines = [l for l in raw.decode('utf-8').splitlines() if l and not l.startswith('#')]
    if not data_lines or data_lines[0] != 'op\tcategory\tparity_gate':
        sys.exit(f'{tsv_path}: header must be op\\tcategory\\tparity_gate')
    internal_non_exports = {'mlx_pad_scalar', '_mlx_array_is_available', '_mlx_array_is_row_contiguous', 'mlx_array_data_raw'}
    # Internal logicalBoxFromArr key -> public MLX-C export exercised by f64.* parity rows.
    alias_to_export = {'mlx_pad_scalar': 'mlx_pad'}
    seen = set()
    categories = {}
    f64_stream_ops = set()
    required_f64_exports = set()
    for line in data_lines[1:]:
        cols = line.split('\t')
        if len(cols) != 3 or any(not c for c in cols):
            sys.exit(f'{tsv_path}: malformed row {line!r}')
        op, cat, gate = cols
        if op in seen:
            sys.exit(f'{tsv_path}: duplicate op {op}')
        seen.add(op)
        categories[op] = cat
        if op not in native and op not in internal_non_exports:
            sys.exit(f'{tsv_path}: op {op} is not a native export in src/mlx_compat/exports.zig')
        if gate not in {'host', 'f64', 'f64_stream'}:
            sys.exit(f'{tsv_path}: unknown parity_gate {gate!r} for {op}')
        if gate == 'host':
            if op not in internal_non_exports:
                sys.exit(f'{tsv_path}: exported op {op} cannot use parity_gate=host; require f64 or f64_stream parity row')
            continue
        mapped_op = alias_to_export.get(op, op)
        required_f64_exports.add(mapped_op)
        if gate == 'f64_stream':
            f64_stream_ops.add(mapped_op)
    if check_class_completeness:
        bodies = _mlx_zig_exported_bodies(mlx_zig_path)
        required_views = {
            name for name in native
            if any(k in bodies.get(name, '') for k in _VIEW_MARKERS)
            and not any(k in bodies.get(name, '') for k in _COMPUTE_MARKERS)
        }
        required_meta_and_io = {
            name for name in native
            if name in {'mlx_array_dim', 'mlx_array_dtype', 'mlx_array_ndim', 'mlx_array_size',
                        'mlx_array_itemsize', 'mlx_array_nbytes', 'mlx_array_shape',
                        'mlx_array_strides', 'mlx_array_tostring', 'mlx_array_set_data', 'mlx_load'}
            or name.startswith('mlx_array_item_')
        }
        required_creators = {
            name for name in native
            if any(k in bodies.get(name, '') for k in _F64_CREATOR_MARKERS)
            or ('mlx_array_new_data(' in bodies.get(name, '') and '.float64' in bodies.get(name, ''))
        }
        missing_creators = sorted(required_creators - seen)
        if missing_creators:
            sys.exit(f'{tsv_path}: float64 creator ops missing from host_f64_ops.tsv: {missing_creators}')
        missing_class = sorted((required_views | required_meta_and_io) - seen)
        if missing_class:
            sys.exit(f'{tsv_path}: view/meta/io ops missing from host_f64_ops.tsv: {missing_class}')
        non_stream_views = sorted((required_views | {'mlx_load'}) - f64_stream_ops)
        if non_stream_views:
            sys.exit(f'{tsv_path}: view/io ops must use parity_gate=f64_stream: {non_stream_views}')
        view_using_device_box = sorted(
            name for name in required_views
            if 'deviceBoxFromArr(' in bodies.get(name, '')
        )
        if view_using_device_box:
            sys.exit(f'{tsv_path}: view ops must use logicalBoxFromArr, not deviceBoxFromArr: {view_using_device_box}')
    f64_rows = [r for r in table_rows if r['id'].startswith('f64.')]
    refusal_exports = set()
    cpu_f64_exports = set()
    for r in f64_rows:
        if r['form'] == 'f64_gpu_refusals':
            refusal_exports.update(r['exports'])
        elif r['form'] != 'f64_device_refusals':
            cpu_f64_exports.update(r['exports'])
    missing_refusal = sorted(f64_stream_ops - refusal_exports)
    if missing_refusal:
        sys.exit(f'{tsv_path}: f64_stream ops missing from f64_gpu_refusals: {missing_refusal}')
    covered_f64 = cpu_f64_exports | SCAFFOLD | {'mlx_array_data_float64'}
    missing_cpu = sorted(required_f64_exports - covered_f64)
    if missing_cpu:
        sys.exit(f'{tsv_path}: host_f64_ops entries missing from CPU f64 parity rows: {missing_cpu}')


def records(stream):
    """Each output on a provider's binary stdout as (row id, dtype and shape, bytes): a line
    'id meta count' and then count raw bytes. meta is 'error' for a call the provider refused."""
    while header := stream.readline():
        name, meta, count = header.decode().split()  # a ValueError marks a broken stream
        data = stream.read(int(count))
        if len(data) != int(count):
            raise ValueError(f'{name}: {len(data)} of {count} output bytes')
        yield name, meta, data


_DTYPE_ENUM = {f'MLX_{d.upper()}': i for i, d in enumerate(DTYPES)}
_C_TOK_RE = re.compile(r'->|<=|>=|==|!=|&&|\|\||[A-Za-z_]\w*|\d+|[{}();,:?+\-*/%<>!&|^=[\]]')
_C_FN_SIG_RE = re.compile(r'(?m)^static\b[^;{}()=]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{')
_C_MACRO_SKIP = frozenset({
    'OK', 'RUN', 'RUN_EMPTY', 'REFUSAL', 'BEGIN', 'END', 'RAMP',
    'X_FORM', 'XB_FORM', 'MIXED_FORM', 'EDGE_FORM', 'HOST', 'DATA',
    'ARG', 'OP', 'YIELD', 'CLOSURE', 'CLOSURE_END', 'PY_SCALAR', 'PUT',
})


def _strip_c_comments_and_strings(src):
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            j = src.find('\n', i)
            i = n if j == -1 else j
        elif c == '/' and i + 1 < n and src[i + 1] == '*':
            j = src.find('*/', i + 2)
            out.append(' ')
            i = n if j == -1 else j + 2
        elif c in ('"', "'"):
            q = c
            out.append(q)
            i += 1
            while i < n:
                if src[i] == '\\':
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            out.append(q)
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def _skip_c_parens(toks, i):
    d, start = 0, i
    while i < len(toks):
        if toks[i] == '(':
            d += 1
        elif toks[i] == ')':
            d -= 1
            if d == 0:
                return toks[start + 1:i], i + 1
        i += 1
    return toks[start + 1:], i


def _parse_c_stmts(toks, i=0, stop=()):
    stmts, n = [], len(toks)
    while i < n and toks[i] not in stop:
        s, j = _parse_c_stmt(toks, i)
        if j <= i:
            j = i + 1
        if s is not None:
            stmts.append(s)
        i = j
    return stmts, i


def _parse_c_stmt(toks, i):
    n = len(toks)
    if i >= n:
        return None, i
    t = toks[i]
    if t in (';', '}'):
        return None, i + 1
    if t == '{':
        body, j = _parse_c_stmts(toks, i + 1, stop=('}',))
        return ('block', body), (j + 1 if j < n and toks[j] == '}' else j)
    if t == 'if' and i + 1 < n and toks[i + 1] == '(':
        cond, j = _skip_c_parens(toks, i + 1)
        then_s, j = _parse_c_stmt(toks, j)
        else_s = None
        if j < n and toks[j] == 'else':
            else_s, j = _parse_c_stmt(toks, j + 1)
        return ('if', cond, then_s, else_s), j
    if t in ('for', 'while') and i + 1 < n and toks[i + 1] == '(':
        hdr, j = _skip_c_parens(toks, i + 1)
        body, j = _parse_c_stmt(toks, j)
        return ('loop', hdr, body), j
    if t == 'do':
        body, j = _parse_c_stmt(toks, i + 1)
        if j < n and toks[j] == 'while' and j + 1 < n and toks[j + 1] == '(':
            hdr, j = _skip_c_parens(toks, j + 1)
            if j < n and toks[j] == ';':
                j += 1
            return ('do', hdr, body), j
        return body, j
    if t == 'switch' and i + 1 < n and toks[i + 1] == '(':
        expr, j = _skip_c_parens(toks, i + 1)
        if j < n and toks[j] == '{':
            j += 1
            cases, cur_labels, cur_stmts = [], None, []
            while j < n and toks[j] != '}':
                if toks[j] == 'case':
                    if cur_labels is not None and cur_stmts:
                        cases.append((cur_labels, cur_stmts))
                        cur_labels, cur_stmts = [], []
                    elif cur_labels is None:
                        cur_labels = []
                    j += 1
                    val = []
                    while j < n and toks[j] != ':':
                        val.append(toks[j])
                        j += 1
                    if j < n:
                        j += 1
                    cur_labels.append(val)
                elif toks[j] == 'default':
                    if cur_labels is not None and cur_stmts:
                        cases.append((cur_labels, cur_stmts))
                        cur_labels, cur_stmts = [], []
                    elif cur_labels is None:
                        cur_labels = []
                    j += 1
                    if j < n and toks[j] == ':':
                        j += 1
                    cur_labels.append(None)
                else:
                    s, j2 = _parse_c_stmt(toks, j)
                    j = j2 if j2 > j else j + 1
                    if s is not None:
                        cur_stmts.append(s)
            if cur_labels is not None:
                cases.append((cur_labels, cur_stmts))
            if j < n and toks[j] == '}':
                j += 1
            return ('switch', expr, cases), j
        return ('stmt', expr), j
    start, p, b = i, 0, 0
    while i < n:
        tk = toks[i]
        if tk == '(':
            p += 1
        elif tk == ')':
            p = max(0, p - 1)
        elif tk == '{':
            b += 1
        elif tk == '}':
            if b == 0:
                break
            b -= 1
        elif tk == ';' and p == 0 and b == 0:
            i += 1
            break
        i += 1
    return ('stmt', toks[start:i]), i


def _safe_eval_int_ast(node):
    if isinstance(node, ast.Expression):
        return _safe_eval_int_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int)):
        return int(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _safe_eval_int_ast(node.operand)
        if v is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.Not):
            return int(not v)
        return None
    if isinstance(node, ast.BinOp):
        a, b = _safe_eval_int_ast(node.left), _safe_eval_int_ast(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.FloorDiv):
            return None if b == 0 else a // b
        if isinstance(node.op, ast.Mod):
            return None if b == 0 else a % b
        if isinstance(node.op, ast.BitAnd):
            return a & b
        if isinstance(node.op, ast.BitOr):
            return a | b
        if isinstance(node.op, ast.BitXor):
            return a ^ b
        return None
    if isinstance(node, ast.BoolOp):
        vals = [_safe_eval_int_ast(v) for v in node.values]
        if any(v is None for v in vals):
            return None
        return int(all(vals) if isinstance(node.op, ast.And) else any(vals))
    if isinstance(node, ast.Compare):
        left = _safe_eval_int_ast(node.left)
        if left is None:
            return None
        for op, comp in zip(node.ops, node.comparators):
            right = _safe_eval_int_ast(comp)
            if right is None:
                return None
            ok = (left == right if isinstance(op, ast.Eq) else
                  left != right if isinstance(op, ast.NotEq) else
                  left < right if isinstance(op, ast.Lt) else
                  left <= right if isinstance(op, ast.LtE) else
                  left > right if isinstance(op, ast.Gt) else
                  left >= right if isinstance(op, ast.GtE) else None)
            if ok is None:
                return None
            if not ok:
                return 0
            left = right
        return 1
    return None


def _eval_c_int_expr(toks, env):
    if not toks:
        return None
    py, i, n = [], 0, len(toks)
    while i < n:
        t = toks[i]
        if t == 'r' and i + 2 < n and toks[i + 1] == '->':
            field = toks[i + 2]
            if field in ('param', 'dt', 'rank') and f'r->{field}' in env:
                py.append(str(env[f'r->{field}']))
                i += 3
                continue
            if field == 'dims' and i + 5 < n and toks[i + 3] == '[' and toks[i + 5] == ']':
                idx_s = toks[i + 4]
                if idx_s.isdigit() and f'r->dims[{idx_s}]' in env:
                    py.append(str(env[f'r->dims[{idx_s}]']))
                    i += 6
                    continue
            return None
        if t in _DTYPE_ENUM:
            py.append(str(_DTYPE_ENUM[t]))
        elif t in env and env[t] is not None:
            py.append(str(env[t]))
        elif t.isdigit():
            py.append(t)
        elif t in ('==', '!=', '<', '<=', '>', '>=', '+', '-', '*', '%', '(', ')', '&', '|', '^'):
            py.append(t)
        elif t == '/':
            py.append('//')
        elif t == '&&':
            py.append(' and ')
        elif t == '||':
            py.append(' or ')
        elif t == '!':
            py.append(' not ')
        else:
            return None
        i += 1
    try:
        return _safe_eval_int_ast(ast.parse(''.join(py), mode='eval'))
    except SyntaxError:
        return None


def check_static_exports(table_rows, forms_dir=FORMS_DIR):
    """Static call-scan of parity.c + scripts/abi/forms/*.c against every row's exports column.
    Collects ALL mismatches (missing unconditional calls or impossible listed exports) and returns
    them as a list of human-readable diagnostic strings (no GPU, no oracle)."""
    non_scaffold_native = {n for n in native if not scaffold(n)}
    all_c = ((here/'parity.c').read_text(encoding='utf-8') + '\n'
             + '\n'.join(p.read_text(encoding='utf-8') for p in sorted(Path(forms_dir).glob('*.c'))))
    clean_c = _strip_c_comments_and_strings(all_c)
    macro_bodies = {}
    for m in re.finditer(r'(?m)^\s*#define\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(.+)$', clean_c):
        if m.group(1) not in _C_MACRO_SKIP:
            macro_bodies[m.group(1)] = m.group(2)
    clean_nopp = re.sub(r'(?m)^\s*#.*(?:\\\n.*)*$', '', clean_c)
    fn_bodies = {}
    for m in re.finditer(r'(?m)^X_FORM\(f_(\w+),\s*(.+)\)\s*$', clean_nopp):
        fn_bodies['f_' + m.group(1)] = f'mlx_array x=in(r,0); RUN({m.group(2)}); release(x);'
    for m in re.finditer(r'(?m)^XB_FORM\(f_(\w+),\s*(.+)\)\s*$', clean_nopp):
        fn_bodies['f_' + m.group(1)] = f'mlx_array x=in(r,0),b=in(r,1); RUN({m.group(2)}); release(x); release(b);'
    for m in re.finditer(r'(?m)^MIXED_FORM\(f_(\w+),\s*(.+)\)\s*$', clean_nopp):
        fn_bodies['f_' + m.group(1)] = f'mlx_array x=make_hashed_int(r),b=make_hashed_int(r); RUN({m.group(2)});'
    for m in re.finditer(r'(?m)^EDGE_FORM\(f_(\w+),\s*(\w+),\s*(.+)\)\s*$', clean_nopp):
        fn_bodies['f_' + m.group(1)] = f'mlx_array x={m.group(2)}(r,0),b={m.group(2)}(r,1); RUN({m.group(3)});'
    for m in re.finditer(r'(?m)^CLOSURE\((\w+)\)(.*?)^CLOSURE_END\b', clean_nopp, re.S):
        fn_bodies[m.group(1)] = m.group(2)
    for m in _C_FN_SIG_RE.finditer(clean_nopp):
        name, start, depth, i, n = m.group(1), m.end(), 1, m.end(), len(clean_nopp)
        while i < n and depth > 0:
            if clean_nopp[i] == '{':
                depth += 1
            elif clean_nopp[i] == '}':
                depth -= 1
            i += 1
        fn_bodies[name] = clean_nopp[start:i - 1]
    for mname, mbody in macro_bodies.items():
        fn_bodies[mname] = mbody + ';'
    parsed = {k: ('block', _parse_c_stmts(_C_TOK_RE.findall(v))[0]) for k, v in fn_bodies.items()}

    def stmt_calls(toks):
        assigned = {}
        if toks and toks[0] in ('int', 'const'):
            j = 1 + (1 if len(toks) > 1 and toks[1] == 'int' else 0)
            cur, pd, parts = [], 0, []
            for tk in toks[j:]:
                if tk == '(':
                    pd += 1
                elif tk == ')':
                    pd -= 1
                if tk in (',', ';') and pd == 0:
                    parts.append(cur)
                    cur = []
                else:
                    cur.append(tk)
            for p in parts:
                if len(p) >= 3 and re.fullmatch(r'[A-Za-z_]\w*', p[0]) and p[1] == '=':
                    assigned[p[0]] = p[2:]
        has_cond = '?' in toks or '&&' in toks or '||' in toks
        may, must = set(), set()
        for k in range(len(toks) - 1):
            if toks[k + 1] == '(' and re.fullmatch(r'[A-Za-z_]\w*', toks[k]):
                fn = toks[k]
                may.add(fn)
                if not has_cond:
                    must.add(fn)
        for tk in toks:
            if tk in parsed and not tk.startswith('f_'):
                may.add(tk)
                if 'run_compiled' in may and not has_cond:
                    must.add(tk)
        if 'OP' in may:
            for tk in toks:
                if tk in non_scaffold_native:
                    may.add(tk)
                    if not has_cond:
                        must.add(tk)
        may_refuse = 'REFUSAL' in may or 'ignore_error' in toks
        is_ret = bool(toks and toks[0] == 'return')
        is_brk = bool(toks and toks[0] == 'break')
        return must, may, may_refuse, is_ret, is_brk, assigned

    helper_cache = {}

    def eval_helper(fn, depth):
        if fn in helper_cache:
            return helper_cache[fn]
        helper_cache[fn] = (set(), set())
        m, y, _, _, _ = analyze(parsed[fn], {}, depth)
        helper_cache[fn] = (m, y)
        return m, y

    def analyze(node, env, depth=0):
        if node is None or depth > 6:
            return set(), set(), False, False, False
        kind = node[0]
        if kind == 'block':
            must_a, may_a, env, stop_m, any_r, any_b = set(), set(), dict(env), False, False, False
            for s in node[1]:
                sm, sy, mret, mbrk, mstop = analyze(s, env, depth)
                may_a |= sy
                if not stop_m:
                    must_a |= sm
                if mstop or mret or mbrk:
                    stop_m = True
                any_r |= mret
                any_b |= mbrk
            return must_a, may_a, any_r, any_b, stop_m
        if kind == 'stmt':
            toks = node[1]
            m_fns, y_fns, may_ref, is_ret, is_brk, assigned = stmt_calls(toks)
            for var, expr_toks in assigned.items():
                val = _eval_c_int_expr(expr_toks, env)
                if val is not None:
                    env[var] = val
            for k in range(len(toks) - 1):
                if toks[k] in env and toks[k + 1] == '=' and (k == 0 or toks[k - 1] not in ('int', 'const')):
                    env.pop(toks[k], None)
            must_n = m_fns & non_scaffold_native
            may_n = y_fns & non_scaffold_native
            for fn in y_fns:
                if fn in parsed and not fn.startswith('f_'):
                    hm, hy = eval_helper(fn, depth + 1)
                    may_n |= hy
                    if fn in m_fns:
                        must_n |= hm
            return must_n, may_n, is_ret, is_brk, (may_ref or is_ret or is_brk)
        if kind == 'if':
            cond, then_s, else_s = node[1], node[2], node[3]
            cm, cy, cref, _, _, _ = stmt_calls(cond)
            cond_must, cond_may = cm & non_scaffold_native, cy & non_scaffold_native
            for fn in cy:
                if fn in parsed and not fn.startswith('f_'):
                    hm, hy = eval_helper(fn, depth + 1)
                    cond_may |= hy
                    if fn in cm:
                        cond_must |= hm
            val = _eval_c_int_expr(cond, env)
            if val is not None:
                bm, by, bret, bbrk, bstop = analyze(then_s if val else else_s, dict(env), depth)
                return cond_must | (set() if cref else bm), cond_may | by, bret, bbrk, (cref or bstop)
            tm, ty, tret, tbrk, tstop = analyze(then_s, dict(env), depth)
            em, ey, eret, ebrk, estop = analyze(else_s, dict(env), depth)
            both_must = (tm & em) if else_s is not None else set()
            return (cond_must | (set() if cref else both_must), cond_may | ty | ey,
                    (tret or eret), (tbrk or ebrk), (cref or tstop or estop))
        if kind == 'switch':
            expr, cases = node[1], node[2]
            val = _eval_c_int_expr(expr, env)
            if val is not None:
                matched_idx = default_idx = None
                for ci, (labels, _) in enumerate(cases):
                    for lb in labels:
                        if lb is None:
                            default_idx = ci
                        elif _eval_c_int_expr(lb, env) == val:
                            matched_idx = ci
                idx = matched_idx if matched_idx is not None else default_idx
                if idx is not None:
                    must_a, may_a, stop_m, any_r, cenv = set(), set(), False, False, dict(env)
                    for ci in range(idx, len(cases)):
                        sm, sy, mret, mbrk, mstop = analyze(('block', cases[ci][1]), cenv, depth)
                        may_a |= sy
                        if not stop_m:
                            must_a |= sm
                        if mstop or mret:
                            stop_m = True
                        any_r |= mret
                        if mbrk or mret:
                            break
                    return must_a, may_a, any_r, False, stop_m
            may_a, any_r, stop_m = set(), False, False
            for _, cstmts in cases:
                _, sy, mret, _, mstop = analyze(('block', cstmts), dict(env), depth)
                may_a |= sy
                any_r |= mret
                stop_m |= mstop
            return set(), may_a, any_r, False, stop_m
        if kind in ('loop', 'do'):
            hdr, body = node[1], node[2]
            _, hy, _, _, _ = analyze(('stmt', hdr), dict(env), depth)
            bm, by, mret, _, mstop = analyze(body, dict(env), depth)
            return (bm if kind == 'do' else set()), hy | by, mret, False, mstop
        return set(), set(), False, False, False

    problems = []
    for r in table_rows:
        form = r['form']
        if form in GENERIC:
            continue
        fn_key = 'f_' + form
        if fn_key not in parsed:
            problems.append(f'{r["id"]}: form f_{form} not found in parity.c or scripts/abi/forms/*.c')
            continue
        env = {'r->rank': len(r['dims'])}
        param = r['param']
        if param in DTYPES:
            env['r->param'] = DTYPES.index(param)
        elif SIGNED_INT.fullmatch(param):
            env['r->param'] = int(param)
        if r['dtype'] in DTYPES:
            env['r->dt'] = DTYPES.index(r['dtype'])
        for di, dv in enumerate(r['dims']):
            env[f'r->dims[{di}]'] = int(dv)
        must_n, may_n, _, _, _ = analyze(parsed[fn_key], env)
        listed = set(r['exports'])
        miss = sorted(must_n - listed)
        extra = sorted((listed & non_scaffold_native) - may_n)
        if miss or extra:
            parts = []
            if miss:
                parts.append(f'missing {"+".join(miss)}')
            if extra:
                parts.append(f'unreachable {"+".join(extra)}')
            problems.append(f'{r["id"]} (form={form}, param={param}): {"; ".join(parts)}')
    return problems


def parse(provider, stdout, stderr, active_rows=None):
    """One provider's run: its output per row, the exports it reached, its device, and any per-row
    bookkeeping mismatches (export-list or dtype/shape cell mismatches). Structural failures exit
    immediately; bookkeeping mismatches are ALL collected so the caller can still compare every row
    and report every mismatch together at the end."""
    check_rows = rows if active_rows is None else active_rows
    check_ids = [r['id'] for r in check_rows]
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
    if list(traced) != check_ids or list(outputs) != check_ids:
        missing = [i for i in check_ids if i not in outputs]
        sys.exit(f'{provider}: rows without output {missing}, outputs not in the table '
                 f'{sorted(set(outputs) - set(check_ids))}, case order {list(traced) == check_ids}')
    bookkeeping = []
    for r in check_rows:
        got = traced[r['id']] & native
        listed = set(r['exports'])
        # A refused call ends its row early, so the row may not reach every export it lists.
        refused = outputs[r['id']][0] == 'error'
        if not (listed <= got or refused) or {n for n in got - listed if not scaffold(n)}:
            bookkeeping.append(
                f'{provider}: {r["id"]} lists {"+".join(r["exports"])} but reaches '
                f'{"+".join(sorted(n for n in got if not scaffold(n)))}'
            )
        # The dtype and shape cells name the row's first table input, or the output of a form
        # that takes none; '-' means the form uses neither. A refused row has no output to check,
        # so only its INPUT lines are.
        listed_meta = '-' if r['dtype'] == '-' else ','.join([str(DTYPES.index(r['dtype']))] + r['dims'])
        used = inputs[r['id']][0] if inputs[r['id']] else outputs[r['id']][0]
        if refused and not inputs[r['id']]:
            continue
        if listed_meta != '-' and listed_meta != used or listed_meta == '-' and inputs[r['id']]:
            bookkeeping.append(f'{provider}: {r["id"]} lists dtype,shape {listed_meta} but uses {used}')
    return outputs, reached & native, devices[0], bookkeeping


def build(tmp,inc,lib,provider,defines=(),tag=''):
    binary=tmp/(provider+tag+''.join(defines))
    old='window_size' not in (inc/'mlx/c/fast.h').read_text()
    subprocess.run(['clang','-std=c11',*(['-DOLD_SDPA'] if old else []),*defines,'-I'+str(inc),'-I'+str(here),'-I'+str(tmp),
                    str(here/'parity.c'),'-L'+str(lib),'-l'+provider,'-Wl,-rpath,'+str(lib),'-o',str(binary)],check=True)
    return binary


def run(binary, provider, env, active_rows=None):
    # Outputs at served shapes reach 128 MB per row: read them as they arrive. stderr goes to a
    # file so neither pipe blocks the other.
    with tempfile.TemporaryFile('w+') as err:
        with subprocess.Popen([binary],env=env,stdout=subprocess.PIPE,stderr=err) as p:
            try:
                out, broken = list(records(p.stdout)), False
            except ValueError:
                out, broken = None, True
                p.stdout.read()
        err.seek(0)
        stderr = err.read()
    if p.returncode or broken:
        sys.exit(provider+' failed: '+stderr[-700:])
    return parse(provider, out, stderr, active_rows=active_rows)


def host_hw_info():
    """Return (cpu_brand, gpu_family, gpu_arch) for parity logs without hostnames."""
    cpu_brand = platform.processor() or 'unknown'
    gpu_family = 'unknown'
    gpu_arch = 'unknown'
    if sys.platform == 'darwin':
        try:
            out = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
            if out:
                cpu_brand = out
        except Exception:
            pass
        try:
            objc = ctypes.cdll.LoadLibrary('/usr/lib/libobjc.A.dylib')
            metal = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/Metal.framework/Metal')
            metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
            msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
            msg_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(('objc_msgSend', objc))
            dev = metal.MTLCreateSystemDefaultDevice()
            if dev:
                sel_utf8 = objc.sel_registerName(b'UTF8String')
                sel_name = objc.sel_registerName(b'name')
                sel_arch = objc.sel_registerName(b'architecture')
                sel_supports = objc.sel_registerName(b'supportsFamily:')
                arch_obj = msg_id(dev, sel_arch)
                if arch_obj:
                    raw_arch = msg_cstr(msg_id(arch_obj, sel_name), sel_utf8)
                    if raw_arch:
                        gpu_arch = raw_arch.decode('utf-8', errors='replace')
                for n in range(12, 0, -1):
                    if msg_bool(dev, sel_supports, 1000 + n):
                        gpu_family = f'Apple{n}'
                        break
        except Exception:
            pass
    return cpu_brand, gpu_family, gpu_arch


def first_diff(meta, ref, got):
    """The first differing element: its flat index and both bit patterns (little-endian bytes as
    one hex word), so a reader can decode the two values."""
    size = ITEM_BYTES[int(meta.split(',')[0])]
    i = next(k for k,(a,b) in enumerate(zip(ref,got)) if a!=b) // size
    word = lambda data: data[i*size:(i+1)*size][::-1].hex()
    return f'element {i}: mlx 0x{word(ref)} quicksilver 0x{word(got)}'


def compare(ref, actual, stock_device, native_device, active_ids=None):
    """Rows that differ, as a list of (id, message). Dtype, shape, length and bytes must match."""
    if stock_device != native_device:
        sys.exit('The providers ran on different devices, so their bytes are not comparable')
    check_ids = ids if active_ids is None else active_ids
    failed = []
    for name in check_ids:
        (meta, data), (shape, values) = ref[name], actual[name]
        if 'error' in (meta, shape):
            who = ' and '.join(p for p, m in (('mlx', meta), ('quicksilver', shape)) if m == 'error')
            failed.append((name, f'{who} refused the call'))
        elif meta != shape or len(values) != len(data) or not data:
            failed.append((name, f'metadata mismatch {meta} {shape}, {len(data)} and {len(values)} bytes'))
        elif data != values:
            delta = [i for i, (a, b) in enumerate(zip(data, values)) if a != b]
            detail = f'{len(delta)} of {len(data)} bytes differ, first at {first_diff(meta, data, values)}'
            failed.append((name, detail))
    return failed


def selftest():
    """Every guard of parse(), compare() and load_host_dependent() on fabricated provider output,
    so each one is tested without a GPU: each broken run must fail with that guard's message."""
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
    def verdict(native, base=good):
        try:
            ref, _, ref_device, ref_bk = parse('mlxc', records(stream(base[0])), '\n'.join(base[1]))
            got, _, got_device, got_bk = parse('quicksilver', records(stream(native[0])), '\n'.join(native[1]))
            failed = compare(ref, got, ref_device, got_device)
            msgs = list(ref_bk) + list(got_bk) + [message for _, message in failed]
            return ' '.join(msgs)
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

    hw = host_hw_info()
    if len(hw) != 3 or not all(isinstance(x, str) and x for x in hw):
        sys.exit(f'selftest host_hw_info: invalid result {hw!r}')
    print(f'selftest host_hw_info: pass ({hw[0]}, {hw[1]}, {hw[2]})')

    # Verify parse() collects ALL export-list mismatches AND compare() still runs on every row.
    second_id, third_id = rows[1]['id'], rows[2]['id']
    line2 = good[0][2]
    meta2 = line2.split()[1]
    extra1 = next(n for n in sorted(native) if not scaffold(n) and n not in rows[1]['exports'])
    multi_err = swap(swap(good[1], f'CASE {first}', f'CASE {first}\nTRACE {extra}'),
                     f'CASE {second_id}', f'CASE {second_id}\nTRACE {extra1}')
    multi_out = swap(good[0], line2, f'{third_id} {meta2} 00 02')
    multi_res = verdict((multi_out, multi_err))
    for want in (first, second_id, '1 of 2 bytes differ'):
        if want not in multi_res:
            sys.exit(f'selftest multi bookkeeping + byte diff missed {want!r} in {multi_res!r}')
    print('selftest multi bookkeeping + byte diff collected together: pass')

    # Verify check_static_exports() catches missing and unreachable exports together without a GPU.
    sample = next(r for r in rows if r['form'] == 'copy_ext1' and r['param'] == '0')
    bad_miss = dict(sample, id='selftest.missing', exports=['mlx_astype'])
    bad_extra = dict(sample, id='selftest.extra', exports=sample['exports'] + ['mlx_sin'])
    static_hits = check_static_exports([bad_miss, bad_extra])
    if len(static_hits) != 2 or 'mlx_transpose' not in static_hits[0] or 'unreachable mlx_sin' not in static_hits[1]:
        sys.exit(f'selftest check_static_exports unexpected hits: {static_hits!r}')
    print('selftest check_static_exports: pass')

    # Parser guards for load_host_dependent(): kind=gpu_test and closed-set kind=parity (#1506).
    checked_parity, checked_gpu = load_host_dependent(
        set(ids), known_red_ids=frozenset(ledger), stock_ref_ids=frozenset(stock_reference),
    )
    if not checked_gpu:
        sys.exit('selftest checked-in host-dependent table has no gpu_test entries')
    if len(checked_parity) != len(ALLOWED_HOST_DEPENDENT_IDS):
        sys.exit(f'selftest checked-in host-dependent table expected {len(ALLOWED_HOST_DEPENDENT_IDS)} parity entries, got {len(checked_parity)}')
    if (host_chip_family('Apple M1 Ultra (Virtual)') != 'M1'
            or host_chip_family('Apple M4 Max (Virtual)') != 'M4'
            or host_chip_family('Apple M5 Max') != 'M5'
            or host_chip_family('unknown') != ''):
        sys.exit('selftest host_chip_family mismatch')
    print('selftest host_chip_family: pass')
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        hdr = '# Host-dependent allowances.\nkind\tid\tdevice\tremover\n'
        valid_gpu_test = 'gpu_tests.sdpa.test.gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) bit-exact vs Stock MLX 0.33.0'
        valid_parity_id = sorted(ALLOWED_HOST_DEPENDENT_IDS)[0]
        empty_p = td/'empty.tsv'
        empty_p.write_bytes(hdr.encode())
        if load_host_dependent(set(ids), empty_p) != ({}, set()):
            sys.exit('selftest empty host-dependent table: expected empty dict and set')
        print('selftest empty host-dependent table: pass')

        gpu_only_p = td/'gpu_only.tsv'
        gpu_only_p.write_bytes((hdr + f'gpu_test\t{valid_gpu_test}\tM5\t#667\n').encode())
        if load_host_dependent(set(ids), gpu_only_p) != ({}, {valid_gpu_test}):
            sys.exit('selftest valid gpu_test row did not parse')
        print('selftest valid gpu_test row: pass')

        parity_only_p = td/'parity_only.tsv'
        parity_only_p.write_bytes((hdr + f'parity\t{valid_parity_id}\tM1\t{HOST_DEPENDENT_REMOVER}\n').encode())
        if load_host_dependent(set(ids), parity_only_p) != ({(valid_parity_id, 'M1'): HOST_DEPENDENT_REMOVER}, set()):
            sys.exit('selftest valid parity row did not parse')
        print('selftest valid parity row: pass')

        bad_cases = [
            ('unlisted parity id', hdr + f'parity\t{ids[0]}\tM1\t{HOST_DEPENDENT_REMOVER}\n', f'outside the 9 temporary {HOST_DEPENDENT_REMOVER} rows'),
            ('unknown parity id', hdr + f'parity\tno.such.row\tM1\t{HOST_DEPENDENT_REMOVER}\n', 'unknown parity case id'),
            ('parity paravirtual device', hdr + f'parity\t{valid_parity_id}\tApple Paravirtual device\t{HOST_DEPENDENT_REMOVER}\n', 'parity device must name a chip family'),
            ('parity wrong remover', hdr + f'parity\t{valid_parity_id}\tM1\t#919\n', f'parity remover must be {HOST_DEPENDENT_REMOVER}'),
            ('parity duplicate', hdr + f'parity\t{valid_parity_id}\tM1\t{HOST_DEPENDENT_REMOVER}\nparity\t{valid_parity_id}\tM1\t{HOST_DEPENDENT_REMOVER}\n', 'duplicate parity entry'),
            ('unknown kind', hdr + f'other\t{valid_gpu_test}\tM5\t#667\n', 'unknown kind'),
            ('wildcard device', hdr + f'gpu_test\t{valid_gpu_test}\tM*\t#667\n', 'wildcards'),
            ('padded device', hdr + f'gpu_test\t{valid_gpu_test}\t M5 \t#667\n', 'surrounding spaces'),
            ('gpu_test non-family device', hdr + f'gpu_test\t{valid_gpu_test}\tnot-paravirtual\t#667\n', 'gpu_test device must name a chip family'),
            ('gpu_test paravirtual device', hdr + f'gpu_test\t{valid_gpu_test}\tApple Paravirtual device\t#667\n', 'gpu_test device must name a chip family'),
            ('gpu_test bad remover', hdr + f'gpu_test\t{valid_gpu_test}\tM5\t667\n', 'gpu_test remover must be an issue #N'),
            ('gpu_test unknown test', hdr + 'gpu_test\tgpu_tests.sdpa.test.does_not_exist\tM5\t#667\n', 'does not match a test'),
            ('gpu_test duplicate', hdr + f'gpu_test\t{valid_gpu_test}\tM5\t#667\ngpu_test\t{valid_gpu_test}\tM5\t#667\n', 'duplicate gpu_test entry'),
            ('crlf', (hdr + f'gpu_test\t{valid_gpu_test}\tM5\t#667\n').replace('\n', '\r\n'), 'no \\r'),
            ('wrong header', 'id\tdevice\tremover\n', 'the header must be'),
            ('wrong column count', hdr + f'gpu_test\t{valid_gpu_test}\tM5\n', 'expected 4 non-empty columns'),
            ('empty column', hdr + f'gpu_test\t{valid_gpu_test}\t\t#667\n', 'expected 4 non-empty columns'),
            ('blank line', hdr + '\n' + f'gpu_test\t{valid_gpu_test}\tM5\t#667\n', 'no blank line'),
        ]
        for label, content, expect in bad_cases:
            p = td/(label.replace(' ', '_') + '.tsv')
            p.write_bytes(content.encode())
            try:
                load_host_dependent(set(ids), p)
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest parser {label}: expected {expect!r}, got {str(exc)!r}')
                print(f'selftest parser {label}: caught: {exc}')
            else:
                sys.exit(f'selftest parser {label}: accepted invalid table')
        for label, kw, expect in [
            ('parity overlaps ledger', {'known_red_ids': {valid_parity_id}}, 'also listed in'),
            ('parity overlaps stock_ref', {'stock_ref_ids': {valid_parity_id}}, 'also listed in'),
        ]:
            try:
                load_host_dependent(set(ids), parity_only_p, **kw)
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest parser {label}: expected {expect!r}, got {str(exc)!r}')
                print(f'selftest parser {label}: caught: {exc}')
            else:
                sys.exit(f'selftest parser {label}: accepted invalid overlap')
        for label, target in [('symlink', td/'link.tsv'), ('missing file', td/'missing.tsv')]:
            if label == 'symlink':
                target.symlink_to(empty_p)
            try:
                load_host_dependent(set(ids), target)
            except SystemExit as exc:
                if 'not a symlink or missing' not in str(exc):
                    sys.exit(f'selftest parser {label}: unexpected {str(exc)!r}')
                print(f'selftest parser {label}: caught: {exc}')
            else:
                sys.exit(f'selftest parser {label}: accepted {label}')

        # run_verdict() host-dependent parity guards: matching chip family allows byte diff only
        # (never counted as identical); other chip families and refusals/metadata mismatches fail.
        hd_map = {(valid_parity_id, 'M1'): HOST_DEPENDENT_REMOVER}
        hd_ref = {valid_parity_id: ('10,2', b'\x01\x02')}
        hd_diff = {valid_parity_id: ('10,2', b'\x01\x03')}
        hd_lines, hd_fail = run_verdict(
            [(valid_parity_id, '1 of 2 bytes differ')], hd_diff, {}, total_cases=1,
            ref=hd_ref, chip='Apple M1 Ultra (Virtual) / Apple5 / air64_v27',
            host_dep=hd_map, chip_family='M1',
        )
        if hd_fail or '0 of 1 identical cases; 1 known host-dependent; 0 known red; 0 problems' not in hd_lines[-1]:
            sys.exit(f'selftest host_dep M1 byte diff: unexpected {hd_lines}, failed={hd_fail}')
        print(f'selftest host_dep M1 byte diff: pass ({hd_lines[-1]})')
        hd_lines_m4, hd_fail_m4 = run_verdict(
            [(valid_parity_id, '1 of 2 bytes differ')], hd_diff, {}, total_cases=1,
            ref=hd_ref, chip='Apple M4 Max (Virtual) / Apple5 / air64_v27',
            host_dep=hd_map, chip_family='M4',
        )
        if not hd_fail_m4 or '0 of 1 identical cases; 0 known red; 1 problems' not in hd_lines_m4[-1]:
            sys.exit(f'selftest host_dep M4 stays strict: unexpected {hd_lines_m4}, failed={hd_fail_m4}')
        print('selftest host_dep M4 stays strict: pass')
        hd_lines_ref, hd_fail_ref = run_verdict(
            [(valid_parity_id, 'quicksilver refused the call')], {valid_parity_id: ('error', b'')}, {}, total_cases=1,
            ref=hd_ref, chip='Apple M1 Ultra (Virtual) / Apple5 / air64_v27',
            host_dep=hd_map, chip_family='M1',
        )
        if not hd_fail_ref or '0 of 1 identical cases; 0 known red; 1 problems' not in hd_lines_ref[-1]:
            sys.exit(f'selftest host_dep M1 refusal stays strict: unexpected {hd_lines_ref}, failed={hd_fail_ref}')
        print('selftest host_dep M1 refusal stays strict: pass')

        # Negative checks for host_f64_ops.tsv parity & class-completeness cross-checks.
        real_f64_tsv = (root/'src/mlx_compat/host_f64_ops.tsv').read_text()
        dropped_moveaxis = '\n'.join(l for l in real_f64_tsv.splitlines() if not l.startswith('mlx_moveaxis\t')) + '\n'
        dropped_zeros = '\n'.join(l for l in real_f64_tsv.splitlines() if not l.startswith('mlx_zeros\t')) + '\n'
        for label, body, expect in [
            ('uncovered f64 op', real_f64_tsv + 'mlx_bitwise_invert\tunary\tf64\n', 'missing from CPU f64 parity rows'),
            ('uncovered data reader', real_f64_tsv + 'mlx_array_data_uint16\tdata\tf64\n', 'missing from CPU f64 parity rows'),
            ('exported op using host gate', real_f64_tsv + 'mlx_bitwise_invert\tunary\thost\n', 'cannot use parity_gate=host'),
            ('missing view op', dropped_moveaxis, 'view/meta/io ops missing from host_f64_ops.tsv'),
            ('missing creator op', dropped_zeros, 'float64 creator ops missing from host_f64_ops.tsv'),
        ]:
            fp = td/(label.replace(' ', '_') + '.tsv')
            fp.write_bytes(body.encode())
            try:
                check_host_f64_ops(rows, fp)
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest host_f64_ops {label}: expected {expect!r}, got {str(exc)!r}')
                print(f'selftest host_f64_ops {label}: caught: {exc}')
            else:
                sys.exit(f'selftest host_f64_ops {label}: accepted invalid table')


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
    for name, lines in [('a CR in the ledger', [header + '\r']), ('a blank ledger line', [header, ''])]:
        try:
            parse_ledger(lines, ids)
            sys.exit(f'selftest {name}: accepted')
        except SystemExit as exit:
            if 'no \\r and no blank line' not in str(exit):
                sys.exit(f'selftest {name}: expected the line-rule refusal, got {exit}')
            print(f'selftest {name}: caught: {exit}')
    # The file rules of load_ledger(): a symlink and a missing final newline are refused.
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        good_p, no_nl, link = td/'good.tsv', td/'no_newline.tsv', td/'link.tsv'
        good_p.write_text(header + '\n')
        no_nl.write_text(header)
        link.symlink_to(good_p)
        if load_ledger(ids, good_p) != {}:
            sys.exit('selftest an empty ledger file: expected no rows')
        for name, path, message in [('a ledger symlink', link, 'not a symlink'),
                                    ('a ledger without a final newline', no_nl, 'lines end in \\n')]:
            try:
                load_ledger(ids, path)
                sys.exit(f'selftest {name}: accepted')
            except SystemExit as exit:
                if message not in str(exit):
                    sys.exit(f'selftest {name}: expected {message!r}, got {exit}')
                print(f'selftest {name}: caught: {exit}')


def scoped_selftest():
    """Verify smoke/canary table validation and scoped row selection / ledger isolation without a GPU."""
    # Checked-in smoke/canary table must load, stay concise (~50-80 rows), and cover required canary families.
    loaded = load_smoke(ids, SMOKE)
    if len(loaded) < 40 or len(loaded) > 85:
        sys.exit(f'selftest smoke count out of expected 40..85 range: {len(loaded)}')
    by_id = {r['id']: r for r in rows}
    canary_forms = {by_id[rid]['form'] for rid in loaded}
    for req_form in ('compile_softplus', 'compile_relu', 'compile_swiglu', 'compile_gelu', 'slice', 'sort_stock', 'fft_1369'):
        if req_form not in canary_forms:
            sys.exit(f'selftest smoke/canary table missing required family form {req_form!r}')
    # Selecting one family export yields smoke union all rows for that export, in table order.
    sel = select_scoped_rows(rows, loaded, ['mlx_softmax_axis'], [])
    sel_ids = [r['id'] for r in sel]
    want_sm = {r['id'] for r in rows if 'mlx_softmax_axis' in r['exports']}
    if not (set(loaded) <= set(sel_ids) and want_sm <= set(sel_ids)):
        sys.exit('selftest scoped selection missed smoke or family export rows')
    if len(sel) >= len(rows):
        sys.exit('selftest scoped selection did not narrow the table')
    # Unknown row or unknown export must fail closed.
    for label, exps, rids, expect in [
        ('unknown scope row', [], ['nonexistent.row.id'], 'unknown --scope-rows'),
        ('unknown scope export', ['mlx_not_a_real_export'], [], 'unknown --scope-exports'),
    ]:
        try:
            select_scoped_rows(rows, loaded, exps, rids)
            sys.exit(f'selftest {label}: accepted invalid input')
        except SystemExit as exc:
            if expect not in str(exc):
                sys.exit(f'selftest {label}: expected {expect!r}, got {exc}')
            print(f'selftest {label}: caught: {exc}')
    # Scoped ledger only checks known-red rows that actually ran.
    a, b = ids[0], ids[1]
    actual = {a: ('10,2', b'\x01\x02')}
    full_book = {b: ('#1', digest(('10,2', b'\x03\x04')))}
    active_book = {k: v for k, v in full_book.items() if k in actual}
    lines_out, arm_failed = run_verdict([], actual, active_book, total_cases=1)
    if arm_failed or '1 of 1 identical' not in lines_out[-1]:
        sys.exit(f'selftest scoped ledger: unexpected verdict {lines_out}')
    # Smoke file format guards (missing header, duplicate, unknown id, symlink).
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        good = td/'good.tsv'
        good.write_text(f'id\n{ids[0]}\n')
        if load_smoke(ids, good) != [ids[0]]:
            sys.exit('selftest load_smoke valid file failed')
        link = td/'link.tsv'
        link.symlink_to(good)
        for label, p, content, expect in [
            ('smoke symlink', link, None, 'not a symlink'),
            ('smoke bad header', td/'hdr.tsv', f'row\n{ids[0]}\n', 'the header must be: id'),
            ('smoke duplicate', td/'dup.tsv', f'id\n{ids[0]}\n{ids[0]}\n', 'duplicate smoke row'),
            ('smoke unknown id', td/'unk.tsv', 'id\nno.such.row\n', 'not in parity cases'),
        ]:
            if content is not None:
                p.write_text(content)
            try:
                load_smoke(ids, p)
                sys.exit(f'selftest {label}: accepted invalid smoke table')
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest {label}: expected {expect!r}, got {exc}')
                print(f'selftest {label}: caught: {exc}')
    print(f'selftest scoped mode: pass ({len(loaded)} smoke rows, {len(sel)} rows for mlx_softmax_axis)')


def stock_ref_selftest():
    """Verify both directions of parity-stock-reference.tsv and all parser guards without a GPU."""
    # Checked-in file must load and contain the 11 scan 3x133 8-bit rows.
    checked = load_stock_reference(ids, ledger_ids=ledger, path=STOCK_REF)
    if len(checked) < 11:
        sys.exit(f'selftest stock_ref: expected at least 11 rows in {STOCK_REF.name}, got {len(checked)}')
    a, b = ids[0], ids[1]
    right_out = ('1,4,3,133', b'\x01\x02\x03\x04')
    bad_stock_out = ('1,4,3,133', b'\x42\x02\x03\x04')
    bad_qs_out = ('1,4,3,133', b'\x00\x02\x03\x04')
    want_sha = digest(right_out)
    bad_stock_sha = digest(bad_stock_out)
    sref = {a: ('#1471', want_sha, 'host:test')}
    chip = 'Apple M1 Ultra / Apple7 / applegpu_g13d'

    # Direction 1a: stock == right answer AND quicksilver == stock -> identical, 0 problems.
    lines_out, failed_flag = run_verdict(
        [], {a: right_out}, {}, total_cases=1, ref={a: right_out}, stock_ref=sref, chip=chip
    )
    if failed_flag or lines_out != ['1 of 1 identical cases; 0 known red; 0 problems']:
        sys.exit(f'selftest stock_ref dir1a (stock right, qs right): unexpected {lines_out}, failed={failed_flag}')
    print('selftest stock_ref dir1a (stock right, qs right): pass')

    # Direction 1b: stock == right answer AND quicksilver != stock -> MUST FAIL strictly as today.
    lines_out, failed_flag = run_verdict(
        [(a, '1 of 4 bytes differ')], {a: bad_qs_out}, {}, total_cases=1,
        ref={a: right_out}, stock_ref=sref, chip=chip,
    )
    if not failed_flag or '0 of 1 identical cases; 0 known red; 1 problems' not in lines_out[-1]:
        sys.exit(f'selftest stock_ref dir1b (stock right, qs wrong): unexpected {lines_out}, failed={failed_flag}')
    print(f'selftest stock_ref dir1b (stock right, qs wrong): caught: {lines_out[0]}')

    # Direction 2a: stock != right answer AND quicksilver == right answer -> 'stock wrong here', NOT identical, 0 problems.
    lines_out, failed_flag = run_verdict(
        [(a, '1 of 4 bytes differ')], {a: right_out}, {}, total_cases=1,
        ref={a: bad_stock_out}, stock_ref=sref, chip=chip,
    )
    joined = '\n'.join(lines_out)
    if (failed_flag or '0 of 1 identical cases; 1 stock wrong here; 0 known red; 0 problems' not in lines_out[-1]
            or 'stock wrong here (' not in joined or 'ours wrong too' in joined
            or chip not in joined or a not in joined or want_sha not in joined or bad_stock_sha not in joined):
        sys.exit(f'selftest stock_ref dir2a (stock wrong, qs right): unexpected {lines_out}, failed={failed_flag}')
    print(f'selftest stock_ref dir2a (stock wrong, qs right): pass ({lines_out[-1]})')

    # Direction 2b: both wrong (stock != right AND quicksilver != right, whether bytes differ or match) ->
    # 'stock wrong, ours wrong too' with our hash, NOT identical, 0 problems.
    bad_qs_sha = digest(bad_qs_out)
    for label, qs_out, qs_sha, fl in [
        ('both wrong differing bytes', bad_qs_out, bad_qs_sha, [(a, '1 of 4 bytes differ')]),
        ('both wrong same bytes', bad_stock_out, bad_stock_sha, []),
    ]:
        lines_out, failed_flag = run_verdict(
            fl, {a: qs_out}, {}, total_cases=1,
            ref={a: bad_stock_out}, stock_ref=sref, chip=chip,
        )
        joined = '\n'.join(lines_out)
        if (failed_flag or '0 of 1 identical cases; 1 stock wrong here; 0 known red; 0 problems' not in lines_out[-1]
                or 'stock wrong, ours wrong too' not in joined or chip not in joined
                or a not in joined or want_sha not in joined or bad_stock_sha not in joined or qs_sha not in joined):
            sys.exit(f'selftest stock_ref dir2b ({label}): unexpected {lines_out}, failed={failed_flag}')
        print(f'selftest stock_ref dir2b ({label}): pass ({lines_out[0]})')

    # Direction 2c: stock != right answer BUT quicksilver refused, returned wrong shape/dtype, or wrong length -> MUST FAIL.
    for label, qs_broken, fail_msg in [
        ('qs refused', ('error', b''), 'quicksilver refused the call'),
        ('qs wrong shape', ('5,4,3,133', b'\x00\x02\x03\x04'), 'metadata mismatch 1,4,3,133 5,4,3,133, 4 and 4 bytes'),
        ('qs wrong length', ('1,4,3,133', b'\x00\x02'), 'metadata mismatch 1,4,3,133 1,4,3,133, 4 and 2 bytes'),
    ]:
        lines_out, failed_flag = run_verdict(
            [(a, fail_msg)], {a: qs_broken}, {}, total_cases=1,
            ref={a: bad_stock_out}, stock_ref=sref, chip=chip,
        )
        if not failed_flag or '0 of 1 identical cases; 0 known red; 1 problems' not in lines_out[-1]:
            sys.exit(f'selftest stock_ref dir2c ({label}): unexpected {lines_out}, failed={failed_flag}')
        print(f'selftest stock_ref dir2c ({label}): caught: {lines_out[0]}')

    # Strictness: unlisted row b stays strict even when stock_ref has entry a.
    lines_out, failed_flag = run_verdict(
        [(b, '1 of 4 bytes differ')], {a: right_out, b: bad_qs_out}, {}, total_cases=2,
        ref={a: right_out, b: bad_stock_out}, stock_ref=sref, chip=chip,
    )
    if not failed_flag or '1 of 2 identical cases; 0 known red; 1 problems' not in lines_out[-1]:
        sys.exit(f'selftest stock_ref unlisted row: unexpected {lines_out}, failed={failed_flag}')
    print('selftest stock_ref unlisted row stays strict: pass')

    # Parser guards.
    header = '\t'.join(STOCK_REF_COLUMNS)
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        empty_p = td/'empty.tsv'
        empty_p.write_text(header + '\n')
        if load_stock_reference(ids, path=empty_p) != {}:
            sys.exit('selftest stock_ref empty file failed')
        link = td/'link.tsv'
        link.symlink_to(empty_p)
        bad_files = [
            ('symlink', link, None, 'not a symlink'),
            ('missing', td/'missing.tsv', None, 'not a symlink or missing'),
            ('no trailing newline', td/'nonl.tsv', header, 'lines end in \\n'),
            ('crlf', td/'crlf.tsv', f'{header}\r\n{a}\t#1\t{want_sha}\thost:x\r\n', 'no \\r'),
            ('blank line', td/'blank.tsv', f'{header}\n\n{a}\t#1\t{want_sha}\thost:x\n', 'no blank line'),
            ('bad header', td/'hdr.tsv', 'id\tissue\tsha256\n', 'the header must be'),
            ('comma sha256', td/'comma.tsv', f'{header}\n{a}\t#1\t{want_sha},{bad_stock_sha}\thost:x\n', 'one host sha256'),
            ('bad sha256', td/'sha.tsv', f'{header}\n{a}\t#1\tdeadbeef\thost:x\n', 'one sha256 and host:<ref>'),
            ('bad issue', td/'iss.tsv', f'{header}\n{a}\t1471\t{want_sha}\thost:x\n', 'issue #N'),
            ('non-host ref', td/'gpu.tsv', f'{header}\n{a}\t#1471\t{want_sha}\tm5:stock\n', 'host:<ref>'),
            ('empty host ref', td/'emptyref.tsv', f'{header}\n{a}\t#1471\t{want_sha}\thost:\n', 'host:<ref>'),
            ('unknown id', td/'unk.tsv', f'{header}\nno.such.row\t#1471\t{want_sha}\thost:x\n', 'ids not in the table'),
            ('duplicate id', td/'dup.tsv', f'{header}\n{a}\t#1471\t{want_sha}\thost:x\n{a}\t#1471\t{want_sha}\thost:x\n', 'expected a new id'),
        ]
        for label, p, content, expect in bad_files:
            if content is not None:
                p.write_bytes(content.encode())
            try:
                load_stock_reference(ids, path=p)
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest stock_ref {label}: expected {expect!r}, got {exc}')
                print(f'selftest stock_ref {label}: caught: {exc}')
            else:
                sys.exit(f'selftest stock_ref {label}: accepted invalid table')
        overlap_p = td/'overlap.tsv'
        overlap_p.write_text(f'{header}\n{a}\t#1471\t{want_sha}\thost:x\n')
        try:
            load_stock_reference(ids, ledger_ids=[a], path=overlap_p)
        except SystemExit as exc:
            if 'overlap' not in str(exc):
                sys.exit(f'selftest stock_ref overlap: unexpected {exc}')
            print(f'selftest stock_ref overlap: caught: {exc}')
        else:
            sys.exit('selftest stock_ref overlap: accepted overlapping ledger row')


# Float32 NAX-routed rows verified under `MLX_ENABLE_TF32=0` on both Stock MLX and Quicksilver
# (covering matmul, quantized_matmul, SDPA full/masked/split, gather_mm, segmented_mm, gated_delta).
TF32_OFF_ROW_IDS = (
    'matmul_f32.mn_nn_aligned',
    'matmul_f32.mn_nt_unaligned',
    'matmul_f32.mn_splitk_tt_32x32',
    'addmm_f32.fused_large_mn',
    'block_masked_mm.steel_nn_bs32.f32.1x64x64x64',
    'conv2d.plain.winograd.float32',
    'conv3d.transpose.stride_two.float32',
    'qmm_f32.qmm_t_nax_bm64_al_b8_g64',
    'qmm_f32.qmm_t_nax_splitk_b2_g64',
    'qmm_f32.qmm_n_nax_b4_g32',
    'sdpa1345.prefill.f32.d128_causal',
    'sdpa1345.prefill.f32.d256_causal',
    'sdpa1345.prefill_mask.fmask.f32.d128',
    'sdpa1345.split.f32.d128',
    'sdpa.d512.f32.gqa4.prefill_2048',
    'gather_mm.rhs_nt.f32.3x70x70x37',
    'segmented_mm.nn.f32.64x128x64',
    'gated1369.chunk.f32.out',
)
TF32_OFF_ROW_SET = set(TF32_OFF_ROW_IDS)


if __name__ == '__main__':
    test_map_text = inventory(rows)
    if sys.argv[1:] == ['--print']:
        try:
            sys.stdout.write(test_map_text)
            sys.stdout.flush()
        except BrokenPipeError:
            pass
        sys.exit(0)
    if sys.argv[1:] == ['--check']:
        check_host_f64_ops(rows)
        load_smoke(ids, SMOKE)
        static_export_problems = check_static_exports(rows)
        if static_export_problems:
            for msg in static_export_problems:
                print(f'static export-list mismatch: {msg}', file=sys.stderr)
            sys.exit(f'parity --check: {len(static_export_problems)} row(s) have static export-list mismatches')
        missing_tf32 = sorted(TF32_OFF_ROW_SET - set(ids))
        if missing_tf32:
            sys.exit(f'TF32_OFF_ROW_IDS not found in cases/*.tsv: {missing_tf32}')
        # Exercise boundary conditions even in jobs without a GPU.
        require_coverage(244, 256)
        require_coverage(247, 260)
        for count, total in [(243, 256), (243, 250), (246, 260)]:
            try:
                require_coverage(count, total)
            except SystemExit:
                continue
            sys.exit(f'Coverage gate accepted regression {count}/{total}')
        print(f'{len(rows)} static parity test-map rows checked ({len(smoke_ids)} smoke rows; no device parity run). All native exports have test call sites. Static coverage and export-list guards passed.')
        sys.exit(0)
    if sys.argv[1:] == ['--selftest']:
        selftest()
        ledger_selftest()
        stock_ref_selftest()
        scoped_selftest()
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        with tempfile.TemporaryDirectory() as path:
            tmp = Path(path)
            (tmp/'trace.inc').write_text('\n'.join(
                f'#define {name}(...) (fprintf(stderr,"TRACE {name}\\n"), {name}(__VA_ARGS__))'
                for name in sorted(native))+'\n')
            (tmp/'forms.inc').write_text(render_forms_inc())
            (tmp/'cases.inc').write_text(render(rows))
            for defines in ((), ('-DPARITY_NATIVE_ORDER=0',)):
                subprocess.run(['clang','-std=c11','-Wall','-Werror','-fsyntax-only',*defines,'-I'+sys.argv[2],
                                '-I'+str(here),'-I'+str(tmp),str(here/'parity.c')],check=True)
        sys.exit(0)

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--scoped', action='store_true')
    ap.add_argument('--all-arms', action='store_true')
    ap.add_argument('--smoke-file', type=Path, default=SMOKE)
    ap.add_argument('--scope-exports', default='')
    ap.add_argument('--scope-rows', default='')
    ap.add_argument('pos', nargs='*')
    cli = ap.parse_args(sys.argv[1:])
    if len(cli.pos) != 3 or (not cli.scoped and (cli.scope_exports or cli.scope_rows)):
        sys.exit(__doc__)

    canary_ids = load_smoke(ids, cli.smoke_file)
    if cli.scoped:
        scope_exps = [s.strip() for s in cli.scope_exports.split(',') if s.strip()]
        scope_rids = [s.strip() for s in cli.scope_rows.split(',') if s.strip()]
        active_rows = select_scoped_rows(rows, canary_ids, scope_exps, scope_rids)
    else:
        active_rows = rows
    active_ids = [r['id'] for r in active_rows]
    active_id_set = set(active_ids)
    active_ledger = {k: v for k, v in ledger.items() if k in active_id_set}
    active_stock_ref = {k: v for k, v in stock_reference.items() if k in active_id_set}
    canary_id_set = set(canary_ids)
    canary_rows = [r for r in active_rows if r['id'] in canary_id_set]
    if len(canary_rows) != len(canary_ids):
        sys.exit(f'Internal error: active_rows missed canary rows ({len(canary_rows)}/{len(canary_ids)})')
    canary_ids = [r['id'] for r in canary_rows]
    canary_ledger = {k: v for k, v in ledger.items() if k in canary_id_set}
    canary_stock_ref = {k: v for k, v in stock_reference.items() if k in canary_id_set}
    use_canary_arms = (not cli.all_arms) and (len(canary_rows) < len(active_rows))
    if cli.scoped:
        print(f'Scoped parity mode: running {len(active_rows)} of {len(rows)} rows '
              f'(smoke={len(canary_ids)}, scope_exports={len(scope_exps)}, scope_rows={len(scope_rids)}, '
              f'all_arms={cli.all_arms})')
    elif not cli.all_arms:
        print(f'Full 2-arm + 6-canary parity mode: {len(active_rows)} rows on unset (AOT on/off), '
              f'{len(canary_rows)} canary rows on the other 6 math-order arms')
    else:
        print(f'Full 8-arm parity mode (--all-arms): {len(active_rows)} rows on all 8 arms')

    with tempfile.TemporaryDirectory() as path:
        tmp=Path(path)
        # Wrap the real calls after including the provider headers. Record even
        # macro-expanded scalar accessors, but never count unexecuted branches.
        trace_inc = '\n'.join(
            f'#define {name}(...) (fprintf(stderr,"TRACE {name}\\n"), {name}(__VA_ARGS__))'
            for name in sorted(native))+'\n'
        forms_inc = render_forms_inc()
        (tmp/'trace.inc').write_text(trace_inc)
        (tmp/'forms.inc').write_text(forms_inc)
        (tmp/'cases.inc').write_text(render(active_rows))
        stock=Path(cli.pos[1]).resolve()
        # The stock side is a stage from scripts/abi/oracle.sh; its record names the wheel, the mlx-c
        # profile and commit, and every applied patch.
        if not (stock/'oracle.txt').is_file():
            sys.exit(f'{stock} has no oracle.txt: build it with scripts/abi/oracle.sh')
        print((stock/'oracle.txt').read_text(), end='')
        cpu_brand, gpu_family, gpu_arch = host_hw_info()
        chip = f'{cpu_brand} / {gpu_family} / {gpu_arch}'
        chip_family = host_chip_family(cpu_brand)
        print(f'Host hardware: cpu={cpu_brand}, gpu_family={gpu_family}, gpu_arch={gpu_arch}')
        # The providers run with no tuning variables, so a local run tests what CI tests.
        tuning = sorted(k for k in os.environ if re.match(r'(QUICKSILVER|QS|MLX)_', k))
        print('Stripped from the provider env:', ', '.join(tuning) or 'nothing')
        clean = {k: v for k, v in os.environ.items() if k not in tuning}
        ref,stock_calls,stock_device,stock_bookkeeping=run(build(tmp,stock/'include',stock/'lib','mlxc'),'mlxc',clean,active_rows=active_rows)
        print(f'mlxc device: {stock_device}')
        for msg in stock_bookkeeping:
            print(f'mlxc bookkeeping mismatch: {msg}')
        headers = Path(cli.pos[0]).resolve()
        libs = {'on': root/'zig-out/lib', 'off': Path(cli.pos[2]).resolve()}
        dylib = lambda d: (d/'libquicksilver.dylib').read_bytes()
        if dylib(libs['on']) == dylib(libs['off']):
            sys.exit(f'{libs["off"]} holds the same libquicksilver as zig-out/lib; build it with -Dprecompile-metal=false')
        primary_binaries = {aot: build(tmp,headers,lib,'quicksilver',(),f'-aot-{aot}')
                            for aot, lib in libs.items()}
        if use_canary_arms:
            ctmp = tmp/'canary'
            ctmp.mkdir()
            (ctmp/'trace.inc').write_text(trace_inc)
            (ctmp/'forms.inc').write_text(forms_inc)
            (ctmp/'cases.inc').write_text(render(canary_rows))
            canary_binaries = {(aot, native_set): build(ctmp,headers,lib,'quicksilver',
                                                        ('-DPARITY_NATIVE_ORDER=0',) if native_set else (),
                                                        f'-canary-aot-{aot}')
                               for aot, lib in libs.items() for native_set in (False, True)}
            ns_binaries = {}
        else:
            canary_binaries = {}
            ns_binaries = {aot: build(tmp,headers,lib,'quicksilver',('-DPARITY_NATIVE_ORDER=0',),f'-aot-{aot}')
                           for aot, lib in libs.items()}
        # The mlx_* ABI always runs MLX's order, whatever the process default (enforced statically by
        # zigcheck MO-1/MO-2). Full rows run on the two arms whose compiled Metal code can differ
        # (unset, AOT on & off); the other 6 math-order defaults run the canary set (or full rows
        # under --all-arms on the daily scheduled main run).
        arms = [('QUICKSILVER_MATH_ORDER=unset', False, {}),
                ('QUICKSILVER_MATH_ORDER=mlx', False, {'QUICKSILVER_MATH_ORDER': 'mlx'}),
                ('QUICKSILVER_MATH_ORDER=fast_lossless', False, {'QUICKSILVER_MATH_ORDER': 'fast_lossless'}),
                ('qs_ext_set_math_order(0)', True, {})]
        any_failed = bool(stock_bookkeeping)
        for (name, native_set, order_env), aot in itertools.product(arms, libs):
            arm_is_canary = use_canary_arms and (name != 'QUICKSILVER_MATH_ORDER=unset')
            if arm_is_canary:
                arm_rows, arm_ids, arm_ledger, arm_stock_ref = canary_rows, canary_ids, canary_ledger, canary_stock_ref
                arm_bin = canary_binaries[aot, native_set]
            else:
                arm_rows, arm_ids, arm_ledger, arm_stock_ref = active_rows, active_ids, active_ledger, active_stock_ref
                arm_bin = ns_binaries[aot] if native_set else primary_binaries[aot]
            actual,native_calls,native_device,native_bookkeeping=run(arm_bin,'quicksilver',dict(clean, **order_env),active_rows=arm_rows)
            label = f'{name}, AOT {aot}' + (f' (canary {len(arm_rows)}/{len(active_rows)} rows)' if arm_is_canary else '')
            print(f'{label}: quicksilver device: {native_device}')
            for msg in native_bookkeeping:
                print(f'{label}: bookkeeping mismatch: {msg}')
            failed = compare(ref, actual, stock_device, native_device, active_ids=arm_ids)
            both = stock_calls & native_calls
            if cli.scoped or arm_is_canary:
                mode_tag = 'canary' if arm_is_canary else 'scoped'
                print(f'{label}: {mode_tag} executed on both providers: {len(both)}/{len(native)} exports across {len(arm_rows)}/{len(rows)} rows')
                # Refused rows end early; only fail if a non-refused row's export was unreached.
                refused_ids = {rid for rid in arm_ids if ref[rid][0] == 'error' or actual[rid][0] == 'error'}
                required_arm = {e for r in arm_rows if r['id'] not in refused_ids for e in r['exports'] if not scaffold(e)} & native
                missing_req = sorted(required_arm - both)
                if missing_req:
                    print(f'{label}: {mode_tag.capitalize()} parity missed declared exports: {missing_req}')
                    any_failed = True
            else:
                print(f'{label}: executed on both providers: {len(both)}/{len(native)} ({len(both)/len(native):.2%})')
                print(f'{label}: unreached:', ', '.join(f'{n} ({UNCALLABLE[n]})' for n in sorted(native - both)) or 'none')
                if native - both != set(UNCALLABLE):
                    print(f'{label}: every export must run on both providers except {sorted(UNCALLABLE)}; '
                          f'unreached: {sorted(native - both)}')
                    any_failed = True
                mapped = {line.split('\t')[0] for line in test_map_text.splitlines()[1:]
                          if 'stock comparison' in line.split('\t')[1]} & native
                if mapped != both:
                    print(f'{label}: execution and coverage map disagree: {sorted(mapped ^ both)}')
                    any_failed = True
            lines_out, arm_failed = run_verdict(
                failed, actual, arm_ledger, total_cases=len(arm_rows),
                ref=ref, stock_ref=arm_stock_ref, chip=chip,
                host_dep=host_dependent_parity, chip_family=chip_family,
            )
            for line in lines_out:
                print(f'{label}: {line}')
            any_failed |= arm_failed or bool(native_bookkeeping)
        if stock_bookkeeping:
            print(f'mlxc: {len(stock_bookkeeping)} bookkeeping mismatch(es) recorded above')
        # Verify MLX_ENABLE_TF32=0 matches Stock MLX bit-for-bit on NAX-routed float32 rows.
        tf32_rows = [r for r in active_rows if r['id'] in TF32_OFF_ROW_SET]
        if tf32_rows:
            tf32_ids = [r['id'] for r in tf32_rows]
            tf32_id_set = set(tf32_ids)
            tf32_ledger = {k: v for k, v in active_ledger.items() if k in tf32_id_set}
            tf32_stock_ref = {k: v for k, v in active_stock_ref.items() if k in tf32_id_set}
            tmp_tf32 = tmp / 'tf32'
            tmp_tf32.mkdir()
            (tmp_tf32 / 'trace.inc').write_text(trace_inc)
            (tmp_tf32 / 'forms.inc').write_text(forms_inc)
            (tmp_tf32 / 'cases.inc').write_text(render(tf32_rows))
            tf32_env = dict(clean, MLX_ENABLE_TF32='0')
            tf32_ref, _, tf32_stock_device, tf32_stock_bk = run(
                build(tmp_tf32, stock / 'include', stock / 'lib', 'mlxc', tag='-tf32'),
                'mlxc',
                tf32_env,
                active_rows=tf32_rows,
            )
            for msg in tf32_stock_bk:
                print(f'MLX_ENABLE_TF32=0 mlxc bookkeeping mismatch: {msg}')
            any_failed |= bool(tf32_stock_bk)
            for aot, lib in libs.items():
                tf32_bin = build(tmp_tf32, headers, lib, 'quicksilver', tag=f'-tf32-aot-{aot}')
                tf32_actual, _, tf32_native_device, tf32_native_bk = run(
                    tf32_bin,
                    'quicksilver',
                    tf32_env,
                    active_rows=tf32_rows,
                )
                label = f'MLX_ENABLE_TF32=0, AOT {aot}'
                for msg in tf32_native_bk:
                    print(f'{label}: bookkeeping mismatch: {msg}')
                tf32_failed = compare(tf32_ref, tf32_actual, tf32_stock_device, tf32_native_device, active_ids=tf32_ids)
                lines_out, arm_failed = run_verdict(
                    tf32_failed, tf32_actual, tf32_ledger, total_cases=len(tf32_rows),
                    ref=tf32_ref, stock_ref=tf32_stock_ref, chip=chip,
                    host_dep=host_dependent_parity, chip_family=chip_family,
                )
                for line in lines_out:
                    print(f'{label}: {line}')
                any_failed |= arm_failed or bool(tf32_native_bk)
        sys.exit(any_failed)
