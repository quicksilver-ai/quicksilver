"""Check a compiled model binary for MLX-C symbols Quicksilver does not export.

The check runs `llvm-nm` on compiled objects, archives, libraries or
executables and collects their undefined external symbols. Every `mlx_*`
symbol the binary needs must be in Quicksilver's native export list. The
default export list is `docs/MLX-COVERAGE.tsv` (`quicksilver_export ==
"native"`); `--exports-lib` reads the defined `mlx_*` exports of a compiled
library instead. Dynamic-loader symbols `dlopen`, `dlsym`, `dlvsym` and the
macOS `dyld`/`CFBundle` lookup entrypoints fail closed because they resolve
symbols by name at runtime. Missing tools, missing inputs, source files,
unreadable objects, and binaries with no `mlx_*` symbols also fail closed as
`unverified`.
"""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
COVERAGE_TSV = ROOT / 'docs' / 'MLX-COVERAGE.tsv'
DYNAMIC_LOADERS = {
    'dlopen', 'dlsym', 'dlvsym',
    'dlopen_preflight',
    'NSAddImage', 'NSLookupSymbolInImage', 'NSAddressOfSymbol',
    'NSCreateObjectFileImageFromFile', 'NSLinkModule',
    'NSLookupSymbolInModule',
    'CFBundleGetFunctionPointerForName',
    'CFBundleGetFunctionPointersForNames',
}
SOURCE_SUFFIXES = {
    '.zig', '.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.m', '.mm',
    '.swift', '.s', '.txt', '.md',
}


def fail(message):
    sys.exit(f'unverified: {message}')


def find_llvm_nm():
    found = shutil.which('llvm-nm')
    if found:
        return found
    if sys.platform == 'darwin':
        result = subprocess.run(['xcrun', '-f', 'llvm-nm'], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    fail('llvm-nm not found on PATH (macOS falls back to xcrun -f llvm-nm)')


def normalize_symbol(symbol):
    # Mach-O prefixes C symbols with one underscore; ELF may append a version.
    if '@' in symbol:
        symbol = symbol.split('@', 1)[0]
    if symbol.startswith('_'):
        candidate = symbol[1:]
        if candidate.startswith('mlx_') or candidate in DYNAMIC_LOADERS:
            return candidate
    return symbol


def check_input(path):
    if not path.exists():
        fail(f'missing input {path}')
    if path.is_dir():
        fail(f'directory input is not supported (pass compiled objects): {path}')
    if path.suffix.lower() in SOURCE_SUFFIXES:
        fail(f'source input is not supported (pass a compiled object): {path}')


def collect_symbols(llvm_nm, flags, path):
    result = subprocess.run(
        [llvm_nm, *flags, '--format=just-symbols', '--', str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        fail(f'llvm-nm failed on {path}: {result.stderr.strip()[-400:]}')
    symbols = set()
    for line in result.stdout.splitlines():
        text = line.strip()
        if not text or text.endswith(':'):
            continue  # archive member header such as `foo.o:`
        symbols.add(normalize_symbol(text))
    return symbols


def load_coverage_exports():
    if not COVERAGE_TSV.is_file():
        fail(f'cannot read export list {COVERAGE_TSV}')
    lines = COVERAGE_TSV.read_text().splitlines()
    if not lines:
        fail(f'empty export list {COVERAGE_TSV}')
    header = lines[0].split('\t')
    if 'symbol' not in header or 'quicksilver_export' not in header:
        fail(f'malformed export list header in {COVERAGE_TSV}')
    symbol_col = header.index('symbol')
    export_col = header.index('quicksilver_export')
    exports = set()
    for line in lines[1:]:
        if not line.strip():
            continue
        fields = line.split('\t')
        if len(fields) <= max(symbol_col, export_col):
            fail(f'malformed export list row in {COVERAGE_TSV}')
        if fields[export_col] == 'native':
            symbol = fields[symbol_col].strip()
            if not symbol.startswith('mlx_'):
                fail(f'non-mlx export row in {COVERAGE_TSV}: {symbol}')
            exports.add(symbol)
    if not exports:
        fail(f'empty native export list in {COVERAGE_TSV}')
    return exports


def load_lib_exports(llvm_nm, path):
    check_input(path)
    defined = collect_symbols(llvm_nm, ('--defined-only', '--extern-only'), path)
    exports = {s for s in defined if s.startswith('mlx_')}
    if not exports:
        fail(f'--exports-lib has no defined mlx_* symbols: {path}')
    return exports


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('binaries', nargs='+', type=Path, help='compiled objects, archives, libraries or executables')
parser.add_argument('--exports-lib', type=Path, help='compiled library whose defined mlx_* symbols form the allowlist')
args = parser.parse_args()

for binary in args.binaries:
    check_input(binary)
llvm_nm = find_llvm_nm()
exports = load_lib_exports(llvm_nm, args.exports_lib) if args.exports_lib else load_coverage_exports()

undefined = set()
for binary in args.binaries:
    undefined.update(collect_symbols(llvm_nm, ('--undefined-only', '--extern-only'), binary))

loaders = sorted(undefined & DYNAMIC_LOADERS)
if loaders:
    fail(f'dynamic symbol lookup is not allowed: {", ".join(loaders)}')

mlx_symbols = {s for s in undefined if s.startswith('mlx_')}
if not mlx_symbols:
    fail('no undefined mlx_* external symbols found (refusing vacuous pass)')

missing = sorted(mlx_symbols - exports)
for name in missing:
    print(f'missing native {name}', file=sys.stderr)
print(f'{len(mlx_symbols)-len(missing)}/{len(mlx_symbols)} mlx symbols exported')
sys.exit(bool(missing))
