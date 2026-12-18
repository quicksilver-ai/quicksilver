"""Check a compiled model binary for MLX-C symbols Quicksilver does not export.

The check runs `llvm-nm --arch=all` over compiled objects, archives, libraries
or executables and collects their undefined and defined external symbols across
every architecture slice. Every `mlx_*` symbol a binary references at link time
must be in the native export list of the built Quicksilver library passed with
`--exports-lib <path>`. The library must define a `qs_ext_*` marker symbol so
a stock MLX library cannot be passed as the allowlist. Each input must
reference at least one `mlx_*` symbol, and no input may define an external
`mlx_*` symbol itself (a copy of MLX code in the consumer is not a call into
Quicksilver). Dynamic-loader symbols (`dlopen`, `dlsym`, `dlvsym` and the macOS
`dyld`/`CFBundle` lookup entrypoints) fail closed because they resolve symbols
by name at runtime. This check covers link-time `mlx_*` references only:
runtime name lookups performed inside other libraries are not checked. Missing
tools, missing inputs, source files, unreadable objects, and binaries with no
`mlx_*` symbols also fail closed as `unverified`.
"""
from pathlib import Path
import argparse
import re
import shutil
import stat
import subprocess
import sys

DYNAMIC_LOADERS = {
    'dlopen', 'dlsym', 'dlvsym', 'dlopen_preflight', 'dlopen_from',
    'dlopen_audited', '__libc_dlsym', '__libc_dlopen_mode',
    '_dyld_lookup_and_bind', '_dyld_lookup_and_bind_with_hint',
    '_dyld_lookup_and_bind_fully',
    'NSAddImage', 'NSLookupSymbolInImage', 'NSAddressOfSymbol',
    'NSCreateObjectFileImageFromFile', 'NSLinkModule',
    'NSLookupSymbolInModule',
    'NSLookupAndBindSymbol', 'NSLookupAndBindSymbolWithHint',
    'NSIsSymbolNameDefined', 'NSIsSymbolNameDefinedWithHint',
    'NSIsSymbolNameDefinedInImage',
    'CFBundleGetFunctionPointerForName',
    'CFBundleGetFunctionPointersForNames',
    'CFBundleGetDataPointerForName', 'CFBundleGetDataPointersForNames',
}
SOURCE_SUFFIXES = {
    '.zig', '.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.m', '.mm',
    '.swift', '.s', '.txt', '.md',
}
UNDEFINED_FLAGS = ('--undefined-only', '--extern-only', '--arch=all')
DEFINED_FLAGS = ('--defined-only', '--extern-only', '--arch=all')


def fail(message):
    sys.exit(f'unverified: {message}')


def find_llvm_nm():
    # On macOS resolve strictly through /usr/bin/xcrun so neither a spoofed
    # llvm-nm/xcrun earlier on PATH nor a failing xcrun (e.g. invalid
    # DEVELOPER_DIR) can fall back to an untrusted tool on PATH.
    if sys.platform == 'darwin':
        xcrun = '/usr/bin/xcrun'
        if not Path(xcrun).is_file():
            fail('/usr/bin/xcrun not found on macOS')
        try:
            result = subprocess.run([xcrun, '-f', 'llvm-nm'], capture_output=True, text=True)
        except OSError as exc:
            fail(f'/usr/bin/xcrun -f llvm-nm failed: {exc}')
        if result.returncode != 0:
            fail(f'/usr/bin/xcrun -f llvm-nm failed: {result.stderr.strip()[-400:]}')
        candidate = result.stdout.strip()
        if not candidate or not Path(candidate).is_file():
            fail(f'/usr/bin/xcrun -f llvm-nm returned missing tool: {candidate!r}')
        return candidate
    found = shutil.which('llvm-nm')
    if found:
        return found
    fail('llvm-nm not found on PATH')


def llvm_nm_version(llvm_nm):
    result = subprocess.run([llvm_nm, '--version'], capture_output=True, text=True)
    if result.returncode != 0:
        fail(f'llvm-nm --version failed for {llvm_nm}: {result.stderr.strip()[-400:]}')
    lines = result.stdout.strip().splitlines()
    if not lines:
        fail(f'llvm-nm --version produced no output for {llvm_nm}')
    return lines[0].strip()


def normalize_symbol(symbol):
    # Mach-O prefixes C symbols with one underscore; ELF may append a version.
    if '@' in symbol:
        symbol = symbol.split('@', 1)[0]
    if symbol.startswith('_'):
        candidate = symbol[1:]
        if candidate.startswith(('mlx_', 'qs_ext_')) or candidate in DYNAMIC_LOADERS:
            return candidate
    return symbol


def check_input(path):
    try:
        st = path.stat()
    except OSError:
        fail(f'missing input {path}')
    if stat.S_ISDIR(st.st_mode):
        fail(f'directory input is not supported (pass compiled objects): {path}')
    if not stat.S_ISREG(st.st_mode):
        fail(f'non-regular file input is not supported: {path}')
    if path.suffix.lower() in SOURCE_SUFFIXES:
        fail(f'source input is not supported (pass a compiled object): {path}')


ARCH_HEADER_RE = re.compile(r'\(for architecture ([^)]+)\):$')


def collect_symbols_by_arch(llvm_nm, flags, path):
    result = subprocess.run(
        [llvm_nm, *flags, '--format=just-symbols', '--', str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        fail(f'llvm-nm failed on {path}: {result.stderr.strip()[-400:]}')
    slices = {}
    current_arch = None
    for line in result.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        if text.endswith(':'):
            match = ARCH_HEADER_RE.search(text)
            if match:
                current_arch = match.group(1)
                slices.setdefault(current_arch, set())
            continue  # archive member or fat-slice header such as `foo.o:`
        key = current_arch if current_arch is not None else 'default'
        slices.setdefault(key, set()).add(normalize_symbol(text))
    return slices


def collect_symbols(llvm_nm, flags, path):
    slices = collect_symbols_by_arch(llvm_nm, flags, path)
    symbols = set()
    for slice_syms in slices.values():
        symbols.update(slice_syms)
    return symbols


def load_lib_exports(llvm_nm, path):
    check_input(path)
    slices = collect_symbols_by_arch(llvm_nm, DEFINED_FLAGS, path)
    if not slices:
        fail(f'--exports-lib has no defined symbols: {path}')
    exports = None
    for arch, defined in slices.items():
        if not any(s.startswith('qs_ext_') for s in defined):
            fail(f'--exports-lib slice {arch} has no qs_ext_* Quicksilver marker symbol: {path}')
        slice_mlx = {s for s in defined if s.startswith('mlx_')}
        exports = slice_mlx if exports is None else (exports & slice_mlx)
    if not exports:
        fail(f'--exports-lib has no defined mlx_* symbols across all slices: {path}')
    return exports


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('binaries', nargs='*', type=Path, help='compiled objects, archives, libraries or executables')
parser.add_argument('--exports-lib', type=Path, required=True,
                    help='compiled Quicksilver library whose defined mlx_* symbols form the allowlist')
parser.add_argument('--print-exports', action='store_true',
                    help='print the sorted exported mlx_* symbols of --exports-lib (one per line) and exit')
args = parser.parse_args()

if args.print_exports:
    if args.binaries:
        parser.error('--print-exports does not accept positional binaries')
    llvm_nm = find_llvm_nm()
    version_line = llvm_nm_version(llvm_nm)
    print(f'llvm-nm: {llvm_nm} ({version_line})', file=sys.stderr)
    exports = load_lib_exports(llvm_nm, args.exports_lib)
    for name in sorted(exports):
        print(name)
    sys.exit(0)

if not args.binaries:
    parser.error('the following arguments are required: binaries')

for binary in args.binaries:
    check_input(binary)
llvm_nm = find_llvm_nm()
version_line = llvm_nm_version(llvm_nm)
print(f'llvm-nm: {llvm_nm} ({version_line})')
exports = load_lib_exports(llvm_nm, args.exports_lib)

undefined = set()
mlx_symbols = set()
for binary in args.binaries:
    defined = collect_symbols(llvm_nm, DEFINED_FLAGS, binary)
    consumer_defined = sorted(s for s in defined if s.startswith('mlx_'))
    if consumer_defined:
        fail(f'consumer defines mlx_* symbols instead of calling Quicksilver: '
             f'{", ".join(consumer_defined)} in {binary}')
    input_undefined = collect_symbols(llvm_nm, UNDEFINED_FLAGS, binary)
    input_mlx = {s for s in input_undefined if s.startswith('mlx_')}
    if not input_mlx:
        fail(f'no undefined mlx_* external symbols in {binary} (refusing vacuous pass)')
    undefined.update(input_undefined)
    mlx_symbols.update(input_mlx)

loaders = sorted(undefined & DYNAMIC_LOADERS)
if loaders:
    fail(f'dynamic symbol lookup is not allowed: {", ".join(loaders)}')

missing = sorted(mlx_symbols - exports)
for name in missing:
    print(f'missing native {name}', file=sys.stderr)
print(f'{len(mlx_symbols)-len(missing)}/{len(mlx_symbols)} link-time mlx_* references exported '
      f'(runtime name lookups in other libraries are not checked)')
sys.exit(bool(missing))
