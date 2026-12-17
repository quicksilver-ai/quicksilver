"""Regression tests for scripts/abi/check-model.py (compiled-binary symbol check).

Compiles small consumer objects, archives and libraries in a temporary directory
and checks their undefined MLX-C symbols with llvm-nm. Requires `zig`, `clang`
(or `cc`) and `llvm-nm` (macOS resolves it through xcrun).
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / 'check-model.py'


def run_check(*paths, args=(), env=None):
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(a) for a in args], *[str(p) for p in paths]],
        cwd=ROOT, env=full_env, capture_output=True, text=True, timeout=180,
    )


def find_c_compiler():
    for candidate in (shutil.which('clang'), shutil.which('cc'), '/usr/bin/clang'):
        if candidate:
            return candidate
    raise RuntimeError('no clang/cc compiler found')


def links(candidate):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'main.c'
        out = Path(tmp) / 'main'
        src.write_text('int main(void) { return 0; }\n')
        result = subprocess.run(
            [candidate, str(src), '-o', str(out)], capture_output=True, text=True,
        )
        return result.returncode == 0 and out.is_file()


def find_linking_cc():
    for candidate in (shutil.which('cc'), shutil.which('clang'), '/usr/bin/clang'):
        if candidate and links(candidate):
            return candidate
    return None


class CheckModelBinary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cc = find_c_compiler()
        self.zig = shutil.which('zig') or 'zig'

    def write(self, name, text):
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def compile_zig_obj(self, name, text):
        src = self.write(name + '.zig', text)
        obj = self.tmp / (name + '.o')
        result = subprocess.run(
            [self.zig, 'build-obj', str(src), f'-femit-bin={obj}'],
            cwd=self.tmp, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return obj

    def compile_c_obj(self, name, text):
        src = self.write(name + '.c', text)
        obj = self.tmp / (name + '.o')
        result = subprocess.run(
            [self.cc, '-c', str(src), '-o', str(obj)],
            cwd=self.tmp, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return obj

    def test_unexported_symbols_rejected_in_zig_object(self):
        # Direct, quoted, @extern, struct-field fn pointer and module path forms
        # all resolve to undefined symbols in a compiled object, so aliasing or
        # naming tricks cannot hide them from the symbol table.
        obj = self.compile_zig_obj('bad_zig', (
            'const c = struct {\n'
            '    extern "c" fn @"mlx_unexported_quoted"(c_int) c_int;\n'
            '};\n'
            'extern "c" fn mlx_unexported_direct(c_int) c_int;\n'
            'extern "c" fn mlx_unexported_field(c_int) c_int;\n'
            'extern "c" fn mlx_add(c_int) c_int;\n'
            'const via_extern = @extern(*const fn (c_int) callconv(.c) c_int, .{ .name = "mlx_unexported_extern" });\n'
            'const V = extern struct { f: *const fn (c_int) callconv(.c) c_int };\n'
            'export fn use(v: *const V, x: c_int) c_int {\n'
            '    return c.@"mlx_unexported_quoted"(x) + mlx_unexported_direct(x) + via_extern(x) + v.f(x) + mlx_add(x);\n'
            '}\n'
            'export const table: *const V = &.{ .f = mlx_unexported_field };\n'
        ))
        result = run_check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        for name in (
            'mlx_unexported_quoted',
            'mlx_unexported_direct',
            'mlx_unexported_extern',
            'mlx_unexported_field',
        ):
            self.assertIn(f'missing native {name}', result.stderr)
        self.assertNotIn('mlx_add', result.stderr)

    def test_unexported_symbols_rejected_in_c_object(self):
        # Includes a C function pointer to an unexported symbol.
        obj = self.compile_c_obj('bad_c', (
            'extern int mlx_unexported_c(int);\n'
            'extern int mlx_unexported_c_fp(int);\n'
            'extern int mlx_add(int);\n'
            'typedef int (*fn_t)(int);\n'
            'int use(int (*f)(int), int x) {\n'
            '    fn_t g = mlx_unexported_c_fp;\n'
            '    return f(x) + g(x) + mlx_unexported_c(x) + mlx_add(x);\n'
            '}\n'
        ))
        result = run_check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('missing native mlx_unexported_c', result.stderr)
        self.assertIn('missing native mlx_unexported_c_fp', result.stderr)
        self.assertNotIn('missing native mlx_add', result.stderr)

    def test_exported_symbols_pass(self):
        zig_obj = self.compile_zig_obj('ok_zig', (
            'extern "c" fn mlx_add(c_int) c_int;\n'
            'extern "c" fn mlx_empty(c_int) c_int;\n'
            'export fn use(x: c_int) c_int { return mlx_add(x) + mlx_empty(x); }\n'
        ))
        result = run_check(zig_obj)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('2/2 mlx symbols exported', result.stdout)

        c_obj = self.compile_c_obj('ok_c', (
            'extern int mlx_add(int);\n'
            'int use(int x) { return mlx_add(x); }\n'
        ))
        result = run_check(c_obj)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('1/1 mlx symbols exported', result.stdout)

    def test_archive_members_are_checked(self):
        obj = self.compile_c_obj('member', (
            'extern int mlx_unexported_archive(int);\n'
            'int use(int x) { return mlx_unexported_archive(x); }\n'
        ))
        archive = self.tmp / 'libmember.a'
        ar = shutil.which('ar') or '/usr/bin/ar'
        result = subprocess.run([ar, 'rcs', str(archive), str(obj)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        check = run_check(archive)
        self.assertNotEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertIn('missing native mlx_unexported_archive', check.stderr)

    def test_dynamic_loader_fails_closed(self):
        obj = self.compile_c_obj('loader', (
            'extern void *dlopen(const char *, int);\n'
            'extern void *dlsym(void *, const char *);\n'
            'extern int mlx_add(int);\n'
            'int use(int x) {\n'
            '    void *h = dlopen("libquicksilver.dylib", 0);\n'
            '    return dlsym(h, "mlx_add") != 0 && mlx_add(x) > 0;\n'
            '}\n'
        ))
        result = run_check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('dynamic symbol lookup', result.stderr)
        self.assertNotIn('mlx symbols exported', result.stdout)

    def test_vacuous_binary_fails_closed(self):
        obj = self.compile_c_obj('empty_consumer', 'int use(int x) { return x + 1; }\n')
        result = run_check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('no undefined mlx_* external symbols', result.stderr)

    def test_source_and_invalid_inputs_fail_closed(self):
        zig_src = self.write('model.zig', 'export fn use() void { _ = mlx.mlx_add; }\n')
        c_src = self.write('model.c', 'extern int mlx_unexported_src(int);\nint use(void) { return mlx_unexported_src(1); }\n')
        missing = self.tmp / 'does_not_exist.o'
        for path in (zig_src, c_src, missing, self.tmp):
            result = run_check(path)
            self.assertNotEqual(result.returncode, 0, f'{path}: {result.stdout}{result.stderr}')
            self.assertIn('unverified:', result.stderr)
            self.assertNotIn('mlx symbols exported', result.stdout)
        # A file with a binary-like extension that is not an object also fails.
        junk = self.write('junk.o', 'not an object file\n')
        result = run_check(junk)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('llvm-nm failed', result.stderr)

    def test_exports_lib_allowlist(self):
        provider_src = self.write('provider.zig', (
            'export fn mlx_test_library_only(x: c_int) c_int { return x; }\n'
            'export fn mlx_add(x: c_int) c_int { return x + 1; }\n'
        ))
        provider = self.tmp / 'libprovider.dylib'
        result = subprocess.run(
            [self.zig, 'build-lib', str(provider_src), '-dynamic', f'-femit-bin={provider}'],
            cwd=self.tmp, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        consumer_ok = self.compile_c_obj('consumer_lib_ok', (
            'extern int mlx_test_library_only(int);\n'
            'extern int mlx_add(int);\n'
            'int use(int x) { return mlx_test_library_only(x) + mlx_add(x); }\n'
        ))
        # Library-only symbol is not in the default coverage allowlist.
        default_check = run_check(consumer_ok)
        self.assertNotEqual(default_check.returncode, 0, default_check.stdout + default_check.stderr)
        self.assertIn('missing native mlx_test_library_only', default_check.stderr)
        lib_check = run_check(consumer_ok, args=('--exports-lib', provider))
        self.assertEqual(lib_check.returncode, 0, lib_check.stdout + lib_check.stderr)
        self.assertIn('2/2 mlx symbols exported', lib_check.stdout)

        consumer_bad = self.compile_c_obj('consumer_lib_bad', (
            'extern int mlx_test_library_only(int);\n'
            'extern int mlx_unexported_op(int);\n'
            'int use(int x) { return mlx_test_library_only(x) + mlx_unexported_op(x); }\n'
        ))
        bad_check = run_check(consumer_bad, args=('--exports-lib', provider))
        self.assertNotEqual(bad_check.returncode, 0, bad_check.stdout + bad_check.stderr)
        self.assertIn('missing native mlx_unexported_op', bad_check.stderr)
        self.assertNotIn('missing native mlx_test_library_only', bad_check.stderr)

        # A library with no mlx_* exports fails closed instead of allowing nothing.
        plain_src = self.write('plain.c', 'int plain_fn(int x) { return x; }\n')
        plain_lib = self.tmp / 'libplain.a'
        result = subprocess.run(
            [self.zig, 'build-lib', str(plain_src), '-static', f'-femit-bin={plain_lib}'],
            cwd=self.tmp, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        empty_check = run_check(consumer_ok, args=('--exports-lib', plain_lib))
        self.assertNotEqual(empty_check.returncode, 0, empty_check.stdout + empty_check.stderr)
        self.assertIn('unverified:', empty_check.stderr)

    def test_executable_is_checked(self):
        linker = find_linking_cc()
        if not linker:
            self.fail('no C compiler can link executables')
        src = self.write('main.c', (
            'extern int mlx_unexported_exe(int);\n'
            'int main(void) { return mlx_unexported_exe(1); }\n'
        ))
        exe = self.tmp / 'consumer'
        result = subprocess.run(
            [linker, str(src), '-o', str(exe), '-Wl,-undefined,dynamic_lookup'],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            self.fail(f'cannot link executable with dynamic lookup: {result.stderr[-200:]}')
        check = run_check(exe)
        self.assertNotEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertIn('missing native mlx_unexported_exe', check.stderr)

    def test_macos_dyld_lookup_fails_closed(self):
        # NSLookupSymbolInImage from <mach-o/dyld.h> (declared directly so the
        # object compiles with any C compiler) resolves symbols by name like
        # dlsym and must fail closed alongside an exported mlx_* call.
        obj = self.compile_c_obj('ns_lookup', (
            'extern int mlx_add(int);\n'
            'extern void *NSLookupSymbolInImage(const void *, const char *, unsigned int);\n'
            'int use(const void *image, int x) {\n'
            '    return NSLookupSymbolInImage(image, "_mlx_add", 0) != 0 && mlx_add(x) > 0;\n'
            '}\n'
        ))
        result = run_check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('dynamic symbol lookup', result.stderr)
        self.assertIn('NSLookupSymbolInImage', result.stderr)
        self.assertNotIn('mlx symbols exported', result.stdout)


if __name__ == '__main__':
    unittest.main()
