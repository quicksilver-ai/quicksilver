"""Regression tests for scripts/abi/check-model.py (compiled-binary symbol check).

Compiles small consumer objects, archives, libraries and executables in a
temporary directory and checks their undefined and defined MLX-C symbols with
`llvm-nm --arch=all`. Every check passes `--exports-lib` pointing at a mock
Quicksilver library built here that exports a `qs_ext_*` marker and the
expected `mlx_*` symbols. Requires `zig`, `clang` (or `cc`), `lipo` and
`llvm-nm` (macOS resolves it through `xcrun -f llvm-nm`).
"""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / 'check-model.py'
PROVIDER_SOURCE = (
    'export fn qs_ext_test_marker() void {}\n'
    'export fn mlx_add(x: c_int) c_int { return x + 1; }\n'
    'export fn mlx_empty(x: c_int) c_int { return x; }\n'
    'export fn mlx_test_library_only(x: c_int) c_int { return x; }\n'
)


def run_check(*paths, args=(), env=None):
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(a) for a in args], *[str(p) for p in paths]],
        cwd=ROOT, env=full_env, capture_output=True, text=True, timeout=180,
    )


def find_c_compiler():
    for candidate in ('/usr/bin/clang', shutil.which('clang'), shutil.which('cc')):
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
    for candidate in ('/usr/bin/clang', shutil.which('cc'), shutil.which('clang')):
        if candidate and links(candidate):
            return candidate
    return None


def find_zig():
    zig = shutil.which('zig')
    if not zig:
        raise RuntimeError('zig not found on PATH')
    return zig


class CheckModelBinary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.class_tmp = Path(tmp.name)
        cls.zig = find_zig()
        cls.provider = cls.build_library('provider', PROVIDER_SOURCE, dynamic=True)

    @classmethod
    def build_library(cls, name, source, dynamic=True):
        src = cls.class_tmp / f'{name}.zig'
        src.write_text(source)
        lib = cls.class_tmp / (f'lib{name}.dylib' if dynamic else f'lib{name}.a')
        result = subprocess.run(
            [cls.zig, 'build-lib', str(src), '-dynamic' if dynamic else '-static',
             f'-femit-bin={lib}'],
            cwd=cls.class_tmp, capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f'cannot build {lib}: {result.stderr[-400:]}')
        return lib

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cc = find_c_compiler()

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

    def compile_c_obj(self, name, text, arch=None):
        src = self.write(name + '.c', text)
        obj = self.tmp / (name + '.o')
        cmd = [self.cc, '-c', str(src), '-o', str(obj)]
        if arch:
            cmd[1:1] = ['-arch', arch]
        result = subprocess.run(cmd, cwd=self.tmp, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return obj

    def check(self, *paths):
        return run_check(*paths, args=('--exports-lib', self.provider))

    def test_exports_lib_is_required(self):
        obj = self.compile_c_obj('require_lib', (
            'extern int mlx_add(int);\n'
            'int use(int x) { return mlx_add(x); }\n'
        ))
        result = run_check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('--exports-lib', result.stderr)
        self.assertNotIn('references exported', result.stdout)

    def test_unexported_symbols_rejected_in_zig_object(self):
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
        result = self.check(obj)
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
        result = self.check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('missing native mlx_unexported_c', result.stderr)
        self.assertIn('missing native mlx_unexported_c_fp', result.stderr)
        self.assertNotIn('missing native mlx_add', result.stderr)

    def test_exported_symbols_pass_and_print_tool_provenance(self):
        zig_obj = self.compile_zig_obj('ok_zig', (
            'extern "c" fn mlx_add(c_int) c_int;\n'
            'extern "c" fn mlx_empty(c_int) c_int;\n'
            'export fn use(x: c_int) c_int { return mlx_add(x) + mlx_empty(x); }\n'
        ))
        result = self.check(zig_obj)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('2/2 link-time mlx_* references exported', result.stdout)
        self.assertIn('runtime name lookups in other libraries are not checked', result.stdout)
        first_line = result.stdout.splitlines()[0]
        self.assertRegex(first_line, r'^llvm-nm: /\S+ \(.+\)$')

        c_obj = self.compile_c_obj('ok_c', (
            'extern int mlx_add(int);\n'
            'int use(int x) { return mlx_add(x); }\n'
        ))
        result = self.check(c_obj)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('1/1 link-time mlx_* references exported', result.stdout)

    def test_archive_members_are_checked(self):
        obj = self.compile_c_obj('member', (
            'extern int mlx_unexported_archive(int);\n'
            'int use(int x) { return mlx_unexported_archive(x); }\n'
        ))
        archive = self.tmp / 'libmember.a'
        ar = shutil.which('ar') or '/usr/bin/ar'
        result = subprocess.run([ar, 'rcs', str(archive), str(obj)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        check = self.check(archive)
        self.assertNotEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertIn('missing native mlx_unexported_archive', check.stderr)

    def test_universal_binary_non_host_slice_is_checked(self):
        # A fat file must be inspected in every architecture slice, not only
        # the host slice that llvm-nm prints by default.
        lipo = shutil.which('lipo') or '/usr/bin/lipo'
        if not Path(lipo).is_file():
            self.fail('lipo not found (required for universal binary test)')
        host = platform.machine()
        other = 'x86_64' if host != 'x86_64' else 'arm64'
        ok_src = 'extern int mlx_add(int);\nint use(int x) { return mlx_add(x); }\n'
        bad_src = (
            'extern int mlx_add(int);\n'
            'extern int mlx_unexported_fat(int);\n'
            'int use(int x) { return mlx_unexported_fat(x) + mlx_add(x); }\n'
        )
        host_ok = self.compile_c_obj('fat_host_ok', ok_src, arch=host)
        other_ok = self.compile_c_obj('fat_other_ok', ok_src, arch=other)
        good_fat = self.tmp / 'good_fat.o'
        result = subprocess.run(
            [lipo, '-create', str(host_ok), str(other_ok), '-output', str(good_fat)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        good_check = self.check(good_fat)
        self.assertEqual(good_check.returncode, 0, good_check.stdout + good_check.stderr)
        self.assertIn('1/1 link-time mlx_* references exported', good_check.stdout)

        other_bad = self.compile_c_obj('fat_other_bad', bad_src, arch=other)
        bad_fat = self.tmp / 'bad_fat.o'
        result = subprocess.run(
            [lipo, '-create', str(host_ok), str(other_bad), '-output', str(bad_fat)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        bad_check = self.check(bad_fat)
        self.assertNotEqual(bad_check.returncode, 0, bad_check.stdout + bad_check.stderr)
        self.assertIn('missing native mlx_unexported_fat', bad_check.stderr)
        self.assertNotIn('missing native mlx_add', bad_check.stderr)

    def test_consumer_defined_mlx_symbols_rejected(self):
        # A consumer that carries its own copy of MLX code defines mlx_* itself.
        obj = self.compile_c_obj('defines_mlx', (
            'int mlx_consumer_copy(int x) { return x + 1; }\n'
            'extern int mlx_add(int);\n'
            'int use(int x) { return mlx_consumer_copy(x) + mlx_add(x); }\n'
        ))
        result = self.check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('consumer defines mlx_* symbols', result.stderr)
        self.assertIn('mlx_consumer_copy', result.stderr)
        self.assertNotIn('missing native mlx_add', result.stderr)

        archive = self.tmp / 'libdefines.a'
        ar = shutil.which('ar') or '/usr/bin/ar'
        added = subprocess.run([ar, 'rcs', str(archive), str(obj)], capture_output=True, text=True)
        self.assertEqual(added.returncode, 0, added.stderr)
        archive_check = self.check(archive)
        self.assertNotEqual(archive_check.returncode, 0, archive_check.stdout + archive_check.stderr)
        self.assertIn('consumer defines mlx_* symbols', archive_check.stderr)
        self.assertIn('mlx_consumer_copy', archive_check.stderr)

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
        result = self.check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('dynamic symbol lookup', result.stderr)
        self.assertNotIn('references exported', result.stdout)

    def test_additional_dynamic_loaders_fail_closed(self):
        names = (
            'NSLookupAndBindSymbol',
            'NSLookupAndBindSymbolWithHint',
            'NSIsSymbolNameDefined',
            'NSIsSymbolNameDefinedWithHint',
            'NSIsSymbolNameDefinedInImage',
            'CFBundleGetDataPointerForName',
            'CFBundleGetDataPointersForNames',
            'dlopen_from',
            'dlopen_audited',
        )
        for name in names:
            with self.subTest(loader=name):
                obj = self.compile_c_obj(f'loader_{name}', (
                    'extern int mlx_add(int);\n'
                    f'extern void *{name}(void);\n'
                    f'int use(int x) {{ return {name}() != 0 && mlx_add(x) > 0; }}\n'
                ))
                result = self.check(obj)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('unverified:', result.stderr)
                self.assertIn('dynamic symbol lookup', result.stderr)
                self.assertIn(name, result.stderr)
                self.assertNotIn('references exported', result.stdout)

    def test_vacuous_binary_fails_closed(self):
        obj = self.compile_c_obj('empty_consumer', 'int use(int x) { return x + 1; }\n')
        result = self.check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('no undefined mlx_* external symbols', result.stderr)

    def test_each_input_must_reference_mlx_symbols(self):
        good = self.compile_c_obj('good_input', (
            'extern int mlx_add(int);\n'
            'int use(int x) { return mlx_add(x); }\n'
        ))
        unrelated = self.compile_c_obj('unrelated_input', 'int use(int x) { return x + 1; }\n')
        for order in ((good, unrelated), (unrelated, good)):
            with self.subTest(order=[p.name for p in order]):
                result = self.check(*order)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('unverified:', result.stderr)
                self.assertIn('no undefined mlx_* external symbols', result.stderr)
                self.assertIn('unrelated_input.o', result.stderr)
                self.assertNotIn('references exported', result.stdout)

    def test_source_and_invalid_inputs_fail_closed(self):
        zig_src = self.write('model.zig', 'export fn use() void { _ = mlx.mlx_add; }\n')
        c_src = self.write('model.c', 'extern int mlx_unexported_src(int);\nint use(void) { return mlx_unexported_src(1); }\n')
        missing = self.tmp / 'does_not_exist.o'
        for path in (zig_src, c_src, missing, self.tmp):
            result = self.check(path)
            self.assertNotEqual(result.returncode, 0, f'{path}: {result.stdout}{result.stderr}')
            self.assertIn('unverified:', result.stderr)
            self.assertNotIn('references exported', result.stdout)
        # A FIFO must fail closed immediately as non-regular instead of hanging llvm-nm.
        fifo = self.tmp / 'input.fifo'
        os.mkfifo(fifo)
        fifo_result = self.check(fifo)
        self.assertNotEqual(fifo_result.returncode, 0, fifo_result.stdout + fifo_result.stderr)
        self.assertIn('unverified:', fifo_result.stderr)
        self.assertIn('non-regular file', fifo_result.stderr)
        self.assertNotIn('references exported', fifo_result.stdout)

        # A file with a binary-like extension that is not an object also fails.
        junk = self.write('junk.o', 'not an object file\n')
        result = self.check(junk)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('llvm-nm failed', result.stderr)

    def test_exports_lib_allowlist(self):
        consumer_ok = self.compile_c_obj('consumer_lib_ok', (
            'extern int mlx_test_library_only(int);\n'
            'extern int mlx_add(int);\n'
            'int use(int x) { return mlx_test_library_only(x) + mlx_add(x); }\n'
        ))
        lib_check = self.check(consumer_ok)
        self.assertEqual(lib_check.returncode, 0, lib_check.stdout + lib_check.stderr)
        self.assertIn('2/2 link-time mlx_* references exported', lib_check.stdout)

        consumer_bad = self.compile_c_obj('consumer_lib_bad', (
            'extern int mlx_test_library_only(int);\n'
            'extern int mlx_unexported_op(int);\n'
            'int use(int x) { return mlx_test_library_only(x) + mlx_unexported_op(x); }\n'
        ))
        bad_check = self.check(consumer_bad)
        self.assertNotEqual(bad_check.returncode, 0, bad_check.stdout + bad_check.stderr)
        self.assertIn('missing native mlx_unexported_op', bad_check.stderr)
        self.assertNotIn('missing native mlx_test_library_only', bad_check.stderr)

        # A library with no mlx_* exports fails closed instead of allowing nothing.
        plain_lib = self.build_library('plain', 'export fn plain_fn(x: c_int) c_int { return x; }\n', dynamic=False)
        empty_check = run_check(consumer_ok, args=('--exports-lib', plain_lib))
        self.assertNotEqual(empty_check.returncode, 0, empty_check.stdout + empty_check.stderr)
        self.assertIn('unverified:', empty_check.stderr)

        # A stock MLX-like library defining mlx_* without a qs_ext_* marker is
        # not a Quicksilver library and must fail closed.
        nomarker = self.build_library(
            'nomarker',
            'export fn mlx_add(x: c_int) c_int { return x + 1; }\n',
            dynamic=True,
        )
        nomarker_check = run_check(consumer_ok, args=('--exports-lib', nomarker))
        self.assertNotEqual(nomarker_check.returncode, 0, nomarker_check.stdout + nomarker_check.stderr)
        self.assertIn('unverified:', nomarker_check.stderr)
        self.assertIn('qs_ext_', nomarker_check.stderr)
        self.assertNotIn('references exported', nomarker_check.stdout)

        # Universal --exports-lib must intersect exports across slices and require
        # a qs_ext_* marker in every slice.
        lipo = shutil.which('lipo') or '/usr/bin/lipo'
        if not Path(lipo).is_file():
            self.fail('lipo not found (required for universal --exports-lib test)')
        arm_src = self.write('prov_arm.c', (
            'void qs_ext_test_marker(void) {}\n'
            'int mlx_add(int x) { return x + 1; }\n'
            'int mlx_only_one_slice(int x) { return x; }\n'
        ))
        x86_src = self.write('prov_x86.c', (
            'void qs_ext_test_marker(void) {}\n'
            'int mlx_add(int x) { return x + 1; }\n'
        ))
        arm_lib = self.tmp / 'prov_arm.dylib'
        x86_lib = self.tmp / 'prov_x86.dylib'
        fat_lib = self.tmp / 'prov_fat.dylib'
        for arch, src, out in (('arm64', arm_src, arm_lib), ('x86_64', x86_src, x86_lib)):
            res = subprocess.run([self.cc, '-arch', arch, '-dynamiclib', str(src), '-o', str(out)],
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
        res = subprocess.run([lipo, '-create', str(arm_lib), str(x86_lib), '-output', str(fat_lib)],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        one_slice_consumer = self.compile_c_obj('one_slice_consumer', (
            'extern int mlx_only_one_slice(int);\n'
            'int use(int x) { return mlx_only_one_slice(x); }\n'
        ))
        fat_check = run_check(one_slice_consumer, args=('--exports-lib', fat_lib))
        self.assertNotEqual(fat_check.returncode, 0, fat_check.stdout + fat_check.stderr)
        self.assertIn('missing native mlx_only_one_slice', fat_check.stderr)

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
        check = self.check(exe)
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
        result = self.check(obj)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('unverified:', result.stderr)
        self.assertIn('dynamic symbol lookup', result.stderr)
        self.assertIn('NSLookupSymbolInImage', result.stderr)
        self.assertNotIn('references exported', result.stdout)

    def test_macos_ignores_spoofed_llvm_nm_on_path(self):
        if sys.platform != 'darwin':
            self.fail('xcrun -f llvm-nm resolution is macOS-only; run this suite on macOS')
        fakebin = self.tmp / 'fakebin'
        fakebin.mkdir()
        fake_nm = fakebin / 'llvm-nm'
        fake_nm.write_text(
            '#!/bin/sh\n'
            'if [ "$1" = "--version" ]; then echo "llvm-nm fake"; exit 0; fi\n'
            'echo _mlx_add\n'
        )
        fake_nm.chmod(0o755)
        fake_xcrun = fakebin / 'xcrun'
        fake_xcrun.write_text(f'#!/bin/sh\necho {fake_nm}\n')
        fake_xcrun.chmod(0o755)
        obj = self.compile_c_obj('spoof_consumer', (
            'extern int mlx_add(int);\n'
            'extern int mlx_unexported_spoof(int);\n'
            'int use(int x) { return mlx_add(x) + mlx_unexported_spoof(x); }\n'
        ))
        result = run_check(
            obj, args=('--exports-lib', self.provider),
            env={'PATH': f'{fakebin}:{os.environ.get("PATH", "")}'},
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('missing native mlx_unexported_spoof', result.stderr)
        first_line = result.stdout.splitlines()[0]
        self.assertTrue(first_line.startswith('llvm-nm: /'), first_line)
        self.assertNotIn('fake', first_line)
        self.assertRegex(first_line, r'^llvm-nm: /\S+ \(.+\)$')

        # Even if xcrun fails (e.g. broken DEVELOPER_DIR), macOS must fail closed
        # rather than falling back to the spoofed llvm-nm on PATH.
        broken_xcrun = run_check(
            obj, args=('--exports-lib', self.provider),
            env={
                'PATH': f'{fakebin}:{os.environ.get("PATH", "")}',
                'DEVELOPER_DIR': str(self.tmp / 'no_such_developer_dir'),
            },
        )
        self.assertNotEqual(broken_xcrun.returncode, 0, broken_xcrun.stdout + broken_xcrun.stderr)
        self.assertIn('unverified:', broken_xcrun.stderr)
        self.assertIn('/usr/bin/xcrun', broken_xcrun.stderr)
        self.assertNotIn('references exported', broken_xcrun.stdout)

    def test_print_exports_single_reader(self):
        result = run_check(args=('--print-exports', '--exports-lib', self.provider))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ['mlx_add', 'mlx_empty', 'mlx_test_library_only'],
        )
        self.assertRegex(result.stderr.splitlines()[0], r'^llvm-nm: /\S+ \(.+\)$')

        nomarker = self.build_library(
            'nomarker_print',
            'export fn mlx_add(x: c_int) c_int { return x + 1; }\n',
            dynamic=True,
        )
        bad = run_check(args=('--print-exports', '--exports-lib', nomarker))
        self.assertNotEqual(bad.returncode, 0, bad.stdout + bad.stderr)
        self.assertIn('unverified:', bad.stderr)
        self.assertIn('qs_ext_', bad.stderr)
        self.assertEqual(bad.stdout.strip(), '')

        obj = self.compile_c_obj('extra_for_print', 'extern int mlx_add(int); int f(int x){return mlx_add(x);}\n')
        extra = run_check(obj, args=('--print-exports', '--exports-lib', self.provider))
        self.assertEqual(extra.returncode, 2, extra.stdout + extra.stderr)

        abi_script = (ROOT / 'scripts' / 'check-mlx-abi.sh').read_text()
        self.assertIn('check-model.py --print-exports --exports-lib', abi_script)
        self.assertNotIn('nm -gU', abi_script)


if __name__ == '__main__':
    unittest.main()
