"""Headless unit tests for Quicksilver Python C ABI bindings."""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import quicksilver as qs

_REPO_ROOT = Path(__file__).resolve().parents[3]
_INCLUDE_DIR = _REPO_ROOT / "include"


def _probe_c_header_facts() -> dict[str, object]:
    """Compile a tiny C program against `include/quicksilver.h` so Python ABI assertions
    verify directly against the single C header owner (no hand-copied literals)."""
    probe_c = textwrap.dedent(
        """
        #include <stddef.h>
        #include <stdio.h>
        #include "quicksilver.h"

        int main(void) {
            printf("{\\n");
            printf("  \\"QUICKSILVER_VERSION_MAJOR\\": %d,\\n", QUICKSILVER_VERSION_MAJOR);
            printf("  \\"QUICKSILVER_VERSION_MINOR\\": %d,\\n", QUICKSILVER_VERSION_MINOR);
            printf("  \\"QUICKSILVER_VERSION_PATCH\\": %d,\\n", QUICKSILVER_VERSION_PATCH);
            printf("  \\"QUICKSILVER_ABI_VERSION\\": %u,\\n", (unsigned)QUICKSILVER_ABI_VERSION);
            printf("  \\"QUICKSILVER_VERSION_STRING\\": \\"%s\\",\\n", QUICKSILVER_VERSION_STRING);
            printf("  \\"QS_PLUGIN_ABI_VERSION\\": %u,\\n", (unsigned)QS_PLUGIN_ABI_VERSION);
            printf("  \\"QS_BACKEND_MASK_METAL\\": %u,\\n", (unsigned)QS_BACKEND_MASK_METAL);
            printf("  \\"QS_BACKEND_MASK_CUDA\\": %u,\\n", (unsigned)QS_BACKEND_MASK_CUDA);
            printf("  \\"QS_BACKEND_MASK_HIP\\": %u,\\n", (unsigned)QS_BACKEND_MASK_HIP);
            printf("  \\"QS_BACKEND_MASK_RDNA4\\": %u,\\n", (unsigned)QS_BACKEND_MASK_RDNA4);
            printf("  \\"QS_BACKEND_MASK_ALL\\": %u,\\n", (unsigned)QS_BACKEND_MASK_ALL);
            printf("  \\"QS_OP_FLAG_DETERMINISTIC\\": %u,\\n", (unsigned)QS_OP_FLAG_DETERMINISTIC);
            printf("  \\"QS_OP_FLAG_INPLACE\\": %u,\\n", (unsigned)QS_OP_FLAG_INPLACE);
            printf("  \\"QS_OP_FLAG_REPLAYABLE\\": %u,\\n", (unsigned)QS_OP_FLAG_REPLAYABLE);
            printf("  \\"sizeof_QsTensorView\\": %zu,\\n", sizeof(QsTensorView));
            printf("  \\"sizeof_QsOpContext\\": %zu,\\n", sizeof(QsOpContext));
            printf("  \\"sizeof_QsOpDesc\\": %zu,\\n", sizeof(QsOpDesc));
            printf("  \\"BackendKind\\": {\\"METAL\\": %d, \\"CUDA\\": %d, \\"HIP\\": %d, \\"RDNA4_HSA\\": %d},\\n",
                (int)QS_BACKEND_METAL, (int)QS_BACKEND_CUDA, (int)QS_BACKEND_HIP, (int)QS_BACKEND_RDNA4_HSA);
            printf("  \\"DType\\": {\\"BOOL\\": %d, \\"UINT8\\": %d, \\"UINT16\\": %d, \\"UINT32\\": %d, \\"UINT64\\": %d, "
                   "\\"INT8\\": %d, \\"INT16\\": %d, \\"INT32\\": %d, \\"INT64\\": %d, "
                   "\\"FLOAT16\\": %d, \\"FLOAT32\\": %d, \\"BFLOAT16\\": %d}\\n",
                (int)QS_DTYPE_BOOL, (int)QS_DTYPE_UINT8, (int)QS_DTYPE_UINT16, (int)QS_DTYPE_UINT32, (int)QS_DTYPE_UINT64,
                (int)QS_DTYPE_INT8, (int)QS_DTYPE_INT16, (int)QS_DTYPE_INT32, (int)QS_DTYPE_INT64,
                (int)QS_DTYPE_FLOAT16, (int)QS_DTYPE_FLOAT32, (int)QS_DTYPE_BFLOAT16);
            printf("}\\n");
            return 0;
        }
        """
    )
    with tempfile.TemporaryDirectory(prefix="qs-py-abi-probe-") as td:
        src = Path(td) / "probe.c"
        exe = Path(td) / "probe"
        src.write_text(probe_c, encoding="utf-8")
        cc = os.environ.get("CC", "cc")
        comp = subprocess.run(
            [cc, "-std=c11", f"-I{_INCLUDE_DIR}", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"failed to compile header probe: {comp.stderr}")
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        if run.returncode != 0:
            raise RuntimeError(f"header probe exited {run.returncode}: {run.stderr}")
        return json.loads(run.stdout)


_HEADER_FACTS: dict[str, object] | None = None
_TEST_OPS_LIB_DIR: tempfile.TemporaryDirectory[str] | None = None
_TEST_OPS_LIB_PATH: str | None = None


def _get_test_ops_lib_path() -> str:
    """Compile a tiny C shared library providing real image-backed `QsOpInvokeFn` callbacks
    so Python binding tests satisfy `#896` `acceptCode` verification."""
    global _TEST_OPS_LIB_DIR, _TEST_OPS_LIB_PATH
    if _TEST_OPS_LIB_PATH is not None:
        return _TEST_OPS_LIB_PATH
    c_src = textwrap.dedent(
        """
        #include <pthread.h>
        #include <stdint.h>
        #include <stdlib.h>
        #include "quicksilver_ext.h"

        typedef struct {
            int count;
            int backend_kind;
        } CountState;

        typedef struct {
            pthread_mutex_t mu;
            pthread_cond_t cv;
            int entered;
            int release;
            int worker_rc;
            int (*invoke_op_fn)(const char*, QsOpContext*);
        } BusyHolderState;

        void* qs_py_test_busy_new(void* invoke_op_fn) {
            BusyHolderState* st = (BusyHolderState*)calloc(1, sizeof(BusyHolderState));
            if (!st) return NULL;
            pthread_mutex_init(&st->mu, NULL);
            pthread_cond_init(&st->cv, NULL);
            st->invoke_op_fn = (int (*)(const char*, QsOpContext*))invoke_op_fn;
            return st;
        }

        void qs_py_test_busy_wait_entered(void* ud) {
            BusyHolderState* st = (BusyHolderState*)ud;
            pthread_mutex_lock(&st->mu);
            while (!st->entered) pthread_cond_wait(&st->cv, &st->mu);
            pthread_mutex_unlock(&st->mu);
        }

        void qs_py_test_busy_release(void* ud) {
            BusyHolderState* st = (BusyHolderState*)ud;
            pthread_mutex_lock(&st->mu);
            st->release = 1;
            pthread_cond_broadcast(&st->cv);
            pthread_mutex_unlock(&st->mu);
        }

        void qs_py_test_busy_free(void* ud) {
            BusyHolderState* st = (BusyHolderState*)ud;
            if (!st) return;
            pthread_mutex_destroy(&st->mu);
            pthread_cond_destroy(&st->cv);
            free(st);
        }

        int qs_py_test_noop(QsOpContext* ctx, void* ud) {
            (void)ctx; (void)ud;
            return 0;
        }

        int qs_py_test_count(QsOpContext* ctx, void* ud) {
            if (ud) {
                CountState* st = (CountState*)ud;
                st->count += 1;
                st->backend_kind = ctx ? ctx->backend_kind : -1;
            }
            return 0;
        }

        int qs_py_test_busy_holder(QsOpContext* ctx, void* ud) {
            BusyHolderState* st = (BusyHolderState*)ud;
            if (!st) return -1;
            pthread_mutex_lock(&st->mu);
            st->entered = 1;
            pthread_cond_broadcast(&st->cv);
            while (!st->release) {
                pthread_cond_wait(&st->cv, &st->mu);
            }
            pthread_mutex_unlock(&st->mu);
            if (st->invoke_op_fn) {
                st->worker_rc = st->invoke_op_fn("py.test.busy_worker", ctx);
            }
            return st->worker_rc;
        }
        """
    )
    _TEST_OPS_LIB_DIR = tempfile.TemporaryDirectory(prefix="qs-py-test-ops-")
    td = Path(_TEST_OPS_LIB_DIR.name)
    src = td / "test_ops.c"
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out = td / f"libqs_py_test_ops{ext}"
    src.write_text(c_src, encoding="utf-8")
    cc = os.environ.get("CC", "cc")
    comp = subprocess.run(
        [cc, "-shared", "-fPIC", "-O2", "-pthread", f"-I{_INCLUDE_DIR}", str(src), "-o", str(out)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"failed to compile test ops helper library: {comp.stderr}")
    _TEST_OPS_LIB_PATH = str(out)
    return _TEST_OPS_LIB_PATH


def _c_invoke_fn(symbol: str = "qs_py_test_noop") -> qs.OpInvokeFn:
    lib = ctypes.CDLL(_get_test_ops_lib_path())
    addr = ctypes.cast(getattr(lib, symbol), ctypes.c_void_p).value
    return qs.OpInvokeFn(addr)


def _get_header_facts() -> dict[str, object]:
    global _HEADER_FACTS
    if _HEADER_FACTS is None:
        _HEADER_FACTS = _probe_c_header_facts()
    return _HEADER_FACTS


def _run_isolated(case: unittest.TestCase, body: str) -> None:
    """Run a lifecycle test in a fresh Python process so `qs.shutdown()` (permanent Closed, 7b)
    cannot affect sibling tests and no test-only reset symbol is needed in `libquicksilver`."""
    script = (
        "import ctypes, gc, os, sys, threading, time\n"
        "import quicksilver as qs\n"
        "qs.load_lib()\n"
        f"_OPS_LIB = ctypes.CDLL({_get_test_ops_lib_path()!r})\n"
        "def _c_fn(name='qs_py_test_noop'):\n"
        "    return qs.OpInvokeFn(ctypes.cast(getattr(_OPS_LIB, name), ctypes.c_void_p).value)\n"
        + textwrap.dedent(body)
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        case.fail(
            f"isolated subprocess failed (rc={proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )


class TestAbiLayouts(unittest.TestCase):
    """Verify ctypes struct sizes, constants, and enum ordinals match include/quicksilver*.h."""

    def test_struct_sizes_match_c_header(self) -> None:
        facts = _get_header_facts()
        self.assertEqual(ctypes.sizeof(qs.TensorView), facts["sizeof_QsTensorView"])
        self.assertEqual(ctypes.sizeof(qs.OpContext), facts["sizeof_QsOpContext"])
        self.assertEqual(ctypes.sizeof(qs.OpDesc), facts["sizeof_QsOpDesc"])

    def test_constants_and_enums_match_c_header(self) -> None:
        facts = _get_header_facts()
        self.assertEqual(qs.QUICKSILVER_VERSION_MAJOR, facts["QUICKSILVER_VERSION_MAJOR"])
        self.assertEqual(qs.QUICKSILVER_VERSION_MINOR, facts["QUICKSILVER_VERSION_MINOR"])
        self.assertEqual(qs.QUICKSILVER_VERSION_PATCH, facts["QUICKSILVER_VERSION_PATCH"])
        self.assertEqual(qs.__version__, facts["QUICKSILVER_VERSION_STRING"])
        self.assertEqual(qs.QUICKSILVER_ABI_VERSION, facts["QUICKSILVER_ABI_VERSION"])
        self.assertEqual(qs.QS_PLUGIN_ABI_VERSION, facts["QS_PLUGIN_ABI_VERSION"])

        pyproject = (_REPO_ROOT / "bindings" / "python" / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
        self.assertIsNotNone(m, "pyproject.toml missing version")
        self.assertEqual(m.group(1), facts["QUICKSILVER_VERSION_STRING"])

        for const_name in (
            "QS_BACKEND_MASK_METAL",
            "QS_BACKEND_MASK_CUDA",
            "QS_BACKEND_MASK_HIP",
            "QS_BACKEND_MASK_RDNA4",
            "QS_BACKEND_MASK_ALL",
            "QS_OP_FLAG_DETERMINISTIC",
            "QS_OP_FLAG_INPLACE",
            "QS_OP_FLAG_REPLAYABLE",
        ):
            self.assertEqual(getattr(qs, const_name), facts[const_name], const_name)

        header_backends = facts["BackendKind"]
        assert isinstance(header_backends, dict)
        self.assertEqual({m.name: int(m) for m in qs.BackendKind}, header_backends)

        header_dtypes = facts["DType"]
        assert isinstance(header_dtypes, dict)
        self.assertEqual({m.name: int(m) for m in qs.DType}, header_dtypes)

    def test_removed_api_absent(self) -> None:
        self.assertFalse(hasattr(qs, "QS_OP_FLAG_ALLOW_OVERRIDE"))
        for removed in (
            "unregister_op",
            "unload_plugins",
            "load_plugin",
            "load_plugin_entrypoint",
            "load_plugin_for_backend",
            "load_plugin_for_endpoint",
            "load_plugins_dir",
            "load_plugins_env",
            "plugin_count",
        ):
            self.assertFalse(hasattr(qs.PluginRegistry, removed), removed)


class TestLibQuicksilverHeadless(unittest.TestCase):
    """Headless C ABI runtime verification against libquicksilver."""

    @classmethod
    def setUpClass(cls) -> None:
        qs.load_lib()

    def test_version_and_abi(self) -> None:
        facts = _get_header_facts()
        self.assertEqual(qs.abi_version(), qs.QUICKSILVER_ABI_VERSION)
        self.assertEqual(qs.abi_version(), facts["QUICKSILVER_ABI_VERSION"])
        self.assertEqual(qs.version(), facts["QUICKSILVER_VERSION_STRING"])
        self.assertIsInstance(qs.last_error(), str)

    def test_backend_discovery_and_queries(self) -> None:
        discovered = qs.discover_backends()
        self.assertIsInstance(discovered, int)
        self.assertGreaterEqual(discovered, 0)
        for kind in qs.BackendKind:
            loaded = qs.is_backend_loaded(kind)
            self.assertIsInstance(loaded, bool)
            name = qs.backend_name(kind)
            self.assertTrue(name is None or isinstance(name, str))

    def test_replay_graph_lifecycle(self) -> None:
        with qs.ReplayGraph() as graph:
            self.assertEqual(graph.cmd_count, 0)
            self.assertGreater(graph.handle, 0)
        graph.close()
        with self.assertRaises(qs.QuicksilverError):
            _ = graph.cmd_count

    def test_plugin_registry_rejects_forbidden_override_flag_while_building(self) -> None:
        desc = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=1,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC | (1 << 3),
            name=b"py.test.override_flag",
            userdata=None,
            invoke=_c_invoke_fn(),
        )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.register_op(desc)
        self.assertFalse(qs.PluginRegistry.has_op("py.test.override_flag"))
        self.assertEqual(qs.PluginRegistry.op_count(), 0)

    def test_register_op_refuses_non_image_jit_trampoline_and_data_ptr(self) -> None:
        @qs.OpInvokeFn
        def _jit_trampoline(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            return 0

        desc_jit = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=1,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC,
            name=b"py.test.jit_refused",
            userdata=None,
            invoke=_jit_trampoline,
        )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.register_op(desc_jit)
        self.assertFalse(qs.PluginRegistry.has_op("py.test.jit_refused"))

        buf = ctypes.create_string_buffer(64)
        desc_data = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=1,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC,
            name=b"py.test.data_refused",
            userdata=None,
            invoke=qs.OpInvokeFn(ctypes.addressof(buf)),
        )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.register_op(desc_data)
        self.assertFalse(qs.PluginRegistry.has_op("py.test.data_refused"))

    def test_null_arg_registry_call_sets_error(self) -> None:
        rc = int(qs.get_lib().qs_ext_register_op(None))
        self.assertEqual(rc, -1)
        self.assertIn("null descriptor", qs.last_error())

    def test_python_register_op_rejects_deinit_callback(self) -> None:
        @qs.OpDeinitFn
        def _deinit(_userdata: int) -> None:
            return None

        desc = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=1,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC,
            name=b"py.test.nonnull_deinit",
            userdata=None,
            invoke=_c_invoke_fn(),
            deinit=_deinit,
        )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.register_op(desc)
        self.assertFalse(qs.PluginRegistry.has_op("py.test.nonnull_deinit"))

    def test_error_handling(self) -> None:
        with self.assertRaises(qs.QuicksilverError):
            qs.init_backend(999)
        with self.assertRaises(qs.QuicksilverError):
            qs.load_backend("/nonexistent/quicksilver/libmissing_backend.dylib")
        with self.assertRaises(ValueError):
            qs.is_backend_loaded(300)

    def test_plugin_registry_roundtrip(self) -> None:
        _run_isolated(
            self,
            """
            reg = qs.PluginRegistry()
            assert reg.op_count() == 0
            assert reg.list_ops() == []
            assert not reg.has_op("py.test.noop")

            class _CountState(ctypes.Structure):
                _fields_ = [("count", ctypes.c_int), ("backend_kind", ctypes.c_int)]

            st = _CountState(0, -1)
            _invoke = _c_fn("qs_py_test_count")

            desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=4,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC | qs.QS_OP_FLAG_REPLAYABLE,
                name=b"py.test.noop",
                userdata=ctypes.addressof(st),
                invoke=_invoke,
            )
            reg.register_op(desc)
            assert reg.op_count() == 1
            assert reg.has_op("py.test.noop")
            assert reg.list_ops() == ["py.test.noop"]

            ctx = qs.OpContext(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backend_kind=int(qs.BackendKind.METAL),
            )
            try:
                reg.invoke_op("py.test.noop", ctx)
                raise AssertionError("expected NotFrozen before freeze")
            except qs.QuicksilverError:
                pass
            assert st.count == 0

            reg.freeze()
            reg.invoke_op("py.test.noop", ctx)
            assert st.count == 1
            assert st.backend_kind == int(qs.BackendKind.METAL)

            try:
                reg.register_op(desc)
                raise AssertionError("expected Frozen on post-freeze register_op")
            except qs.QuicksilverError:
                pass

            override_desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=1,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC | (1 << 3),
                name=b"py.test.override_rejected",
                userdata=None,
                invoke=_invoke,
            )
            try:
                reg.register_op(override_desc)
                raise AssertionError("expected error on forbidden override bit")
            except qs.QuicksilverError:
                pass
            assert reg.list_ops() == ["py.test.noop"]
            qs.shutdown()
            """,
        )

    def test_plugin_registry_retains_op_desc_across_gc(self) -> None:
        _run_isolated(
            self,
            """
            class _CountState(ctypes.Structure):
                _fields_ = [("count", ctypes.c_int), ("backend_kind", ctypes.c_int)]

            st = _CountState(0, -1)

            def _register_ephemeral():
                desc = qs.OpDesc(
                    abi_version=qs.QS_PLUGIN_ABI_VERSION,
                    backends_mask=qs.QS_BACKEND_MASK_ALL,
                    min_inputs=0,
                    max_inputs=1,
                    num_outputs=0,
                    flags=qs.QS_OP_FLAG_DETERMINISTIC,
                    name=b"py.test.gc_safe",
                    userdata=ctypes.addressof(st),
                    invoke=_c_fn("qs_py_test_count"),
                )
                qs.PluginRegistry.register_op(desc)

            _register_ephemeral()
            gc.collect()
            assert b"py.test.gc_safe" in qs.PluginRegistry._registered_ops

            qs.PluginRegistry.freeze()
            ctx = qs.OpContext(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backend_kind=int(qs.BackendKind.METAL),
            )
            qs.PluginRegistry.invoke_op("py.test.gc_safe", ctx)
            assert st.count == 1

            qs.shutdown()
            assert qs.PluginRegistry._registered_ops == {}

            try:
                _register_ephemeral()
                raise AssertionError("expected Closed after shutdown")
            except qs.QuicksilverError:
                pass
            assert qs.PluginRegistry._registered_ops == {}
            """,
        )

    def test_global_registry_stays_closed_after_shutdown(self) -> None:
        _run_isolated(
            self,
            """
            _invoke = _c_fn()

            desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=1,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC,
                name=b"py.test.perm_closed",
                userdata=None,
                invoke=_invoke,
            )
            qs.PluginRegistry.register_op(desc)
            qs.PluginRegistry.freeze()

            ctx = qs.OpContext(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backend_kind=int(qs.BackendKind.METAL),
            )
            qs.PluginRegistry.invoke_op("py.test.perm_closed", ctx)

            qs.shutdown()

            for label, fn in (
                ("shutdown", qs.shutdown),
                ("freeze", qs.PluginRegistry.freeze),
                ("list_ops", qs.PluginRegistry.list_ops),
                ("op_count", qs.PluginRegistry.op_count),
                ("has_op", lambda: qs.PluginRegistry.has_op("py.test.perm_closed")),
                ("register_op", lambda: qs.PluginRegistry.register_op(desc)),
                ("invoke_op", lambda: qs.PluginRegistry.invoke_op("py.test.perm_closed", ctx)),
            ):
                try:
                    fn()
                    raise AssertionError(f"{label} unexpectedly succeeded after shutdown")
                except qs.QuicksilverError as exc:
                    assert "closed" in str(exc).lower(), f"{label}: unexpected error {exc!r}"

            assert qs.PluginRegistry._registered_ops == {}
            """,
        )

    def test_shutdown_busy_leaves_registry_and_runtime_intact(self) -> None:
        _run_isolated(
            self,
            """
            class _CountState(ctypes.Structure):
                _fields_ = [("count", ctypes.c_int), ("backend_kind", ctypes.c_int)]

            _OPS_LIB.qs_py_test_busy_new.argtypes = [ctypes.c_void_p]
            _OPS_LIB.qs_py_test_busy_new.restype = ctypes.c_void_p
            _OPS_LIB.qs_py_test_busy_wait_entered.argtypes = [ctypes.c_void_p]
            _OPS_LIB.qs_py_test_busy_release.argtypes = [ctypes.c_void_p]
            _OPS_LIB.qs_py_test_busy_free.argtypes = [ctypes.c_void_p]

            worker_st = _CountState(0, -1)
            invoke_sym = ctypes.cast(qs.get_lib().qs_ext_invoke_op, ctypes.c_void_p).value
            busy_ud = _OPS_LIB.qs_py_test_busy_new(invoke_sym)
            try:
                for name, fn, ud in (
                    (b"py.test.busy_worker", _c_fn("qs_py_test_count"), ctypes.addressof(worker_st)),
                    (b"py.test.busy_holder", _c_fn("qs_py_test_busy_holder"), busy_ud),
                ):
                    desc = qs.OpDesc(
                        abi_version=qs.QS_PLUGIN_ABI_VERSION,
                        backends_mask=qs.QS_BACKEND_MASK_ALL,
                        min_inputs=0,
                        max_inputs=1,
                        num_outputs=0,
                        flags=qs.QS_OP_FLAG_DETERMINISTIC,
                        name=name,
                        userdata=ud,
                        invoke=fn,
                    )
                    qs.PluginRegistry.register_op(desc)
                qs.PluginRegistry.freeze()

                ctx = qs.OpContext(
                    abi_version=qs.QS_PLUGIN_ABI_VERSION,
                    backend_kind=int(qs.BackendKind.METAL),
                )
                holder_err = []

                def _run_holder():
                    try:
                        qs.PluginRegistry.invoke_op("py.test.busy_holder", ctx)
                    except BaseException as exc:
                        holder_err.append(exc)

                t = threading.Thread(target=_run_holder)
                t.start()
                _OPS_LIB.qs_py_test_busy_wait_entered(busy_ud)

                try:
                    qs.shutdown()
                    raise AssertionError("expected Busy while reader holds registry")
                except qs.QuicksilverError as exc:
                    assert "busy" in str(exc).lower(), repr(exc)
                assert b"py.test.busy_worker" in qs.PluginRegistry._registered_ops

                _OPS_LIB.qs_py_test_busy_release(busy_ud)
                t.join(timeout=5.0)
                assert holder_err == [], repr(holder_err)
                assert worker_st.count == 1

                # Retry now succeeds once all readers have exited.
                qs.shutdown()
                assert qs.PluginRegistry._registered_ops == {}
            finally:
                _OPS_LIB.qs_py_test_busy_free(busy_ud)
            """,
        )

    def test_list_ops_racing_shutdown(self) -> None:
        _run_isolated(
            self,
            """
            _invoke = _c_fn()

            names = [f"py.test.race_{i}" for i in range(8)]
            for name in names:
                desc = qs.OpDesc(
                    abi_version=qs.QS_PLUGIN_ABI_VERSION,
                    backends_mask=qs.QS_BACKEND_MASK_ALL,
                    min_inputs=0,
                    max_inputs=1,
                    num_outputs=0,
                    flags=qs.QS_OP_FLAG_DETERMINISTIC,
                    name=name.encode("utf-8"),
                    userdata=None,
                    invoke=_invoke,
                )
                qs.PluginRegistry.register_op(desc)
            qs.PluginRegistry.freeze()

            stop = threading.Event()
            errors = []
            observed = {"calls": 0, "closed_seen": 0}
            observed_lock = threading.Lock()
            expected = set(names)

            def _reader():
                try:
                    while not stop.is_set():
                        try:
                            seen = qs.PluginRegistry.list_ops()
                        except qs.QuicksilverError:
                            with observed_lock:
                                observed["calls"] += 1
                                observed["closed_seen"] += 1
                            continue
                        seen_set = set(seen)
                        if seen_set - expected:
                            raise AssertionError(f"unexpected op name: {seen_set - expected!r}")
                        with observed_lock:
                            observed["calls"] += 1
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_reader) for _ in range(4)]
            for t in threads:
                t.start()
            try:
                deadline = time.monotonic() + 5.0
                while True:
                    try:
                        qs.shutdown()
                        break
                    except qs.QuicksilverError:
                        if time.monotonic() >= deadline:
                            raise AssertionError("shutdown never succeeded while list_ops raced")
                        time.sleep(0.001)
                time.sleep(0.01)
            finally:
                stop.set()
                for t in threads:
                    t.join()

            assert errors == [], repr(errors)
            assert observed["calls"] > 0
            assert observed["closed_seen"] > 0
            """,
        )

    def test_register_op_racing_shutdown(self) -> None:
        for _ in range(3):
            _run_isolated(
                self,
                """
                errors = []
                start_barrier = threading.Barrier(5)

                def _registrar(tid):
                    try:
                        start_barrier.wait()
                        for j in range(16):
                            op_name = f"py.test.reg_race.t{tid}.n{j}"

                            _cb = _c_fn()

                            desc = qs.OpDesc(
                                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                                backends_mask=qs.QS_BACKEND_MASK_ALL,
                                min_inputs=0,
                                max_inputs=1,
                                num_outputs=0,
                                flags=qs.QS_OP_FLAG_DETERMINISTIC,
                                name=op_name.encode("utf-8"),
                                userdata=None,
                                invoke=_cb,
                            )
                            try:
                                qs.PluginRegistry.register_op(desc)
                            except qs.QuicksilverError:
                                pass
                    except BaseException as exc:
                        errors.append(exc)

                def _closer():
                    try:
                        start_barrier.wait()
                        time.sleep(0.0005)
                        for _ in range(4):
                            try:
                                qs.shutdown()
                                break
                            except qs.QuicksilverError:
                                time.sleep(0.0005)
                    except BaseException as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=_registrar, args=(i,)) for i in range(4)]
                threads.append(threading.Thread(target=_closer))
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                assert errors == [], repr(errors)
                gc.collect()
                assert qs.PluginRegistry._registered_ops == {}
                try:
                    qs.PluginRegistry.list_ops()
                    raise AssertionError("expected Closed after shutdown")
                except qs.QuicksilverError:
                    pass
                """,
            )

    def test_register_op_racing_shutdown_deterministic(self) -> None:
        _run_isolated(
            self,
            """
            _seed_invoke = _c_fn()

            seed_desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=1,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC,
                name=b"py.test.det_seed",
                userdata=None,
                invoke=_seed_invoke,
            )
            qs.PluginRegistry.register_op(seed_desc)

            real_get_lib = qs.get_lib
            real_lib = real_get_lib()
            native_shutdown_done = threading.Event()
            allow_shutdown_return = threading.Event()
            reg_started = threading.Event()
            reg_finished = threading.Event()
            reg_err = []
            errors = []

            class _HookLib:
                def __getattr__(self, item):
                    return getattr(real_lib, item)

                def qs_ext_shutdown(self):
                    rc = int(real_lib.qs_ext_shutdown())
                    native_shutdown_done.set()
                    allow_shutdown_return.wait(timeout=5.0)
                    return rc

            hook_lib = _HookLib()
            qs.get_lib = lambda: hook_lib
            try:
                def _do_shutdown():
                    try:
                        qs.shutdown()
                    except BaseException as exc:
                        errors.append(exc)

                def _do_register():
                    try:
                        _late_cb = _c_fn()

                        desc = qs.OpDesc(
                            abi_version=qs.QS_PLUGIN_ABI_VERSION,
                            backends_mask=qs.QS_BACKEND_MASK_ALL,
                            min_inputs=0,
                            max_inputs=1,
                            num_outputs=0,
                            flags=qs.QS_OP_FLAG_DETERMINISTIC,
                            name=b"py.test.det_late",
                            userdata=None,
                            invoke=_late_cb,
                        )
                        reg_started.set()
                        try:
                            qs.PluginRegistry.register_op(desc)
                        except qs.QuicksilverError as exc:
                            reg_err.append(exc)
                        reg_finished.set()
                    except BaseException as exc:
                        errors.append(exc)

                t_shut = threading.Thread(target=_do_shutdown)
                t_reg = threading.Thread(target=_do_register)
                t_shut.start()
                assert native_shutdown_done.wait(timeout=5.0)

                t_reg.start()
                assert reg_started.wait(timeout=5.0)
                assert not reg_finished.wait(timeout=0.03)

                allow_shutdown_return.set()
                t_shut.join(timeout=5.0)
                t_reg.join(timeout=5.0)
            finally:
                allow_shutdown_return.set()
                qs.get_lib = real_get_lib

            assert errors == [], repr(errors)
            assert reg_finished.is_set()
            assert len(reg_err) == 1
            assert qs.PluginRegistry._registered_ops == {}
            """,
        )

        _run_isolated(
            self,
            """
            real_get_lib = qs.get_lib
            real_lib = real_get_lib()
            native_reg_done = threading.Event()
            allow_reg_return = threading.Event()
            shut_started = threading.Event()
            shut_finished = threading.Event()
            errors = []

            class _HookLib:
                def __getattr__(self, item):
                    return getattr(real_lib, item)

                def qs_ext_register_op(self, desc_ptr):
                    rc = int(real_lib.qs_ext_register_op(desc_ptr))
                    native_reg_done.set()
                    allow_reg_return.wait(timeout=5.0)
                    return rc

            hook_lib = _HookLib()
            qs.get_lib = lambda: hook_lib
            try:
                def _do_register():
                    try:
                        _cb = _c_fn()

                        desc = qs.OpDesc(
                            abi_version=qs.QS_PLUGIN_ABI_VERSION,
                            backends_mask=qs.QS_BACKEND_MASK_ALL,
                            min_inputs=0,
                            max_inputs=1,
                            num_outputs=0,
                            flags=qs.QS_OP_FLAG_DETERMINISTIC,
                            name=b"py.test.det_before_shut",
                            userdata=None,
                            invoke=_cb,
                        )
                        qs.PluginRegistry.register_op(desc)
                    except BaseException as exc:
                        errors.append(exc)

                def _do_shutdown():
                    try:
                        shut_started.set()
                        qs.shutdown()
                        shut_finished.set()
                    except BaseException as exc:
                        errors.append(exc)

                t_reg = threading.Thread(target=_do_register)
                t_shut = threading.Thread(target=_do_shutdown)
                t_reg.start()
                assert native_reg_done.wait(timeout=5.0)

                t_shut.start()
                assert shut_started.wait(timeout=5.0)
                assert not shut_finished.wait(timeout=0.03)

                allow_reg_return.set()
                t_reg.join(timeout=5.0)
                t_shut.join(timeout=5.0)
            finally:
                allow_reg_return.set()
                qs.get_lib = real_get_lib

            assert errors == [], repr(errors)
            assert shut_finished.is_set()
            assert qs.PluginRegistry._registered_ops == {}
            """,
        )

    def test_python_register_op_distinct_non_utf8_bytes_retained(self) -> None:
        _run_isolated(
            self,
            """
            class _CountState(ctypes.Structure):
                _fields_ = [("count", ctypes.c_int), ("backend_kind", ctypes.c_int)]

            st_ff = _CountState(0, -1)
            st_fe = _CountState(0, -1)

            def _register_pair():
                for raw_name, st in ((b"py.probe.\\xff", st_ff), (b"py.probe.\\xfe", st_fe)):
                    desc = qs.OpDesc(
                        abi_version=qs.QS_PLUGIN_ABI_VERSION,
                        backends_mask=qs.QS_BACKEND_MASK_ALL,
                        min_inputs=0,
                        max_inputs=1,
                        num_outputs=0,
                        flags=qs.QS_OP_FLAG_DETERMINISTIC,
                        name=raw_name,
                        userdata=ctypes.addressof(st),
                        invoke=_c_fn("qs_py_test_count"),
                    )
                    qs.PluginRegistry.register_op(desc)

            _register_pair()
            gc.collect()
            assert qs.PluginRegistry.op_count() == 2
            assert len(qs.PluginRegistry._registered_ops) == 2
            assert b"py.probe.\\xff" in qs.PluginRegistry._registered_ops
            assert b"py.probe.\\xfe" in qs.PluginRegistry._registered_ops

            qs.PluginRegistry.freeze()
            ctx = qs.OpContext(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backend_kind=int(qs.BackendKind.METAL),
            )
            qs.PluginRegistry.invoke_op(b"py.probe.\\xff", ctx)
            qs.PluginRegistry.invoke_op(b"py.probe.\\xfe", ctx)
            assert st_ff.count == 1 and st_fe.count == 1
            qs.shutdown()
            """,
        )


class TestRuntimeDiscovery(unittest.TestCase):
    """Verify Python binding reads the runtime library layout from qpk's .qpk-runtime owner (#502)."""

    def _run_discovery(
        self,
        cwd: str,
        env_overrides: dict[str, str | None],
        pythonpath: str | None = None,
        load_real: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        from pathlib import Path

        env: dict[str, str] = {}
        if "PATH" in os.environ:
            env["PATH"] = os.environ["PATH"]
        env["PYTHONPATH"] = pythonpath or str(Path(qs.__file__).resolve().parents[1])
        for key, val in env_overrides.items():
            if val is None:
                env.pop(key, None)
            else:
                env[key] = val
        if load_real:
            script = (
                "import quicksilver as qs\n"
                "lib = qs.load_lib()\n"
                "print(qs.loaded_library_path())\n"
                "assert int(lib.qs_abi_version()) == qs.QUICKSILVER_ABI_VERSION\n"
            )
        else:
            script = (
                "import quicksilver as qs\n"
                "print(qs.find_library())\n"
            )
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_runtime_resolve_vector_table(self) -> None:
        """Drive Python's fixed path rule over every row in packages/quickpack/testdata/runtime-resolve.tsv."""
        import shutil
        import tempfile
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        tsv_path = repo_root / "packages" / "quickpack" / "testdata" / "runtime-resolve.tsv"
        self.assertTrue(tsv_path.is_file(), f"missing vector table: {tsv_path}")

        lib_name = qs._lib._lib_filenames()[0]
        pkg_dir = Path(qs.__file__).resolve().parent

        rows: list[tuple[str, str, str, str, str, str]] = []
        for raw_line in tsv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            self.assertEqual(len(parts), 6, f"malformed vector row: {line!r}")
            rows.append((parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]))
        self.assertEqual(len(rows), 32)

        def make_slot(slot_dir: Path, marker_kind: str) -> Path:
            (slot_dir / "bin").mkdir(parents=True, exist_ok=True)
            (slot_dir / "lib").mkdir(parents=True, exist_ok=True)
            (slot_dir / "bin" / "qpk").write_text("qpk-stub\n", encoding="utf-8")
            lib_file = slot_dir / "lib" / lib_name
            lib_file.write_text("lib-stub\n", encoding="utf-8")
            if marker_kind == "normal":
                (slot_dir / ".qpk-runtime").write_text(
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=lib\n",
                    encoding="utf-8",
                )
            elif marker_kind == "pre502":
                (slot_dir / ".qpk-runtime").write_text(
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\n",
                    encoding="utf-8",
                )
            elif marker_kind == "bad_marker":
                (slot_dir / ".qpk-runtime").write_text(
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=.git\n",
                    encoding="utf-8",
                )
            elif marker_kind == "corrupt_hash":
                (slot_dir / ".qpk-runtime").write_text(
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=lib\n"
                    f"bin_sha256={'0' * 64}\nlib_sha256={'0' * 64}\n",
                    encoding="utf-8",
                )
            elif marker_kind == "no_marker":
                pass
            elif marker_kind == "no_lib_file":
                lib_file.unlink()
                (slot_dir / "lib" / "other.txt").write_text("not-the-lib\n", encoding="utf-8")
            return lib_file

        for row_id, setup_spec, env_spec, cwd_rel, _qpk_exp, py_exp in rows:
            with self.subTest(row=row_id):
                with tempfile.TemporaryDirectory() as tmp_str:
                    tmp = Path(tmp_str).resolve()
                    site_pkg = tmp / "site_packages"
                    shutil.copytree(pkg_dir, site_pkg / "quicksilver")
                    qp_home = tmp / "qp_home"
                    user_home = tmp / "user_home"
                    proj = tmp / "proj"
                    outside = tmp / "outside"
                    for d in (qp_home, user_home, proj, outside):
                        d.mkdir(parents=True, exist_ok=True)

                    expected_libs: dict[str, Path] = {}
                    slot_dirs: dict[str, Path] = {}
                    ex_lib = tmp / "explicit" / lib_name
                    ex_rel_lib = f"../explicit/{lib_name}"
                    missing_lib = tmp / "missing" / lib_name

                    if setup_spec != "-":
                        for item in setup_spec.split(","):
                            if item.startswith("slot:"):
                                name = item.split(":", 1)[1]
                                sdir = qp_home / "toolchains" / "quicksilver" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "normal")
                            elif item.startswith("slot_pre502:"):
                                name = item.split(":", 1)[1]
                                sdir = qp_home / "toolchains" / "quicksilver" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "pre502")
                            elif item.startswith("slot_bad_marker:"):
                                name = item.split(":", 1)[1]
                                sdir = qp_home / "toolchains" / "quicksilver" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "bad_marker")
                            elif item.startswith("slot_corrupt_hash:"):
                                name = item.split(":", 1)[1]
                                sdir = qp_home / "toolchains" / "quicksilver" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "corrupt_hash")
                            elif item.startswith("slot_no_marker:"):
                                name = item.split(":", 1)[1]
                                sdir = qp_home / "toolchains" / "quicksilver" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "no_marker")
                            elif item.startswith("slot_no_lib_file:"):
                                name = item.split(":", 1)[1]
                                sdir = qp_home / "toolchains" / "quicksilver" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "no_lib_file")
                            elif item.startswith("slot_alt_in_home:"):
                                name = item.split(":", 1)[1]
                                sdir = qp_home / "alt" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "normal")
                            elif item.startswith("current_alt:"):
                                name = item.split(":", 1)[1]
                                (qp_home / "current").symlink_to(slot_dirs[name])
                            elif item.startswith("tc_symlink_slot:"):
                                name = item.split(":", 1)[1]
                                tc_real = qp_home / "tc_real"
                                sdir = tc_real / "quicksilver" / name
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "normal")
                                (qp_home / "toolchains").symlink_to(tc_real)
                            elif item.startswith("current_tc_symlink:"):
                                name = item.split(":", 1)[1]
                                (qp_home / "current").symlink_to(qp_home / "toolchains" / "quicksilver" / name)
                            elif item.startswith("pending_tc_symlink:"):
                                name = item.split(":", 1)[1]
                                hdir = qp_home / "tc_real" / "quicksilver" / ".history" / name
                                hdir.mkdir(parents=True, exist_ok=True)
                                (hdir / "pending").write_text("v1\n", encoding="utf-8")
                            elif item.startswith("pin_real_dir:"):
                                name = item.split(":", 1)[1]
                                pin_d = proj / ".quickpack" / "runtime"
                                slot_dirs[name] = pin_d
                                expected_libs[name] = make_slot(pin_d, "normal")
                            elif item.startswith("store_symlink_to_pin:"):
                                name = item.split(":", 1)[1]
                                real_store = tmp / "real_store"
                                real_store.mkdir(parents=True, exist_ok=True)
                                (real_store / "runtime").symlink_to(slot_dirs[name])
                                (proj / ".quickpack").symlink_to(real_store)
                            elif item.startswith("pin_relative:"):
                                name = item.split(":", 1)[1]
                                (proj / ".quickpack").mkdir(parents=True, exist_ok=True)
                                (proj / ".quickpack" / "runtime").symlink_to(
                                    f"../../qp_home/toolchains/quicksilver/{name}"
                                )
                            elif item.startswith("pin_to_file:"):
                                (proj / ".quickpack").mkdir(parents=True, exist_ok=True)
                                (proj / ".quickpack" / "runtime").symlink_to(ex_lib)
                            elif item.startswith("home_slot:"):
                                name = item.split(":", 1)[1]
                                sdir = user_home / ".quickpack" / "toolchains" / "quicksilver" / name
                                slot_dirs[f"HOME_{name}"] = sdir
                                expected_libs[f"HOME_{name}"] = make_slot(sdir, "normal")
                            elif item.startswith("slot_outside:"):
                                name = item.split(":", 1)[1]
                                sdir = tmp / "outside_slot"
                                slot_dirs[name] = sdir
                                expected_libs[name] = make_slot(sdir, "normal")
                            elif item.startswith("pin:"):
                                name = item.split(":", 1)[1]
                                (proj / ".quickpack").mkdir(parents=True, exist_ok=True)
                                (proj / ".quickpack" / "runtime").symlink_to(slot_dirs[name])
                            elif item == "pin_dangling":
                                (proj / ".quickpack").mkdir(parents=True, exist_ok=True)
                                (proj / ".quickpack" / "runtime").symlink_to(qp_home / "toolchains" / "quicksilver" / "nonexistent")
                            elif item == "pin_outside":
                                (proj / ".quickpack").mkdir(parents=True, exist_ok=True)
                                (proj / ".quickpack" / "runtime").symlink_to(tmp / "outside_slot")
                            elif item.startswith("pin_chained:"):
                                name = item.split(":", 1)[1]
                                hop = qp_home / "link_hop"
                                hop.symlink_to(slot_dirs[name])
                                (proj / ".quickpack").mkdir(parents=True, exist_ok=True)
                                (proj / ".quickpack" / "runtime").symlink_to(hop)
                            elif item.startswith("current:"):
                                name = item.split(":", 1)[1]
                                (qp_home / "current").symlink_to(slot_dirs[name])
                            elif item.startswith("home_current:"):
                                name = item.split(":", 1)[1]
                                (user_home / ".quickpack" / "current").symlink_to(slot_dirs[f"HOME_{name}"])
                            elif item.startswith("pending:"):
                                name = item.split(":", 1)[1]
                                hdir = qp_home / "toolchains" / "quicksilver" / ".history" / name
                                hdir.mkdir(parents=True, exist_ok=True)
                                (hdir / "pending").write_text("v1\n", encoding="utf-8")
                            elif item.startswith("journal:"):
                                name = item.split(":", 1)[1]
                                hdir = qp_home / "toolchains" / "quicksilver" / ".history" / name
                                hdir.mkdir(parents=True, exist_ok=True)
                                (hdir / "journal").write_text("stage=x\n", encoding="utf-8")
                            elif item.startswith("explicit:"):
                                name = item.split(":", 1)[1]
                                ex_lib.parent.mkdir(parents=True, exist_ok=True)
                                ex_lib.write_text("explicit-stub\n", encoding="utf-8")
                                expected_libs[name] = ex_lib
                            elif item == "intree_zigout":
                                (proj / "zig-out" / "lib").mkdir(parents=True, exist_ok=True)
                                (proj / "zig-out" / "lib" / lib_name).write_text("intree-stub\n", encoding="utf-8")
                            elif item.startswith("subdir:"):
                                (tmp / item.split(":", 1)[1]).mkdir(parents=True, exist_ok=True)
                            else:
                                self.fail(f"unknown setup token {item!r} in row {row_id}")

                    tokens = {
                        "$QP_HOME": str(qp_home),
                        "$USER_HOME": str(user_home),
                        "$EX_REL_LIB": ex_rel_lib,
                        "$EX_LIB": str(ex_lib),
                        "$MISSING_LIB": str(missing_lib),
                        "$SLOT_A": str(slot_dirs.get("A", qp_home / "toolchains" / "quicksilver" / "A")),
                        "$SLOT_B_LIB": str(expected_libs.get("B", qp_home / "toolchains" / "quicksilver" / "B" / "lib" / lib_name)),
                    }
                    row_env: dict[str, str | None] = {}
                    if env_spec != "-":
                        for kv in env_spec.split(","):
                            k, v = kv.split("=", 1)
                            for tok, repl in tokens.items():
                                v = v.replace(tok, repl)
                            row_env[k] = v

                    cwd_dir = tmp / cwd_rel
                    proc = self._run_discovery(str(cwd_dir), row_env, pythonpath=str(site_pkg), load_real=False)
                    if py_exp == "error":
                        self.assertNotEqual(proc.returncode, 0, f"{row_id}: expected error, got stdout={proc.stdout!r}")
                        self.assertIn("FileNotFoundError", proc.stderr, f"{row_id}: expected FileNotFoundError, got {proc.stderr!r}")
                    elif py_exp.startswith("selected:"):
                        want_key = py_exp.split(":", 1)[1]
                        self.assertEqual(proc.returncode, 0, f"{row_id}: unexpected failure: {proc.stderr}")
                        got_path = Path(proc.stdout.strip())
                        self.assertTrue(got_path.is_absolute(), f"{row_id}: expected absolute path, got {got_path!r}")
                        self.assertEqual(
                            got_path.resolve(),
                            expected_libs[want_key].resolve(),
                            f"{row_id}: wrong resolved library",
                        )
                    else:
                        self.fail(f"unknown py_expect {py_exp!r} in row {row_id}")

    def test_loads_real_lib_via_qpk_runtime_lib_and_pin_order(self) -> None:
        """End-to-end ctypes load verifying QPK_RUNTIME_LIB > QUICKSILVER_LIB > project pin > current."""
        import shutil
        import tempfile
        from pathlib import Path

        src_lib = Path(qs.find_library()).resolve()
        lib_name = src_lib.name
        pkg_dir = Path(qs.__file__).resolve().parent

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str).resolve()
            outside = tmp / "outside"
            outside.mkdir()
            site_pkg = tmp / "site_packages"
            shutil.copytree(pkg_dir, site_pkg / "quicksilver")

            qpk_home = tmp / "qpk_home"
            rt_a = qpk_home / "toolchains" / "quicksilver" / "vA"
            rt_b = qpk_home / "toolchains" / "quicksilver" / "vB"
            for rt in (rt_a, rt_b):
                (rt / "lib").mkdir(parents=True)
                shutil.copy2(src_lib, rt / "lib" / lib_name)
            (qpk_home / "current").symlink_to(rt_b)

            proj = tmp / "project"
            (proj / ".quickpack").mkdir(parents=True)
            (proj / ".quickpack" / "runtime").symlink_to(rt_a)

            # 1. Project pin A beats current B (D1).
            proc_pin = self._run_discovery(str(proj), {"QUICKPACK_HOME": str(qpk_home)}, pythonpath=str(site_pkg))
            self.assertEqual(proc_pin.returncode, 0, proc_pin.stderr)
            self.assertEqual(Path(proc_pin.stdout.strip()).resolve(), (rt_a / "lib" / lib_name).resolve())

            # 2. QPK_RUNTIME_LIB (set by `qpk run`) beats QUICKSILVER_LIB, pin, and current (D5).
            proc_qpk = self._run_discovery(
                str(proj),
                {
                    "QPK_RUNTIME_LIB": str(rt_b / "lib" / lib_name),
                    "QUICKSILVER_LIB": str(rt_a / "lib" / lib_name),
                    "QUICKPACK_HOME": str(qpk_home),
                },
                pythonpath=str(site_pkg),
            )
            self.assertEqual(proc_qpk.returncode, 0, proc_qpk.stderr)
            self.assertEqual(Path(proc_qpk.stdout.strip()).resolve(), (rt_b / "lib" / lib_name).resolve())

            # 3. Outside project, QUICKPACK_HOME/current loads B.
            proc_cur = self._run_discovery(str(outside), {"QUICKPACK_HOME": str(qpk_home)}, pythonpath=str(site_pkg))
            self.assertEqual(proc_cur.returncode, 0, proc_cur.stderr)
            self.assertEqual(Path(proc_cur.stdout.strip()).resolve(), (rt_b / "lib" / lib_name).resolve())

            # 4. Empty HOME + empty QUICKPACK_HOME returns None from _home_runtime_root (kills M8).
            from unittest.mock import patch

            with patch.dict(os.environ, {"QUICKPACK_HOME": "", "HOME": ""}, clear=True):
                self.assertIsNone(qs._lib._home_runtime_root())


class TestCtypesBoundaryValidation(unittest.TestCase):
    """Single ctypes boundary validation: embedded NUL refusal (#720) and C integer range checks (#721)."""

    @classmethod
    def setUpClass(cls) -> None:
        qs.load_lib()

    def test_embedded_nul_op_names_refused_without_truncation(self) -> None:
        """Red-first repro for #720: embedded NUL must never truncate to a registered op."""
        _run_isolated(
            self,
            """
            class _CountState(ctypes.Structure):
                _fields_ = [("count", ctypes.c_int), ("backend_kind", ctypes.c_int)]

            st = _CountState(0, -1)
            _invoke = _c_fn("qs_py_test_count")

            desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=1,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC,
                name=b"py.probe.nul",
                userdata=ctypes.addressof(st),
                invoke=_invoke,
            )
            qs.PluginRegistry.register_op(desc)
            qs.PluginRegistry.freeze()
            ctx = qs.OpContext(abi_version=qs.QS_PLUGIN_ABI_VERSION, backend_kind=0)

            for bad_name in (
                "py.probe.nul\\x00garbage",
                b"py.probe.nul\\x00garbage",
                bytearray(b"py.probe.nul\\x00garbage"),
                "\\x00",
                b"\\x00",
            ):
                try:
                    qs.PluginRegistry.has_op(bad_name)
                    raise AssertionError(f"has_op accepted embedded NUL: {bad_name!r}")
                except ValueError:
                    pass
                try:
                    qs.PluginRegistry.invoke_op(bad_name, ctx)
                    raise AssertionError(f"invoke_op accepted embedded NUL: {bad_name!r}")
                except ValueError:
                    pass

            assert st.count == 0, f"NUL-suffixed invoke_op ran callback {st.count} times"

            # Control: exact registered name still works cleanly.
            assert qs.PluginRegistry.has_op("py.probe.nul")
            qs.PluginRegistry.invoke_op("py.probe.nul", ctx)
            assert st.count == 1

            # OpDesc construction and mutation refuse embedded NUL before ctypes truncates.
            try:
                qs.OpDesc(
                    abi_version=qs.QS_PLUGIN_ABI_VERSION,
                    backends_mask=qs.QS_BACKEND_MASK_ALL,
                    min_inputs=0,
                    max_inputs=1,
                    num_outputs=0,
                    flags=qs.QS_OP_FLAG_DETERMINISTIC,
                    name=b"py.probe.nul\\x00garbage",
                    userdata=None,
                    invoke=_invoke,
                )
                raise AssertionError("OpDesc.__init__ accepted embedded NUL in name")
            except ValueError:
                pass

            good_desc = qs.OpDesc(name=b"py.probe.ok")
            try:
                good_desc.name = b"py.probe.ok\\x00suffix"
                raise AssertionError("OpDesc.__setattr__ accepted embedded NUL in name")
            except ValueError:
                pass
            assert good_desc.name == b"py.probe.ok"
            qs.shutdown()
            """,
        )

    def test_embedded_nul_load_backend_path_refused(self) -> None:
        from pathlib import Path

        for bad_path in (
            "/tmp/libquicksilver\x00evil.dylib",
            b"/tmp/libquicksilver\x00evil.dylib",
            Path("/tmp/libquicksilver\x00evil.dylib"),
        ):
            with self.assertRaises(ValueError):
                qs.load_backend(bad_path)

    def test_oversized_ints_refused_in_init_backend_and_arena(self) -> None:
        """Red-first repro for #721: oversized/wrapping ints must never wrap through c_int/c_size_t."""
        c_int_bits = ctypes.sizeof(ctypes.c_int) * 8
        c_int_min = -(1 << (c_int_bits - 1))
        c_int_max = (1 << (c_int_bits - 1)) - 1
        c_size_bits = ctypes.sizeof(ctypes.c_size_t) * 8

        # 1. init_backend: values outside c_int range must raise ValueError (not wrap to Metal=0).
        for bad_kind in (1 << c_int_bits, c_int_max + 1, c_int_min - 1, -(1 << c_int_bits)):
            with self.assertRaises(ValueError, msg=f"init_backend({bad_kind})"):
                qs.init_backend(bad_kind)
        for bad_type in (True, False, 1.5, "0"):
            with self.assertRaises(TypeError, msg=f"init_backend({bad_type!r})"):
                qs.init_backend(bad_type)  # type: ignore[arg-type]

        # Exact in-range invalid backend kinds still reach C and raise QuicksilverError.
        with self.assertRaises(qs.QuicksilverError):
            qs.init_backend(c_int_max)
        with self.assertRaises(qs.QuicksilverError):
            qs.init_backend(c_int_min)

        # 2. Arena capacity: values outside c_size_t range (or <= 0) must raise ValueError.
        for bad_cap in ((1 << c_size_bits) + 16384, 1 << c_size_bits, -1, 0):
            with self.assertRaises(ValueError, msg=f"Arena({bad_cap})"):
                qs.Arena(bad_cap)
        for bad_type in (True, False, 4096.5, "4096", ctypes.c_size_t(16384)):
            with self.assertRaises(TypeError, msg=f"Arena({bad_type!r})"):
                qs.Arena(bad_type)  # type: ignore[arg-type]

        # Positive control: valid Arena capacity allocates and closes cleanly via `_call_c`.
        with qs.Arena(16384) as arena:
            self.assertGreater(arena.handle, 0)
            self.assertEqual(arena.used, 0)
            self.assertEqual(arena.high_water, 0)
            arena.reset()

        # Pre-wrapped ctypes scalars/strings cannot sneak past boundary validation.
        with self.assertRaises(TypeError):
            qs.init_backend(ctypes.c_int(0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            qs.PluginRegistry.has_op(ctypes.c_char_p(b"py.probe"))  # type: ignore[arg-type]

        # 3. uint8 backend queries.
        for bad_u8 in (-1, 256, 1 << 8, 1 << 32):
            with self.assertRaises(ValueError):
                qs.is_backend_loaded(bad_u8)
            with self.assertRaises(ValueError):
                qs.backend_name(bad_u8)
        with self.assertRaises(TypeError):
            qs.is_backend_loaded(True)

    def test_checked_structure_int_ranges_and_null_control(self) -> None:
        with self.assertRaises(ValueError):
            qs.OpDesc(abi_version=1 << 32)
        with self.assertRaises(ValueError):
            qs.OpDesc(flags=-1)
        with self.assertRaises(ValueError):
            qs.OpContext(backend_kind=1 << 32)
        with self.assertRaises(ValueError):
            qs.OpContext(num_inputs=1 << (ctypes.sizeof(ctypes.c_size_t) * 8))
        with self.assertRaises(ValueError):
            qs.TensorView(dtype=256)
        with self.assertRaises(ValueError):
            qs.TensorView(ndim=-1)
        with self.assertRaises(ValueError):
            qs.TensorView(shape=(1 << 32,))
        with self.assertRaises(ValueError):
            qs.TensorView(byte_offset=-1)
        with self.assertRaises(TypeError):
            qs.OpContext(backend_kind=True)
        with self.assertRaises(AttributeError):
            qs.OpDesc(nonexistent_field=1)
        with self.assertRaises(TypeError):
            qs.OpDesc(1, struct_size=1)
        with self.assertRaises(ValueError):
            qs.TensorView(shape=(1, 2, 3, 4, 5, 6, 7, 8, 9))

        # Controls: None name clears inline char[256], non-UTF-8 bytes without NUL, valid IntEnum, and valid shape tuple pass.
        d_null = qs.OpDesc(name=None)
        self.assertEqual(d_null.name, b"")
        d_raw = qs.OpDesc(name=b"py.ok.\xff")
        self.assertEqual(d_raw.name, b"py.ok.\xff")
        tv = qs.TensorView(dtype=qs.DType.FLOAT32, ndim=2, shape=(4, 8))
        self.assertEqual(tv.dtype, int(qs.DType.FLOAT32))
        self.assertEqual((tv.shape[0], tv.shape[1]), (4, 8))

    def test_every_c_call_in_init_routes_through_single_boundary_helper(self) -> None:
        """Structural guard: no direct `*.qs_*(` calls bypass `_call_c` in `quicksilver/__init__.py`."""
        import ast
        from pathlib import Path

        init_path = Path(qs.__file__).resolve()
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))

        direct_c_calls: list[str] = []
        called_via_helper: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("qs_"):
                    direct_c_calls.append(f"{node.lineno}:{node.func.attr}")
                elif isinstance(node.func, ast.Name) and node.func.id == "_call_c":
                    self.assertTrue(
                        node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str),
                        f"_call_c at line {node.lineno} must pass a literal C symbol name",
                    )
                    called_via_helper.add(node.args[0].value)

        self.assertEqual(
            direct_c_calls,
            [],
            f"Direct C calls bypassing _call_c found in __init__.py: {direct_c_calls}",
        )
        self.assertGreater(len(called_via_helper), 0)
        missing = called_via_helper - set(qs._lib._C_SIGNATURES.keys())
        self.assertEqual(missing, set(), f"_call_c names missing from _C_SIGNATURES: {missing}")


if __name__ == "__main__":
    unittest.main()
