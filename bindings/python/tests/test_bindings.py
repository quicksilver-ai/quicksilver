"""Headless unit tests for Quicksilver Python C ABI bindings."""

from __future__ import annotations

import ctypes
import gc
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import quicksilver as qs


class TestAbiLayouts(unittest.TestCase):
    """Verify ctypes struct sizes and enum ordinals match include/quicksilver_ext.h."""

    def test_struct_sizes_64bit(self) -> None:
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("64-bit ABI layout assertions require 64-bit pointers")
        self.assertEqual(ctypes.sizeof(qs.TensorView), 136)
        self.assertEqual(ctypes.sizeof(qs.OpContext), 96)
        self.assertEqual(ctypes.sizeof(qs.OpDesc), 56)

    def test_enum_values(self) -> None:
        self.assertEqual(int(qs.BackendKind.METAL), 0)
        self.assertEqual(int(qs.BackendKind.CUDA), 1)
        self.assertEqual(int(qs.BackendKind.HIP), 2)
        self.assertEqual(int(qs.BackendKind.RDNA4_HSA), 3)
        self.assertEqual(qs.QS_BACKEND_MASK_RDNA4, 1 << 3)

        self.assertEqual(int(qs.DType.BOOL), 0)
        self.assertEqual(int(qs.DType.FLOAT16), 9)
        self.assertEqual(int(qs.DType.FLOAT32), 10)
        self.assertEqual(int(qs.DType.BFLOAT16), 11)

    def test_removed_api_absent(self) -> None:
        self.assertFalse(hasattr(qs, "QS_OP_FLAG_ALLOW_OVERRIDE"))
        self.assertFalse(hasattr(qs.PluginRegistry, "unregister_op"))
        self.assertFalse(hasattr(qs.PluginRegistry, "unload_plugins"))


class TestLibQuicksilverHeadless(unittest.TestCase):
    """Headless C ABI runtime verification against libquicksilver."""

    @classmethod
    def setUpClass(cls) -> None:
        qs.load_lib()

    def tearDown(self) -> None:
        qs.shutdown()

    def test_version_and_abi(self) -> None:
        self.assertEqual(qs.abi_version(), qs.QUICKSILVER_ABI_VERSION)
        self.assertEqual(qs.abi_version(), 2)
        self.assertEqual(qs.version(), "0.1.0")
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
        # Closed graph must reject further access and tolerate idempotent close()
        graph.close()
        with self.assertRaises(qs.QuicksilverError):
            _ = graph.cmd_count

    def test_plugin_registry_roundtrip(self) -> None:
        reg = qs.PluginRegistry()
        self.assertEqual(reg.plugin_count(), 0)
        self.assertEqual(reg.op_count(), 0)
        self.assertEqual(reg.list_ops(), [])
        self.assertFalse(reg.has_op("py.test.noop"))

        invoked = {"count": 0, "backend_kind": -1}

        @qs.OpInvokeFn
        def _invoke(ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            invoked["count"] += 1
            invoked["backend_kind"] = ctx_ptr.contents.backend_kind
            return 0

        desc = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=4,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC | qs.QS_OP_FLAG_REPLAYABLE,
            name=b"py.test.noop",
            userdata=None,
            invoke=_invoke,
        )
        reg.register_op(desc)
        self.assertEqual(reg.op_count(), 1)
        self.assertTrue(reg.has_op("py.test.noop"))
        self.assertEqual(reg.list_ops(), ["py.test.noop"])

        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        with self.assertRaises(qs.QuicksilverError):
            reg.invoke_op("py.test.noop", ctx)
        self.assertEqual(invoked["count"], 0)

        reg.freeze()
        reg.invoke_op("py.test.noop", ctx)
        self.assertEqual(invoked["count"], 1)
        self.assertEqual(invoked["backend_kind"], int(qs.BackendKind.METAL))

        with self.assertRaises(qs.QuicksilverError):
            reg.register_op(desc)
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
        with self.assertRaises(qs.QuicksilverError):
            reg.register_op(override_desc)
        self.assertEqual(reg.list_ops(), ["py.test.noop"])

    def test_plugin_registry_rejects_forbidden_override_flag_while_building(self) -> None:
        @qs.OpInvokeFn
        def _invoke(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            return 0

        desc = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=1,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC | (1 << 3),
            name=b"py.test.override_flag",
            userdata=None,
            invoke=_invoke,
        )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.register_op(desc)
        self.assertFalse(qs.PluginRegistry.has_op("py.test.override_flag"))
        self.assertEqual(qs.PluginRegistry.op_count(), 0)

    def test_plugin_registry_retains_op_desc_across_gc(self) -> None:
        calls = {"n": 0}

        def _register_ephemeral() -> None:
            @qs.OpInvokeFn
            def _ephemeral_invoke(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
                calls["n"] += 1
                return 0

            desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=1,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC,
                name=b"py.test.gc_safe",
                userdata=None,
                invoke=_ephemeral_invoke,
            )
            qs.PluginRegistry.register_op(desc)

        _register_ephemeral()
        gc.collect()
        self.assertIn(b"py.test.gc_safe", qs.PluginRegistry._registered_ops)

        qs.PluginRegistry.freeze()
        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        qs.PluginRegistry.invoke_op("py.test.gc_safe", ctx)
        self.assertEqual(calls["n"], 1)

        # A successful shutdown frees the registry and clears the retained descriptors.
        qs.shutdown()
        self.assertNotIn(b"py.test.gc_safe", qs.PluginRegistry._registered_ops)

        # The registry is back in building, so a fresh registration succeeds again.
        _register_ephemeral()
        self.assertIn(b"py.test.gc_safe", qs.PluginRegistry._registered_ops)
        qs.shutdown()
        self.assertEqual(qs.PluginRegistry._registered_ops, {})

    def test_shutdown_reentrant_from_invoke_fails_busy(self) -> None:
        result = {"raised": False, "ops_intact": False, "detail": ""}

        @qs.OpInvokeFn
        def _invoke(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            try:
                qs.shutdown()
            except qs.QuicksilverError as exc:
                result["raised"] = True
                result["detail"] = str(exc)
            with qs.PluginRegistry._ops_lock:
                result["ops_intact"] = b"py.test.reentrant_shutdown" in qs.PluginRegistry._registered_ops
            return 0

        desc = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=1,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC,
            name=b"py.test.reentrant_shutdown",
            userdata=None,
            invoke=_invoke,
        )
        qs.PluginRegistry.register_op(desc)
        qs.PluginRegistry.freeze()
        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        qs.PluginRegistry.invoke_op("py.test.reentrant_shutdown", ctx)

        self.assertTrue(result["raised"], result["detail"])
        self.assertTrue(result["ops_intact"])
        self.assertIn(b"py.test.reentrant_shutdown", qs.PluginRegistry._registered_ops)

        # Once the invocation returned, no reader pins the registry and shutdown succeeds.
        qs.shutdown()
        self.assertEqual(qs.PluginRegistry._registered_ops, {})

    def test_list_ops_racing_shutdown(self) -> None:
        @qs.OpInvokeFn
        def _invoke(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            return 0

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
        errors: list[BaseException] = []
        observed = {"calls": 0}
        observed_lock = threading.Lock()
        expected = set(names)

        def _reader() -> None:
            try:
                while not stop.is_set():
                    try:
                        seen = qs.PluginRegistry.list_ops()
                    except qs.QuicksilverError:
                        # list_ops returns -1 (Closed) if it observes shutdown mid-flight.
                        with observed_lock:
                            observed["calls"] += 1
                        continue
                    seen_set = set(seen)
                    if seen_set - expected:
                        raise AssertionError(f"unexpected op name: {seen_set - expected!r}")
                    with observed_lock:
                        observed["calls"] += 1
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=_reader) for _ in range(4)]
        for t in threads:
            t.start()
        try:
            # Shutdown may fail Busy while a list_ops reader is live; retry until it lands.
            deadline = time.monotonic() + 5.0
            while True:
                try:
                    qs.shutdown()
                    break
                except qs.QuicksilverError:
                    if time.monotonic() >= deadline:
                        self.fail("shutdown never succeeded while list_ops readers raced it")
                    time.sleep(0.001)
        finally:
            stop.set()
            for t in threads:
                t.join()

        self.assertEqual(errors, [])
        self.assertGreater(observed["calls"], 0)

    def test_register_op_racing_shutdown(self) -> None:
        # Rev 3 P19: `_ops_lock` serializes `register_op`, `freeze`, and `shutdown` across
        # both the native call and `_registered_ops` so no surviving op loses its callback thunk.
        for round_idx in range(6):
            invoked = {"n": 0}
            invoked_lock = threading.Lock()
            errors: list[BaseException] = []
            start_barrier = threading.Barrier(5)

            def _registrar(tid: int) -> None:
                try:
                    start_barrier.wait()
                    for j in range(12):
                        op_name = f"py.test.reg_race.r{round_idx}.t{tid}.n{j}"

                        @qs.OpInvokeFn
                        def _cb(
                            _ctx_ptr: ctypes.POINTER(qs.OpContext),
                            _userdata: int,
                        ) -> int:
                            with invoked_lock:
                                invoked["n"] += 1
                            return 0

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
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            def _closer() -> None:
                try:
                    start_barrier.wait()
                    for _ in range(4):
                        try:
                            qs.shutdown()
                        except qs.QuicksilverError:
                            pass
                        time.sleep(0.0005)
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=_registrar, args=(i,)) for i in range(4)]
            threads.append(threading.Thread(target=_closer))
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            gc.collect()

            surviving = qs.PluginRegistry.list_ops()
            with qs.PluginRegistry._ops_lock:
                retained = set(qs.PluginRegistry._registered_ops.keys())
            self.assertEqual({s.encode("utf-8") for s in surviving}, retained)

            qs.PluginRegistry.freeze()
            ctx = qs.OpContext(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backend_kind=int(qs.BackendKind.METAL),
            )
            for name in surviving:
                qs.PluginRegistry.invoke_op(name, ctx)
            self.assertEqual(invoked["n"], len(surviving))

            qs.shutdown()
            self.assertEqual(qs.PluginRegistry._registered_ops, {})

    def test_register_op_racing_shutdown_deterministic(self) -> None:
        @qs.OpInvokeFn
        def _seed_invoke(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            return 0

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
        invoked = {"n": 0}
        errors: list[BaseException] = []

        class _HookLib:
            def __getattr__(self, item: str) -> object:
                return getattr(real_lib, item)

            def qs_ext_shutdown(self) -> int:
                rc = int(real_lib.qs_ext_shutdown())
                native_shutdown_done.set()
                allow_shutdown_return.wait(timeout=5.0)
                return rc

        hook_lib = _HookLib()
        qs.get_lib = lambda: hook_lib  # type: ignore[assignment]
        try:
            def _do_shutdown() -> None:
                try:
                    qs.shutdown()
                except BaseException as exc:
                    errors.append(exc)

            def _do_register() -> None:
                try:
                    @qs.OpInvokeFn
                    def _surv_cb(
                        _ctx_ptr: ctypes.POINTER(qs.OpContext),
                        _userdata: int,
                    ) -> int:
                        invoked["n"] += 1
                        return 0

                    desc = qs.OpDesc(
                        abi_version=qs.QS_PLUGIN_ABI_VERSION,
                        backends_mask=qs.QS_BACKEND_MASK_ALL,
                        min_inputs=0,
                        max_inputs=1,
                        num_outputs=0,
                        flags=qs.QS_OP_FLAG_DETERMINISTIC,
                        name=b"py.test.det_survivor",
                        userdata=None,
                        invoke=_surv_cb,
                    )
                    reg_started.set()
                    qs.PluginRegistry.register_op(desc)
                    reg_finished.set()
                except BaseException as exc:
                    errors.append(exc)

            t_shut = threading.Thread(target=_do_shutdown)
            t_reg = threading.Thread(target=_do_register)
            t_shut.start()
            self.assertTrue(native_shutdown_done.wait(timeout=5.0))

            t_reg.start()
            self.assertTrue(reg_started.wait(timeout=5.0))
            # With `_ops_lock` held across both `shutdown()` and `register_op()`, the registrar
            # must stay blocked until `shutdown()` finishes clearing `_registered_ops`.
            self.assertFalse(reg_finished.wait(timeout=0.03))

            allow_shutdown_return.set()
            t_shut.join(timeout=5.0)
            t_reg.join(timeout=5.0)
        finally:
            allow_shutdown_return.set()
            qs.get_lib = real_get_lib  # type: ignore[assignment]

        self.assertEqual(errors, [])
        self.assertTrue(reg_finished.is_set())
        gc.collect()
        self.assertEqual(qs.PluginRegistry.list_ops(), ["py.test.det_survivor"])
        self.assertIn(b"py.test.det_survivor", qs.PluginRegistry._registered_ops)

        qs.PluginRegistry.freeze()
        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        qs.PluginRegistry.invoke_op("py.test.det_survivor", ctx)
        self.assertEqual(invoked["n"], 1)

    def test_python_register_op_distinct_non_utf8_bytes_retained(self) -> None:
        calls = {"ff": 0, "fe": 0}

        def _register_pair() -> None:
            @qs.OpInvokeFn
            def _cb_ff(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
                calls["ff"] += 1
                return 0

            @qs.OpInvokeFn
            def _cb_fe(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
                calls["fe"] += 1
                return 0

            for raw_name, cb in ((b"py.probe.\xff", _cb_ff), (b"py.probe.\xfe", _cb_fe)):
                desc = qs.OpDesc(
                    abi_version=qs.QS_PLUGIN_ABI_VERSION,
                    backends_mask=qs.QS_BACKEND_MASK_ALL,
                    min_inputs=0,
                    max_inputs=1,
                    num_outputs=0,
                    flags=qs.QS_OP_FLAG_DETERMINISTIC,
                    name=raw_name,
                    userdata=None,
                    invoke=cb,
                )
                qs.PluginRegistry.register_op(desc)

        _register_pair()
        gc.collect()
        self.assertEqual(qs.PluginRegistry.op_count(), 2)
        self.assertEqual(len(qs.PluginRegistry._registered_ops), 2)
        self.assertIn(b"py.probe.\xff", qs.PluginRegistry._registered_ops)
        self.assertIn(b"py.probe.\xfe", qs.PluginRegistry._registered_ops)

        qs.PluginRegistry.freeze()
        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        qs.PluginRegistry.invoke_op(b"py.probe.\xff", ctx)
        qs.PluginRegistry.invoke_op(b"py.probe.\xfe", ctx)
        self.assertEqual(calls, {"ff": 1, "fe": 1})

    def test_list_ops_returns_error_on_closed_during_shutdown(self) -> None:
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        include_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "include")
        )
        c_src = """
#include <stddef.h>
#include "quicksilver_ext.h"
typedef int (*ListOpsFn)(char*, size_t, size_t*, size_t*);
static ListOpsFn g_list_fn = NULL;
static int g_closed_rc = 99;
void qs_set_list_fn(ListOpsFn fn) { g_list_fn = fn; g_closed_rc = 99; }
int qs_closed_list_rc(void) { return g_closed_rc; }
int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
    (void)host;
    info->abi_version = QS_PLUGIN_ABI_VERSION;
    info->name = "closed_list_probe";
    return 0;
}
void qs_plugin_shutdown(void) {
    if (g_list_fn) {
        size_t cnt = 0, req = 0;
        g_closed_rc = g_list_fn(NULL, 0, &cnt, &req);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "closed_list_probe.c")
            out_path = os.path.join(tmpdir, f"libclosed_list_probe{suffix}")
            with open(src_path, "w", encoding="utf-8") as fh:
                fh.write(c_src)
            subprocess.run(
                ["cc", "-shared", "-fPIC", "-O2", f"-I{include_dir}", src_path, "-o", out_path],
                check=True,
                capture_output=True,
            )

            plug = ctypes.CDLL(out_path)
            plug.qs_set_list_fn.argtypes = [ctypes.c_void_p]
            plug.qs_set_list_fn.restype = None
            plug.qs_closed_list_rc.argtypes = []
            plug.qs_closed_list_rc.restype = ctypes.c_int

            list_fn_addr = ctypes.cast(qs.get_lib().qs_ext_list_ops, ctypes.c_void_p).value
            plug.qs_set_list_fn(list_fn_addr)

            qs.PluginRegistry.load_plugin(out_path)
            qs.PluginRegistry.freeze()
            qs.shutdown()

            self.assertEqual(int(plug.qs_closed_list_rc()), -1)

    def test_null_arg_registry_call_sets_error(self) -> None:
        rc = int(qs.get_lib().qs_ext_register_op(None))
        self.assertEqual(rc, -1)
        self.assertIn("null descriptor", qs.last_error())

    def test_python_register_op_rejects_deinit_callback(self) -> None:
        @qs.OpInvokeFn
        def _invoke(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            return 0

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
            invoke=_invoke,
            deinit=_deinit,
        )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.register_op(desc)
        self.assertFalse(qs.PluginRegistry.has_op("py.test.nonnull_deinit"))

    def test_stale_registry_error_cleared_by_non_registry_call(self) -> None:
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin("/nonexistent/quicksilver/stale_marker_xyz.dylib")
        self.assertIn("stale_marker_xyz", qs.last_error())

        with self.assertRaises(qs.QuicksilverError):
            qs.init_backend(999)
        self.assertNotIn("stale_marker_xyz", qs.last_error())

    def test_error_handling(self) -> None:
        with self.assertRaises(qs.QuicksilverError):
            qs.init_backend(999)
        with self.assertRaises(qs.QuicksilverError):
            qs.load_backend("/nonexistent/quicksilver/libmissing_backend.dylib")
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin("/nonexistent/quicksilver/libmissing_plugin.dylib")
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_entrypoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "qs_plugin_init_rdna4",
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_entrypoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "qs_plugin_init_metal",
                "qs_plugin_shutdown_metal",
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_backend(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                qs.BackendKind.RDNA4_HSA,
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_backend(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                999,
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_endpoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "rdna4-gfx1201",
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_endpoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "../invalid",
            )
        with self.assertRaises(ValueError):
            qs.is_backend_loaded(300)


if __name__ == "__main__":
    unittest.main()
