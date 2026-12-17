"""Headless unit tests for Quicksilver Python C ABI bindings."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import textwrap
import unittest

import quicksilver as qs


def _run_isolated(case: unittest.TestCase, body: str) -> None:
    """Run a lifecycle test in a fresh Python process so `qs.shutdown()` (permanent Closed, 7b)
    cannot affect sibling tests and no test-only reset symbol is needed in `libquicksilver`."""
    script = (
        "import ctypes, gc, os, subprocess, sys, tempfile, threading, time\n"
        "import quicksilver as qs\n"
        "qs.load_lib()\n"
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

    def test_plugin_registry_roundtrip(self) -> None:
        _run_isolated(
            self,
            """
            reg = qs.PluginRegistry()
            assert reg.plugin_count() == 0
            assert reg.op_count() == 0
            assert reg.list_ops() == []
            assert not reg.has_op("py.test.noop")

            invoked = {"count": 0, "backend_kind": -1}

            @qs.OpInvokeFn
            def _invoke(ctx_ptr, _userdata):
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
            assert invoked["count"] == 0

            reg.freeze()
            reg.invoke_op("py.test.noop", ctx)
            assert invoked["count"] == 1
            assert invoked["backend_kind"] == int(qs.BackendKind.METAL)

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
            calls = {"n": 0}

            def _register_ephemeral():
                @qs.OpInvokeFn
                def _ephemeral_invoke(_ctx_ptr, _userdata):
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
            assert b"py.test.gc_safe" in qs.PluginRegistry._registered_ops

            qs.PluginRegistry.freeze()
            ctx = qs.OpContext(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backend_kind=int(qs.BackendKind.METAL),
            )
            qs.PluginRegistry.invoke_op("py.test.gc_safe", ctx)
            assert calls["n"] == 1

            # A successful shutdown closes the global registry permanently and clears retained thunks.
            qs.shutdown()
            assert qs.PluginRegistry._registered_ops == {}

            # Rev 4 addendum 7b: post-shutdown registration must fail with Closed and leave dict empty.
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
            @qs.OpInvokeFn
            def _invoke(_ctx_ptr, _userdata):
                return 0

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

            # Rev 4 addendum 7b: every subsequent registry operation and repeated shutdown fails Closed.
            for label, fn in (
                ("shutdown", qs.shutdown),
                ("freeze", qs.PluginRegistry.freeze),
                ("list_ops", qs.PluginRegistry.list_ops),
                ("register_op", lambda: qs.PluginRegistry.register_op(desc)),
                ("invoke_op", lambda: qs.PluginRegistry.invoke_op("py.test.perm_closed", ctx)),
                ("load_plugin", lambda: qs.PluginRegistry.load_plugin("/nonexistent/plugin.dylib")),
            ):
                try:
                    fn()
                    raise AssertionError(f"{label} unexpectedly succeeded after shutdown")
                except qs.QuicksilverError as exc:
                    assert "closed" in str(exc).lower(), f"{label}: unexpected error {exc!r}"

            assert not qs.PluginRegistry.has_op("py.test.perm_closed")
            assert qs.PluginRegistry.op_count() == 0
            assert qs.PluginRegistry._registered_ops == {}
            """,
        )

    def test_shutdown_reentrant_from_invoke_fails_busy(self) -> None:
        _run_isolated(
            self,
            """
            result = {"raised": False, "ops_intact": False, "detail": ""}

            @qs.OpInvokeFn
            def _invoke(_ctx_ptr, _userdata):
                try:
                    qs.shutdown()
                except qs.QuicksilverError as exc:
                    result["raised"] = True
                    result["detail"] = str(exc)
                with qs.PluginRegistry._ops_lock:
                    result["ops_intact"] = (
                        b"py.test.reentrant_shutdown" in qs.PluginRegistry._registered_ops
                    )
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

            assert result["raised"], result["detail"]
            assert result["ops_intact"]
            assert b"py.test.reentrant_shutdown" in qs.PluginRegistry._registered_ops

            # Once invocation returns, no reader pins the registry and shutdown succeeds.
            qs.shutdown()
            assert qs.PluginRegistry._registered_ops == {}
            """,
        )

    def test_list_ops_racing_shutdown(self) -> None:
        _run_isolated(
            self,
            """
            @qs.OpInvokeFn
            def _invoke(_ctx_ptr, _userdata):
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
        # Rev 3 P19 + 7b: `_ops_lock` serializes `register_op` and `shutdown`; once `shutdown()`
        # lands, the global registry is permanently Closed and `_registered_ops` is empty.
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

                            @qs.OpInvokeFn
                            def _cb(_ctx_ptr, _userdata):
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
        # Direction 1: `shutdown()` holds `_ops_lock` across native `qs_ext_shutdown` + dict clear,
        # blocking a concurrent `register_op()` until the clear completes (after which `register_op`
        # sees Closed and leaves `_registered_ops` empty).
        _run_isolated(
            self,
            """
            @qs.OpInvokeFn
            def _seed_invoke(_ctx_ptr, _userdata):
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
                        @qs.OpInvokeFn
                        def _late_cb(_ctx_ptr, _userdata):
                            return 0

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
                # Must stay blocked on `_ops_lock` until `shutdown()` finishes clearing dict.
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

        # Direction 2: `register_op()` holds `_ops_lock` across native `qs_ext_register_op` +
        # dict insert, blocking a concurrent `shutdown()` so `shutdown()` cannot clear the dict
        # BEFORE `register_op()` inserts a stale thunk.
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
                        @qs.OpInvokeFn
                        def _cb(_ctx_ptr, _userdata):
                            return 0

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
                # Must stay blocked on `_ops_lock` until `register_op()` inserts into dict.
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
            calls = {"ff": 0, "fe": 0}

            def _register_pair():
                @qs.OpInvokeFn
                def _cb_ff(_ctx_ptr, _userdata):
                    calls["ff"] += 1
                    return 0

                @qs.OpInvokeFn
                def _cb_fe(_ctx_ptr, _userdata):
                    calls["fe"] += 1
                    return 0

                for raw_name, cb in ((b"py.probe.\\xff", _cb_ff), (b"py.probe.\\xfe", _cb_fe)):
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
            assert calls == {"ff": 1, "fe": 1}
            qs.shutdown()
            """,
        )

    def test_list_ops_returns_error_on_closed_during_shutdown(self) -> None:
        include_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "include")
        )
        c_src = (
            '#include <stddef.h>\n'
            '#include "quicksilver_ext.h"\n'
            'typedef int (*ListOpsFn)(char*, size_t, size_t*, size_t*);\n'
            'static ListOpsFn g_list_fn = NULL;\n'
            'static int g_closed_rc = 99;\n'
            'void qs_set_list_fn(ListOpsFn fn) { g_list_fn = fn; g_closed_rc = 99; }\n'
            'int qs_closed_list_rc(void) { return g_closed_rc; }\n'
            'int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {\n'
            '    (void)host;\n'
            '    info->abi_version = QS_PLUGIN_ABI_VERSION;\n'
            '    info->name = "closed_list_probe";\n'
            '    return 0;\n'
            '}\n'
            'void qs_plugin_shutdown(void) {\n'
            '    if (g_list_fn) {\n'
            '        size_t cnt = 0, req = 0;\n'
            '        g_closed_rc = g_list_fn(NULL, 0, &cnt, &req);\n'
            '    }\n'
            '}\n'
        )
        _run_isolated(
            self,
            f"""
            suffix = ".dylib" if sys.platform == "darwin" else ".so"
            include_dir = {include_dir!r}
            c_src = {c_src!r}
            with tempfile.TemporaryDirectory() as tmpdir:
                src_path = os.path.join(tmpdir, "closed_list_probe.c")
                out_path = os.path.join(tmpdir, f"libclosed_list_probe{{suffix}}")
                with open(src_path, "w", encoding="utf-8") as fh:
                    fh.write(c_src)
                subprocess.run(
                    ["cc", "-shared", "-fPIC", "-O2", f"-I{{include_dir}}", src_path, "-o", out_path],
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

                assert int(plug.qs_closed_list_rc()) == -1
            """,
        )


if __name__ == "__main__":
    unittest.main()
