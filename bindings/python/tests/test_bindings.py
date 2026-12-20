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
        "import ctypes, gc, os, sys, threading, time\n"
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
            worker_result = {"value": 0}
            entered = threading.Event()
            shutdown_failed = threading.Event()
            holder_errors = []

            @qs.OpInvokeFn
            def _worker(_ctx_ptr, _userdata):
                worker_result["value"] = 42
                return 0

            @qs.OpInvokeFn
            def _holder(ctx_ptr, _userdata):
                try:
                    entered.set()
                    assert shutdown_failed.wait(timeout=5.0)
                    # After Busy qs.shutdown() returned -1, the live reader must still be able
                    # to invoke ops and read the intact registry cleanly.
                    qs.PluginRegistry.invoke_op("py.test.busy_worker", ctx_ptr.contents)
                except BaseException as exc:
                    holder_errors.append(exc)
                    return -1
                return 0

            for name, fn in ((b"py.test.busy_worker", _worker), (b"py.test.busy_holder", _holder)):
                desc = qs.OpDesc(
                    abi_version=qs.QS_PLUGIN_ABI_VERSION,
                    backends_mask=qs.QS_BACKEND_MASK_ALL,
                    min_inputs=0,
                    max_inputs=1,
                    num_outputs=0,
                    flags=qs.QS_OP_FLAG_DETERMINISTIC,
                    name=name,
                    userdata=None,
                    invoke=fn,
                )
                qs.PluginRegistry.register_op(desc)
            qs.PluginRegistry.freeze()

            ctx = qs.OpContext(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backend_kind=int(qs.BackendKind.METAL),
            )
            t = threading.Thread(target=qs.PluginRegistry.invoke_op, args=("py.test.busy_holder", ctx))
            t.start()
            assert entered.wait(timeout=5.0)

            try:
                qs.shutdown()
                raise AssertionError("expected Busy while reader holds registry")
            except qs.QuicksilverError as exc:
                assert "busy" in str(exc).lower(), repr(exc)
            assert b"py.test.busy_worker" in qs.PluginRegistry._registered_ops

            shutdown_failed.set()
            t.join(timeout=5.0)
            assert holder_errors == [], repr(holder_errors)
            assert worker_result["value"] == 42

            # Retry now succeeds once all readers have exited.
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


class TestRuntimeDiscovery(unittest.TestCase):
    """Verify Python binding reads the runtime library layout from qpk's .qpk-runtime owner (#502)."""

    def _run_discovery(
        self,
        cwd: str,
        env_overrides: dict[str, str | None],
        pythonpath: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        from pathlib import Path

        env = os.environ.copy()
        env["PYTHONPATH"] = pythonpath or str(Path(qs.__file__).resolve().parents[1])
        env.pop("QUICKSILVER_LIB", None)
        env.pop("QUICKSILVER_HOME", None)
        env.pop("QUICKPACK_HOME", None)
        for key, val in env_overrides.items():
            if val is None:
                env.pop(key, None)
            else:
                env[key] = val
        script = (
            "import quicksilver as qs\n"
            "lib = qs.load_lib()\n"
            "print(qs.loaded_library_path())\n"
            "assert int(lib.qs_abi_version()) == qs.QUICKSILVER_ABI_VERSION\n"
        )
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_discovers_runtime_layout_from_owner_marker(self) -> None:
        import shutil
        import tempfile
        from pathlib import Path

        src_lib = Path(qs.find_library()).resolve()
        lib_name = src_lib.name
        pkg_dir = Path(qs.__file__).resolve().parent

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            outside = tmp / "outside"
            outside.mkdir()
            # Copy the Python package out of the repo tree so `pkg_file.parents[3]` has no zig-out/lib,
            # matching an installed site-packages wheel.
            site_pkg = tmp / "site_packages"
            shutil.copytree(pkg_dir, site_pkg / "quicksilver")

            # 1. Standard qpk runtime layout under QUICKPACK_HOME/current with lib_dir=lib (out-of-tree).
            qpk_home = tmp / "qpk_home"
            rt_ver = qpk_home / "toolchains" / "quicksilver" / "v1"
            (rt_ver / "lib").mkdir(parents=True)
            dst_lib = rt_ver / "lib" / lib_name
            shutil.copy2(src_lib, dst_lib)
            (rt_ver / ".qpk-runtime").write_text(
                "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=lib\n",
                encoding="utf-8",
            )
            (qpk_home / "current").symlink_to(rt_ver)

            proc = self._run_discovery(str(outside), {"QUICKPACK_HOME": str(qpk_home)}, pythonpath=str(site_pkg))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(Path(proc.stdout.strip()).resolve(), dst_lib.resolve())

            # 2. Search-order check (B1): with BOTH an in-tree zig-out/lib AND a global QUICKPACK_HOME/current
            #    present, find_library() MUST prefer the in-tree build over the global home runtime.
            in_tree = tmp / "checkout"
            (in_tree / "zig-out" / "lib").mkdir(parents=True)
            in_tree_lib = in_tree / "zig-out" / "lib" / lib_name
            shutil.copy2(src_lib, in_tree_lib)
            proc_intree = self._run_discovery(
                str(in_tree),
                {"QUICKPACK_HOME": str(qpk_home)},
                pythonpath=str(site_pkg),
            )
            self.assertEqual(proc_intree.returncode, 0, proc_intree.stderr)
            self.assertEqual(Path(proc_intree.stdout.strip()).resolve(), in_tree_lib.resolve())

            # 3. Project-pinned .quickpack/runtime symlink beats in-tree zig-out/lib.
            proj = tmp / "project"
            (proj / ".quickpack").mkdir(parents=True)
            (proj / ".quickpack" / "runtime").symlink_to(rt_ver)
            (proj / "zig-out" / "lib").mkdir(parents=True)
            shutil.copy2(src_lib, proj / "zig-out" / "lib" / lib_name)
            proc_proj = self._run_discovery(str(proj), {})
            self.assertEqual(proc_proj.returncode, 0, proc_proj.stderr)
            self.assertEqual(Path(proc_proj.stdout.strip()).resolve(), dst_lib.resolve())

            # 4. QUICKSILVER_HOME (as exported by `qpk run`) with a non-default lib_dir proves
            #    Python reads the layout from the owner marker instead of a hard-coded "lib" copy.
            custom_rt = tmp / "custom_rt"
            (custom_rt / "lib64").mkdir(parents=True)
            custom_dst = custom_rt / "lib64" / lib_name
            shutil.copy2(src_lib, custom_dst)
            (custom_rt / ".qpk-runtime").write_text(
                "v1\nversion=custom\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=lib64\n",
                encoding="utf-8",
            )
            proc_custom = self._run_discovery(str(in_tree), {"QUICKSILVER_HOME": str(custom_rt)})
            self.assertEqual(proc_custom.returncode, 0, proc_custom.stderr)
            self.assertEqual(Path(proc_custom.stdout.strip()).resolve(), custom_dst.resolve())

            # 5. Unsafe lib_dir values (control byte, traversal, slash, leading dash, '..', >128 chars,
            #    duplicate, symlink marker, FIFO marker) are refused matching manifest.isSafeName.
            for idx, bad_text in enumerate(
                (
                    "v1\nlib_dir=li\x01b\n",
                    "v1\nlib_dir=a\x0bb\n",
                    "v1\r\nlib_dir=lib\r\n",
                    "v1\nlib_dir=../lib\n",
                    "v1\nlib_dir=a/b\n",
                    "v1\nlib_dir=-lib\n",
                    "v1\nlib_dir=.\n",
                    "v1\nlib_dir=..\n",
                    "v1\nlib_dir=a..b\n",
                    f"v1\nlib_dir={'a' * 129}\n",
                    "v1\nlib_dir=lib\nlib_dir=lib\n",
                )
            ):
                bad_rt = tmp / f"bad_rt_{idx}"
                bad_rt.mkdir()
                (bad_rt / ".qpk-runtime").write_text(bad_text, encoding="utf-8")
                self.assertIsNone(qs._lib._runtime_lib_dir(bad_rt), bad_text)

            sym_rt = tmp / "sym_rt"
            sym_rt.mkdir()
            (sym_rt / ".qpk-runtime").symlink_to(rt_ver / ".qpk-runtime")
            self.assertIsNone(qs._lib._runtime_lib_dir(sym_rt))

            if hasattr(os, "mkfifo"):
                fifo_rt = tmp / "fifo_rt"
                fifo_rt.mkdir()
                os.mkfifo(fifo_rt / ".qpk-runtime")
                self.assertIsNone(qs._lib._runtime_lib_dir(fifo_rt))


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
            calls = {"n": 0}

            @qs.OpInvokeFn
            def _invoke(_ctx_ptr, _ud):
                calls["n"] += 1
                return 0

            desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=1,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC,
                name=b"py.probe.nul",
                userdata=None,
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

            assert calls["n"] == 0, f"NUL-suffixed invoke_op ran callback {calls['n']} times"

            # Control: exact registered name still works cleanly.
            assert qs.PluginRegistry.has_op("py.probe.nul")
            qs.PluginRegistry.invoke_op("py.probe.nul", ctx)
            assert calls["n"] == 1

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
            qs.OpDesc(1, abi_version=1)
        with self.assertRaises(ValueError):
            qs.TensorView(shape=(1, 2, 3, 4, 5, 6, 7, 8, 9))

        # Controls: None name, non-UTF-8 bytes without NUL, valid IntEnum, and valid shape tuple pass.
        d_null = qs.OpDesc(name=None)
        self.assertIsNone(d_null.name)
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
