"""Headless unit tests for Quicksilver Python C ABI bindings."""

from __future__ import annotations

import ctypes
import gc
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
        # Every test must leave the runtime in a state that shuts down cleanly.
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
        # While building, invoke is refused; freeze commits the registry for invocation.
        with self.assertRaises(qs.QuicksilverError):
            reg.invoke_op("py.test.noop", ctx)
        self.assertEqual(invoked["count"], 0)

        reg.freeze()
        reg.invoke_op("py.test.noop", ctx)
        self.assertEqual(invoked["count"], 1)
        self.assertEqual(invoked["backend_kind"], int(qs.BackendKind.METAL))

        # After freeze, registration is refused.
        with self.assertRaises(qs.QuicksilverError):
            reg.register_op(desc)
        # An op name cannot be overridden: flag bit (1 << 3) is forbidden.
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
        self.assertIn("py.test.gc_safe", qs.PluginRegistry._registered_ops)

        qs.PluginRegistry.freeze()
        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        qs.PluginRegistry.invoke_op("py.test.gc_safe", ctx)
        self.assertEqual(calls["n"], 1)

        # A successful shutdown frees the registry and clears the retained descriptors.
        qs.shutdown()
        self.assertNotIn("py.test.gc_safe", qs.PluginRegistry._registered_ops)

        # The registry is back in building, so a fresh registration succeeds again.
        _register_ephemeral()
        self.assertIn("py.test.gc_safe", qs.PluginRegistry._registered_ops)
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
                result["ops_intact"] = "py.test.reentrant_shutdown" in qs.PluginRegistry._registered_ops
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
        self.assertIn("py.test.reentrant_shutdown", qs.PluginRegistry._registered_ops)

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
                    seen = qs.PluginRegistry.list_ops()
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
