"""Zero-dependency Python bindings for the Quicksilver GPU compute runtime."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Any

from ._lib import (
    QS_BACKEND_MASK_ALL,
    QS_BACKEND_MASK_CUDA,
    QS_BACKEND_MASK_HIP,
    QS_BACKEND_MASK_METAL,
    QS_BACKEND_MASK_RDNA4,
    QS_OP_FLAG_DETERMINISTIC,
    QS_OP_FLAG_INPLACE,
    QS_OP_FLAG_REPLAYABLE,
    QS_PLUGIN_ABI_VERSION,
    QUICKSILVER_ABI_VERSION,
    QUICKSILVER_VERSION_MAJOR,
    QUICKSILVER_VERSION_MINOR,
    QUICKSILVER_VERSION_PATCH,
    BackendKind,
    DType,
    OpContext,
    OpDeinitFn,
    OpDesc,
    OpInvokeFn,
    QuicksilverError,
    TensorView,
    find_library,
    get_lib,
    load_lib,
    loaded_library_path,
)

__version__ = (
    f"{QUICKSILVER_VERSION_MAJOR}."
    f"{QUICKSILVER_VERSION_MINOR}."
    f"{QUICKSILVER_VERSION_PATCH}"
)

__all__ = [
    "__version__",
    "QUICKSILVER_VERSION_MAJOR",
    "QUICKSILVER_VERSION_MINOR",
    "QUICKSILVER_VERSION_PATCH",
    "QUICKSILVER_ABI_VERSION",
    "QS_PLUGIN_ABI_VERSION",
    "QS_BACKEND_MASK_METAL",
    "QS_BACKEND_MASK_CUDA",
    "QS_BACKEND_MASK_HIP",
    "QS_BACKEND_MASK_RDNA4",
    "QS_BACKEND_MASK_ALL",
    "QS_OP_FLAG_DETERMINISTIC",
    "QS_OP_FLAG_INPLACE",
    "QS_OP_FLAG_REPLAYABLE",
    "QuicksilverError",
    "BackendKind",
    "DType",
    "TensorView",
    "OpContext",
    "OpDesc",
    "OpInvokeFn",
    "OpDeinitFn",
    "Arena",
    "ReplayGraph",
    "PluginRegistry",
    "abi_version",
    "version",
    "last_error",
    "init_backend",
    "shutdown",
    "load_backend",
    "discover_backends",
    "is_backend_loaded",
    "backend_name",
    "find_library",
    "load_lib",
    "loaded_library_path",
]


def _encode_path(path: str | os.PathLike[str]) -> bytes:
    return os.fsencode(path)


def _decode_cstr(raw: bytes | None) -> str:
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def _validate_backend_u8(kind: BackendKind | int) -> int:
    val = int(kind)
    if val < 0 or val > 255:
        raise ValueError(f"backend kind must fit in uint8 (0..255), got {val}")
    return val


def abi_version() -> int:
    """Return the C ABI version reported by ``libquicksilver``."""
    return int(get_lib().qs_abi_version())


def version() -> str:
    """Return the semantic version string reported by ``libquicksilver``."""
    return _decode_cstr(get_lib().qs_version_string())


def last_error() -> str:
    """Return the last runtime error message recorded by ``libquicksilver``."""
    return _decode_cstr(get_lib().qs_ext_last_error())


def init_backend(kind: BackendKind | int) -> None:
    """Select and initialize the active GPU backend."""
    rc = int(get_lib().qs_ext_init_backend(int(kind)))
    if rc != 0:
        detail = last_error()
        suffix = f": {detail}" if detail else ""
        raise QuicksilverError(f"Failed to initialize backend {kind!r} (rc={rc}){suffix}")


def shutdown() -> None:
    """Tear down the active runtime backend and shut down the global plugin registry.

    Holds ``PluginRegistry._ops_lock`` across the native call and dict clear so a concurrent
    ``register_op`` is serialized against shutdown (P19). Raises ``QuicksilverError`` while
    readers (for example a live ``invoke_op`` callback) are active without clearing the dict.
    Once shutdown succeeds, the global registry remains permanently closed for the rest of
    the process lifetime; subsequent registry calls and repeated ``shutdown()`` raise
    ``QuicksilverError``.
    """
    with PluginRegistry._ops_lock:
        rc = int(get_lib().qs_ext_shutdown())
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to shut down Quicksilver runtime (rc={rc}){suffix}")
        PluginRegistry._registered_ops.clear()


def load_backend(path: str | os.PathLike[str]) -> None:
    """Dynamically load a modular backend extension shared library."""
    rc = int(get_lib().qs_backend_load(_encode_path(path)))
    if rc != 0:
        detail = last_error()
        suffix = f": {detail}" if detail else ""
        raise QuicksilverError(f"Failed to load backend extension {str(path)!r} (rc={rc}){suffix}")


def discover_backends() -> int:
    """Discover and load backend extensions from ``QUICKSILVER_BACKEND_PATH`` and ``.quickpack/backends``."""
    return int(get_lib().qs_backend_discover())


def is_backend_loaded(kind: BackendKind | int) -> bool:
    """Return True if a modular backend extension for ``kind`` is loaded."""
    return bool(get_lib().qs_backend_is_loaded(_validate_backend_u8(kind)))


def backend_name(kind: BackendKind | int) -> str | None:
    """Return the loaded backend extension name for ``kind``, or None if not loaded."""
    raw = get_lib().qs_backend_name(_validate_backend_u8(kind))
    if raw is None:
        return None
    return raw.decode("utf-8", errors="replace")


class Arena:
    """Static 256-byte-aligned bump-pointer scratch arena (context manager)."""

    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes <= 0:
            raise ValueError(f"capacity_bytes must be > 0, got {capacity_bytes}")
        self._lib = get_lib()
        handle = self._lib.qs_ext_arena_create(int(capacity_bytes))
        if not handle:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(
                f"Failed to allocate Arena of {capacity_bytes} bytes{suffix}"
            )
        self._handle: int | None = int(handle)

    @property
    def handle(self) -> int:
        if self._handle is None:
            raise QuicksilverError("Arena has been closed")
        return self._handle

    def reset(self) -> None:
        """Reset bump pointer to zero without freeing backing memory."""
        self._lib.qs_ext_arena_reset(self.handle)

    @property
    def used(self) -> int:
        """Current allocated bytes in the arena."""
        return int(self._lib.qs_ext_arena_used(self.handle))

    @property
    def high_water(self) -> int:
        """Peak allocated bytes observed in the arena."""
        return int(self._lib.qs_ext_arena_high_water(self.handle))

    def close(self) -> None:
        """Destroy the underlying native arena (idempotent)."""
        if self._handle is not None:
            handle = self._handle
            self._handle = None
            self._lib.qs_ext_arena_destroy(handle)

    def __enter__(self) -> Arena:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ReplayGraph:
    """Zero-allocation command-buffer replay graph (context manager)."""

    def __init__(self) -> None:
        self._lib = get_lib()
        handle = self._lib.qs_ext_graph_create()
        if not handle:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to create ReplayGraph{suffix}")
        self._handle: int | None = int(handle)

    @property
    def handle(self) -> int:
        if self._handle is None:
            raise QuicksilverError("ReplayGraph has been closed")
        return self._handle

    @property
    def cmd_count(self) -> int:
        """Number of recorded commands in this graph."""
        return int(self._lib.qs_ext_graph_cmd_count(self.handle))

    def close(self) -> None:
        """Destroy the underlying native replay graph (idempotent)."""
        if self._handle is not None:
            handle = self._handle
            self._handle = None
            self._lib.qs_ext_graph_destroy(handle)

    def __enter__(self) -> ReplayGraph:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class PluginRegistry:
    """Interface to the global Quicksilver dynamic plugin and custom-op registry."""

    _ops_lock: threading.Lock = threading.Lock()
    _registered_ops: dict[bytes, OpDesc] = {}

    @classmethod
    def load_plugin(cls, path: str | os.PathLike[str]) -> None:
        """Load a dynamic plugin shared library (``.dylib`` / ``.so``)."""
        rc = int(get_lib().qs_ext_load_plugin(_encode_path(path)))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to load plugin {str(path)!r} (rc={rc}){suffix}")

    @classmethod
    def load_plugin_entrypoint(
        cls,
        path: str | os.PathLike[str],
        init_symbol: str,
        shutdown_symbol: str | None = None,
    ) -> None:
        """Load a dynamic plugin using an explicit init symbol (and optional shutdown symbol)."""
        shut_c = shutdown_symbol.encode("utf-8") if shutdown_symbol is not None else None
        rc = int(
            get_lib().qs_ext_load_plugin_entrypoint(
                _encode_path(path),
                init_symbol.encode("utf-8"),
                shut_c,
            )
        )
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(
                f"Failed to load plugin {str(path)!r} via entrypoint {init_symbol!r} (rc={rc}){suffix}"
            )

    @classmethod
    def load_plugin_for_backend(
        cls,
        path: str | os.PathLike[str],
        kind: BackendKind | int,
    ) -> None:
        """Load a dynamic plugin trying ``qs_plugin_init_<backend>``, falling back to ``qs_plugin_init``."""
        rc = int(get_lib().qs_ext_load_plugin_for_backend(_encode_path(path), int(kind)))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(
                f"Failed to load plugin {str(path)!r} for backend {kind!r} (rc={rc}){suffix}"
            )

    @classmethod
    def load_plugin_for_endpoint(
        cls,
        path: str | os.PathLike[str],
        endpoint: str,
    ) -> None:
        """Load a dynamic plugin using hierarchical endpoint resolution (e.g. ``rdna4-gfx1201``)."""
        rc = int(
            get_lib().qs_ext_load_plugin_for_endpoint(
                _encode_path(path),
                endpoint.encode("utf-8"),
            )
        )
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(
                f"Failed to load plugin {str(path)!r} for endpoint {endpoint!r} (rc={rc}){suffix}"
            )

    @classmethod
    def load_plugins_dir(cls, dir_path: str | os.PathLike[str]) -> int:
        """Load all plugins from a directory and return the count loaded."""
        loaded = ctypes.c_size_t(0)
        rc = int(
            get_lib().qs_ext_load_plugins_dir(
                _encode_path(dir_path), ctypes.byref(loaded)
            )
        )
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(
                f"Failed to load plugins from {str(dir_path)!r} (rc={rc}){suffix}"
            )
        return int(loaded.value)

    @classmethod
    def load_plugins_env(cls) -> int:
        """Load plugins from ``QUICKSILVER_PLUGIN_PATH`` and return the count loaded."""
        loaded = ctypes.c_size_t(0)
        rc = int(get_lib().qs_ext_load_plugins_env(ctypes.byref(loaded)))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(
                f"Failed to load plugins from QUICKSILVER_PLUGIN_PATH (rc={rc}){suffix}"
            )
        return int(loaded.value)

    @classmethod
    def plugin_count(cls) -> int:
        """Return the number of currently loaded dynamic plugins."""
        return int(get_lib().qs_ext_plugin_count())

    @classmethod
    def op_count(cls) -> int:
        """Return the number of currently registered custom ops."""
        return int(get_lib().qs_ext_op_count())

    @classmethod
    def has_op(cls, name: str | bytes) -> bool:
        """Return True if a custom op named ``name`` is registered."""
        raw_name = bytes(name) if isinstance(name, (bytes, bytearray)) else name.encode("utf-8")
        return bool(get_lib().qs_ext_has_op(raw_name))

    @classmethod
    def list_ops(cls) -> list[str]:
        """Return the list of all registered custom op names."""
        lib = get_lib()
        count = ctypes.c_size_t(0)
        required = ctypes.c_size_t(0)
        rc = int(lib.qs_ext_list_ops(None, 0, ctypes.byref(count), ctypes.byref(required)))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to list ops (rc={rc}){suffix}")
        cap = int(required.value)
        while cap > 0:
            buf = ctypes.create_string_buffer(cap)
            written = ctypes.c_size_t(0)
            needed = ctypes.c_size_t(0)
            rc = int(lib.qs_ext_list_ops(buf, cap, ctypes.byref(written), ctypes.byref(needed)))
            if rc != 0:
                detail = last_error()
                suffix = f": {detail}" if detail else ""
                raise QuicksilverError(f"Failed to list ops (rc={rc}){suffix}")
            req_bytes = int(needed.value)
            if req_bytes == 0:
                return []
            if req_bytes <= cap:
                raw = buf.raw[:req_bytes]
                parts = raw.split(b"\0")[: written.value]
                return [part.decode("utf-8", errors="replace") for part in parts]
            # Names were added between the sizing call and the copy; retry with the larger size.
            cap = req_bytes
        return []

    @classmethod
    def freeze(cls) -> None:
        """Freeze the global registry, committing all registered ops for invocation."""
        with cls._ops_lock:
            rc = int(get_lib().qs_ext_freeze())
            if rc != 0:
                detail = last_error()
                suffix = f": {detail}" if detail else ""
                raise QuicksilverError(f"Failed to freeze plugin registry (rc={rc}){suffix}")

    @classmethod
    def register_op(cls, desc: OpDesc) -> None:
        """Register an in-process custom op descriptor (Python ops must use ``deinit=None``)."""
        if bool(desc.deinit):
            raise QuicksilverError(
                "Python custom ops must register with deinit=None; PluginRegistry owns callback lifetime"
            )
        raw_name = desc.name
        op_key = bytes(raw_name) if raw_name is not None else None
        with cls._ops_lock:
            rc = int(get_lib().qs_ext_register_op(ctypes.byref(desc)))
            if rc != 0:
                detail = last_error()
                suffix = f": {detail}" if detail else ""
                raise QuicksilverError(f"Failed to register op (rc={rc}){suffix}")
            if op_key is not None:
                cls._registered_ops[op_key] = desc

    @classmethod
    def invoke_op(cls, name: str | bytes, ctx: OpContext) -> None:
        """Invoke a registered custom op by name."""
        raw_name = bytes(name) if isinstance(name, (bytes, bytearray)) else name.encode("utf-8")
        rc = int(get_lib().qs_ext_invoke_op(raw_name, ctypes.byref(ctx)))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to invoke op {name!r} (rc={rc}){suffix}")
