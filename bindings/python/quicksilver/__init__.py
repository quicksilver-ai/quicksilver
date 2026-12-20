"""Zero-dependency Python bindings for the Quicksilver GPU compute runtime."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Any

from ._lib import (
    _C_SIGNATURES,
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
    validate_c_value,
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


# C functions whose `c_char_p` argument accepts a filesystem path (`str | bytes | os.PathLike`).
_PATH_C_ARGS: frozenset[tuple[str, int]] = frozenset({("qs_backend_load", 0)})
# C functions whose `c_char_p` argument is an output buffer (may be `None` or a `ctypes.Array`).
_BUFFER_C_ARGS: frozenset[tuple[str, int]] = frozenset({("qs_ext_list_ops", 0)})


def _call_c(fn_name: str, *args: Any, lib: Any = None) -> Any:
    """Single ctypes boundary helper that every C ABI call in this module passes through.

    Validates every argument against its authoritative C signature in ``_lib._C_SIGNATURES``:
    - C strings/paths: refuses embedded NUL bytes instead of silently truncating at ``c_char_p``.
    - C integers: range-checks against the exact C type width & signedness (refusing wrap/bool/float).
    - C pointers: range-checks integer handles against ``c_void_p``.
    """
    argtypes, _ = _C_SIGNATURES[fn_name]
    if len(args) != len(argtypes):
        raise TypeError(f"{fn_name} expects {len(argtypes)} argument(s), got {len(args)}")
    checked = [
        validate_c_value(
            argtype,
            arg,
            f"{fn_name}[{idx}]",
            allow_none=(fn_name, idx) in _BUFFER_C_ARGS,
            allow_str=True,
            allow_path=(fn_name, idx) in _PATH_C_ARGS,
            allow_buffer=(fn_name, idx) in _BUFFER_C_ARGS,
        )
        for idx, (argtype, arg) in enumerate(zip(argtypes, args))
    ]
    target_lib = get_lib() if lib is None else lib
    return getattr(target_lib, fn_name)(*checked)


def _decode_cstr(raw: bytes | None) -> str:
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def abi_version() -> int:
    """Return the C ABI version reported by ``libquicksilver``."""
    return int(_call_c("qs_abi_version"))


def version() -> str:
    """Return the semantic version string reported by ``libquicksilver``."""
    return _decode_cstr(_call_c("qs_version_string"))


def last_error() -> str:
    """Return the last runtime error message recorded by ``libquicksilver``."""
    return _decode_cstr(_call_c("qs_ext_last_error"))


def init_backend(kind: BackendKind | int) -> None:
    """Select and initialize the active GPU backend."""
    rc = int(_call_c("qs_ext_init_backend", kind))
    if rc != 0:
        detail = last_error()
        suffix = f": {detail}" if detail else ""
        raise QuicksilverError(f"Failed to initialize backend {kind!r} (rc={rc}){suffix}")


def shutdown() -> None:
    """Close the global custom-op registry first, then tear down the active runtime backend.

    Holds ``PluginRegistry._ops_lock`` across the native call and dict clear so a concurrent
    ``register_op`` is serialized against shutdown (P19). Raises ``QuicksilverError`` while
    readers (for example a live ``invoke_op`` callback) are active, leaving both the frozen
    registry and the active runtime untouched without clearing the dict.
    Once shutdown succeeds, the global registry remains permanently closed for the rest of
    the process lifetime; subsequent registry calls and repeated ``shutdown()`` raise
    ``QuicksilverError``.
    """
    with PluginRegistry._ops_lock:
        rc = int(_call_c("qs_ext_shutdown"))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to shut down Quicksilver runtime (rc={rc}){suffix}")
        PluginRegistry._registered_ops.clear()


def load_backend(path: str | os.PathLike[str]) -> None:
    """Dynamically load a modular backend extension shared library."""
    rc = int(_call_c("qs_backend_load", path))
    if rc != 0:
        detail = last_error()
        suffix = f": {detail}" if detail else ""
        raise QuicksilverError(f"Failed to load backend extension {str(path)!r} (rc={rc}){suffix}")


def discover_backends() -> int:
    """Discover and load backend extensions from ``QUICKSILVER_BACKEND_PATH`` and ``.quickpack/backends``."""
    return int(_call_c("qs_backend_discover"))


def is_backend_loaded(kind: BackendKind | int) -> bool:
    """Return True if a modular backend extension for ``kind`` is loaded."""
    return bool(_call_c("qs_backend_is_loaded", kind))


def backend_name(kind: BackendKind | int) -> str | None:
    """Return the loaded backend extension name for ``kind``, or None if not loaded."""
    raw = _call_c("qs_backend_name", kind)
    if raw is None:
        return None
    return raw.decode("utf-8", errors="replace")


class Arena:
    """Static 256-byte-aligned bump-pointer scratch arena (context manager)."""

    def __init__(self, capacity_bytes: int) -> None:
        # Validate against c_size_t first (rejects bool/float/negative/overflow), then require > 0.
        checked_cap = validate_c_value(ctypes.c_size_t, capacity_bytes, "capacity_bytes")
        if checked_cap <= 0:
            raise ValueError(f"capacity_bytes must be > 0, got {checked_cap}")
        self._lib = get_lib()
        handle = _call_c("qs_ext_arena_create", checked_cap, lib=self._lib)
        if not handle:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(
                f"Failed to allocate Arena of {checked_cap} bytes{suffix}"
            )
        self._handle: int | None = int(handle)

    @property
    def handle(self) -> int:
        if self._handle is None:
            raise QuicksilverError("Arena has been closed")
        return self._handle

    def reset(self) -> None:
        """Reset bump pointer to zero without freeing backing memory."""
        _call_c("qs_ext_arena_reset", self.handle, lib=self._lib)

    @property
    def used(self) -> int:
        """Current allocated bytes in the arena."""
        return int(_call_c("qs_ext_arena_used", self.handle, lib=self._lib))

    @property
    def high_water(self) -> int:
        """Peak allocated bytes observed in the arena."""
        return int(_call_c("qs_ext_arena_high_water", self.handle, lib=self._lib))

    def close(self) -> None:
        """Destroy the underlying native arena (idempotent)."""
        if self._handle is not None:
            handle = self._handle
            self._handle = None
            _call_c("qs_ext_arena_destroy", handle, lib=self._lib)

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
        handle = _call_c("qs_ext_graph_create", lib=self._lib)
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
        return int(_call_c("qs_ext_graph_cmd_count", self.handle, lib=self._lib))

    def close(self) -> None:
        """Destroy the underlying native replay graph (idempotent)."""
        if self._handle is not None:
            handle = self._handle
            self._handle = None
            _call_c("qs_ext_graph_destroy", handle, lib=self._lib)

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
    """Interface to the global Quicksilver custom-op registry."""

    _ops_lock: threading.Lock = threading.Lock()
    _registered_ops: dict[bytes, OpDesc] = {}

    @classmethod
    def op_count(cls) -> int:
        """Return the number of currently registered custom ops."""
        count = ctypes.c_size_t(0)
        rc = int(_call_c("qs_ext_op_count", ctypes.byref(count)))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to query op count (rc={rc}){suffix}")
        return int(count.value)

    @classmethod
    def has_op(cls, name: str | bytes) -> bool:
        """Return True if a custom op named ``name`` is registered."""
        rc = int(_call_c("qs_ext_has_op", name))
        if rc < 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to query op {name!r} (rc={rc}){suffix}")
        return rc != 0

    @classmethod
    def list_ops(cls) -> list[str]:
        """Return the list of all registered custom op names."""
        lib = get_lib()
        count = ctypes.c_size_t(0)
        required = ctypes.c_size_t(0)
        rc = int(
            _call_c(
                "qs_ext_list_ops",
                None,
                0,
                ctypes.byref(count),
                ctypes.byref(required),
                lib=lib,
            )
        )
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to list ops (rc={rc}){suffix}")
        cap = int(required.value)
        while cap > 0:
            buf = ctypes.create_string_buffer(cap)
            written = ctypes.c_size_t(0)
            needed = ctypes.c_size_t(0)
            rc = int(
                _call_c(
                    "qs_ext_list_ops",
                    buf,
                    cap,
                    ctypes.byref(written),
                    ctypes.byref(needed),
                    lib=lib,
                )
            )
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
            rc = int(_call_c("qs_ext_freeze"))
            if rc != 0:
                detail = last_error()
                suffix = f": {detail}" if detail else ""
                raise QuicksilverError(f"Failed to freeze plugin registry (rc={rc}){suffix}")

    @classmethod
    def register_op(cls, desc: OpDesc) -> None:
        """Register an in-process custom op descriptor (Python ops must use ``deinit=None``)."""
        if not isinstance(desc, OpDesc):
            raise TypeError(f"desc must be an OpDesc instance, got {type(desc).__name__}")
        if bool(desc.deinit):
            raise QuicksilverError(
                "Python custom ops must register with deinit=None; PluginRegistry owns callback lifetime"
            )
        raw_name = desc.name
        op_key = bytes(raw_name) if raw_name is not None else None
        with cls._ops_lock:
            rc = int(_call_c("qs_ext_register_op", ctypes.byref(desc)))
            if rc != 0:
                detail = last_error()
                suffix = f": {detail}" if detail else ""
                raise QuicksilverError(f"Failed to register op (rc={rc}){suffix}")
            if op_key is not None:
                cls._registered_ops[op_key] = desc

    @classmethod
    def invoke_op(cls, name: str | bytes, ctx: OpContext) -> None:
        """Invoke a registered custom op by name."""
        rc = int(_call_c("qs_ext_invoke_op", name, ctypes.byref(ctx)))
        if rc != 0:
            detail = last_error()
            suffix = f": {detail}" if detail else ""
            raise QuicksilverError(f"Failed to invoke op {name!r} (rc={rc}){suffix}")
