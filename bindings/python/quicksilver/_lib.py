"""Low-level ctypes loader and C ABI definitions for ``libquicksilver``."""

from __future__ import annotations

import ctypes
import operator
import os
import sys
from enum import IntEnum
from pathlib import Path
from typing import Any

QUICKSILVER_VERSION_MAJOR = 0
QUICKSILVER_VERSION_MINOR = 1
QUICKSILVER_VERSION_PATCH = 0
QUICKSILVER_ABI_VERSION = 2

QS_PLUGIN_ABI_VERSION = 2
QS_OP_NAME_MAX = 256

QS_BACKEND_MASK_METAL = 1 << 0
QS_BACKEND_MASK_CUDA = 1 << 1
QS_BACKEND_MASK_HIP = 1 << 2
QS_BACKEND_MASK_RDNA4 = 1 << 3
QS_BACKEND_MASK_ALL = (
    QS_BACKEND_MASK_METAL
    | QS_BACKEND_MASK_CUDA
    | QS_BACKEND_MASK_HIP
    | QS_BACKEND_MASK_RDNA4
)

QS_OP_FLAG_DETERMINISTIC = 1 << 0
QS_OP_FLAG_INPLACE = 1 << 1
QS_OP_FLAG_REPLAYABLE = 1 << 2
# Bit (1 << 3) is reserved and forbidden: ops cannot override an existing name.


class QuicksilverError(RuntimeError):
    """Raised when a ``libquicksilver`` C ABI call fails."""


class BackendKind(IntEnum):
    """GPU backend identifier matching ``QsBackendKind`` in ``quicksilver_ext.h``."""

    METAL = 0
    CUDA = 1
    HIP = 2
    RDNA4_HSA = 3


class DType(IntEnum):
    """Element data type matching ``QsDType`` in ``quicksilver_ext.h``."""

    BOOL = 0
    UINT8 = 1
    UINT16 = 2
    UINT32 = 3
    UINT64 = 4
    INT8 = 5
    INT16 = 6
    INT32 = 7
    INT64 = 8
    FLOAT16 = 9
    FLOAT32 = 10
    BFLOAT16 = 11


_INT_CTYPES: tuple[type[Any], ...] = (
    ctypes.c_byte,
    ctypes.c_ubyte,
    ctypes.c_short,
    ctypes.c_ushort,
    ctypes.c_int,
    ctypes.c_uint,
    ctypes.c_long,
    ctypes.c_ulong,
    ctypes.c_longlong,
    ctypes.c_ulonglong,
    ctypes.c_int8,
    ctypes.c_uint8,
    ctypes.c_int16,
    ctypes.c_uint16,
    ctypes.c_int32,
    ctypes.c_uint32,
    ctypes.c_int64,
    ctypes.c_uint64,
    ctypes.c_size_t,
    ctypes.c_ssize_t,
)

_VOID_P_MAX: int = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1


def _c_int_bounds(ctype: Any) -> tuple[int, int]:
    bits = ctypes.sizeof(ctype) * 8
    if ctype(-1).value < 0:
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


def validate_c_value(
    argtype: Any,
    value: Any,
    label: str,
    *,
    allow_none: bool = False,
    allow_str: bool = False,
    allow_path: bool = False,
    allow_buffer: bool = False,
) -> Any:
    """Single ctypes boundary validator for C strings, integer ranges, pointers, and int arrays.

    Refuses embedded NUL bytes in C strings/paths and refuses out-of-range integers (or bool/float)
    so Python values never silently truncate or wrap across the ctypes ABI boundary.
    """
    if argtype is ctypes.c_char_p:
        if value is None:
            if allow_none:
                return None
            raise TypeError(f"{label} cannot be None")
        if allow_buffer and isinstance(value, ctypes.Array) and value._type_ is ctypes.c_char:
            return value
        if allow_path and isinstance(value, (str, bytes, os.PathLike)):
            raw = os.fsencode(value)
        elif isinstance(value, (bytes, bytearray)):
            raw = bytes(value)
        elif allow_str and isinstance(value, str):
            raw = value.encode("utf-8")
        else:
            raise TypeError(f"{label} expected C string bytes, got {type(value).__name__}")
        if b"\x00" in raw:
            raise ValueError(f"embedded NUL byte in {label}: {raw!r}")
        return raw

    if argtype in _INT_CTYPES:
        if isinstance(value, bool):
            raise TypeError(f"{label} must be an integer (not bool), got {value!r}")
        val = operator.index(value)
        lo, hi = _c_int_bounds(argtype)
        if val < lo or val > hi:
            raise ValueError(
                f"{label} value {val} out of range for {argtype.__name__} ({lo}..{hi})"
            )
        return val

    if argtype is ctypes.c_void_p:
        if value is None:
            return None
        if isinstance(value, bool):
            raise TypeError(f"{label} pointer cannot be bool, got {value!r}")
        if isinstance(value, int):
            if value < 0 or value > _VOID_P_MAX:
                raise ValueError(
                    f"{label} pointer {value} out of range for c_void_p (0..{_VOID_P_MAX})"
                )
            return value
        return value

    if isinstance(argtype, type) and issubclass(argtype, ctypes.Array) and argtype._type_ is ctypes.c_char:
        if value is None:
            return b""
        if isinstance(value, (bytes, bytearray)):
            raw = bytes(value)
        elif allow_str and isinstance(value, str):
            raw = value.encode("utf-8")
        else:
            raise TypeError(f"{label} expected C string bytes, got {type(value).__name__}")
        if b"\x00" in raw:
            raise ValueError(f"embedded NUL byte in {label}: {raw!r}")
        if len(raw) >= argtype._length_:
            raise ValueError(
                f"{label} length {len(raw)} must be < {argtype._length_} (NUL terminator required)"
            )
        return raw

    if isinstance(argtype, type) and issubclass(argtype, ctypes.Array) and argtype._type_ in _INT_CTYPES:
        elem_type = argtype._type_
        if isinstance(value, argtype):
            return value
        if isinstance(value, (tuple, list)):
            if len(value) > argtype._length_:
                raise ValueError(
                    f"{label} length {len(value)} exceeds fixed array length {argtype._length_}"
                )
            return argtype(
                *(
                    validate_c_value(elem_type, elem, f"{label}[{idx}]")
                    for idx, elem in enumerate(value)
                )
            )
        return value

    return value


_STRUCT_FIELD_MAPS: dict[type[Any], dict[str, Any]] = {}


class _CheckedStructure(ctypes.Structure):
    """ctypes.Structure base that validates every field through ``validate_c_value``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        cls = type(self)
        fields = cls._fields_
        if len(args) > len(fields):
            raise TypeError(
                f"{cls.__name__} takes at most {len(fields)} positional arguments "
                f"({len(args)} given)"
            )
        field_map = _STRUCT_FIELD_MAPS.get(cls)
        if field_map is None:
            field_map = {fname: ftype for fname, ftype in fields}
            _STRUCT_FIELD_MAPS[cls] = field_map
        super().__init__()
        seen: set[str] = set()
        for (fname, _), val in zip(fields, args):
            seen.add(fname)
            setattr(self, fname, val)
        for fname, val in kwargs.items():
            if fname not in field_map:
                raise AttributeError(f"{cls.__name__} has no field {fname!r}")
            if fname in seen:
                raise TypeError(f"duplicate values for field {fname!r}")
            setattr(self, fname, val)

    def __setattr__(self, name: str, value: Any) -> None:
        cls = type(self)
        field_map = _STRUCT_FIELD_MAPS.get(cls)
        if field_map is None:
            field_map = {fname: ftype for fname, ftype in cls._fields_}
            _STRUCT_FIELD_MAPS[cls] = field_map
        ftype = field_map.get(name)
        if ftype is not None:
            value = validate_c_value(
                ftype,
                value,
                f"{cls.__name__}.{name}",
                allow_none=(ftype is ctypes.c_char_p or ftype is ctypes.c_void_p),
            )
        super().__setattr__(name, value)


class TensorView(_CheckedStructure):
    """C ABI tensor descriptor matching ``QsTensorView`` (136 bytes on 64-bit)."""

    _fields_ = [
        ("mtl_buf", ctypes.c_void_p),
        ("byte_offset", ctypes.c_size_t),
        ("host_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("inline_ptr", ctypes.c_void_p),
        ("shape", ctypes.c_int32 * 8),
        ("strides", ctypes.c_int64 * 8),
        ("ndim", ctypes.c_uint8),
        ("dtype", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
    ]


class OpContext(_CheckedStructure):
    """C ABI op invocation context matching ``QsOpContext`` (96 bytes on 64-bit)."""


OpInvokeFn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(OpContext), ctypes.c_void_p)
OpDeinitFn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class OpDesc(_CheckedStructure):
    """C ABI custom op descriptor matching ``QsOpDesc`` (312 bytes on 64-bit, ABI v2)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("backends_mask", ctypes.c_uint32),
        ("min_inputs", ctypes.c_uint32),
        ("max_inputs", ctypes.c_uint32),
        ("num_outputs", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("name", ctypes.c_char * QS_OP_NAME_MAX),
        ("userdata", ctypes.c_void_p),
        ("invoke", OpInvokeFn),
        ("deinit", OpDeinitFn),
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if not args and "struct_size" not in kwargs:
            kwargs["struct_size"] = ctypes.sizeof(OpDesc)
        super().__init__(*args, **kwargs)


OpContext._fields_ = [
    ("abi_version", ctypes.c_uint32),
    ("backend_kind", ctypes.c_int32),
    ("device_raw", ctypes.c_void_p),
    ("encoder_raw", ctypes.c_void_p),
    ("arena_raw", ctypes.c_void_p),
    ("replay_graph_raw", ctypes.c_void_p),
    ("inputs", ctypes.POINTER(TensorView)),
    ("num_inputs", ctypes.c_size_t),
    ("outputs", ctypes.POINTER(TensorView)),
    ("num_outputs", ctypes.c_size_t),
    ("params_ptr", ctypes.c_void_p),
    ("params_len", ctypes.c_size_t),
    ("_reserved", ctypes.c_void_p),
]

if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert ctypes.sizeof(TensorView) == 136, (
        f"TensorView ABI size mismatch: expected 136, got {ctypes.sizeof(TensorView)}"
    )
    assert ctypes.sizeof(OpContext) == 96, (
        f"OpContext ABI size mismatch: expected 96, got {ctypes.sizeof(OpContext)}"
    )
    assert ctypes.sizeof(OpDesc) == 312, (
        f"OpDesc ABI size mismatch: expected 312, got {ctypes.sizeof(OpDesc)}"
    )


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libquicksilver.dylib",)
    if sys.platform == "win32":
        return ("quicksilver.dll",)
    return ("libquicksilver.so",)


# Cross-language frozen relative library subdirectory pinned by
# packages/quickpack/testdata/runtime-resolve.tsv (py-runtime-class design §5.4).
_RUNTIME_LIB_SUBDIR = "lib"


def _home_runtime_root() -> Path | None:
    qpk_home = os.environ.get("QUICKPACK_HOME")
    if qpk_home:
        return Path(qpk_home) / "current"
    home = os.environ.get("HOME")
    if home:
        return Path(home) / ".quickpack" / "current"
    return None


def _resolve_slot_lib(slot_root: Path, label: str) -> str:
    """Resolve ``<slot_root>/lib/libquicksilver.<ext>`` with no marker parsing and no fall-through."""
    lib_dir = slot_root / _RUNTIME_LIB_SUBDIR
    names = _lib_filenames()
    for name in names:
        candidate = lib_dir / name
        if candidate.is_file():
            return str(candidate)
    expected = ", ".join(str(lib_dir / name) for name in names)
    raise FileNotFoundError(
        f"Selected Quicksilver runtime ({label}: {slot_root}) is missing library: {expected}"
    )


# Single authoritative C ABI signature table shared by `_bind_signatures` and `__init__._call_c`.
_C_SIGNATURES: dict[str, tuple[tuple[Any, ...], Any]] = {
    # Versioned C ABI metadata (quicksilver.h)
    "qs_abi_version": ((), ctypes.c_uint32),
    "qs_version_string": ((), ctypes.c_char_p),
    # Runtime lifecycle & errors (quicksilver_ext.h)
    "qs_ext_init_backend": ((ctypes.c_int,), ctypes.c_int),
    "qs_ext_shutdown": ((), ctypes.c_int),
    "qs_ext_last_error": ((), ctypes.c_char_p),
    # Modular backend loader (quicksilver_backend.h)
    "qs_backend_load": ((ctypes.c_char_p,), ctypes.c_int),
    "qs_backend_discover": ((), ctypes.c_int),
    "qs_backend_is_loaded": ((ctypes.c_uint8,), ctypes.c_int),
    "qs_backend_name": ((ctypes.c_uint8,), ctypes.c_char_p),
    # Static scratch Arena
    "qs_ext_arena_create": ((ctypes.c_size_t,), ctypes.c_void_p),
    "qs_ext_arena_destroy": ((ctypes.c_void_p,), None),
    "qs_ext_arena_reset": ((ctypes.c_void_p,), None),
    "qs_ext_arena_used": ((ctypes.c_void_p,), ctypes.c_size_t),
    "qs_ext_arena_high_water": ((ctypes.c_void_p,), ctypes.c_size_t),
    # Zero-allocation ReplayGraph
    "qs_ext_graph_create": ((), ctypes.c_void_p),
    "qs_ext_graph_destroy": ((ctypes.c_void_p,), None),
    "qs_ext_graph_cmd_count": ((ctypes.c_void_p,), ctypes.c_size_t),
    # Custom Op Registry
    "qs_ext_register_op": ((ctypes.POINTER(OpDesc),), ctypes.c_int),
    "qs_ext_freeze": ((), ctypes.c_int),
    "qs_ext_has_op": ((ctypes.c_char_p,), ctypes.c_int),
    "qs_ext_invoke_op": ((ctypes.c_char_p, ctypes.POINTER(OpContext)), ctypes.c_int),
    "qs_ext_list_ops": (
        (
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ),
        ctypes.c_int,
    ),
    "qs_ext_op_count": ((ctypes.POINTER(ctypes.c_size_t),), ctypes.c_int),
}


def _bind_signatures(lib: ctypes.CDLL) -> None:
    for fn_name, (argtypes, restype) in _C_SIGNATURES.items():
        fn = getattr(lib, fn_name)
        fn.argtypes = list(argtypes)
        fn.restype = restype


_LIB: ctypes.CDLL | None = None
_LIB_PATH: str | None = None


def find_library(explicit_path: str | os.PathLike[str] | None = None) -> str:
    """Locate ``libquicksilver.dylib`` / ``libquicksilver.so``.

    Fixed path rule (D1-D6, D7(b), one-hop D8):
    1. Explicit ``explicit_path`` argument.
    2. ``QPK_RUNTIME_LIB`` (exported by ``qpk run``).
    3. ``QUICKSILVER_LIB`` (explicit user override).
    4. ``./.quickpack/runtime/lib/libquicksilver.<ext>`` in cwd only (no parent walk).
    5. ``<QUICKPACK_HOME or $HOME/.quickpack>/current/lib/libquicksilver.<ext>``.
    A missing library at any selected candidate raises ``FileNotFoundError`` with no fall-through.
    """
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Quicksilver library not found at {p}")
        return str(p.resolve())

    # 1. QPK_RUNTIME_LIB (set only by `qpk run`).
    qpk_rt = os.environ.get("QPK_RUNTIME_LIB")
    if qpk_rt:
        p = Path(qpk_rt)
        if not p.is_file():
            raise FileNotFoundError(f"QPK_RUNTIME_LIB points to missing file: {p}")
        return str(p.resolve())

    # 2. Explicit QUICKSILVER_LIB.
    env_path = os.environ.get("QUICKSILVER_LIB")
    if env_path:
        p = Path(env_path)
        if not p.is_file():
            raise FileNotFoundError(f"QUICKSILVER_LIB points to missing file: {p}")
        return str(p.resolve())

    # 3. Project pin in current directory only (no parent walk).
    project_pin = Path.cwd() / ".quickpack" / "runtime"
    if os.path.lexists(project_pin):
        return _resolve_slot_lib(project_pin, ".quickpack/runtime")

    # 4. Global active runtime `<QUICKPACK_HOME or $HOME/.quickpack>/current`.
    home_rt = _home_runtime_root()
    if home_rt is not None and os.path.lexists(home_rt):
        return _resolve_slot_lib(home_rt, str(home_rt))

    raise FileNotFoundError(
        f"Could not locate libquicksilver ({', '.join(_lib_filenames())}). "
        "Set QUICKSILVER_LIB or install quicksilver with `qpk install`."
    )


def load_lib(path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Load and bind ``libquicksilver``, verifying ABI version compatibility."""
    global _LIB, _LIB_PATH
    resolved = find_library(path)
    lib = ctypes.CDLL(resolved)
    _bind_signatures(lib)
    actual_abi = int(lib.qs_abi_version())
    if actual_abi != QUICKSILVER_ABI_VERSION:
        raise QuicksilverError(
            f"Quicksilver C ABI mismatch: Python bindings expect v{QUICKSILVER_ABI_VERSION}, "
            f"but {resolved} reports v{actual_abi}"
        )
    _LIB = lib
    _LIB_PATH = resolved
    return lib


def get_lib() -> ctypes.CDLL:
    """Return the cached ``libquicksilver`` CDLL handle, loading it on first use."""
    if _LIB is None:
        return load_lib()
    return _LIB


def loaded_library_path() -> str | None:
    """Return the filesystem path of the currently loaded ``libquicksilver``."""
    return _LIB_PATH
