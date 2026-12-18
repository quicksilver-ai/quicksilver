"""Low-level ctypes loader and C ABI definitions for ``libquicksilver``."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import stat
import sys
from enum import IntEnum
from pathlib import Path
from typing import Iterable

QUICKSILVER_VERSION_MAJOR = 0
QUICKSILVER_VERSION_MINOR = 1
QUICKSILVER_VERSION_PATCH = 0
QUICKSILVER_ABI_VERSION = 2

QS_PLUGIN_ABI_VERSION = 1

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


class TensorView(ctypes.Structure):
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


class OpContext(ctypes.Structure):
    """C ABI op invocation context matching ``QsOpContext`` (96 bytes on 64-bit)."""


OpInvokeFn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(OpContext), ctypes.c_void_p)
OpDeinitFn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class OpDesc(ctypes.Structure):
    """C ABI custom op descriptor matching ``QsOpDesc`` (56 bytes on 64-bit)."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("backends_mask", ctypes.c_uint32),
        ("min_inputs", ctypes.c_uint32),
        ("max_inputs", ctypes.c_uint32),
        ("num_outputs", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("userdata", ctypes.c_void_p),
        ("invoke", OpInvokeFn),
        ("deinit", OpDeinitFn),
    ]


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
    assert ctypes.sizeof(OpDesc) == 56, (
        f"OpDesc ABI size mismatch: expected 56, got {ctypes.sizeof(OpDesc)}"
    )


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libquicksilver.dylib",)
    if sys.platform == "win32":
        return ("quicksilver.dll", "libquicksilver.dll")
    return ("libquicksilver.so",)


# Protocol names owned by packages/quickpack/src/runtime.zig (`STATE_MARKER`, `formatRuntimeRecord`).
_RUNTIME_STATE_MARKER = ".qpk-runtime"
_RUNTIME_LIB_DIR_PREFIX = "lib_dir="
_MAX_RUNTIME_MARKER_BYTES = 65536

# Exact match of packages/quickpack/src/manifest.zig `isSafeName`:
# non-empty, <= 128 ASCII chars in [A-Za-z0-9._-], no leading '-', not '.', and no '..'.
_SAFE_NAME_RE = re.compile(r"\A(?!-)(?!\.\Z)(?!.*\.\.)[A-Za-z0-9._-]{1,128}\Z", re.ASCII)


def _is_safe_name(name: str) -> bool:
    return _SAFE_NAME_RE.match(name) is not None


def _runtime_lib_dir(runtime_root: Path) -> Path | None:
    """Read the runtime library subdirectory from ``<runtime_root>/.qpk-runtime``,
    written by ``packages/quickpack/src/runtime.zig`` (the single layout owner)."""
    marker = runtime_root / _RUNTIME_STATE_MARKER
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(marker, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_RUNTIME_MARKER_BYTES:
            return None
        chunks: list[bytes] = []
        remaining = _MAX_RUNTIME_MARKER_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if len(raw) > _MAX_RUNTIME_MARKER_BYTES:
            return None
    except OSError:
        return None
    finally:
        os.close(fd)

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None

    lib_dir: str | None = None
    for line in text.split("\n"):
        if line.startswith(_RUNTIME_LIB_DIR_PREFIX):
            val = line[len(_RUNTIME_LIB_DIR_PREFIX):]
            if lib_dir is not None or not _is_safe_name(val):
                return None
            lib_dir = val
    if lib_dir is None:
        return None
    return runtime_root / lib_dir


def _home_runtime_root() -> Path | None:
    qpk_home = os.environ.get("QUICKPACK_HOME")
    if qpk_home:
        return Path(qpk_home) / "current"
    try:
        return Path.home() / ".quickpack" / "current"
    except RuntimeError:
        return None


def _candidate_paths() -> Iterable[Path]:
    names = _lib_filenames()
    cwd = Path.cwd()
    pkg_file = Path(__file__).resolve()
    # bindings/python/quicksilver/_lib.py -> repo root is parents[3] when in-tree
    repo_root = pkg_file.parents[3] if len(pkg_file.parents) >= 4 else None

    seen_dirs: set[Path] = set()

    def _emit_dir(base: Path) -> Iterable[Path]:
        if base in seen_dirs:
            return
        seen_dirs.add(base)
        for name in names:
            yield base / name

    # 1. Explicit QUICKSILVER_HOME (exported by `qpk run`).
    qs_home = os.environ.get("QUICKSILVER_HOME")
    if qs_home:
        lib_dir = _runtime_lib_dir(Path(qs_home))
        if lib_dir is not None:
            yield from _emit_dir(lib_dir)

    # 2-5. Project-local and in-tree checkout paths:
    #      cwd/.quickpack/runtime, cwd/zig-out/lib, repo/.quickpack/runtime, repo/zig-out/lib.
    roots: list[Path] = [cwd]
    if repo_root is not None and repo_root != cwd:
        roots.append(repo_root)
    for root in roots:
        rt_lib = _runtime_lib_dir(root / ".quickpack" / "runtime")
        if rt_lib is not None:
            yield from _emit_dir(rt_lib)
        yield from _emit_dir(root / "zig-out" / "lib")

    # 6. Global/home active qpk runtime (`$QUICKPACK_HOME/current` or `~/.quickpack/current`) LAST,
    #    so an in-tree `zig-out/lib` build is never shadowed by an older global runtime.
    home_rt = _home_runtime_root()
    if home_rt is not None:
        home_lib = _runtime_lib_dir(home_rt)
        if home_lib is not None:
            yield from _emit_dir(home_lib)


def _bind_signatures(lib: ctypes.CDLL) -> None:
    # Versioned C ABI metadata (quicksilver.h)
    lib.qs_abi_version.argtypes = []
    lib.qs_abi_version.restype = ctypes.c_uint32

    lib.qs_version_string.argtypes = []
    lib.qs_version_string.restype = ctypes.c_char_p

    # Runtime lifecycle & errors (quicksilver_ext.h)
    lib.qs_ext_init_backend.argtypes = [ctypes.c_int]
    lib.qs_ext_init_backend.restype = ctypes.c_int

    lib.qs_ext_shutdown.argtypes = []
    lib.qs_ext_shutdown.restype = ctypes.c_int

    lib.qs_ext_last_error.argtypes = []
    lib.qs_ext_last_error.restype = ctypes.c_char_p

    # Modular backend loader (quicksilver_backend.h)
    lib.qs_backend_load.argtypes = [ctypes.c_char_p]
    lib.qs_backend_load.restype = ctypes.c_int

    lib.qs_backend_discover.argtypes = []
    lib.qs_backend_discover.restype = ctypes.c_int

    lib.qs_backend_is_loaded.argtypes = [ctypes.c_uint8]
    lib.qs_backend_is_loaded.restype = ctypes.c_int

    lib.qs_backend_name.argtypes = [ctypes.c_uint8]
    lib.qs_backend_name.restype = ctypes.c_char_p

    # Static scratch Arena
    lib.qs_ext_arena_create.argtypes = [ctypes.c_size_t]
    lib.qs_ext_arena_create.restype = ctypes.c_void_p

    lib.qs_ext_arena_destroy.argtypes = [ctypes.c_void_p]
    lib.qs_ext_arena_destroy.restype = None

    lib.qs_ext_arena_reset.argtypes = [ctypes.c_void_p]
    lib.qs_ext_arena_reset.restype = None

    lib.qs_ext_arena_used.argtypes = [ctypes.c_void_p]
    lib.qs_ext_arena_used.restype = ctypes.c_size_t

    lib.qs_ext_arena_high_water.argtypes = [ctypes.c_void_p]
    lib.qs_ext_arena_high_water.restype = ctypes.c_size_t

    # Zero-allocation ReplayGraph
    lib.qs_ext_graph_create.argtypes = []
    lib.qs_ext_graph_create.restype = ctypes.c_void_p

    lib.qs_ext_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.qs_ext_graph_destroy.restype = None

    lib.qs_ext_graph_cmd_count.argtypes = [ctypes.c_void_p]
    lib.qs_ext_graph_cmd_count.restype = ctypes.c_size_t

    # Custom Op Registry
    lib.qs_ext_register_op.argtypes = [ctypes.POINTER(OpDesc)]
    lib.qs_ext_register_op.restype = ctypes.c_int

    lib.qs_ext_freeze.argtypes = []
    lib.qs_ext_freeze.restype = ctypes.c_int

    lib.qs_ext_has_op.argtypes = [ctypes.c_char_p]
    lib.qs_ext_has_op.restype = ctypes.c_int

    lib.qs_ext_invoke_op.argtypes = [ctypes.c_char_p, ctypes.POINTER(OpContext)]
    lib.qs_ext_invoke_op.restype = ctypes.c_int

    lib.qs_ext_list_ops.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.qs_ext_list_ops.restype = ctypes.c_int

    lib.qs_ext_op_count.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
    lib.qs_ext_op_count.restype = ctypes.c_int


_LIB: ctypes.CDLL | None = None
_LIB_PATH: str | None = None


def find_library(explicit_path: str | os.PathLike[str] | None = None) -> str:
    """Locate ``libquicksilver.dylib`` / ``libquicksilver.so``."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Quicksilver library not found at {p}")
        return str(p)

    env_path = os.environ.get("QUICKSILVER_LIB")
    if env_path:
        p = Path(env_path)
        if not p.is_file():
            raise FileNotFoundError(
                f"QUICKSILVER_LIB points to missing file: {p}"
            )
        return str(p)

    for candidate in _candidate_paths():
        if candidate.is_file():
            return str(candidate)

    sys_found = ctypes.util.find_library("quicksilver")
    if sys_found:
        return sys_found

    searched = ", ".join(str(p) for p in _candidate_paths())
    raise FileNotFoundError(
        f"Could not locate libquicksilver ({', '.join(_lib_filenames())}). "
        f"Set QUICKSILVER_LIB or build with `zig build lib`. Searched: {searched}"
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
