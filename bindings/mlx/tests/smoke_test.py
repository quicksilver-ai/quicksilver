#!/usr/bin/env python3
"""Smoke test of the mlx-c binding: each mlx.core API category the oMLX path uses.

Every case runs on three `mlx` packages and its outputs are compared bit for bit with the stock
MLX 0.33.0 wheel's:
  ref    the stock mlx 0.33.0 wheel (the behaviour to match)
  stock  this binding over stock libmlxc (bindings/mlx/build.sh --stock): the self-check
  qs     this binding over libquicksilver
Verdicts: pass (both builds match ref), qs-only (stock matches, QS does not: an ABI gap or a
Quicksilver difference), both (the stock build fails too: a binding bug), stock-only.

    smoke_test.py compare --ref-python <py with mlx 0.33.0> --python <py with numpy>
                          --stock <build>/stock --qs <build>/qs
    smoke_test.py run <out.pkl>      # one package, the one `import mlx` finds
    smoke_test.py selfcheck <pkg>    # binding-only checks on <build>/stock or <build>/qs

The cases run on the GPU; run `compare` on a Metal machine.
"""
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import traceback

CASES = []


def case(category):
    def wrap(fn):
        CASES.append((category, fn.__name__, fn))
        return fn
    return wrap


def det(mx, np, shape, dtype, seed):
    """A deterministic input array built on the host (no MLX random ops)."""
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)


# Each case returns a dict of outputs: mx arrays (compared by dtype, shape and bytes), numbers,
# strings, or tuples/lists of these.

# --- arrays ---------------------------------------------------------------

@case("arrays")
def create_and_props(mx, np):
    a = mx.array([[1.5, 2.0], [3.0, 4.25]], dtype=mx.float16)
    b = mx.array([1, 2, 3])
    c = mx.array(3.5)
    d = mx.array([True, False])
    return {"a": a, "b": b, "c": c, "d": d, "shape": a.shape, "dtype": str(a.dtype),
            "ndim": a.ndim, "size": a.size, "nbytes": a.nbytes, "itemsize": a.itemsize,
            "b_dtype": str(b.dtype), "c_dtype": str(c.dtype)}


@case("arrays")
def constructors(mx, np):
    return {"zeros": mx.zeros((2, 3)), "ones": mx.ones((3,), dtype=mx.int32),
            "full": mx.full((2, 2), 7.0), "arange": mx.arange(10),
            "arange_f": mx.arange(0.0, 1.0, 0.25), "eye": mx.eye(3),
            "zeros_like": mx.zeros_like(mx.ones((2, 2))), "linspace": mx.linspace(0, 1, 5)}


@case("arrays")
def host_reads(mx, np):
    a = mx.arange(6).reshape(2, 3)
    return {"item": a[1, 2].item(), "tolist": a.tolist(), "int": int(a[0, 1]),
            "float": float(a.astype(mx.float32)[1, 0]), "bool": bool(a[0, 1] > 0),
            "len": len(a), "iter": [x.tolist() for x in a], "repr": repr(a),
            "repr_bf16": repr(mx.array([1.5, -2.0], dtype=mx.bfloat16)),
            "repr_bool": repr(mx.array([True, False])), "repr_device": repr(mx.gpu),
            "repr_dtype": repr(mx.float16)}


@case("arrays")
def dtype_facts(mx, np):
    return {"issub": [mx.issubdtype(mx.float16, mx.floating), mx.issubdtype(mx.int8, mx.inexact),
                      mx.issubdtype(mx.integer, mx.number), mx.issubdtype(mx.bfloat16, mx.bfloat16)],
            "finfo": [mx.finfo(mx.float16).min, mx.finfo(mx.bfloat16).eps, mx.finfo(mx.float32).max],
            "iinfo": [mx.iinfo(mx.int8).min, mx.iinfo(mx.uint32).max],
            "arange_promote": mx.arange(0, 5, 1.5), "broadcast": mx.broadcast_shapes((2, 1), (3,))}


DTYPES = ("bool_", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64",
          "float16", "float32", "float64", "bfloat16", "complex64")


@case("arrays")
def dtype_pairs(mx, np):
    # Every cell of the promotion table (src/dtype_bridge.cpp promote_types, from Quicksilver's
    # dtype_rules table), through mx.result_type and mx.can_cast on each ordered dtype pair.
    out = {}
    for a in DTYPES:
        for b in DTYPES:
            ta, tb = getattr(mx, a), getattr(mx, b)
            out[f"result_type({a},{b})"] = str(mx.result_type(ta, tb))
            out[f"can_cast({a},{b})"] = mx.can_cast(ta, tb)
    return out


@case("arrays")
def astype_and_weak_scalars(mx, np):
    a = mx.array([1, 2, 3], dtype=mx.int8)
    h = mx.array([1.0, 2.0], dtype=mx.float16)
    return {"i8+1": a + 1, "i8*2.5": a * 2.5, "f16+1.5": h + 1.5, "f16*int": h * 3,
            "bf16": h.astype(mx.bfloat16), "f32": a.astype(mx.float32),
            "int64": mx.array([2 ** 40]), "true_div": a / 2, "floordiv": a // 2}


# --- indexing ---------------------------------------------------------------

@case("indexing-get")
def getitem(mx, np):
    a = mx.arange(24).reshape(2, 3, 4)
    idx = mx.array([2, 0])
    return {"int": a[1], "slice": a[:, 1:3], "step": a[..., ::2], "neg": a[:, -1],
            "none": a[None, 0], "ellipsis": a[..., 0], "array": a[:, idx],
            "list": a[0, [0, 2]], "mixed": a[1, idx, 1:3], "rev": a[:, ::-1, 0]}


@case("indexing-set")
def setitem(mx, np):
    a = mx.zeros((3, 4))
    a[1] = 5
    a[0, 1:3] = mx.array([7.0, 8.0])
    a[:, 0] = mx.arange(3)
    a[mx.array([2]), 3] = -1.0
    b = mx.zeros((5,))
    b = b.at[mx.array([0, 0, 3])].add(1.0)
    c = mx.ones((4,))
    c = c.at[mx.array([1, 2])].multiply(mx.array([2.0, 3.0]))
    return {"a": a, "b": b, "c": c}


@case("indexing-set")
def setitem_keeps_other_holders(mx, np):
    """Cache writes update in place when nothing else holds the array; every holder of the old
    value must still read it, and reads after a write must see the write."""
    a = det(mx, np, (1, 2, 64, 32), mx.bfloat16, 5)
    x = det(mx, np, (1, 2, 1, 32), mx.bfloat16, 6)
    out = {}
    for i in range(4):
        a[..., i:i + 1, :] = x + i
        out[f"write{i}"] = a * 1
    view, shared, host = a[..., :8, :], mx.array(a), np.array(a.astype(mx.float32))
    alias = a
    a[..., 4:5, :] = x
    a[..., 5:6, :] = a[..., 4:5, :] * 2
    a[..., 1:9, :] = a[..., 0:8, :]
    return {**out, "view": view, "shared": shared, "host": host, "alias": alias, "a": a}


# --- ops ------------------------------------------------------------------

@case("ops")
def elementwise(mx, np):
    x = mx.array([[-1.0, 0.5], [2.0, 3.0]])
    y = mx.array([[2.0, 4.0], [0.5, 1.0]])
    return {"add": x + y, "sub": x - y, "mul": x * y, "div": x / y, "neg": -x,
            "exp": mx.exp(x), "log": mx.log(y), "sigmoid": mx.sigmoid(x), "tanh": mx.tanh(x),
            "rsqrt": mx.rsqrt(y), "maximum": mx.maximum(x, y), "where": mx.where(x > 0, x, y),
            "ne": x != y, "eq": x == y, "isnan": mx.isnan(x), "erf": mx.erf(x),
            "pow": x ** 2, "clip": mx.clip(x, 0.0, 1.0)}


@case("ops")
def integer_ops(mx, np):
    a = mx.array([1, 6, 12], dtype=mx.int64)
    b = mx.array([3, 5, 7], dtype=mx.int64)
    return {"xor": a ^ b, "and": a & b, "or": a | b, "shl": a << 2, "rem": a % b,
            "mul": a * b, "inv": ~a}


@case("ops")
def reductions(mx, np):
    x = mx.arange(24, dtype=mx.float32).reshape(2, 3, 4) / 7
    return {"sum": x.sum(), "sum1": x.sum(axis=1), "sum_k": x.sum(axis=(0, 2), keepdims=True),
            "mean": mx.mean(x), "mean2": x.mean(axis=-1), "max": x.max(), "max1": x.max(axis=1),
            "min1": x.min(axis=0), "argmax": mx.argmax(x, axis=-1), "argmin": mx.argmin(x, axis=1),
            "logsumexp": mx.logsumexp(x, axis=-1), "softmax": mx.softmax(x, axis=-1),
            "softmax_all": mx.softmax(x), "all": mx.all(x > 0), "any": mx.any(x > 3, axis=0),
            "cumsum": mx.cumsum(x, axis=-1), "prod": mx.prod(x[0, 0, 1:3]),
            "var": mx.var(x, axis=-1)}


@case("ops")
def shape_ops(mx, np):
    x = mx.arange(12).reshape(3, 4)
    return {"reshape": x.reshape(4, 3), "transpose": x.T, "swap": mx.swapaxes(x, 0, 1),
            "concat": mx.concatenate([x, x], axis=1), "stack": mx.stack([x, x], axis=0),
            "expand": mx.expand_dims(x, 1), "squeeze": mx.squeeze(x[:, :1], axis=1),
            "split": mx.split(x, 2, axis=1), "pad": mx.pad(x, [(1, 0), (0, 2)]),
            "tile": mx.tile(x, (1, 2)), "repeat": mx.repeat(x, 2, axis=0),
            "broadcast": mx.broadcast_to(x[:1], (3, 4)), "flatten": x.flatten(),
            "take_along": mx.take_along_axis(x, mx.array([[3], [0], [1]]), axis=1),
            "take": mx.take(x, mx.array([2, 0]), axis=0)}


@case("ops")
def sort_select(mx, np):
    x = mx.array([[3.0, 1.0, 2.0, 5.0], [0.5, 4.0, -1.0, 2.5]])
    return {"sort": mx.sort(x, axis=-1), "argsort": mx.argsort(x, axis=-1),
            "argpartition": mx.sort(mx.argpartition(x, kth=1, axis=-1)[:, :2], axis=-1),
            "topk": mx.sort(mx.topk(x, 2, axis=-1), axis=-1)}


@case("ops")
def matmul_and_quant(mx, np):
    x = det(mx, np, (4, 64), mx.float16, 3)
    w = det(mx, np, (32, 64), mx.float16, 4)
    wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
    return {"matmul": x @ w.T, "addmm": mx.addmm(mx.ones((4, 32), dtype=mx.float16), x, w.T),
            "wq": wq, "scales": scales, "biases": biases,
            "dequant": mx.dequantize(wq, scales, biases, group_size=64, bits=4),
            "qmm": mx.quantized_matmul(x, wq, scales, biases, transpose=True,
                                       group_size=64, bits=4)}


# --- fast -----------------------------------------------------------------

@case("fast")
def fast_norms_rope(mx, np):
    x = det(mx, np, (2, 8, 64), mx.bfloat16, 5)
    w = det(mx, np, (64,), mx.bfloat16, 6)
    b = det(mx, np, (64,), mx.bfloat16, 7)
    q = det(mx, np, (1, 2, 8, 64), mx.float16, 8)
    return {"rms_norm": mx.fast.rms_norm(x, w, 1e-6),
            "layer_norm": mx.fast.layer_norm(x, w, b, 1e-5),
            "rope": mx.fast.rope(q, 64, traditional=False, base=10000.0, scale=1.0, offset=3)}


@case("fast")
def fast_sdpa(mx, np):
    q = det(mx, np, (1, 4, 6, 64), mx.float16, 9)
    k = det(mx, np, (1, 2, 6, 64), mx.float16, 10)
    v = det(mx, np, (1, 2, 6, 64), mx.float16, 11)
    return {"sdpa": mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125),
            "sdpa_causal": mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125,
                                                                mask="causal")}


@case("fast")
def fast_metal_kernel(mx, np):
    source = """
        uint elem = thread_position_in_grid.x;
        T tmp = inp[elem];
        out[elem] = metal::exp(tmp) + T(OFFSET);
    """
    kernel = mx.fast.metal_kernel(name="smoke_exp", input_names=["inp"],
                                  output_names=["out"], source=source)
    a = mx.arange(16, dtype=mx.float32) / 8
    out = kernel(inputs=[a], template=[("T", mx.float32), ("OFFSET", 2)], grid=(16, 1, 1),
                 threadgroup=(16, 1, 1), output_shapes=[a.shape], output_dtypes=[a.dtype])
    return {"out": out[0]}


@case("fast")
def fast_metal_kernel_cpu_stream(mx, np):
    # MLX 0.33.0 runs a metal_kernel call that names no stream on the GPU's default stream, also
    # inside `with mx.stream(mx.cpu)` (src/kernels.cpp resolves the stream); the op after it
    # runs on the CPU.
    source = """
        uint elem = thread_position_in_grid.x;
        out[elem] = inp[elem] * T(3) - T(1);
    """
    kernel = mx.fast.metal_kernel(name="smoke_cpu_stream", input_names=["inp"],
                                  output_names=["out"], source=source)
    a = mx.arange(16, dtype=mx.float32) / 4
    with mx.stream(mx.cpu):
        out = kernel(inputs=[a], template=[("T", mx.float32)], grid=(16, 1, 1),
                     threadgroup=(16, 1, 1), output_shapes=[a.shape], output_dtypes=[a.dtype])
        after = out[0] + 1
        device = str(mx.default_device())
    return {"out": out[0], "after": after, "device": device}


# --- random -----------------------------------------------------------------

@case("random")
def random_ops(mx, np):
    mx.random.seed(42)
    u = mx.random.uniform(shape=(5,))
    n = mx.random.normal((2, 3))
    r = mx.random.randint(0, 10, (6,))
    k = mx.random.key(7)
    k1, k2 = mx.random.split(k)
    c = mx.random.categorical(mx.log(mx.array([[0.1, 0.6, 0.3]])), num_samples=4, key=k1)
    return {"uniform": u, "normal": n, "randint": r, "key": k, "k1": k1, "k2": k2,
            "categorical": c, "uniform_key": mx.random.uniform(shape=(3,), key=k2)}


# --- compile ----------------------------------------------------------------

@case("compile")
def compile_basic(mx, np):
    def f(x, y):
        return mx.exp(x) * y + 1, {"s": (x * y).sum()}
    cf = mx.compile(f)
    x = mx.array([0.5, 1.0, 2.0])
    y = mx.array([2.0, 3.0, 4.0])
    a1, d1 = cf(x, y)
    a2, d2 = cf(x + 1, y)  # same shapes: cached trace
    a3, d3 = cf(mx.ones((2, 2)), mx.ones((2, 2)))  # new shape: new trace
    return {"a1": a1, "s1": d1["s"], "a2": a2, "s2": d2["s"], "a3": a3, "s3": d3["s"],
            "eager": f(x, y)[0]}


@case("compile")
def compile_shapeless_and_state(mx, np):
    from functools import partial
    import mlx.nn as nn
    g = mx.compile(lambda x: nn.silu(x) * 2, shapeless=True)
    state = [mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def noisy(x):
        return x + mx.random.uniform(shape=x.shape)

    mx.random.seed(11)
    n1 = noisy(mx.zeros((3,)))
    n2 = noisy(mx.zeros((3,)))
    return {"g3": g(mx.arange(3, dtype=mx.float32)), "g5": g(mx.arange(5, dtype=mx.float32)),
            "n1": n1, "n2": n2, "softplus": nn.softplus(mx.array([-1.0, 0.0, 2.0]))}


# --- streams --------------------------------------------------------------

@case("streams")
def streams(mx, np):
    s = mx.new_stream(mx.gpu)
    x = mx.arange(4, dtype=mx.float32)
    with mx.stream(s):
        y = x * 2 + 1
    z = mx.add(x, 3, stream=s)
    mx.eval(y, z)
    mx.synchronize(s)
    mx.synchronize()
    return {"y": y, "z": z, "default": str(mx.default_device()),
            "stream_device": str(s.device), "eq": s == s}


@case("streams")
def async_eval(mx, np):
    x = mx.arange(8, dtype=mx.float32)
    y = (x * x).sum()
    mx.async_eval(y)
    mx.eval([y, x])
    return {"y": y}


# --- memory -----------------------------------------------------------------

@case("memory")
def memory_controls(mx, np):
    kinds = {}
    for name in ("get_active_memory", "get_cache_memory", "get_peak_memory"):
        kinds[name] = type(getattr(mx, name)()).__name__
    mx.reset_peak_memory()
    prev = mx.set_cache_limit(1 << 30)
    kinds["set_cache_limit"] = type(prev).__name__
    mx.set_cache_limit(prev)
    prev = mx.set_memory_limit(1 << 34)
    kinds["set_memory_limit"] = type(prev).__name__
    mx.set_memory_limit(prev)
    kinds["set_wired_limit"] = type(mx.set_wired_limit(0)).__name__
    mx.clear_cache()
    kinds["metal_available"] = mx.metal.is_available()
    kinds["device_info_has_arch"] = "architecture" in mx.device_info()
    return kinds


@case("memory")
def memory_frees(mx, np):
    # Deleting arrays returns active memory to its baseline, and a copy of a view
    # (mx.array(x[1:2]), as oMLX's scheduler detaches a finished row) owns its buffer, so the
    # source frees when it is deleted.
    import gc
    MB = 1 << 20

    def active():
        mx.synchronize()
        gc.collect()
        return mx.get_active_memory()

    base = active()
    a = mx.ones((64, 1024, 1024))
    b = a * 2 + 1
    mx.eval(b)
    del a, b
    after_plain = active() - base
    big = mx.ones((64, 1024, 1024))
    row = mx.array(big[1:2])
    mx.eval(row)
    del big
    after_view = active() - base
    view_ok = after_view <= row.nbytes + MB
    del row
    return {"plain_returns_to_baseline": after_plain <= MB,
            "view_copy_frees_source": view_ok,
            "all_returns_to_baseline": active() - base <= MB}


# --- safetensors ------------------------------------------------------------

def write_safetensors(path, tensors, metadata):
    """Write a safetensors file without MLX: {name: (dtype tag, shape, raw bytes)}."""
    header, offset, blobs = {}, 0, []
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    header["__metadata__"] = metadata
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


@case("safetensors")
def safetensors_load(mx, np):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "w.safetensors")
    f32 = np.arange(6, dtype=np.float32).reshape(2, 3) / 3
    bf16 = (np.arange(4, dtype=np.float32) * 1.5).view(np.uint32) >> 16
    write_safetensors(p, {"w": ("F32", (2, 3), f32.tobytes()),
                          "b": ("BF16", (4,), bf16.astype(np.uint16).tobytes()),
                          "i": ("I64", (3,), np.array([1, -2, 3], np.int64).tobytes())},
                      {"format": "mlx"})
    arrays, meta = mx.load(p, return_metadata=True)
    return {"w": arrays["w"], "b": arrays["b"], "i": arrays["i"], "meta": meta,
            "keys": sorted(arrays)}


@case("safetensors")
def safetensors_save_roundtrip(mx, np):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "out.safetensors")
    mx.save_safetensors(p, {"a": mx.arange(5, dtype=mx.float16)}, metadata={"k": "v"})
    arrays, meta = mx.load(p, return_metadata=True)
    return {"a": arrays["a"], "meta": meta}


# --- numpy ------------------------------------------------------------------

@case("numpy")
def numpy_roundtrip(mx, np):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    m = mx.array(a)
    t = mx.array(a.T)  # non-contiguous source
    f64 = mx.array(np.array([1.5, 2.5]))  # float64 numpy -> float32
    i64 = mx.array(np.array([1, 2], dtype=np.int64))
    h = mx.array(np.array([0.5, 1.0], dtype=np.float16))
    back = np.array(m * 2)
    sl = np.array(mx.arange(12).reshape(3, 4)[:, 1])  # strided mlx view
    return {"m": m, "t": t, "f64": f64, "i64": i64, "h": h, "back": back.tolist(),
            "back_dtype": str(back.dtype), "sl": sl.tolist(),
            "memoryview": bytes(memoryview(mx.array([1, 2, 3], dtype=mx.uint8))),
            "asarray": np.asarray(mx.array([[1, 2], [3, 4]], dtype=mx.int16)).tolist()}


# --- nn (pure-Python package on top) ----------------------------------------

@case("numpy")
def writes_through_views(mx, np):
    # As in MLX, a view of an array's host memory is writable, and the array and later GPU work see
    # the write.
    import ctypes
    p = os.path.join(tempfile.mkdtemp(), "w.safetensors")
    write_safetensors(p, {"w": ("F32", (4,), np.arange(4, dtype=np.float32).tobytes())},
                      {"format": "mlx"})
    sources = {
        "computed": lambda: mx.arange(4, dtype=mx.float32) + 1,
        "from host": lambda: mx.array([1.0, 2.0, 3.0, 4.0]),
        "filled": lambda: mx.zeros((4,)),
        "loaded": lambda: mx.load(p)["w"],
    }
    views = {
        "memoryview": memoryview,
        "array copy=False": lambda x: np.array(x, copy=False),
        "asarray": np.asarray,
        "__array__": lambda x: x.__array__(),
        "from_dlpack": lambda x: np.from_dlpack(x, device="cpu"),
        "ctypes": lambda x: (ctypes.c_float * 4).from_buffer(x),
    }
    out = {}
    for sn, source in sources.items():
        for vn, view in views.items():
            x = source()
            try:
                v = view(x)
                v[1] = 9.0
                del v
                out[f"{sn} {vn}"] = x * 2
            except Exception as e:  # noqa: BLE001 - the type is the result
                out[f"{sn} {vn}"] = type(e).__name__
    # Quicksilver runs each call at once, so an earlier result keeps the old values, also while the
    # GPU is still reading them. On stock a write before eval changes a pending result, so this part
    # compares nothing there.
    if "quicksilver" in mx.__version__:
        n = 2048
        ws = [mx.random.normal((n, n), key=mx.random.key(k)) for k in range(6)]
        mx.eval(ws)
        for vn in ("memoryview", "asarray"):  # numpy makes a DLPack import read-only
            for r in range(3):
                x = mx.random.normal((n, n), key=mx.random.key(10 + r))
                want = [np.array(mx.array(np.array(x)) @ w) for w in ws]
                got = [x @ w for w in ws]
                np.asarray(views[vn](x))[:] = 0
                assert all(np.array_equal(np.array(g), h) for g, h in zip(got, want)), f"{vn} changed a running result"
    with open(p, "rb") as f:
        x = mx.zeros((2,))
        f.seek(-8, os.SEEK_END)
        out["readinto"] = (f.readinto(memoryview(x)), x * 2)
    return out


@case("numpy")
def host_imports(mx, np):
    # An import shares the source's memory when it can, keeps its strides, and keeps it alive.
    import gc
    src = np.arange(100_000, dtype=np.int32)
    x = mx.asarray(src, copy=False)
    src[1] = 999
    out = {"shared": x[1].item(), "sum": mx.sum(x)}
    grid = np.arange(12, dtype=np.float32).reshape(3, 4)
    for name, v in {"transposed": grid.T, "stepped": grid[:, ::2], "copied": grid.T.astype(np.float64)}.items():
        y = mx.asarray(v)
        out[name] = (y, y * 2, list(memoryview(y).strides), memoryview(y).c_contiguous)

    def error(fn):
        try:
            return repr(fn())
        except Exception as e:  # noqa: BLE001 - the type is the result
            return type(e).__name__

    out["reversed"] = error(lambda: mx.asarray(grid[::-1], copy=False))
    out["converted"] = error(lambda: mx.asarray(grid, dtype=mx.int32, copy=False))
    # Owners are dropped while the GPU still reads their memory.
    w = mx.ones((64, 64))
    total = mx.zeros(())
    for i in range(200):
        total = total + mx.sum(mx.asarray(np.full((256, 64), i, np.float32), copy=False) @ w)
    gc.collect()
    out["loop"] = total
    big = mx.zeros((2**16,))
    out["errors"] = {k: error(f) for k, f in {
        "rope int": lambda: mx.fast.rope(mx.zeros((1, 2, 8), mx.int32), 8, traditional=False, base=1e4, scale=1.0, offset=0),
        "as_strided": lambda: mx.as_strided(big, (-2, 3), (3, 1), 0),
        "moveaxis": lambda: mx.moveaxis(w, 5, 0),
        "cross": lambda: mx.linalg.cross(mx.zeros(3), mx.zeros(3), axis=1),
        "slice": lambda: mx.slice(w, mx.array([0]), [5], (1,)),
        "kron": lambda: mx.kron(big, big),
        "repeat": lambda: mx.repeat(big, 2**16),
        "tile": lambda: mx.tile(big, 2**16),
        "pad": lambda: mx.pad(big, (2**31 - 1, 0)),
    }.items()}
    v = mx.array([1.23456, -2.0, 1e-7])
    out["print"] = [repr(v)]
    mx.set_printoptions(precision=3)
    out["print"] += [repr(v), repr(v.astype(mx.bfloat16)), repr(mx.arange(3))]
    mx.set_printoptions(precision=-1)
    return out


@case("nn")
def nn_layers(mx, np):
    import mlx.nn as nn
    lin = nn.Linear(64, 8)
    lin.weight = det(mx, np, (8, 64), mx.float32, 12)
    lin.bias = det(mx, np, (8,), mx.float32, 13)
    q = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)
    norm = nn.RMSNorm(64)
    x = det(mx, np, (2, 64), mx.float32, 14)
    return {"linear": lin(x), "qlinear": q(x), "rmsnorm": norm(x),
            "gelu": nn.gelu(x), "params": sorted(lin.parameters().keys())}


# --- config ---------------------------------------------------------------

@case("config")
def config_update(mx, np):
    # The key oMLX sets (engine_core.py:64); the binding accepts it as a documented no-op.
    return {"update": mx.config.update("MLX_SDPA_PAD_HEAD_DIM", 1)}


@case("config")
def sdpa_pad_head_dim(mx, np):
    # Evidence for accepting MLX_SDPA_PAD_HEAD_DIM=1 as a no-op (src/config.cpp): with the value
    # set as oMLX sets it, SDPA must match stock MLX's bits at oMLX's Qwen4 shapes (bf16,
    # head_dim 256, 16 query heads, 2 KV heads, scale 1/16; omlx-parity-cases.tsv sdpa rows).
    # Lq 4096 with Lk 2051 is skipped: the prefill path never has more queries than keys.
    mx.config.update("MLX_SDPA_PAD_HEAD_DIM", 1)
    out = {}
    for lk in (2051, 8192):
        k = det(mx, np, (1, 2, lk, 256), mx.bfloat16, 20 + lk)
        v = det(mx, np, (1, 2, lk, 256), mx.bfloat16, 30 + lk)
        for lq in (1, 4, 4096):
            if lq > lk:
                continue
            q = det(mx, np, (1, 16, lq, 256), mx.bfloat16, 40 + lq)
            mask = None if lq == 1 else "causal"
            out[f"q{lq}_k{lk}"] = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=1.0 / 16, mask=mask)
    return out


@case("errors")
def error_types(mx, np):
    # Callers catch these by type: oMLX falls back to another SDPA route on ValueError.
    x = mx.zeros((2, 3))
    q = mx.zeros((1, 2, 4, 8))
    calls = {
        "broadcast": lambda: x + mx.zeros((4,)),
        "reshape": lambda: x.reshape(5),
        "slice_update": lambda: mx.slice_update(x, mx.zeros((2, 5)), mx.array([0, 0]), (0, 1)),
        "matmul": lambda: x @ x,
        "concatenate": lambda: mx.concatenate([x, mx.zeros((2,))]),
        "sdpa_mask": lambda: mx.fast.scaled_dot_product_attention(
            q.astype(mx.float16), q.astype(mx.float16), q.astype(mx.float16), scale=1.0,
            mask=mx.zeros((4, 4), dtype=mx.float32)),
        "take_axis": lambda: mx.take(x, mx.array([0]), axis=4),
        "squeeze": lambda: mx.squeeze(x, axis=1),
        "quantize": lambda: mx.quantize(mx.zeros((2, 33)), group_size=64, bits=4),
        "gather_qmm": lambda: mx.gather_qmm(x, x, x, x, rhs_indices=mx.array([0])),
        "load": lambda: mx.load("/nonexistent.safetensors"),
        "cholesky": lambda: mx.linalg.cholesky(x, stream=mx.cpu),
    }
    for name in ("sum", "mean", "max", "argmax", "argmin", "softmax", "sort", "cumsum", "logsumexp",
                 "all", "prod", "var", "flip", "expand_dims"):
        calls[f"{name} axis"] = lambda f=getattr(mx, name): f(x, axis=5)
    calls["concatenate axis"] = lambda: mx.concatenate([x, x], axis=5)
    calls["split axis"] = lambda: mx.split(x, 2, axis=5)
    calls["repeat axis"] = lambda: mx.repeat(x, 2, axis=5)
    calls["swapaxes axis"] = lambda: mx.swapaxes(x, 0, 5)
    calls["topk axis"] = lambda: mx.topk(x, 1, axis=5)
    out = {}
    for name, call in calls.items():
        try:
            mx.eval(call())
            out[name] = "no error"
        except Exception as e:  # noqa: BLE001 - the type is the result
            out[name] = type(e).__name__
    return out


# --- runner -----------------------------------------------------------------

def to_plain(mx, np, v):
    if isinstance(v, mx.array):
        if v.dtype == mx.bfloat16:
            v = v.view(mx.uint16)
            tag = "bfloat16"
        else:
            tag = str(v.dtype)
        a = np.array(v)
        return ("array", tag, tuple(a.shape), a.tobytes())
    if isinstance(v, np.ndarray):
        return ("ndarray", str(v.dtype), tuple(v.shape), v.tobytes())
    if isinstance(v, dict):
        return {k: to_plain(mx, np, x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(to_plain(mx, np, x) for x in v)
    return v


def selected():
    only = os.environ.get("SMOKE_ONLY")
    return [c for c in CASES if not only or c[1] in only.split(",")]


def run(out_path):
    import numpy as np
    import mlx.core as mx
    results = {}
    for category, name, fn in selected():
        try:
            out = fn(mx, np)
            results[name] = ("ok", {k: to_plain(mx, np, v) for k, v in out.items()})
        except Exception as e:  # noqa: BLE001 - recorded per case
            msg = f"{type(e).__name__}: {e}".splitlines()[0][:200]
            results[name] = ("error", msg, traceback.format_exc(limit=3))
    with open(out_path, "wb") as f:
        pickle.dump({"file": mx.__file__, "results": results}, f)


def show(v):
    """A short form of an output for the detail column."""
    if isinstance(v, tuple) and len(v) == 4 and v[0] in ("array", "ndarray"):
        import numpy as np
        dt = np.uint16 if v[1] == "bfloat16" else np.dtype(v[1].replace("mlx.core.", ""))
        a = np.frombuffer(v[3], dtype=dt).reshape(v[2])
        return f"{v[1]}{list(v[2])} {a.ravel()[:4].tolist()}"
    return repr(v)[:60]


def as_numpy(v):
    import numpy as np
    dt = np.uint16 if v[1] == "bfloat16" else np.dtype(v[1].replace("mlx.core.", ""))
    a = np.frombuffer(v[3], dtype=dt).reshape(v[2])
    if v[1] == "bfloat16":  # show bfloat16 values, compared as bits
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return a


def first_difference(r, g):
    """The first differing flat index with both values, for arrays; else both values."""
    is_arr = lambda v: isinstance(v, tuple) and len(v) == 4 and v[0] in ("array", "ndarray")
    if is_arr(r) and is_arr(g):
        if r[1] != g[1] or r[2] != g[2]:
            return f"ref {r[1]}{list(r[2])} got {g[1]}{list(g[2])}"
        a, b = as_numpy(r).ravel(), as_numpy(g).ravel()
        ra, ga = r[3], g[3]
        n = len(ra) // max(a.size, 1)
        for i in range(a.size):
            if ra[i * n:(i + 1) * n] != ga[i * n:(i + 1) * n]:
                count = sum(ra[j * n:(j + 1) * n] != ga[j * n:(j + 1) * n] for j in range(a.size))
                return (f"{r[1].replace('mlx.core.', '')}{list(r[2])} first diff [{i}] "
                        f"ref {a[i].item()!r} got {b[i].item()!r} ({count}/{a.size} differ)")
    return f"ref {show(r)} got {show(g)}"


def diff(ref, got):
    """None if equal, else the differing keys with reference and received values."""
    if ref[0] != "ok":
        return "reference raised: " + ref[1]
    if got[0] != "ok":
        return got[1]
    bad = []
    for k, v in ref[1].items():
        if k not in got[1]:
            bad.append(f"{k}: missing")
        elif got[1][k] != v:
            bad.append(f"{k}: {first_difference(v, got[1][k])}")
    return "; ".join(bad) or None


def compare(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-python", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--stock", required=True)
    ap.add_argument("--qs", required=True)
    ap.add_argument("--only", default="", help="comma-separated case names")
    ap.add_argument("--qs-env", action="append", default=[],
                    help="KEY=VALUE set for the Quicksilver run only (e.g. QUICKSILVER_MATH_ORDER=mlx)")
    args = ap.parse_args(argv)
    if args.only:
        os.environ["SMOKE_ONLY"] = args.only
    tmp = tempfile.mkdtemp()
    outs = {}
    for label, py, path in (("ref", args.ref_python, None), ("stock", args.python, args.stock),
                            ("qs", args.python, args.qs)):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        if path:
            env["PYTHONPATH"] = path
        if label == "qs":
            env.update(kv.split("=", 1) for kv in args.qs_env)
        out = os.path.join(tmp, label + ".pkl")
        proc = subprocess.run([py, os.path.abspath(__file__), "run", out], env=env,
                              cwd=tmp, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(out):
            sys.exit(f"{label}: run failed ({proc.returncode})\n{proc.stdout}\n{proc.stderr}")
        with open(out, "rb") as f:
            outs[label] = pickle.load(f)
        extra = f" (env {' '.join(args.qs_env)})" if label == "qs" and args.qs_env else ""
        print(f"{label}: {outs[label]['file']}{extra}")
    rows, counts = [], {}
    for category, name, _ in selected():
        ref = outs["ref"]["results"][name]
        ds = diff(ref, outs["stock"]["results"][name])
        dq = diff(ref, outs["qs"]["results"][name])
        verdict = ("pass" if ds is None and dq is None else
                   "qs-only" if ds is None else
                   "stock-only" if dq is None else "both")
        counts[verdict] = counts.get(verdict, 0) + 1
        rows.append((category, name, verdict, ds or "", dq or ""))
    w = max(len(r[1]) for r in rows)
    print(f"\n{'category':13} {'case':{w}} {'verdict':10} detail")
    for category, name, verdict, ds, dq in rows:
        detail = "; ".join(x for x in (f"stock: {ds}" if ds else "", f"qs: {dq}" if dq else "") if x)
        print(f"{category:13} {name:{w}} {verdict:10} {detail}")
    print("\n" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0 if counts.get("both", 0) == 0 and counts.get("stock-only", 0) == 0 else 1


def selfcheck(pkg):
    """Binding-only checks with no stock reference: each must hold on every build. The config
    refusal (src/config.cpp) accepts only oMLX's (MLX_SDPA_PAD_HEAD_DIM, 1)."""
    sys.path.insert(0, os.path.abspath(pkg))
    import ctypes
    import numpy as np
    import mlx.core as mx
    checks = []

    def raises(label, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - any refusal counts
            checks.append((label, True, f"raised {type(e).__name__}"))
        else:
            checks.append((label, False, "accepted, should be refused"))

    def accepted(label, fn):
        try:
            fn()
            checks.append((label, True, "accepted"))
        except Exception as e:  # noqa: BLE001
            checks.append((label, False, f"raised {type(e).__name__}: {e}"))

    raises("update(MLX_SDPA_PAD_HEAD_DIM, 0)", lambda: mx.config.update("MLX_SDPA_PAD_HEAD_DIM", 0))
    raises("update(MLX_SDPA_PAD_HEAD_DIM, 2)", lambda: mx.config.update("MLX_SDPA_PAD_HEAD_DIM", 2))
    raises("update(SOME_OTHER_KEY, 1)", lambda: mx.config.update("SOME_OTHER_KEY", 1))
    accepted("update(MLX_SDPA_PAD_HEAD_DIM, 1)", lambda: mx.config.update("MLX_SDPA_PAD_HEAD_DIM", 1))

    def copy_writable():
        y = mx.arange(4, dtype=mx.float32)
        for c in (np.array(y), np.array(y, copy=True)):
            c[0] = 9
            assert c[0] == 9 and y[0].item() == 0, "the copy shares the array's buffer"
    accepted("np.array(x) copy is writable", copy_writable)

    class DLTensor(ctypes.Structure):
        _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int32),
                    ("device_id", ctypes.c_int32), ("ndim", ctypes.c_int32),
                    ("dtype", ctypes.c_uint8 * 4), ("shape", ctypes.c_void_p),
                    ("strides", ctypes.c_void_p), ("byte_offset", ctypes.c_uint64)]

    def dlpack_copy_writable(src):
        """__dlpack__(copy=True) owns its storage, so it is writable, as stock's is. The capsule
        is legacy DLPack, which has no read-only flag (numpy imports every legacy capsule
        read-only), so the check writes through the capsule's data pointer."""
        def check():
            before = np.array(src)
            cap = src.__dlpack__(copy=True)
            get = ctypes.pythonapi.PyCapsule_GetPointer
            get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
            t = DLTensor.from_address(get(cap, b"dltensor"))
            shape = [ctypes.cast(t.shape, ctypes.POINTER(ctypes.c_int64))[i] for i in range(t.ndim)]
            if t.strides:
                strides = [ctypes.cast(t.strides, ctypes.POINTER(ctypes.c_int64))[i]
                           for i in range(t.ndim)]
            else:
                strides = [int(np.prod(shape[i + 1:])) for i in range(t.ndim)]
            out = ctypes.cast(t.data + t.byte_offset, ctypes.POINTER(ctypes.c_float))
            got = np.array([out[int(np.dot(i, strides))] for i in np.ndindex(*shape)])
            assert shape == list(before.shape) and (got == before.ravel()).all(), "wrong values"
            out[0] = 9.0
            assert out[0] == 9.0, "the copy did not take the write"
            assert (np.array(src) == before).all(), "the write reached the source array"
        return check
    accepted("x.__dlpack__(copy=True) is writable",
             dlpack_copy_writable(mx.arange(4, dtype=mx.float32)))
    accepted("x.T.__dlpack__(copy=True) is writable",
             dlpack_copy_writable(mx.arange(6, dtype=mx.float32).reshape(2, 3).T))
    accepted("x[::-1].__dlpack__(copy=True) is writable",
             dlpack_copy_writable(mx.arange(5, dtype=mx.float32)[::-2]))

    # A loaded array.
    p = os.path.join(tempfile.mkdtemp(), "w.safetensors")
    write_safetensors(p, {"w": ("F32", (4,), np.arange(4, dtype=np.float32).tobytes())},
                      {"format": "mlx"})
    try:
        w = mx.load(p)["w"]
    except RuntimeError as e:
        if "not exported by libquicksilver" not in str(e):
            raise
        checks.append(("loaded arrays", None, str(e)))
    else:
        accepted("loaded.__dlpack__(copy=True) is writable", dlpack_copy_writable(w))

    def eig_f64_cpu():
        with mx.stream(mx.cpu):
            a = mx.array(np.array([[1.0, 1.0], [3.0, 4.0]], dtype=np.float64), dtype=mx.float64)
            vals, vecs = mx.linalg.eig(a)
            mx.eval(vals, vecs)
            assert vals.dtype == mx.complex64 and vecs.dtype == mx.complex64
            assert bool(mx.allclose(a @ vecs, vals[..., None, :] * vecs, rtol=1e-5, atol=1e-5).item())

    accepted("linalg.eig float64 @ complex64 on CPU", eig_f64_cpu)

    def load_gguf_quantized():
        import struct
        rows, cols = 2, 64
        n_blocks = rows * cols // 32
        rng = np.random.default_rng(7)
        d = np.full((n_blocks, 1), 0.5, dtype=np.float16)
        m = np.full((n_blocks, 1), -1.25, dtype=np.float16)
        q4 = rng.integers(0, 16, size=(n_blocks, 32), dtype=np.uint8)
        q8 = rng.integers(-128, 128, size=(n_blocks, 32), dtype=np.int8)
        d32, m32 = d.astype(np.float32), m.astype(np.float32)
        nib = (q4[:, :16] | (q4[:, 16:] << 4)).astype(np.uint8)
        td = tempfile.mkdtemp()
        for qname, tid, bits, blocks, expected in (
            ("Q4_0", 2, 4, np.concatenate([d.view(np.uint8), nib], axis=1), d32 * (q4.astype(np.float32) - 8)),
            ("Q4_1", 3, 4, np.concatenate([d.view(np.uint8), m.view(np.uint8), nib], axis=1), d32 * q4.astype(np.float32) + m32),
            ("Q8_0", 8, 8, np.concatenate([d.view(np.uint8), q8.view(np.uint8)], axis=1), d32 * q8.astype(np.float32)),
        ):
            gp = os.path.join(td, f"{qname}.gguf")
            with open(gp, "wb") as f:
                f.write(b"GGUF")
                f.write(struct.pack("<IQQ", 3, 1, 4))
                for mk, mval in ((b"k_dup", 1), (b"k_dup", 2)):
                    f.write(struct.pack("<Q", len(mk)) + mk + struct.pack("<II", 4, mval))
                mk_s = b"general.architecture"
                mv_s = b"llama"
                f.write(struct.pack("<Q", len(mk_s)) + mk_s + struct.pack("<IQ", 8, len(mv_s)) + mv_s)
                mk_vs = b"toks"
                f.write(struct.pack("<Q", len(mk_vs)) + mk_vs + struct.pack("<IIQ", 9, 8, 2))
                for tok in (b"a", b"bc"):
                    f.write(struct.pack("<Q", len(tok)) + tok)
                tname = b"tensor.weight"
                f.write(struct.pack("<Q", len(tname)) + tname)
                f.write(struct.pack("<IQQIQ", 2, cols, rows, tid, 0))
                f.write(b"\x00" * (-f.tell() % 32))
                f.write(blocks.tobytes())
            if "+quicksilver" in getattr(mx, "__version__", ""):
                ld, meta = mx.load(gp, return_metadata=True)
                assert meta["general.architecture"] == "llama", meta
                assert int(meta["k_dup"].item()) == 2, meta
                assert meta["toks"] == ["a", "bc"], meta
                assert ld["tensor.weight"].dtype == mx.uint32
                assert ld["tensor.scales"].shape == (rows, cols // 32)
                assert ld["tensor.biases"].shape == (rows, cols // 32)
                dq = mx.dequantize(ld["tensor.weight"], ld["tensor.scales"], ld["tensor.biases"], group_size=32, bits=bits)
                assert np.array_equal(np.array(dq, copy=False).astype(np.float32), expected.reshape(rows, cols)), qname
            else:
                for ret_meta in (False, True):
                    try:
                        mx.load(gp, return_metadata=ret_meta)
                    except RuntimeError as e:
                        msg = str(e)
                        assert "qs_mlx_io_gguf_get_metadata_keys" in msg and "not exported by" in msg, msg
                    else:
                        raise AssertionError(f"expected refusal on stock libmlxc (return_metadata={ret_meta})")

    accepted("load_gguf quantized Q4_0/Q4_1/Q8_0", load_gguf_quantized)

    def default_stream_follows_changes():
        """The binding keeps each thread's default streams; an operation without a stream must see every change."""
        import threading
        with mx.stream(mx.cpu):
            x = mx.array(np.ones(2), dtype=mx.float64)

        def device_used():
            try:
                mx.eval(x + x)  # float64 runs on the CPU only
            except Exception as e:  # noqa: BLE001
                assert "float64" in str(e), e
                return "gpu"
            return "cpu"

        first = mx.default_stream(mx.gpu)
        assert device_used() == "gpu"
        with mx.stream(mx.cpu):
            assert device_used() == "cpu"
        assert device_used() == "gpu"
        extra = mx.new_stream(mx.gpu)
        with mx.stream(extra):
            assert mx.default_stream(mx.gpu) == extra
            assert (mx.arange(4) + 1).tolist() == [1, 2, 3, 4]
        assert mx.default_stream(mx.gpu) == first

        seen = {}

        def other_thread():
            seen["start"] = mx.default_stream(mx.gpu)
            own = mx.new_stream(mx.gpu)
            mx.set_default_stream(own)
            seen["changed"] = mx.default_stream(mx.gpu) == own
            seen["value"] = (mx.arange(4) + 1).tolist()

        t = threading.Thread(target=other_thread)
        t.start()
        t.join()
        assert seen["start"] != first and seen["changed"] and seen["value"] == [1, 2, 3, 4], seen
        assert mx.default_stream(mx.gpu) == first

    accepted("the default stream follows changes, per thread", default_stream_follows_changes)
    print(f"selfcheck: {mx.__file__}")
    for label, ok, detail in checks:
        print(f"{'skip' if ok is None else 'pass' if ok else 'FAIL':5} {label}: {detail}")
    bad = sum(1 for _, ok, _ in checks if ok is False)
    skipped = sum(1 for _, ok, _ in checks if ok is None)
    print(f"\n{len(checks) - bad - skipped} pass, {bad} fail, {skipped} skip")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "selfcheck":
        sys.exit(selfcheck(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2:]))
    else:
        sys.exit(__doc__)
