"""callscan.py: every distinct mlx call a program makes, and which of them another build of mlx refuses.

Record: import this file at interpreter start (sitecustomize) with CALLSCAN_OUT=<prefix>. Each new combination of function,
argument types and ranks is written once, with the shapes of its first use, to <prefix>.<pid>.
Replay: callscan.py replay <records...>  makes each recorded call on made-up arrays of the same types and shapes, and prints
the calls that fail as JSON lines. Compare the lists of two builds: a call that fails on both is an artifact of the made-up data.
"""
import json
import os
import sys

SKIP = {
    "compile", "disable_compile", "enable_compile", "checkpoint", "custom_function", "eval", "async_eval", "synchronize", "metal_kernel",
    "cuda_kernel", "precompiled_cuda_kernel", "grad", "value_and_grad", "vjp", "jvp", "vmap", "load", "save", "save_safetensors", "save_gguf", "savez",
    "savez_compressed", "export_function", "import_function", "exporter", "export_to_dot", "stream", "new_stream", "new_thread_local_stream",
    "default_device", "set_default_device", "default_stream", "set_default_stream", "device_info", "device_count", "is_available",
    "clear_cache", "get_active_memory", "get_cache_memory", "get_peak_memory", "reset_peak_memory", "set_cache_limit",
    "set_memory_limit", "set_wired_limit", "issubdtype", "clear_streams",
}
KEEP_DUNDER = """__add__ __radd__ __iadd__ __sub__ __rsub__ __isub__ __mul__ __rmul__ __imul__ __truediv__ __rtruediv__ __div__ __itruediv__
__floordiv__ __rfloordiv__ __mod__ __rmod__ __pow__ __rpow__ __matmul__ __neg__ __abs__ __eq__ __ne__ __lt__ __le__ __gt__ __ge__ __and__
__or__ __xor__ __invert__ __lshift__ __rshift__ __getitem__ __setitem__""".split()


def owners(mx):
    """(prefix, owner, names) of everything that is wrapped."""
    for prefix, owner in (("", mx), ("fast.", mx.fast), ("random.", mx.random), ("linalg.", mx.linalg), ("fft.", mx.fft)):
        names = [n for n in dir(owner) if n[0] != "_" and n not in SKIP]
        yield prefix, owner, [n for n in names if callable(getattr(owner, n)) and not isinstance(getattr(owner, n), type)]
    skip = {"item", "tolist", "at"}
    yield "array.", mx.array, [n for n in dir(mx.array) if (n[0] != "_" or n in KEEP_DUNDER) and n not in skip and callable(getattr(mx.array, n))]


def describe(mx, v):
    if isinstance(v, mx.array):
        return {"array": [str(v.dtype).split(".")[-1], list(v.shape)]}
    if v is None or isinstance(v, (bool, int, float, str)):
        return {"value": v}
    if isinstance(v, mx.Dtype):
        return {"dtype": str(v).split(".")[-1]}
    if v is Ellipsis:
        return {"ellipsis": 0}
    if isinstance(v, slice):
        return {"slice": [describe(mx, x) for x in (v.start, v.stop, v.step)]}
    if isinstance(v, (list, tuple)):
        return {type(v).__name__ if type(v) in (list, tuple) else "tuple": [describe(mx, x) for x in v]}
    if isinstance(v, dict):
        return {"dict": {str(k): describe(mx, x) for k, x in v.items()}}
    return {"other": type(v).__name__}


def key(d, sizes=False):
    """The same call on other sizes has the same key. With `sizes`, the last axis (head size, width) counts."""
    (kind, v), = d.items()
    if kind == "array":
        return f"{v[0]}/{len(v[1])}" + (f":{v[1][-1]}" if sizes and v[1] else "")
    if kind == "value":
        return type(v).__name__ if not isinstance(v, (bool, str)) else repr(v)
    if kind in ("list", "tuple"):
        parts = [key(x) for x in v]
        return kind + "(" + ",".join(parts if len(set(parts)) > 1 or len(parts) < 3 else [parts[0], "..."]) + ")"
    if kind == "slice":
        return "slice(" + ",".join(key(x) for x in v) + ")"
    if kind == "dict":
        return "{" + ",".join(f"{k}:{key(x)}" for k, x in v.items()) + "}"
    return f"{kind}:{v}"


def record(prefix):
    import mlx.core as mx

    seen, out = set(), []

    def wrap(name, fn):
        def call(*args, **kwargs):
            try:
                a, k = [describe(mx, v) for v in args], {n: describe(mx, v) for n, v in kwargs.items()}
                line = name + "(" + ",".join(key(x, name.startswith("fast.")) for x in a) + ";" + ",".join(f"{n}={key(v)}" for n, v in k.items()) + ")"
                if line not in seen:
                    seen.add(line)
                    if not out:
                        out.append(open(f"{prefix}.{os.getpid()}", "w"))
                    out[0].write(json.dumps({"call": line, "name": name, "args": a, "kwargs": k}) + "\n")
                    out[0].flush()
            except Exception:  # never disturb the program that is recorded
                pass
            return fn(*args, **kwargs)

        call.__name__ = getattr(fn, "__name__", name)
        return call

    for prefix_, owner, names in owners(mx):
        for n in names:
            try:
                setattr(owner, n, wrap(prefix_ + n, getattr(owner, n)))
            except (AttributeError, TypeError):
                pass


class NotTried(Exception):
    pass


def build(mx, d):
    (kind, v), = d.items()
    if kind == "array":
        n = 1
        for s in v[1]:
            n *= s
        if n > 2**28:
            raise NotTried("the array is too large")
        dt = getattr(mx, "bool_" if v[0] == "bool" else v[0])
        return mx.ones(v[1], dt) if v[0].startswith(("float", "bfloat", "bool")) else mx.zeros(v[1], dt)
    if kind == "value":
        return v
    if kind == "dtype":
        return getattr(mx, "bool_" if v == "bool" else v)
    if kind == "ellipsis":
        return Ellipsis
    if kind == "slice":
        return slice(*[build(mx, x) for x in v])
    if kind in ("list", "tuple"):
        return (list if kind == "list" else tuple)(build(mx, x) for x in v)
    if kind == "dict":
        return {k: build(mx, x) for k, x in v.items()}
    raise NotTried(f"an argument is a {v}")


def replay(paths):
    import mlx.core as mx

    calls = {}
    for p in paths:
        with open(p) as f:
            for line in f:
                try:
                    c = json.loads(line)
                except ValueError:
                    continue  # cut by the end of the process
                calls.setdefault(c["call"], c)
    failed = untried = 0
    for c in calls.values():
        try:
            owner = mx
            *path, last = c["name"].split(".")
            for p in path:
                owner = getattr(owner, p)
            args = [build(mx, a) for a in c["args"]]
            result = getattr(owner, last)(*args, **{k: build(mx, v) for k, v in c["kwargs"].items()})
            mx.eval(args[0] if last == "__setitem__" else result)
        except NotTried as e:
            untried += 1
            print(json.dumps({"call": c["call"], "untried": str(e)}))
        except Exception as e:
            failed += 1
            print(json.dumps({"call": c["call"], "error": " ".join(str(e).split())[:200]}))
    print(json.dumps({"calls": len(calls), "failed": failed, "untried": untried, "mlx": mx.__version__}))


def cmp(stock, ours):
    def read(path):
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        if not rows or "calls" not in rows[-1]:
            raise SystemExit(f"{path}: the replay did not finish")
        return {r["call"]: r for r in rows[:-1]}, rows[-1]

    (a, sa), (b, sb) = read(stock), read(ours)
    if sa["calls"] != sb["calls"]:
        raise SystemExit("the two replays did not make the same calls")
    print(f"{sb['calls']} distinct calls; refused by stock {sa['failed']}, by ours {sb['failed']}; not tried {sb['untried']}")
    only = {}
    for call, r in b.items():
        if "error" in r and "error" not in a.get(call, {}):
            only.setdefault(r["error"], []).append(call)
    print(f"{len(only)} reasons why ours refuses a call that stock runs")
    for reason, c in sorted(only.items(), key=lambda x: -len(x[1])):
        print(f"  {reason}: {len(c)} calls, e.g. {c[0][:200]}")
    names = sorted({r["call"].split("(")[0] for r in b.values() if "untried" in r})
    print("not tried:", ", ".join(names) or "none")
    both = sorted({c.split("(")[0] for c, r in b.items() if "error" in r and "error" in a.get(c, {})})
    print("refused by both, so not compared:", ", ".join(both) or "none")
    return 1 if only or not sb["calls"] else 0


if __name__ == "__main__":
    sys.exit({"replay": replay, "cmp": lambda a: cmp(*a)}[sys.argv[1]](sys.argv[2:]))
elif os.environ.get("CALLSCAN_OUT"):
    record(os.environ["CALLSCAN_OUT"])
