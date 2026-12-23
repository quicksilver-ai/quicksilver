"""Does Quicksilver choose the same kernel as stock MLX, over many shapes and types?

Each case is one mlx call on fixed pseudo-random inputs. `run` writes the hash of its output bits and the names of the
kernels that ran. `cmp` lists the cases whose bits differ, and every pair of stock kernel and our kernel it saw.

  sweep.py run <kernel-trace.dylib> <out.tsv> [--only <prefix>]   one library (the one that `import mlx.core` finds)
  sweep.py cmp <stock.tsv> <ours.tsv>                             exit 0 only if every case has equal bits

See sweep.md.
"""
import argparse
import ctypes
import hashlib
from itertools import product
import re
import sys

FLOATS = ("bfloat16", "float16", "float32")


def cases():
    """Yields (name, parameters). The name says which call to make; see `call`."""
    # Row counts around the limits that stock's rules use, and output widths with and without a remainder of 8 and 64.
    for dtype, bits, group in product(FLOATS, (2, 3, 4, 5, 6, 8), (32, 64, 128)):
        for m, n, k in product((1, 2, 8, 32, 33, 700, 2048), (32, 96, 100, 512, 2560), (512, 2560)):
            if group == 64 or (m in (1, 2048) and n in (96, 512) and k == 512):
                yield "qmm", dict(dtype=dtype, bits=bits, group=group, m=m, n=n, k=k)
    for dtype in FLOATS:
        for m, n, k in product((1, 2, 33, 700, 2048), (1, 32, 100, 512, 2560), (64, 512, 2560)):
            yield "matmul", dict(dtype=dtype, m=m, n=n, k=k)
        for dim, (heads, kv), q, keys, mask in product(
            (64, 96, 128, 256),
            ((8, 8), (8, 4), (16, 2), (28, 4)),
            (1, 2, 8, 9, 64, 512, 700, 1024, 2048),
            (0, 1023, 4096, 17000),  # keys before this chunk
            ("none", "causal", "bool", "float"),
        ):
            if (mask == "none" and q > 8) or (keys == 17000 and q > 1 and mask in ("bool", "float")):
                continue
            yield "sdpa", dict(dtype=dtype, dim=dim, heads=heads, kv=kv, q=q, keys=q + keys, mask=mask)
        for dim, q, offset, freqs in product((64, 128, 256), (1, 700, 2048), (0, 5000), (False, True)):
            yield "rope", dict(dtype=dtype, dim=dim, q=q, offset=offset, freqs=freqs)
        for n, rows in product((100, 512, 2560, 10240), (1, 700)):
            for op in ("rms_norm", "softmax", "softmax_precise", "logsumexp", "argmax", "sum", "mean", "max", "tanh", "sigmoid", "exp", "log", "sqrt"):
                yield op, dict(dtype=dtype, rows=rows, n=n)
            for op in ("add", "multiply", "subtract", "divide", "maximum", "minimum", "power"):
                for form in ("vs", "sv", "vv", "row", "odd"):  # odd: an operand that starts at an odd element
                    yield op, dict(dtype=dtype, rows=rows, n=n, form=form)


def key(name, p):
    return name + " " + " ".join(f"{k}={v}" for k, v in p.items())


class Caller:
    def __init__(self, mx):
        self.mx = mx
        self.weights, self.noise = {}, {}

    def normal(self, shape, dtype, seed=0):
        mx = self.mx
        # Not mx.random: both libraries must see the same bits without relying on what is being tested.
        size = 1
        for s in shape:
            size *= s
        import numpy as np

        if seed not in self.noise:
            self.noise[seed] = np.random.default_rng(seed).standard_normal(1048573, dtype=np.float32)  # a prime: rows differ
        values = np.resize(self.noise[seed], size).reshape(shape)
        a = mx.array(values).astype(getattr(mx, dtype))
        mx.eval(a)
        return a

    def quantized(self, p):
        import numpy as np

        mx, k = self.mx, (p["dtype"], p["bits"], p["group"], p["n"], p["k"])
        if k not in self.weights:
            self.weights.clear()
            rng = np.random.default_rng([p["bits"], p["n"], p["k"]])
            w = mx.array(rng.integers(0, 1 << 32, (p["n"], p["k"] * p["bits"] // 32), dtype=np.uint32))
            shape = (p["n"], p["k"] // p["group"])
            self.weights[k] = (w, self.normal(shape, p["dtype"], 1) * 0.01, self.normal(shape, p["dtype"], 2) * 0.1)
            mx.eval(self.weights[k])
        return self.weights[k]

    def prepare(self, name, p):
        """Returns a function that makes exactly the call under test."""
        mx, dtype = self.mx, p["dtype"]
        if name == "qmm":
            w, scales, biases = self.quantized(p)
            x = self.normal((1, p["m"], p["k"]), dtype)
            return lambda: mx.quantized_matmul(x, w, scales, biases, transpose=True, group_size=p["group"], bits=p["bits"])
        if name == "matmul":
            x, w = self.normal((1, p["m"], p["k"]), dtype), self.normal((p["n"], p["k"]), dtype, 1).T
            return lambda: mx.matmul(x, w)
        if name == "sdpa":
            q = self.normal((1, p["heads"], p["q"], p["dim"]), dtype)
            k, v = (self.normal((1, p["kv"], p["keys"], p["dim"]), dtype, s) for s in (1, 2))
            mask = p["mask"]
            if mask in ("bool", "float"):
                keep = mx.arange(p["keys"])[None] <= mx.arange(p["keys"] - p["q"], p["keys"])[:, None]
                mask = keep if mask == "bool" else mx.where(keep, 0.0, -1e4).astype(getattr(mx, dtype))
                mx.eval(mask)
            options = {} if p["mask"] == "none" else {"mask": mask}
            return lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=p["dim"] ** -0.5, **options)
        if name == "rope":
            x = self.normal((1, 8, p["q"], p["dim"]), dtype)
            options = dict(traditional=False, scale=1.0, offset=p["offset"], base=1e6)
            if p["freqs"]:
                options.update(base=None, freqs=1e4 ** (mx.arange(0, p["dim"], 2).astype(mx.float32) / p["dim"]))
                mx.eval(options["freqs"])
            return lambda: mx.fast.rope(x, p["dim"], **options)
        x = self.normal((1, p["rows"], p["n"]), dtype)
        if "form" in p:
            fn, form = getattr(mx, name), p["form"]
            x = mx.abs(x) + 0.5 if name == "power" else x
            y = {"vs": None, "sv": None, "vv": (1, p["rows"], p["n"]), "row": (p["n"],), "odd": (p["n"] + 1,)}[form]
            y = self.normal(y, dtype, 1)[1:] if form == "odd" else y and self.normal(y, dtype, 1)
            mx.eval(x, y if y is not None else [])
            return {"vs": lambda: fn(x, 1.5), "sv": lambda: fn(1.5, x)}.get(form, lambda: fn(x, y))
        if name == "rms_norm":
            w = self.normal((p["n"],), dtype, 1)
            return lambda: mx.fast.rms_norm(x, w, 1e-6)
        if name == "softmax_precise":
            return lambda: mx.softmax(x, axis=-1, precise=True)
        fn = getattr(mx, name)
        if name in ("log", "sqrt"):
            x = mx.abs(x)
            mx.eval(x)
        return (lambda: fn(x)) if name in ("tanh", "sigmoid", "exp", "log", "sqrt") else (lambda: fn(x, axis=-1))


def digest(mx, a):
    import numpy as np

    kind = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32}[a.itemsize]
    return f"{str(a.dtype).split('.')[-1]}{list(a.shape)}:" + hashlib.sha1(np.array(mx.view(a, kind)).tobytes()).hexdigest()[:16]


def run(args):
    trace = ctypes.CDLL(args.trace)
    trace.kernel_trace_take.restype = ctypes.c_char_p
    if trace.kernel_trace_start():
        sys.exit("the Metal hooks did not install")
    import mlx.core as mx

    caller, count = Caller(mx), 0
    with open(args.out, "w") as out:
        for name, p in cases():
            line = key(name, p)
            if not line.startswith(args.only):
                continue
            fn = caller.prepare(name, p)
            mx.synchronize()
            trace.kernel_trace_take()
            try:
                result = fn()
                mx.eval(result)
                mx.synchronize()
                kernels = trace.kernel_trace_take().decode()
                out.write(f"{line}\t{digest(mx, result)}\t{kernels}\n")
            except Exception as e:  # a refused call is a result too
                out.write(f"{line}\terror\t{' '.join(str(e).split())[:200]}\n")
            count += 1
        # Written only when every case ran; cmp refuses a file without it.
        out.write(f"#end\t{count}\t{args.only}\n")
    print(f"mlx {mx.__version__}: {count} cases")


def shape_free(kernels):
    """Kernel names without the parts that only follow the input's size."""
    return re.sub(r"(_nc|_KSPLIT|_K|_M|_N)_?\d+", r"\1#", kernels)


OPTIONS = re.compile(r"(_nc\d|_axpby\d|_(has_batch|use_out_source|do_axpby|align_[MNK])_[tn]|_[01]{5})+")


def without_options(stock, ours):
    """Stock's kernel names, less the option values that stock appends to some of them, where ours is the same kernel."""
    a, b = stock.split(), ours.split()
    if len(a) != len(b):
        return stock
    return " ".join(y if x.startswith(y) and OPTIONS.fullmatch(x[len(y) :]) else x for x, y in zip(a, b))


def compare(stock, ours):
    """Both are lists of [case, output, kernels]. Returns (different cases, {(stock kernels, our kernels): [cases, different]})."""
    if [r[0] for r in stock] != [r[0] for r in ours]:
        raise SystemExit("the two files do not have the same cases")
    wrong, pairs = [], {}
    for a, b in zip(stock, ours):
        bad = a[1] != b[1]
        if bad:
            wrong.append((a[0], a[2], b[2]))
        pair = pairs.setdefault((shape_free(without_options(a[2], b[2])), shape_free(b[2])), [0, 0])
        pair[0] += 1
        pair[1] += bad
    return wrong, pairs


def cmp(args):
    def read(path):
        with open(path) as f:
            rows = [line.rstrip("\n").split("\t") for line in f]
        if not rows or rows[-1][0] != "#end" or int(rows[-1][1]) != len(rows) - 1:
            raise SystemExit(f"{path}: the run did not finish")
        return rows[:-1], rows[-1][2]

    (stock, stock_only), (ours, ours_only) = read(args.stock), read(args.ours)
    if stock_only != ours_only:
        raise SystemExit(f"the runs used different --only filters: {stock_only!r} and {ours_only!r}")
    wrong, pairs = compare(stock, ours)
    refused = [sum(r[1] == "error" for r in rows) for rows in (stock, ours)]
    print(f"{len(stock)} cases, {len(wrong)} with other bits; refused by stock {refused[0]}, by ours {refused[1]}")
    for case, a, b in wrong[: args.limit]:
        print(f"  {case}\n    stock: {a}\n    ours:  {b}")
    if len(wrong) > args.limit:
        print(f"  ... {len(wrong) - args.limit} more")
    both_refused = [(a[0], a[2], b[2]) for a, b in zip(stock, ours) if a[1] == b[1] == "error"]
    print(f"not compared, refused by both: {len(both_refused)}")
    for case, a, b in both_refused[: args.limit]:
        print(f"  {case}\n    stock: {a}\n    ours:  {b}")
    unnamed = [r[0] for pair in zip(stock, ours) for r in pair if r[1] != "error" and (not r[2] or "?" in r[2])]
    unnamed = list(dict.fromkeys(unnamed))
    print(f"kernel names missing: {len(unnamed)}")
    for case in unnamed[: args.limit]:
        print(f"  {case}")
    print("kernels, stock -> ours (cases, with other bits)")
    for (a, b), (n, bad) in sorted(pairs.items(), key=lambda x: (-x[1][1], -x[1][0])):
        if a != b:
            print(f"  {n:5} {bad:5}  {a}  ->  {b}")
    return 1 if wrong or both_refused or unnamed or not stock else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("trace")
    p.add_argument("out")
    p.add_argument("--only", default="", help="only cases whose name starts with this")
    p.set_defaults(fn=run)
    p = sub.add_parser("cmp")
    p.add_argument("stock")
    p.add_argument("ours")
    p.add_argument("--limit", type=int, default=40, help="cases to print in full")
    p.set_defaults(fn=cmp)
    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
