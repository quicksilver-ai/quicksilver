"""Find the operation that makes a model's text differ from stock MLX.

The same mlx-lm code runs once per library. Every mlx call is recorded with the hash of its input bits and its
output bits. An operation is wrong if its inputs are equal on both libraries and its output is not.

  opdiff.py run <model dir> <prompt.txt> <out.tsv>   record one library (the one that `import mlx.core` finds)
  opdiff.py cmp <stock.tsv> <ours.tsv>               list the operations that differ; exit 1 if there are any

See opdiff.md.
"""
import argparse
import hashlib
import sys

MX_NAMES = """add addmm argpartition broadcast_to clip concatenate conv1d dequantize divide exp log logaddexp logsumexp
matmul max maximum mean minimum multiply pad power quantized_matmul repeat rsqrt sigmoid softmax sqrt square subtract sum
take take_along_axis tanh where""".split()
FAST_NAMES = "layer_norm rms_norm rope scaled_dot_product_attention".split()
ARRAY_NAMES = """__add__ __matmul__ __mul__ __neg__ __pow__ __radd__ __rmul__ __rsub__ __sub__ __truediv__
astype""".split()


class Recorder:
    """Wraps mlx functions so that each outermost call writes one line."""

    def __init__(self, mx, np, out):
        self.mx, self.np, self.out = mx, np, out
        self.phase = None  # nothing is recorded while this is None
        self.busy = False  # calls made inside a recorded call are not recorded
        self.count = 0

    def leaves(self, value):
        if isinstance(value, self.mx.array):
            yield value
        elif isinstance(value, (list, tuple)):
            for v in value:
                yield from self.leaves(v)
        elif isinstance(value, dict):
            for v in value.values():
                yield from self.leaves(v)

    def digest(self, a):
        mx = self.mx
        if a.size == 0:
            return "empty"
        if a.dtype != mx.bool_:
            a = mx.view(a, {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.itemsize])
        return hashlib.sha1(self.np.array(a).tobytes()).hexdigest()[:16]

    @staticmethod
    def describe(a):
        return f"{str(a.dtype).split('.')[-1]}{list(a.shape)}"

    def wrap(self, name, fn):
        def call(*args, **kwargs):
            if self.phase is None or self.busy:
                return fn(*args, **kwargs)
            self.busy = True
            try:
                inputs = [*self.leaves(args), *self.leaves(kwargs)]
                before = [self.digest(a) for a in inputs]
                result = fn(*args, **kwargs)
                outputs = list(self.leaves(result))
                self.mx.eval(outputs)
                options = ",".join(f"{k}={v}" for k, v in kwargs.items() if isinstance(v, (bool, int, float, str)))
                fields = (
                    str(self.count),
                    self.phase,
                    name,
                    " ".join(map(self.describe, inputs)),
                    options,
                    " ".join(before),
                    " ".join(map(self.describe, outputs)),
                    " ".join(map(self.digest, outputs)),
                )
                self.out.write("\t".join(fields) + "\n")
                self.count += 1
                return result
            finally:
                self.busy = False

        return call

    def install(self):
        mx = self.mx
        real_compile, real_kernel = mx.compile, mx.fast.metal_kernel

        def compile_(fun=None, *args, **kwargs):
            if fun is None:
                return lambda f: compile_(f, *args, **kwargs)
            return self.wrap("compile:" + getattr(fun, "__name__", "?"), real_compile(fun, *args, **kwargs))

        def metal_kernel(*args, **kwargs):
            return self.wrap("kernel:" + str(kwargs.get("name") or args[0]), real_kernel(*args, **kwargs))

        mx.compile, mx.fast.metal_kernel = compile_, metal_kernel
        for owner, prefix, names in ((mx, "", MX_NAMES), (mx.fast, "fast.", FAST_NAMES), (mx.array, "array.", ARRAY_NAMES)):
            for name in names:
                setattr(owner, name, self.wrap(prefix + name, getattr(owner, name)))


def run(args):
    import mlx.core as mx
    import numpy as np

    with open(args.out, "w") as out:
        rec = Recorder(mx, np, out)
        rec.install()  # before mlx_lm: its modules call mx.compile when they are imported
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        model, tokenizer = load(args.model)
        with open(args.prompt) as f:
            ids = tokenizer.encode(f.read())[: args.tokens]
        cache = make_prompt_cache(model)
        picked = []
        for i in range(0, len(ids), args.chunk):
            rec.phase = f"prefill{i // args.chunk}"
            logits = model(mx.array(ids[i : i + args.chunk])[None], cache=cache)
            mx.eval(logits)
        for step in range(args.steps):
            rec.phase = None
            picked.append(int(mx.argmax(logits[0, -1], axis=-1).item()))
            rec.phase = f"decode{step}"
            logits = model(mx.array([[picked[-1]]]), cache=cache)
            mx.eval(logits)
    print(f"mlx {mx.__version__}: {len(ids)} prompt tokens, {rec.count} calls, picked {picked}")


def compare(stock, ours):
    """Returns (calls, calls with equal inputs, {operation: [first call, phase, times]}, where the lists split)."""
    calls = comparable = 0
    wrong, split = {}, None
    for a, b in zip(stock, ours):
        if a[2:4] != b[2:4]:
            split = a[0]
            break
        calls += 1
        if a[5] != b[5]:
            continue
        comparable += 1
        if a[7] != b[7]:
            wrong.setdefault((a[2], a[3], a[4], a[6]), [a[0], a[1], 0])[2] += 1
    if split is None and len(stock) != len(ours):
        split = str(calls)
    return calls, comparable, wrong, split


def cmp(args):
    def read(path):
        with open(path) as f:
            return [line.rstrip("\n").split("\t") for line in f]

    calls, comparable, wrong, split = compare(read(args.stock), read(args.ours))
    print(f"{calls} calls, {comparable} of them with equal inputs, {len(wrong)} operations differ")
    if split is not None:
        print(f"the two runs make different calls from call {split} on")
    for (name, inputs, options, outputs), (first, phase, times) in wrong.items():
        print(f"  {name}({inputs}) {options} -> {outputs}: {times} times, first at call {first} in {phase}")
    if calls == 0:
        print("nothing was compared")
    return 1 if wrong or split is not None or calls == 0 else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("out")
    p.add_argument("--tokens", type=int, default=4796, help="prompt tokens to use")
    p.add_argument("--chunk", type=int, default=2048, help="prefill chunk")
    p.add_argument("--steps", type=int, default=24, help="greedy decode steps")
    p.set_defaults(fn=run)
    p = sub.add_parser("cmp")
    p.add_argument("stock")
    p.add_argument("ours")
    p.set_defaults(fn=cmp)
    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
