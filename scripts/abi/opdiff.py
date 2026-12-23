"""Find the operation that makes a model's text differ from stock MLX.

The same mlx-lm code runs once per library. Every mlx call is recorded with the hash of its input bits and its
output bits. An operation is wrong if its inputs are equal on both libraries and its output is not.

  opdiff.py run <model dir> <prompt.txt> <out.tsv>   record one library (the one that `import mlx.core` finds)
  opdiff.py run ... --serve <socket>                 stock: also answer a run that follows
  opdiff.py run ... --follow <socket>                ours: take stock's output wherever ours differs
  opdiff.py cmp <stock.tsv> <ours.tsv>               list the operations that differ; exit 0 only if the runs are equal

See opdiff.md.
"""
import argparse
import hashlib
import socket
import struct
import sys

MX_NAMES = """add addmm argpartition broadcast_to clip concatenate conv1d dequantize divide exp gather_mm gather_qmm log logaddexp logsumexp
matmul max maximum mean minimum multiply pad power quantized_matmul repeat rsqrt sigmoid softmax sqrt square subtract sum
take take_along_axis tanh where""".split()
FAST_NAMES = "layer_norm rms_norm rope scaled_dot_product_attention".split()
ARRAY_NAMES = """__add__ __matmul__ __mul__ __neg__ __pow__ __radd__ __rmul__ __rsub__ __sub__ __truediv__
astype""".split()


class Peer:
    """Stock (`serve`) and ours (`follow`) meet after each recorded call. Stock says what it called and the hashes of its
    outputs. Ours answers with the positions it wants, and stock sends those bytes. So a wrong output does not reach
    the next call, and later calls still have equal inputs."""

    def __init__(self, path, serve):
        self.serve = serve
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if serve:
            sock.bind(path)
            sock.listen(1)
            self.sock = sock.accept()[0]
        else:
            sock.connect(path)
            self.sock = sock

    def send(self, data):
        self.sock.sendall(struct.pack("<Q", len(data)) + data)

    def receive(self):
        size = struct.unpack("<Q", self.exactly(8))[0]
        return self.exactly(size)

    def exactly(self, size):
        data = bytearray()
        while len(data) < size:
            part = self.sock.recv(min(size - len(data), 1 << 24))
            if not part:
                raise EOFError("the other run ended")
            data += part
        return bytes(data)

    def meet(self, call, hashes, outputs):
        """`call` names the call; `outputs[i]()` gives the bytes of output i. Returns {i: stock's bytes}."""
        if self.serve:
            self.send("\t".join([call, *hashes]).encode())
            for i in self.receive():
                self.send(outputs[i]())
            return {}
        stock_call, *stock_hashes = self.receive().decode().split("\t")
        if stock_call != call:
            raise RuntimeError(f"stock calls {stock_call}, this run calls {call}")
        wanted = [i for i, (a, b) in enumerate(zip(stock_hashes, hashes)) if a != b]
        self.send(bytes(wanted))
        return {i: self.receive() for i in wanted}


class Recorder:
    """Wraps mlx functions so that each outermost call writes one line."""

    def __init__(self, mx, np, out, peer=None):
        self.mx, self.np, self.out, self.peer = mx, np, out, peer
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

    def carrier(self, a):
        """The numpy-compatible type that holds the bits of `a`."""
        mx = self.mx
        return a.dtype if a.dtype == mx.bool_ else {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.itemsize]

    def data(self, a):
        return self.np.array(self.mx.view(a, self.carrier(a))).tobytes() if a.size else b""

    def digest(self, a):
        return hashlib.sha1(self.data(a)).hexdigest()[:16]

    def from_data(self, like, data):
        name = str(self.carrier(like)).split(".")[-1]
        bits = self.np.frombuffer(data, dtype=name).reshape(like.shape)
        return self.mx.view(self.mx.array(bits), like.dtype)

    def replace(self, value, new):
        """`value` with its arrays taken from the iterator `new`, in the order of `leaves`."""
        if isinstance(value, self.mx.array):
            return next(new)
        if isinstance(value, (list, tuple)):
            return type(value)([self.replace(v, new) for v in value])
        if isinstance(value, dict):
            return {k: self.replace(v, new) for k, v in value.items()}
        return value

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
                scalars = [*enumerate(args), *kwargs.items()]
                options = ",".join(f"{k}={v}" for k, v in scalars if isinstance(v, (bool, int, float, str)))
                fields = (
                    str(self.count),
                    self.phase,
                    name,
                    " ".join(map(self.describe, inputs)),
                    options.replace("\t", "\\t").replace("\n", "\\n"),
                    " ".join(before),
                    " ".join(map(self.describe, outputs)),
                    " ".join(map(self.digest, outputs)),
                )
                self.out.write("\t".join(fields) + "\n")
                self.count += 1
                if self.peer:
                    call = " ".join([fields[0], name, fields[3], "->", fields[6]])
                    stock = self.peer.meet(call, fields[7].split(), [lambda a=a: self.data(a) for a in outputs])
                    if stock:
                        fixed = [self.from_data(a, stock[i]) if i in stock else a for i, a in enumerate(outputs)]
                        self.mx.eval(fixed)
                        result = self.replace(result, iter(fixed))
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

    peer = Peer(args.serve or args.follow, bool(args.serve)) if args.serve or args.follow else None
    with open(args.out, "w") as out:
        rec = Recorder(mx, np, out, peer)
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


FIELDS = 8  # call, phase, name, input types, options, input hashes, output types, output hashes


def compare(stock, ours):
    """Compares two records call by call.

    calls       calls that both runs make, up to `split`
    comparable  those with equal input bits
    wrong       {(name, options, phase kind, output type): [first call's fields, times]} for equal inputs, other output
    unequal     fields of the first call with other inputs, or None
    split       number of the first call that is not the same function on the same shapes, or None
    """
    calls = comparable = 0
    wrong, unequal, split = {}, None, None
    for a, b in zip(stock, ours):
        if a[2:5] != b[2:5]:
            split = calls
            break
        calls += 1
        if a[5] != b[5]:
            unequal = unequal or a
            continue
        comparable += 1
        if a[6:8] != b[6:8]:
            wrong.setdefault((a[2], a[4], a[1].rstrip("0123456789"), a[6]), [a, 0])[1] += 1
    if split is None and len(stock) != len(ours):
        split = calls
    return calls, comparable, wrong, unequal, split


def read(path):
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    for n, row in enumerate(rows, 1):
        if len(row) != FIELDS:
            sys.exit(f"{path}:{n}: {len(row)} fields, expected {FIELDS}")
    return rows


def cmp(args):
    calls, comparable, wrong, unequal, split = compare(read(args.stock), read(args.ours))
    print(f"{calls} calls, {comparable} of them with equal inputs, {len(wrong)} operations differ")
    for (name, options, _, outputs), (first, times) in wrong.items():
        print(f"  {name}({first[3]}) {options} -> {outputs}: {times} times, first at call {first[0]} in {first[1]}")
    if unequal:
        print(f"first call with other inputs: {unequal[0]} in {unequal[1]}, {unequal[2]}({unequal[3]})")
        if not any(int(first[0]) < int(unequal[0]) for first, _ in wrong.values()):
            print("the cause is an operation before that call which opdiff does not record")
    if split is not None:
        print(f"the runs make different calls from call {split} on")
    if calls == 0:
        print("nothing was compared")
    return 1 if wrong or unequal or split is not None or calls == 0 else 0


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
    pair = p.add_mutually_exclusive_group()
    pair.add_argument("--serve", metavar="SOCKET", help="wait here for a run with --follow (stock)")
    pair.add_argument("--follow", metavar="SOCKET", help="take the outputs of the run with --serve where ours differ")
    p.set_defaults(fn=run)
    p = sub.add_parser("cmp")
    p.add_argument("stock")
    p.add_argument("ours")
    p.set_defaults(fn=cmp)
    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
