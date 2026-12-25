# sweep: do we choose stock's kernel?

`sweep.py` makes thousands of single mlx calls on fixed inputs: quantized matmul at 2 to 8 bits, matmul, attention, rope,
norms, reductions and elementwise operations, in bf16, f16 and f32, with row counts and widths around the limits in stock's
rules. It compares the output bits with stock MLX and records the names of the Metal kernels on both sides.

- `parity.py` checks the cases in its table. The sweep finds cases that belong in the table.
- `opdiff.py` checks the calls that one model makes.

You need two Python environments with numpy: one with stock MLX, one with the Quicksilver binding.

```
clang -dynamiclib -fobjc-arc -O1 -framework Metal -framework Foundation -o kernel-trace.dylib scripts/abi/kernel-trace.m
<stock python> scripts/abi/sweep.py run kernel-trace.dylib stock.tsv
<ours python>  scripts/abi/sweep.py run kernel-trace.dylib ours.tsv
python3        scripts/abi/sweep.py cmp stock.tsv ours.tsv
```

`cmp` exits with 0 only if both runs finished, every case ran on both sides with its kernel names recorded, and every case has equal bits. Its second list pairs stock's kernels with ours. A pair with equal bits
can still be slow: look for general kernels and casts on our side. `--only "sdpa dtype=bfloat16"` runs a part.

## Fixed CI selection (standalone C, no Python MLX binding)

`scripts/check-sweep-selection.sh` runs the fixed selection in `scripts/abi/sweep-selection.tsv` (covering every op,
dtype, bitwidth, group size, SDPA mask, RoPE mode, and binary form from `sweep.py`) as part of the Mac parity step:

```
scripts/check-sweep-selection.sh <mlx-c checkout> <oracle/lib> [quicksilver/lib]
```

It compiles `scripts/abi/sweep-selection.c` and `scripts/abi/kernel-trace.m` directly against stock `libmlxc.dylib` and
`libquicksilver.dylib`, then checks bit equality and kernel-name coverage with `scripts/abi/sweep.py cmp`.

**What it does not show:** speed, operations that are not in `cases()`, and what a model really calls. Many cases are corner
cases that no known model uses.

## callscan.py: which calls of a real program does Quicksilver refuse?

A program stops at its first refused call. `callscan.py` lists them all. It records every distinct mlx call (function, types, ranks) while the program runs on stock MLX, and replays them on both builds with made-up arrays.

```sh
mkdir hook && cp scripts/abi/callscan.py hook/sitecustomize.py
PYTHONPATH=hook:<stock mlx> CALLSCAN_OUT=/tmp/rec python3 program.py
PYTHONPATH=<stock mlx> python3 scripts/abi/callscan.py replay /tmp/rec.* > stock.jsonl
PYTHONPATH=<our mlx>   python3 scripts/abi/callscan.py replay /tmp/rec.* > ours.jsonl
python3 scripts/abi/callscan.py cmp stock.jsonl ours.jsonl
```

It compares no results. Calls that differ only in size count as one, except the last axis of `mx.fast` calls. Compiled functions and custom kernels are not replayed. If one call needs two missing functions, only the first shows.
