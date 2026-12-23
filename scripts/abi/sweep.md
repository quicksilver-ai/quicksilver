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

**What it does not show:** speed, operations that are not in `cases()`, and what a model really calls. Many cases are corner
cases that no known model uses.
