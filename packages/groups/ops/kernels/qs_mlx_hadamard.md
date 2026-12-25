# qs_mlx_hadamard.metal

Instantiation wrapper over vendored MLX source. It defines the three `hadamard_radix_m` codelets (`m = 12, 20, 28`) that MLX's generator writes, then includes `packages/mlx_stock_metal/mlx/backend/metal/kernels/hadamard.h` (MLX v0.33.0). It instantiates every transform size MLX accepts (`n = m * 2^k`, `m` in `(1, 12, 20, 28)`): `hadamard_n` up to 8192 and `hadamard_m` for `n` up to `2^26`, for float32, float16 and bfloat16.

## Graph

The kernel bodies come unchanged from vendored `hadamard.h`. The rest of the file is the wrapper's own: stock MLX writes the `hadamard_radix_m` codelet and the one instantiation it needs at run time, one library per size. The wrapper holds the three codelets as overloads and instantiates all sizes in one library.

```mermaid
flowchart LR
  call["mlx_hadamard_transform"] --> plan["stock_hadamard.decompose"] --> enc["stock_hadamard.encode (1 to 3 stages)"] --> unit["kg_ops_mlx_hadamard<br/>Metal 3.2, mlx_stock"] --> v["vendored hadamard.h"]
```

## Inputs and outputs
`in` (`T`, buffer 0, row-contiguous, last axis `N = m * 2^k`), `out` (`T`, buffer 1; later stages work in place on `y`), `scale` (float32, buffer 2, applied on the last stage only).

## Parts that can be swapped
Not built from the KGDAG; no slots. Names, decomposition and stages: `src/mlx_compat/stock_hadamard.zig` (`decompose`, `names`, `encode`).

## Dispatch
- `stock_hadamard.encode` builds 1 to 3 stages. Stage `n1 > 1`: `hadamard_n_<type>_<n1>_<min(n1,16)>_<n2>`, `threads = n1 / @min(n1, 16)`, grid `{threads, size / n, n2}`, threadgroup `{threads, 1, 1}`. Stage `n2 > 1`: `hadamard_n_<type>_<n2>_<min(n2,16)>_1`, `threads = n2 / @min(n2, 16)`, grid `{threads, size / n2, 1}`. `m > 1`: `hadamard_m_<type>_<n>_<m>_<width>` with `readWidth` = 1 (`n == 1`), 2 (`n == 2 or m == 28`) or 4, `threads = @min(n / width, 256)`, grid `{threads, size / m / width / threads, 1}`. `gridDim` returns `InvalidShape` when a grid y does not fit u32.
- Threadgroup memory: `threadgroup float buf[N]` in `hadamard_n` (`hadamard.h`). Function constants: none. Unit `kg_ops_mlx_hadamard`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_hadamard.encode` from `mlx_hadamard_transform` (`mlx.zig`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), the only mode in the unit. Both kernels compute in float32. The final store is `T(x * scale)`: the scale is multiplied in float32, then the result is cast to `T` (`hadamard.h`). Integer and bool inputs are cast to float32 first (`mlx_hadamard_transform`).

## Tests
- Parity rows, run by `scripts/abi/parity.py` on a Metal host: bit for bit against stock MLX on the same device. The 181 `hadamard.*` rows in `scripts/abi/cases/fft.tsv` that use the `hadamard` form run on the GPU stream (default, half, one, transposed, sliced and reshaped inputs; float and integer dtypes). Rows whose last axis is 1 are a scale multiply and do not run this kernel. The `glayout.hadamard_transform.*` rows in `scripts/abi/cases/layout_fft_linalg.tsv` run it on strided, offset and broadcast `4x8` inputs, direct and compiled; their two `.empty.*` rows are refusals.
- The `hadamard.cpu_*` rows and the CPU-stream GPU test in `src/gpu_tests/mlx_compat.zig` use `stock_hadamard.evalCpu`, not this kernel. No test in `src/gpu_tests` runs this kernel.

## Limits
Run-time checks in `mlx_hadamard_transform`: `size == 0` is refused; `stock_hadamard.decompose` returns null (refused) unless `n` is a power of two or `m * 2^k` for `m` in 12, 20, 28, and when `n > 1 << 26` after removing `m`. A last axis of 1 is a scale multiply, not a kernel. No KGDAG core or slots.
