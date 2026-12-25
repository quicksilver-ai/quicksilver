# qs_mlx_hadamard.metal

Instantiation wrapper over vendored MLX source. It defines the three `hadamard_radix_m` codelets (`m = 12, 20, 28`) that MLX's generator writes, then includes `packages/mlx_stock_metal/mlx/backend/metal/kernels/hadamard.h` (MLX v0.33.0). It instantiates every transform size MLX accepts (`n = m * 2^k`, `m` in `(1, 12, 20, 28)`): `hadamard_n` up to 8192 and `hadamard_m` for `n` up to `2^26`, for float32, float16 and bfloat16.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_hadamard_transform"] --> plan["stock_hadamard.decompose"] --> enc["stock_hadamard.encode (1 to 3 stages)"] --> unit["kg_ops_mlx_hadamard<br/>Metal 3.2, mlx_stock"] --> v["vendored hadamard.h"]
```

## Inputs and outputs
`in` (`T`, buffer 0, row-contiguous, last axis `N = m * 2^k`), `out` (`T`, buffer 1; later stages work in place on `y`), `scale` (float32, buffer 2, applied on the last stage only).

## Parts that can be swapped
Not built from the KGDAG; no slots. Names, decomposition and stages: `src/mlx_compat/stock_hadamard.zig` (`decompose`, `names`, `encode`).

## Dispatch
- Stage `n1 > 1`: `hadamard_n_<type>_<n1>_<min(n1,16)>_<n2>`, grid `{n1 / min(n1, 16), size / n, n2}`, threadgroup `{threads, 1, 1}`. Stage `n2 > 1`: `hadamard_n_<type>_<n2>_<min(n2,16)>_1`. `m > 1`: `hadamard_m_<type>_<n>_<m>_<width>` with `width = 1` (n == 1), 2 (n == 2 or m == 28) or 4, `threads = min(n / width, 256)`.
- Threadgroup memory: `threadgroup float buf[N]` in `hadamard_n` (`hadamard.h:52`). Function constants: none. Unit `kg_ops_mlx_hadamard`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_hadamard.encode` (`:87`) from `mlx_hadamard_transform` (`mlx.zig:29104`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on). Both kernels compute in float32 and round to `T` on the final store (`hadamard.h:75`, `:106`, `:150`).

## Tests
- Parity rows: the 189 `hadamard.*` rows in `scripts/abi/cases/fft.tsv` (lines 2 to 182: default, half, one, transposed, sliced, scalar and int/bool/uint8/int64 dtypes; the CPU rows `hadamard.cpu_*` at lines 319 to 325) and the `fft_hadamard.refusals` row at line 249; plus `glayout.hadamard_transform.*` (direct and compiled) in `scripts/abi/cases/layout_fft_linalg.tsv` lines 74 to 85.
- `gpu: #1484 hadamard CPU f32 accumulation, put_along empty/i64, f64 CPU ops + GPU refusals` (`src/gpu_tests/mlx_compat.zig:14259`, CPU stream).
- No GPU value test found in `src/gpu_tests`.

## Limits
Empty input and sizes not of the form `m * 2^k` are refused (`mlx.zig:29108`, `:29122`); `n` above `2^26` is refused (`stock_hadamard.zig:40`). No KGDAG core or slots.
