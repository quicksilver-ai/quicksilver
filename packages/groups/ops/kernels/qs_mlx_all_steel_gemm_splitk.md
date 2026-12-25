# qs_mlx_all_steel_gemm_splitk.metal

Holds the whole of MLX 0.33.0 `steel/gemm/kernels/steel_gemm_splitk.metal`: the non-NAX split-K Steel GEMM kernels (`steel_gemm_splitk_*`) and the accumulation kernels (`steel_gemm_splitk_accum_*`, `_axbpy`) for `float16`, `bfloat16`, `float32` and `complex64`. Unit for the split-K accumulation step. Wrapper only: it includes the vendored file.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  qqmm["stock_qqmm split-K accum (stock_qqmm.encodeQqmm)"] --> unit["unit kg_ops_mlx_all_steel_gemm_splitk"]
  route["stock_route complex64 split-K (stock_route.routeMatmul)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../steel_gemm_splitk.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A`, `B` | float16 / bfloat16 / float32 / complex64 | matrix | Split-K kernels: matmul operands. |
| `C` | float32 (complex64 for complex64 inputs) | `[split_k_partitions, M, N]` | Accumulation kernels: partial products. |
| `D` | input type | `[M, N]` | Output. |

## Parts that can be swapped
None. Names `steel_gemm_splitk_{t}_<type>_<partial type>_bm{16,32}_bn{16,32}_bk16_wm2_wn2_MN_{t,n}aligned_K_{t,n}aligned` and `steel_gemm_splitk_accum_<type>_<partial type>[_axbpy]`; the partial type is `float32`, or `complex64` for complex64 (vendored file).

## Dispatch and exactness
- Accumulation: `encodeQqmm` (`src/mlx_compat/stock_qqmm.zig`) compiles `steel_gemm_splitk_accum_{float16,bfloat16,float32}_float32` from this unit when the FP quantized plan is split-K (`is_splitk`). `routeMatmul` (`src/mlx_compat/stock_route.zig`): complex64 split-K sets `splitk_unit = .kg_ops_mlx_all_steel_gemm_splitk` for both `.unit` and `.accum_unit`.
- Unit `kg_ops_mlx_all_steel_gemm_splitk`: `mlx_stock` only, Metal 3.2, no prewarm (`qs_mlx_all_steel_gemm_splitk.metal.unit`). The wrapper header says the file is all of `steel_gemm_splitk.metal`, verbatim: it only includes the vendored file.

## Tests
- The complex64 GPU and CPU test (`src/gpu_tests/mlx_compat.zig`). Its matmul part runs `mlx_matmul` and `mlx_addmm` on complex64 at M 16, N 16, K 512, which takes the complex64 split-K route and its `steel_gemm_splitk_accum_complex64_complex64` pass. It compares the GPU output to the CPU output within an absolute 1e-3 on each real and imaginary part; this is not a bit-for-bit comparison with stock MLX.
- The `stock_route` complex64 matmul and gemv routing test (`src/tests.zig`). Host check only, no GPU run: it asserts that complex64 at M 16, N 16, K 512 takes the split-K route with `kg_ops_mlx_all_steel_gemm_splitk` and a `steel_gemm_splitk_nn_complex64_complex64_*` name.
- No test here reaches the `encodeQqmm` split-K accumulation: the FP quantized tests use small M and take `qmv` kernels.

## Limits
- Non-NAX split-K; the NAX split-K kernels are in the `qs_mlx_steel_gemm_splitk_*_nax.metal` files. `routeMatmul` takes the non-NAX split-K route only when `!call.force_regular_non_nax and !use_nax and call.batch_size_out == 1` and `tm16 * tn16 <= min_tmn_threshold and tk16 >= 8 and call.k >= @max(call.m, call.n)`, with 16-wide tile counts and `min_tmn_threshold` 2048 on `s`/`d` devices, else 1024 (run-time check).
