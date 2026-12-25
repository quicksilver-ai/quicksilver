# qs_mlx_all_steel_gemm_fused.metal

Holds the whole of MLX 0.33.0 `steel/gemm/kernels/steel_gemm_fused.metal`: the non-NAX fused Steel GEMM kernels `steel_gemm_fused_{nn,nt,tn,tt}_<type>_<type>_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}` for `float16`, `bfloat16`, `float32` and `complex64`. Wrapper only: it includes the vendored file.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  route["stock_route complex64 fused (stock_route.routeMatmul)"] --> unit["unit kg_ops_mlx_all_steel_gemm_fused"]
  unit --> vendor["packages/mlx_stock_metal/.../steel_gemm_fused.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` | float16 / bfloat16 / float32 / complex64 | `[M, K]` (or transposed) | Buffer 0, stride `lda`. |
| `B` | same | `[K, N]` (or transposed) | Buffer 1, stride `ldb`. |
| `C` (optional) | same | `[M, N]` | Buffer 2 when `use_out_source` is true. |
| `D` | same | `[M, N]` | Buffer 3, stride `ldd`. |
| `params` | `GEMMParams` | one struct | Buffer 4; batch shape/strides at buffers 6 and 7. |

## Parts that can be swapped
None. Template arguments `T`, `BM`, `BN`, `BK`, `WM`, `WN`, transpose flags; tile shapes are the vendored `instantiate_gemm_shapes_helper` (six rows).

## Dispatch and exactness
- The live routes use the per-dtype units `kg_ops_steel_gemm_{f16,bf16,f32}` (and their `_nax` siblings); `kg_ops_mlx_all_steel_gemm_fused` is used only for `complex64`: `routeMatmul` (`src/mlx_compat/stock_route.zig`) sets `.unit = if (call.is_complex64) .kg_ops_mlx_all_steel_gemm_fused else ...` on the fused route.
- Unit `kg_ops_mlx_all_steel_gemm_fused`: `mlx_stock` only, Metal 3.2, no prewarm (`qs_mlx_all_steel_gemm_fused.metal.unit`). The wrapper header says the file is all of `steel_gemm_fused.metal`, verbatim: it only includes the vendored file.

## Tests
- The `stock_route` complex64 matmul and gemv routing test (`src/tests.zig`). Host check only, no GPU run: it asserts that the small complex64 fused route picks `kg_ops_mlx_all_steel_gemm_fused`.
- The complex64 GPU and CPU test (`src/gpu_tests/mlx_compat.zig`). Its matmul part runs `mlx_matmul` and `mlx_addmm` on complex64 at M 17, N 19, K 23, which takes the fused route. It compares the GPU output to the CPU output within an absolute 1e-3 on each real and imaginary part; this is not a bit-for-bit comparison with stock MLX.

## Limits
- Non-NAX only; the NAX GEMM kernels are in the `qs_mlx_steel_gemm_*_nax.metal` files. `routeMatmul` never takes NAX for complex64: `use_nax = !call.is_complex64 and ...`.
