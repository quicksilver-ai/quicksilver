# qs_mlx_all_steel_gemm_fused_nax.metal

Holds the whole of MLX 0.33.0 `steel/gemm/kernels/steel_gemm_fused_nax.metal`: the NAX fused Steel GEMM kernels `steel_gemm_fused_nax_{nn,nt,tn,tt}_<type>_<type>_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}` for `float16`, `bfloat16` and `float32`. Wrapper only: it includes the vendored file.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_steel_gemm_fused_nax<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../steel_gemm_fused_nax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` | float16 / bfloat16 / float32 | `[M, K]` (or transposed) | Buffer 0, stride `lda`. |
| `B` | same | `[K, N]` (or transposed) | Buffer 1, stride `ldb`. |
| `C` (optional) | same | `[M, N]` | Buffer 2 when `use_out_source` is true. |
| `D` | same | `[M, N]` | Buffer 3, stride `ldd`. |
| `params` | `GEMMParams` | one struct | Buffer 4; batch shape/strides at buffers 6 and 7. |

## Parts that can be swapped
None. Template arguments `T`, `BM`, `BN`, `BK`, `WM`, `WN`, transpose flags; eight tile shapes (vendored `instantiate_gemm_shapes_helper`).

## Dispatch
- The live NAX routes use the per-dtype units `kg_ops_steel_gemm_{f16,bf16,f32}_nax` (`steelNaxUnit`, `src/mlx_compat/stock_route.zig:139`). No Zig caller of `kg_ops_mlx_all_steel_gemm_fused_nax` found; only its `.unit` sidecar names it.
- Unit `kg_ops_mlx_all_steel_gemm_fused_nax`: `mlx_stock`, Metal 4.0 (`qs_mlx_all_steel_gemm_fused_nax.metal.unit`).

## Exactness
`mlx_stock`. `steel_gemm_fused_nax.metal` is MLX v0.33.0 verbatim.

## Tests
- The NAX fused path is reached by `gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16` (`src/gpu_tests/mlx_compat.zig:1555`) and matmul parity rows. No test found that dispatches this unit directly.

## Limits
- NAX only (Metal 4.0); the non-NAX kernels are in `qs_mlx_all_steel_gemm_fused.metal`.
