# qs_mlx_all_steel_gemm_splitk_nax.metal

Holds the whole of MLX 0.33.0 `steel/gemm/kernels/steel_gemm_splitk_nax.metal`: the NAX split-K Steel GEMM kernels `steel_gemm_splitk_nax_{nn,nt,tn,tt}_{float16,bfloat16,float32}_float32_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}`. Wrapper only: it includes the vendored file.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_steel_gemm_splitk_nax<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../steel_gemm_splitk_nax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A`, `B` | float16 / bfloat16 / float32 | matrix | Strides `lda`, `ldb`. |
| `C` | float32 | `[split_k_partitions, M, N]` | Partial products. |
| `D` | same as input | `[M, N]` | Output via the accumulation kernel. |

## Parts that can be swapped
None. Four tile shapes `64x64x256 wm2 wn2`, `128x128x512 wm4 wn4`, `128x64x512 wm4 wn2`, `64x128x512 wm2 wn4`, per transpose pair and type (vendored file).

## Dispatch
- The live NAX split-K routes use the per-dtype units `kg_ops_steel_gemm_splitk_{f16,bf16,f32}_nax` (`steelSplitKNaxUnit`, `src/mlx_compat/stock_route.zig:147`), selected at `:2134` and `:2165`. No Zig caller of `kg_ops_mlx_all_steel_gemm_splitk_nax` found; only its `.unit` sidecar names it.
- Unit `kg_ops_mlx_all_steel_gemm_splitk_nax`: `mlx_stock`, Metal 4.0 (`qs_mlx_all_steel_gemm_splitk_nax.metal.unit`).

## Exactness
`mlx_stock`. `steel_gemm_splitk_nax.metal` is MLX v0.33.0 verbatim.

## Tests
- The NAX split-K path is reached by `gpu: #1468 nvfp4 quantized_matmul global_scale across bf16/f16/f32, routes, and refusals` (`src/gpu_tests/mlx_compat.zig:10418`) and matmul parity rows. No test found that dispatches this unit directly.

## Limits
- NAX only (Metal 4.0); the non-NAX kernels are in `qs_mlx_all_steel_gemm_splitk.metal`.
