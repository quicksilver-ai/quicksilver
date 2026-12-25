# qs_mlx_all_gemv.metal

Holds the whole of MLX 0.33.0 `gemv.metal`: the `gemv`, `gemv_t`, `gemv_gather`, `gemv_t_gather`, `gemv_wide` and `gemv_wide_gather` kernels in `float32`, `float16`, `bfloat16` and `complex64`. It is the source for the complex64 GEMV route and the gathered GEMV variants. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["stock_route gemv (src/mlx_compat/stock_route.zig:1531)"] --> unit["unit kg_ops_mlx_all_gemv"]
  ext["gathered GEMV (src/mlx_compat/stock_matmul_ext.zig:1578,1744)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../gemv.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `mat` (or `a`, `b`) | float16 / bfloat16 / float32 / complex64 | matrix | Per route; row- or column-major by the transpose flag in the kernel name. |
| `vec` | same type | vector | Per route. |
| `c` (optional) | same type | vector | Only in the `axpby` and fused variants. |
| `y_out` | same type | `[M]` or `[N]` | Output vector. |

## Parts that can be swapped
None. Names `gemv_<t_><type>_bm{bm}_bn{bn}_sm{sm}_sn{sn}_tm{tm}_tn{tn}_nc{nc}_axpby{axpby}`, `gemv_gather_*`, `gemv_t_gather_*`, `gemv_wide[_gather]_<type>_nv{nv}_kl{kl}` (vendored file).

## Dispatch and exactness
- Routes, grids and function constants: `src/mlx_compat/stock_route.zig` (`routeMatmul`, `GemvPlan`, `encodeGemv` at `:1546`) and `src/mlx_compat/stock_matmul_ext.zig` (`:1578`, `:1744`). Batch, `axpby`, gather addressing are function constants (`gemv_wide`) or template parameters.
- Unit `kg_ops_mlx_all_gemv`: `mlx_stock` for this unit (`stock_route.zig:1531-1532`), Metal 3.2 (`qs_mlx_all_gemv.metal.unit`). `gemv.metal` is MLX v0.33.0 verbatim; GPU tests require bit-exact output against Stock MLX 0.33.0.

## Tests
- `gpu: stock_route: #1484 complex64 matmul and gemv routing (non-NAX, small-dev tile, split-K complex64 partials)` (`src/tests.zig:18335`).
- `stock_route (#579): float32 AddMM routes (gemv_wide, gemv/gemv_t, steel fused/splitk NAX + non-NAX)` (`src/tests.zig:14222`).
- `gpu: #1468 mlx_qqmm and mlx_gather_qqmm on MLX 0.33.0 FP quantized kernels` (`src/gpu_tests/matmul.zig:1998`).

## Limits
- `gemv` stays with `M == 1`; `gemv_wide` covers `nv` 2 to 5; larger matrices take the steel GEMM kernels (`gemv.metal` comment). Per-dtype units `kg_ops_gemv_{f16,bf16,f32}` serve the plain routes; this unit serves complex64 and gathered variants.
