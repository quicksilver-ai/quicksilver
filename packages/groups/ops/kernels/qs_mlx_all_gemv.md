# qs_mlx_all_gemv.metal

Holds the whole of MLX 0.33.0 `gemv.metal`: the `gemv`, `gemv_t`, `gemv_gather`, `gemv_t_gather`, `gemv_wide` and `gemv_wide_gather` kernels in `float32`, `float16`, `bfloat16` and `complex64`. It is the source for the complex64 GEMV route and the gathered GEMV variants. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["stock_route gemv (stock_route.routeGemv)"] --> unit["unit kg_ops_mlx_all_gemv"]
  ext["gathered GEMV (stock_matmul_ext.encodeGatherMv, encodeGatherMmWide)"] --> unit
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
- Routes, grids and function constants: `src/mlx_compat/stock_route.zig` (`routeGemv`, `GemvPlan`, `encodeGemv`) and `src/mlx_compat/stock_matmul_ext.zig` (`planGatherMv`, `encodeGatherMv`, `planGatherMmWide`, `encodeGatherMmWide`). `routeGemv` sets grid `{ceilDiv(out_vec_len, n_out_per_tgp), 1, batch_size}` and threadgroup `{32, bn, bm}`; `planGatherMv` uses the same form.
- Unit `kg_ops_mlx_all_gemv`: `routeGemv` picks it only when `call.is_complex64`, with `math_mode = .mlx_stock`; other dtypes take `gemvUnit(call.dtype)`. `mlx_stock` only, Metal 3.2, no prewarm (`qs_mlx_all_gemv.metal.unit`). The wrapper header says the file is all of `gemv.metal`, verbatim: it only includes the vendored file.

## Tests
- The complex64 GPU and CPU test (`src/gpu_tests/mlx_compat.zig`). Its matmul part runs `mlx_matmul` and `mlx_addmm` on complex64 with M or N equal to 1 (shapes 1x1x17, 1x13x29, 13x1x29), which takes the complex64 GEMV route. It compares the GPU output to the CPU output within an absolute 1e-3 on each real and imaginary part; this is not a bit-for-bit comparison with stock MLX.
- The `stock_route` complex64 matmul and gemv routing test (`src/tests.zig`). Host check only, no GPU run: it asserts that the complex64 GEMV route picks `kg_ops_mlx_all_gemv` with a `gemv_t_complex64_*` name.
- The `stock_matmul_ext` segmented, block-masked and gather routing test (`src/tests.zig`). Host check only, no GPU run: its gather part asserts the `gemv_gather_*` name from `planGatherMv` and the `gemv_wide_gather_*` name from `planGatherMmWide`.

## Limits
- Run-time route checks, each returning `null` (no route): `routeGemv` needs `@min(call.m, call.n) == 1`, `call.k > 0` and `call.batch_size != 0`. `routeGemvWide`, which `planGatherMmWide` calls, needs `call.arch_gen >= 15`, `m > 1`, `n > 1`, `@rem(call.k, 4) == 0`, 4-element-aligned offsets, `lda`, `ldb` and batch strides, and `passes = ceilDiv(m, tile_cap) <= 3` with `tile_cap = 4` for float32 and 5 otherwise. Per-dtype units `kg_ops_gemv_{f16,bf16,f32}` serve the plain routes; this unit serves complex64 and gathered variants.
