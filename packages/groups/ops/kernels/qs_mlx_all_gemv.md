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
- Unit `kg_ops_mlx_all_gemv`: `routeGemv` picks it only when `call.is_complex64`, with `math_mode = .mlx_stock`; other dtypes take `gemvUnit(call.dtype)`. Metal 3.2 (`qs_mlx_all_gemv.metal.unit`). `gemv.metal` is MLX v0.33.0 verbatim; GPU tests require bit-exact output against Stock MLX 0.33.0.

## Tests
- `stock_route: #1484 complex64 matmul and gemv routing (non-NAX, small-dev tile, split-K complex64 partials)` (`src/tests.zig`).
- `stock_route (#579): float32 AddMM routes (gemv_wide, gemv/gemv_t, steel fused/splitk NAX + non-NAX)` (`src/tests.zig`).
- `stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing` (`src/tests.zig`).

## Limits
- Run-time route checks, each returning `null` (no route): `routeGemv` needs `@min(call.m, call.n) == 1`, `call.k > 0` and `call.batch_size != 0`. `routeGemvWide`, which `planGatherMmWide` calls, needs `call.arch_gen >= 15`, `m > 1`, `n > 1`, `@rem(call.k, 4) == 0`, 4-element-aligned offsets, `lda`, `ldb` and batch strides, and `passes = ceilDiv(m, tile_cap) <= 3` with `tile_cap = 4` for float32 and 5 otherwise. Per-dtype units `kg_ops_gemv_{f16,bf16,f32}` serve the plain routes; this unit serves complex64 and gathered variants.
