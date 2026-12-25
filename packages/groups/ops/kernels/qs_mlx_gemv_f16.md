# qs_mlx_gemv_f16.metal

Instantiation wrapper over vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h` (MLX v0.33.0). It instantiates the stock `gemv`, `gemv_t` and `gemv_wide` templates for float16 for `min(M, N) == 1` matmuls, with optional `alpha * out + beta * bias`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_matmul / mlx_addmm with min(M, N) = 1"] --> route["stock_route.routeGemv / routeGemvWide"] --> enc["encodeGemv / encodeGemvWide (gemvUnit(.float16))"] --> unit["kg_ops_gemv_f16<br/>Metal 3.2, mlx_safe"] --> v["vendored gemv.h"]
```

## Inputs and outputs
`mat` (float16, buffer 0), `in_vec` (buffer 1), `bias` (buffer 2, when `axpby = 1`), `out_vec` (buffer 3), and the same scalar and batch buffers as `qs_mlx_gemv_bf16.md` (`gemv.h:452`, `:908`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and grid: `src/mlx_compat/stock_route.zig` (`gemvUnit`, `routeGemv`, `routeGemvWide`, `encodeGemv`, `encodeGemvWide`).

## Dispatch
`gemv` / `gemv_t`: grid `{ceil(out_vec_len / n_out_per_tgp), 1, batch_size}`, threadgroup `{32, bn, bm}`, same stock choice as bf16 (`stock_route.zig:1472`). `gemv_wide`: grid `{1 if n >= 65536 else passes, ceil(n / 4), batch_size}`, threadgroup `{32, k_lanes / 8, 1}`, same function constants `gemv_wide_has_batch` (0), `gemv_wide_do_axpby` (1). Names: `gemv_float16_...`, `gemv_t_float16_...`, `gemv_wide_float16_nv<..>_kl<..>`. Unit `kg_ops_gemv_f16`: Metal 3.2, `mlx_safe`, flattened source. Zig: `stock_route.encodeGemv` (`:1546`), `encodeGemvWide` (`:1403`).

## Exactness
`mlx_safe` (`stock_route.zig:1378`, `:1532`). The kernels are MLX v0.33.0 verbatim.

## Tests
`gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array` (`src/gpu_tests/matmul.zig:2526`, runs float16). No bit-exact test of this unit found beyond that call.

## Limits
float16 only here; bf16 and f32 have their own units. `gemv_wide` needs `arch_gen >= 15`, `m > 1`, `k % 4 == 0`, 16-byte alignment and at most 3 passes (`stock_route.zig:1359`). No KGDAG core or slots.
