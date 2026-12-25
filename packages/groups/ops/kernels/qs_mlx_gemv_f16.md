# qs_mlx_gemv_f16.metal

Instantiation wrapper over vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h` (MLX v0.33.0). It instantiates the stock `gemv`, `gemv_t` and `gemv_wide` templates for float16. `gemv` and `gemv_t` serve `min(M, N) == 1` matmuls, with optional `alpha * out + beta * bias`. `gemv_wide` serves `2 <= M <= 15` with `b` transposed.

## Graph

The kernel bodies come unchanged from vendored `gemv.h`. The wrapper is a subset of stock `gemv.metal` for float16: the same 7 `gemv` and 7 `gemv_t` tiles, and `gemv_wide` for `nv` 2 to 5 with `kl32` and `nv` 3 to 5 with `kl16`. Stock also has `nv2_kl16` and the gather kernels; the wrapper leaves them out.

```mermaid
flowchart LR
  call["mlx_matmul / mlx_addmm with min(M, N) = 1"] --> route["stock_route.routeGemv / routeGemvWide"] --> enc["encodeGemv / encodeGemvWide (gemvUnit(.float16))"] --> unit["kg_ops_gemv_f16<br/>Metal 3.2, mlx_safe"] --> v["vendored gemv.h"]
```

## Inputs and outputs
`mat` (float16, buffer 0), `in_vec` (buffer 1), `bias` (buffer 2, when `axpby = 1`), `out_vec` (buffer 3), and the same scalar and batch buffers as `qs_mlx_gemv_bf16.md` (`gemv.h`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and grid: `src/mlx_compat/stock_route.zig` (`gemvUnit`, `routeGemv`, `routeGemvWide`, `encodeGemv`, `encodeGemvWide`).

## Dispatch
`gemv` / `gemv_t` (`routeGemv`, `stock_route.zig`): grid `{ceilDiv(out_vec_len, n_out_per_tgp), 1, batch_size}`, threadgroup `{32, bn, bm}`, same stock choice as bf16. `gemv_wide` (`routeGemvWide`): `tile_cap = 5`, `passes = ceilDiv(m, tile_cap)`, `nv = ceilDiv(m, passes)`; grid `{if (n >= 65536) 1 else passes, ceilDiv(n, 4), batch_size}`, threadgroup `{32, k_lanes / 8, 1}`, same function constants `gemv_wide_has_batch` (0), `gemv_wide_do_axpby` (1). Names: `gemv_float16_...`, `gemv_t_float16_...`, `gemv_wide_float16_nv<..>_kl<..>`. Unit `kg_ops_gemv_f16`: Metal 3.2, `mlx_safe`, flattened source. Zig: `stock_route.encodeGemv`, `encodeGemvWide`.

## Exactness
`mlx_safe`, the only mode in the unit; `routeGemv` and `routeGemvWide` set `.math_mode = .mlx_safe` for float16.

## Limits
float16 only here; bf16 and f32 have their own units. `routeGemvWide` returns null (run time) when `arch_gen < 15`, when `m <= 1 or n <= 1 or k <= 0 or batch_size == 0 or k % 4 != 0`, when `b_offset` or `a_offset` is not a multiple of `4 * dtype.byteSize()` (8 bytes for float16), when `ldb`, `lda` or a batch stride is not a multiple of 4, or when `passes > 3`. No KGDAG core or slots.
