# qs_mlx_gemv_f32.metal

Instantiation wrapper over vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h` (MLX v0.33.0). It instantiates the stock `gemv`, `gemv_t` and `gemv_wide` templates for float32 for `min(M, N) == 1` matmuls, with optional `alpha * out + beta * bias`. `gemv_wide` is instantiated for `nv` 2 to 4 at `kl16` and `kl32` (no `nv5`).

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_matmul / mlx_addmm with min(M, N) = 1"] --> route["stock_route.routeGemv / routeGemvWide"] --> enc["encodeGemv / encodeGemvWide (gemvUnit(.float32))"] --> unit["kg_ops_gemv_f32<br/>Metal 3.2, mlx_safe"] --> v["vendored gemv.h"]
```

## Inputs and outputs
`mat` (float32, buffer 0), `in_vec` (buffer 1), `bias` (buffer 2, when `axpby = 1`), `out_vec` (buffer 3), and the same scalar and batch buffers as `qs_mlx_gemv_bf16.md` (`gemv.h`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and grid: `src/mlx_compat/stock_route.zig` (`gemvUnit`, `routeGemv`, `routeGemvWide`, `encodeGemv`, `encodeGemvWide`).

## Dispatch
`gemv` / `gemv_t` (`routeGemv`, `stock_route.zig`): grid `{ceilDiv(out_vec_len, n_out_per_tgp), 1, batch_size}`, threadgroup `{32, bn, bm}`, same stock choice as bf16. `gemv_wide` (`routeGemvWide`): `tile_cap = if (dtype == .float32) 4 else 5`, so `nv = ceilDiv(m, passes)` is at most 4; grid `{if (n >= 65536) 1 else passes, ceilDiv(n, 4), batch_size}`, threadgroup `{32, k_lanes / 8, 1}`. Names: `gemv_float32_...`, `gemv_t_float32_...`, `gemv_wide_float32_nv<2..4>_kl<16|32>`. Unit `kg_ops_gemv_f32`: Metal 3.2, `mlx_safe`, flattened source. Zig: `stock_route.encodeGemv`, `encodeGemvWide`.

## Exactness
`mlx_safe` (`.math_mode` in `routeGemv` and `routeGemvWide`). The kernels are MLX v0.33.0 verbatim.

## Tests
`gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array` (`src/gpu_tests/matmul.zig`). `gpu: #667 quickgroup-ops gemvt_bm1_bn2_tn4 and f32 gemv_wide (nv2..4 kl16/32) vs Stock MLX & CPU f64` (`src/gpu_tests/ops_matmul_mlx_parity.zig`) tests the separate `qs_f32_mlx_gemv_wide_*` kernels against a CPU f64 reference (atol/rtol 2e-5), not this unit.

## Limits
float32 only here; bf16 and f16 have their own units. `routeGemvWide` returns null (run time) when `arch_gen < 15`, when `m <= 1 or n <= 1 or k <= 0 or batch_size == 0 or k % 4 != 0`, when `b_offset` or `a_offset` is not a multiple of `4 * dtype.byteSize()` (16 bytes for float32), when `ldb`, `lda` or a batch stride is not a multiple of 4, or when `passes > 3`. No KGDAG core or slots.
