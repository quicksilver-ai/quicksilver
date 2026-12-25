# qs_mlx_gemv_f32.metal

Instantiation wrapper over vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h` (MLX v0.33.0). It instantiates the stock `gemv`, `gemv_t` and `gemv_wide` templates for float32 for `min(M, N) == 1` matmuls, with optional `alpha * out + beta * bias`. `gemv_wide` is instantiated for `nv` 2 to 4 at `kl16` and `kl32` (no `nv5`).

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_matmul / mlx_addmm with min(M, N) = 1"] --> route["stock_route.routeGemv / routeGemvWide"] --> enc["encodeGemv / encodeGemvWide (gemvUnit(.float32))"] --> unit["kg_ops_gemv_f32<br/>Metal 3.2, mlx_safe"] --> v["vendored gemv.h"]
```

## Inputs and outputs
`mat` (float32, buffer 0), `in_vec` (buffer 1), `bias` (buffer 2, when `axpby = 1`), `out_vec` (buffer 3), and the same scalar and batch buffers as `qs_mlx_gemv_bf16.md` (`gemv.h:452`, `:908`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and grid: `src/mlx_compat/stock_route.zig` (`gemvUnit`, `routeGemv`, `routeGemvWide`, `encodeGemv`, `encodeGemvWide`).

## Dispatch
`gemv` / `gemv_t`: grid `{ceil(out_vec_len / n_out_per_tgp), 1, batch_size}`, threadgroup `{32, bn, bm}`, same stock choice as bf16 (`stock_route.zig:1472`). `gemv_wide`: grid `{1 if n >= 65536 else passes, ceil(n / 4), batch_size}`, threadgroup `{32, k_lanes / 8, 1}`; float32 caps `vecs_per_tg` at 4 (`stock_route.zig:1370`). Names: `gemv_float32_...`, `gemv_t_float32_...`, `gemv_wide_float32_nv<2..4>_kl<16|32>`. Unit `kg_ops_gemv_f32`: Metal 3.2, `mlx_safe`, flattened source. Zig: `stock_route.encodeGemv` (`:1546`), `encodeGemvWide` (`:1403`).

## Exactness
`mlx_safe` (`stock_route.zig:1378`, `:1532`). The kernels are MLX v0.33.0 verbatim. The `f32 gemv_wide` test requires bit-exact agreement with stock MLX.

## Tests
`gpu: #667 quickgroup-ops gemvt_bm1_bn2_tn4 and f32 gemv_wide (nv2..4 kl16/32) vs Stock MLX & CPU f64` (`src/gpu_tests/ops_matmul_mlx_parity.zig:455`); `gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array` (`src/gpu_tests/matmul.zig:2526`).

## Limits
float32 only here; bf16 and f16 have their own units. `gemv_wide` needs `arch_gen >= 15`, `m > 1`, `k % 4 == 0`, 16-byte alignment and at most 3 passes (`stock_route.zig:1359`). No KGDAG core or slots.
