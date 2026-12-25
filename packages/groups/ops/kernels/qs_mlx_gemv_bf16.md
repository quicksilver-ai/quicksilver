# qs_mlx_gemv_bf16.metal

Instantiation wrapper over vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h` (MLX v0.33.0). It instantiates the stock `gemv`, `gemv_t` and `gemv_wide` templates for bfloat16 for `min(M, N) == 1` matmuls: `out_vec = mat * in_vec`, with optional `alpha * out + beta * bias`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_matmul / mlx_addmm with min(M, N) = 1"] --> route["stock_route.routeGemv / routeGemvWide"] --> enc["encodeGemv / encodeGemvWide (gemvUnit(.bfloat16))"] --> unit["kg_ops_gemv_bf16<br/>Metal 3.2, mlx_safe"] --> v["vendored gemv.h"]
```

## Inputs and outputs
`mat` (bfloat16, buffer 0), `in_vec` (buffer 1), `bias` (buffer 2, when `axpby = 1`), `out_vec` (buffer 3); scalars `in_vec_size`, `out_vec_size`, `matrix_ld` (buffers 4 to 6); `alpha`, `beta` (buffers 7, 8); batch (buffers 9 to 14). `gemv_wide` uses buffers 6 to 17 (`gemv.h:452`, `:908`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and grid: `src/mlx_compat/stock_route.zig` (`gemvUnit`, `routeGemv`, `routeGemvWide`, `encodeGemv`, `encodeGemvWide`).

## Dispatch
- `gemv` / `gemv_t`: grid `{ceil(out_vec_len / n_out_per_tgp), 1, batch_size}`, threadgroup `{32, bn, bm}`; shape choice follows stock `routeGemv` (`stock_route.zig:1472` to `:1543`).
- `gemv_wide`: grid `{1 if n >= 65536 else passes, ceil(n / 4), batch_size}`, threadgroup `{32, k_lanes / 8, 1}`, `nv` 2 to 5, `k_lanes` 16 or 32; function constants `gemv_wide_has_batch` (0), `gemv_wide_do_axpby` (1).
- Unit `kg_ops_gemv_bf16`: Metal 3.2, `mlx_safe`, flattened source. Zig dispatch: `stock_route.encodeGemv` (`:1546`), `encodeGemvWide` (`:1403`).

## Exactness
`mlx_safe` (`stock_route.zig:1378`, `:1532`). MLX v0.33.0 verbatim; `GemvWide` accumulates in `DefaultAccT<T>` (`gemv.h:792`). `gemv_wide` needs `k % 4 == 0`.

## Tests
- Parity row `gemv.bf16` in `scripts/abi/cases/matmul.tsv:44` (`mlx_transpose+mlx_matmul`, bfloat16, shape `1x64`).
- Route test `stock_route (#579): float32 AddMM routes (gemv_wide, gemv/gemv_t, steel fused/splitk NAX + non-NAX)` (`src/tests.zig:14222`); its 16-bit `gemv_wide` rows are at `src/tests.zig:14279` (expects `gemv_wide_bfloat16_nv5_kl32`).
- `gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array` (`src/gpu_tests/matmul.zig:2526`). The `ops_matmul_mlx_parity.zig` GEMV tests (`:411` to `:455`) call the separate `qs_ops_matmul_mlx` kernels, not this unit.
- No bit-exact GPU test of this unit found in `src/gpu_tests`.

## Limits
bfloat16 only here; f16 and f32 have their own units. `gemv_wide` needs `arch_gen >= 15`, `m > 1`, `k % 4 == 0`, 16-byte alignment and at most 3 passes (`stock_route.zig:1359`). No KGDAG core or slots.
