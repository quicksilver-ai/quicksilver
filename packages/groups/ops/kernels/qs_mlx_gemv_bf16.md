# qs_mlx_gemv_bf16.metal

Instantiation wrapper over vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h` (MLX v0.33.0). It instantiates the stock `gemv`, `gemv_t` and `gemv_wide` templates for bfloat16. `gemv` and `gemv_t` serve `min(M, N) == 1` matmuls: `out_vec = mat * in_vec`, with optional `alpha * out + beta * bias`. `gemv_wide` serves `2 <= M <= 15` with `b` transposed.

## Graph

The kernel bodies come unchanged from vendored `gemv.h`. The wrapper is a subset of stock `gemv.metal` for bfloat16: the same 7 `gemv` and 7 `gemv_t` tiles, and `gemv_wide` for `nv` 2 to 5 with `kl32` and `nv` 3 to 5 with `kl16`. Stock also has `nv2_kl16` and the `gemv_gather`, `gemv_t_gather` and `gemv_wide_gather` kernels; the wrapper leaves them out.

```mermaid
flowchart LR
  call["mlx_matmul / mlx_addmm with min(M, N) = 1"] --> route["stock_route.routeGemv / routeGemvWide"] --> enc["encodeGemv / encodeGemvWide (gemvUnit(.bfloat16))"] --> unit["kg_ops_gemv_bf16<br/>Metal 3.2, mlx_safe"] --> v["vendored gemv.h"]
```

## Inputs and outputs
`mat` (bfloat16, buffer 0), `in_vec` (buffer 1), `bias` (buffer 2, when `axpby = 1`), `out_vec` (buffer 3); scalars `in_vec_size`, `out_vec_size`, `matrix_ld` (buffers 4 to 6); `alpha`, `beta` (buffers 7, 8); batch (buffers 9 to 14). `encodeGemvWide` binds `b` (0), `a` (1), `y_out` (3), `k`, `n`, `m` (4 to 6), `ldb`, `lda` (7, 8), batch (11 to 14), and with `do_axpby` `c` (2), `alpha`, `beta` (9, 10), `c` strides, `ldc`, `fdc` (15 to 17).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and grid: `src/mlx_compat/stock_route.zig` (`gemvUnit`, `routeGemv`, `routeGemvWide`, `encodeGemv`, `encodeGemvWide`).

## Dispatch
- `gemv` / `gemv_t` (`routeGemv`, `stock_route.zig`): grid `{ceilDiv(out_vec_len, n_out_per_tgp), 1, batch_size}`, threadgroup `{32, bn, bm}`; `n_out_per_tgp = bn * sn * tn` (`gemv_t`) or `bm * sm * tm` (`gemv`), with the stock `bm`/`bn`/`sm`/`sn` choice.
- `gemv_wide` (`routeGemvWide`): `tile_cap = if (dtype == .float32) 4 else 5`, `passes = ceilDiv(m, tile_cap)`, `nv = ceilDiv(m, passes)` (2 to 5 here), `k_lanes = if (passes == 1 or n <= 64) 32 else 16`; grid `{if (n >= 65536) 1 else passes, ceilDiv(n, 4), batch_size}`, threadgroup `{32, k_lanes / 8, 1}`; function constants `gemv_wide_has_batch` (0), `gemv_wide_do_axpby` (1).
- Unit `kg_ops_gemv_bf16`: Metal 3.2, `mlx_safe`, flattened source. Zig dispatch: `stock_route.encodeGemv`, `encodeGemvWide`.

## Exactness
`mlx_safe`, the only mode in the unit; `routeGemv` and `routeGemvWide` set `.math_mode = .mlx_safe` for bfloat16. `GemvWide` accumulates in `DefaultAccT<T>` (`gemv.h`).

## Tests
- Parity rows in `scripts/abi/cases/matmul.tsv`, run by `scripts/abi/parity.py` on a Metal host: bit for bit against stock MLX on the same device. `gemv.bf16` (`1x64` against a transposed `32x64`) runs `gemv`. The `matmul_mlx.bf16.gemv_*` and `addmm_bf16.gemv_*` rows run `gemv` and `gemv_t` (the `addmm` rows with axpby). The `matmul_mlx.bf16.wide_*`, `matmul_bf16.wide_*` and `addmm_bf16.wide_nv5_kl32_nt` rows run `gemv_wide`, but only on a host with `arch_gen >= 15`; on older hosts `routeGemvWide` returns null and another kernel runs.
- `gpu: ... mlx_addmm adds the right elements of a column c sliced from a wider array` (`src/gpu_tests/matmul.zig`). For bfloat16 it runs `mlx_addmm` with `M = 5`, `N = 1`, `K = 7`, `beta = 1`, which takes `gemv` with axpby. The reference is computed on the CPU from small integers; bfloat16 must be within a relative 1/128. It does not compare with stock MLX.
- The `stock_route` AddMM route test in `src/tests.zig` (`... float32 AddMM routes (gemv_wide, gemv/gemv_t, steel fused/splitk NAX + non-NAX)`). A host check with no GPU run: for bfloat16 it expects `gemv_wide_bfloat16_nv5_kl32` at `M = 5` and no `gemv_wide` at `M = 16`.

## Limits
bfloat16 only here; f16 and f32 have their own units. `routeGemvWide` returns null (run time, falls back to another route) when `arch_gen < 15`, when `m <= 1 or n <= 1 or k <= 0 or batch_size == 0 or k % 4 != 0`, when `b_offset` or `a_offset` is not a multiple of `4 * dtype.byteSize()` (8 bytes for bfloat16), when `ldb`, `lda` or a batch stride is not a multiple of 4, or when `passes > 3`. No KGDAG core or slots.
