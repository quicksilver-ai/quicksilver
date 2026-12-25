# qs_mlx_steel_gemm_gather.metal

Verbatim wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_gather.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates `gather_mm_rhs` and `gather_mm` for float16, bfloat16 and float32. `stock_matmul_ext.encodeGatherMmRhs` and `encodeGatherMmSteel` dispatch it for `mlx_gather_mm`.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `gather_mm_offsets` writes `offsets`; `schedule_row_tile<BM>` picks row tile and group; `loader_a_t`/`loader_b_t` load; `mma_t` runs; `store_result[_safe]` writes `C`.
```mermaid
flowchart LR
  idx["rhs_indices u32"] --> offs["gather_mm_offsets"]
  offs --> sch["schedule_row_tile"]
  a["A [M, K]"] --> la["loader_a_t"]
  b["B [E, K, N]"] --> lb["loader_b_t"]
  sch --> la
  sch --> lb
  la --> mma["GEMMKernel mma"]
  lb --> mma
  mma --> st["store_result / store_result_safe"]
  st --> c["C [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `gather_mm_rhs`: 0 `A`, 1 `B`, 2 `offsets` i32, 3 `C`, 4 `params`, 5 `num_groups` i32 | half, bfloat16_t, float | `A` `[M,K]`; `B` `[E,K,N]`/`[E,N,K]`; `offsets` `[E]`, row indices in `[0, M]`; `C` `[M,N]` | `lda`, `ldb`, `ldd`. |
| `gather_mm`: 0 `A`, 1 `B`, 2 `lhs_indices` u32, 3 `rhs_indices` u32, 4 `C`, 5 `params`, 6..14 batch meta | T; indices u32 | `A`, `B`, `C` of type T | `GEMMParams` (owner `stock_route.zig`); `C` row-major `ldd`. |
## Parts that can be swapped
None. `planGatherMmRhs` (non-NAX `16x64x16 wm1 wn2`, nn/nt) and `planGatherMmSteel`. Names: `GATHER_RHS_PLAIN_KERNELS`, `GATHER_STEEL_KERNELS` in `stock_matmul_ext.zig`.
## Dispatch
- Names `steel_gather_mm_rhs_{nn,nt}_{dtype}_{dtype}_bm16_bn64_bk16_wm1_wn2`; `steel_gather_mm_{nn,nt,tn,tt}_{dtype}_{dtype}_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `64x64x16 wm2 wn2`, `64x64x16 wm1 wn2`, `64x32x32 wm2 wn2`, `32x64x16 wm1 wn2`, `32x32x16 wm2 wn2`.
- Grid `rhs` (`planGatherMmRhs`) `{ceilDiv(n, 64), @min(m_total, ceilDiv(m_total, 16) + num_groups - 1), 1}`, threadgroup `{32, 2, 1}`; `gather_mm` (`planGatherMmSteel`) `{ceilDiv(n, bn), ceilDiv(m, bm), batch_size_out}`, threadgroup `{32, wn, wm}`, tile from `steelTileForDev`.
- Function constants: `align_N` 201, `align_K` 202 (`rhs`); `has_batch` 10 (`batch_ndim > 1`), `align_M` 200, `align_N` 201, `align_K` 202 (`gather_mm`). Metal 3.2, unit `kg_ops_mlx_steel_gemm_gather`; `encodeGatherMmRhs`, `encodeGatherMmSteel` in `stock_matmul_ext.zig`.
## Exactness
Math mode `mlx_stock` (`qs_mlx_steel_gemm_gather.metal.unit`); float32 accumulation. Must match stock MLX 0.33.0 bit for bit.
## Tests
- No GPU test reaches this unit. The `mlx_gather_mm` GPU tests in `src/gpu_tests/mlx_compat.zig` all pass `sorted_indices = false` with `M == 1` or `N == 1`, so they take the `gather_mv` route, or they pass no indices and run `mlx_matmul`.
- Parity rows `gather_mm.steel_*` and `gather_mm.rhs_*` in `scripts/abi/cases/matmul.tsv` are named for the `gather_mm` and `gather_mm_rhs` routes and compare with stock MLX 0.33.0. The `rhs_*` rows reach this unit only on a device without NAX.
- Host only: the `stock_matmul_ext` routing test in `src/tests.zig` checks `planGatherMmRhs` and `planGatherMmSteel` kernel names and grids. It launches no kernel.
## Limits
`planGatherMmRhs` picks this unit when `use_nax = supports_nax and (enable_tf32 or dtype != .float32)` is false; otherwise `qs_mlx_steel_gemm_gather_nax.metal` (`gather_mm` always stays here). `gather_mm_rhs` is nn/nt only. Runtime contract checks: `gatherRhsDims` returns `error.InvalidShape` when `d.m == 0 or d.n == 0 or d.k == 0 or d.e == 0` and `error.InvalidDType` unless `a`, `b`, `out` match the dtype; `offsets` is `E` int32 entries written by `gather_mm_offsets` from uint32 indices (`offsets_contract`).
