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
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `gather_mm_rhs`: 0 `A`, 1 `B`, 2 `offsets` i32, 3 `C`, 4 `params`, 5 `num_groups` i32 | half, bfloat16_t, float | `A` `[M,K]`; `B` `[E,K,N]`/`[E,N,K]`; `offsets` `[E]`, row indices in `[0, M]`; `C` `[M,N]` | `lda`, `ldb`, `ldd`. |
| `gather_mm`: 0 `A`, 1 `B`, 2 `lhs_indices` u32, 3 `rhs_indices` u32, 4 `C`, 5 `params`, 6..14 batch meta | T; indices u32 | `A`, `B`, `C` of type T | `GEMMParams` (owner `stock_route.zig`); `C` row-major `ldd`. |
## Parts that can be swapped
None. `planGatherMmRhs` (non-NAX `16x64x16 wm1 wn2`, nn/nt) and `planGatherMmSteel`. Names: `GATHER_RHS_PLAIN_KERNELS`, `GATHER_STEEL_KERNELS` in `stock_matmul_ext.zig`.
## Dispatch
- Names `steel_gather_mm_rhs_{nn,nt}_{dtype}_{dtype}_bm16_bn64_bk16_wm1_wn2`; `steel_gather_mm_{nn,nt,tn,tt}_{dtype}_{dtype}_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `64x64x16 wm2 wn2`, `64x64x16 wm1 wn2`, `64x32x32 wm2 wn2`, `32x64x16 wm1 wn2`, `32x32x16 wm2 wn2`.
- Grid `rhs` `{ceil(N/BN), min(M, ceil(M/BM)+E-1), 1}`, threadgroup `{32, 2, 1}`; `gather_mm` `{ceil(N/BN), ceil(M/BM), batch_size_out}`, threadgroup `{32, WN, WM}`.
- Function constants: `align_N` 201, `align_K` 202 (`rhs`); `has_batch` 10, `align_M` 200, `align_N` 201, `align_K` 202 (`gather_mm`). Metal 3.2, unit `kg_ops_mlx_steel_gemm_gather`; `encodeGatherMmRhs`, `encodeGatherMmSteel` in `stock_matmul_ext.zig`, mode `mlx_stock`.
## Exactness
Math mode `mlx_stock`; float32 accumulation. Must match stock MLX 0.33.0 bit for bit (parity rows `gather_mm.*`, `scripts/abi/cases/matmul.tsv`).
## Tests
- `stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing` in `src/tests.zig`; `gpu: mlx gather_mm and gather_qmm broadcast lhs and rhs indices as stock does`, `gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16`, `gpu: #1468 gather_mm takes 1-D operands and drops the dimension it adds`, `gpu: strided gather_qmm and gather_mm pass lhs/rhs indices without copy dispatches` in `src/gpu_tests/mlx_compat.zig`.
## Limits
Non-NAX only; NAX `gather_mm_rhs` uses `qs_mlx_steel_gemm_gather_nax.metal` (`gather_mm` stays here). `gather_mm_rhs` is nn/nt only. `offsets` holds E int32 entries, row indices in `[0, M]`.
