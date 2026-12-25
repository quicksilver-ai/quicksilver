# qs_mlx_steel_gemm_gather_nax.metal

Verbatim wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_gather_nax.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates `gather_mm_rhs_nax` for float16, bfloat16 and float32. `stock_matmul_ext.encodeGatherMmRhs` dispatches it for `mlx_gather_mm` with a gathered right operand on a NAX device.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `gather_mm_offsets` builds `offsets`; `schedule_row_tile<BM>` picks row tile and group; the NAX `gemm_loop` runs into `NAXTile`; `store` / `store_safe` writes `C`.
```mermaid
flowchart LR
  idx["rhs_indices u32"] --> offs["gather_mm_offsets"]
  offs --> sch["schedule_row_tile"]
  a["A [M, K]"] --> la["NAX loader A"]
  b["B [E, K, N]"] --> lb["NAX loader B from device"]
  sch --> la
  sch --> lb
  la --> mma["NAXTile gemm_loop"]
  lb --> mma
  mma --> st["store / store_safe"]
  st --> c["C [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (3) | half, bfloat, float | `[M, K]`, `[E, K, N]` or `[E, N, K]`, `[M, N]` | `lda` (no transpose), `group * batch_stride_b` with `ldb`, row-major `ldd`. |
| `offsets` (2) | int32 | `[E]` | First row of each group (`gatherRhsDims` sizes it `d.e`). |
| `params` (4), `num_groups` (5) | `GEMMParams`, int | one struct, scalar | `GEMMParams` owner: `stock_route.zig`. |
## Parts that can be swapped
None. One template `gather_mm_rhs_nax<T, BM, BN, BK, WM, WN, false, transpose_b>`. Names: `GATHER_RHS_NAX_KERNELS` in `stock_matmul_ext.zig`.
## Dispatch
- Names `steel_gather_mm_rhs_nax_{nn,nt}_{dtype}_{dtype}_bm{BM}_bn128_bk128_wm{WM}_wn4`; `planGatherMmRhs`: `avg = m_total / @max(num_groups, 1)`, `bm = if (avg > 48) 64 else if (avg > 24) 32 else 16`, `wm = if (avg > 48) 2 else 1`.
- Grid `{ceilDiv(n, 128), @min(m_total, ceilDiv(m_total, bm) + num_groups - 1), 1}`; threadgroup `{32, 4, wm}`. Function constants `align_N` 201 (`n % 128 == 0`), `align_K` 202 (`k % 128 == 0`).
- Metal 4.0, unit `kg_ops_mlx_steel_gemm_gather_nax`; `planGatherMmRhs`, `encodeGatherMmRhs` in `stock_matmul_ext.zig`.
## Exactness
Math mode `mlx_stock` (`qs_mlx_steel_gemm_gather_nax.metal.unit`); float32 accumulation. Must match stock MLX 0.33.0 bit for bit (parity rows `gather_mm.*`, `scripts/abi/cases/matmul.tsv`).
## Tests
- `stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing` in `src/tests.zig`.
- `gpu: mlx gather_mm and gather_qmm broadcast lhs and rhs indices as stock does` and `gpu: #1468 gather_mm takes 1-D operands and drops the dimension it adds` in `src/gpu_tests/mlx_compat.zig`.
## Limits
`transpose_a = false` only (nn/nt). NAX only: `planGatherMmRhs` sets `use_nax = supports_nax and (enable_tf32 or dtype != .float32)`; otherwise `qs_mlx_steel_gemm_gather.metal`. Needs the pass-1 offsets table. `gatherRhsDims` (runtime) returns `error.InvalidShape` when `d.m == 0 or d.n == 0 or d.k == 0 or d.e == 0`.
