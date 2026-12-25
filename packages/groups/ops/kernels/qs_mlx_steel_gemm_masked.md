# qs_mlx_steel_gemm_masked.metal
Verbatim wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_masked.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates `block_masked_gemm` for float16, bfloat16 and float32. `stock_matmul_ext.encodeBlockMaskedMm` dispatches it for `mlx_block_masked_mm` with `min(M, N) > 1`.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: an `out_mask` bit of 0 writes zeros and returns; otherwise `lhs_mask`/`rhs_mask` gate each K step or scale tiles; `GEMMKernel` MMA; optional multiply by `out_mask`; `store_result[_safe]`.
```mermaid
flowchart LR
  om["out_mask bool/T"] --> chk{"block enabled?"}
  chk -- "no" --> zero["write zeros to D"]
  chk -- "yes" --> la["loader_a_t"]
  chk -- "yes" --> lb["loader_b_t"]
  lm["lhs_mask bool/T"] --> gate["per-K gate / scale"]
  rm["rhs_mask bool/T"] --> gate
  gate --> la
  gate --> lb
  la --> mma["GEMMKernel mma"]
  lb --> mma
  mma --> epi["optional mul by out_mask"]
  epi --> st["store_result / store_result_safe"]
  st --> d["D"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `D` (3) | half, bfloat16_t, float | `[..., M, K]`, `[..., K, N]`, `[..., M, N]` | Strided `lda`, `ldb`; `D` row-major `ldd`. |
| `out_mask` (10), `lhs_mask` (11), `rhs_mask` (12) | bool or T | `[batch, ceil(M/BS), ceil(N/BS)]`, `[batch, ceil(M/BS), ceil(K/BS)]`, `[batch, ceil(K/BS), ceil(N/BS)]` | Present unless mask type is `nomask`. |
| `params` (4), `batch_shape` (6), `batch_strides` (7), `mask_strides` (13) | `GEMMParams`, int32, int64, int32 | one struct, batch rank, `batch_ndim` strides each for `A`, `B` and every active mask (at most `5 * batch_ndim`), 2 strides per active mask | `GEMMParams` owner `stock_route.zig`. |
## Parts that can be swapped
None at dispatch. The header template takes `out_mask_t`, `op_mask_t` in `{bool, T, nomask_t}` (8 pairs). Names: `maskedSteelKernels(dt, bs)` (`MASKED_STEEL32_*`, `MASKED_STEEL64_*`) in `stock_matmul_ext.zig`.
## Dispatch
- Names `steel_gemm_block_outmask_{outmask}_opmask_{opmask}_{t}{t}_{dtype}_{dtype}_bm{BS}_bn{BS}_bk16_wm2_wn2_MN_{t|n}aligned_K_{t|n}aligned`; `BS` 32 or 64; `outmask`/`opmask` are `bool_`, the dtype name or `nomask`.
- `planBlockMaskedMm`: `bm = bn = call.block_size`, `bk = 16`, `wm = wn = 2`; grid `{ceilDiv(n, bn), ceilDiv(m, bm), batch_size_out}`, threadgroup `{32, wn, wm}` = `{32, 2, 2}`. No function constants. Metal 3.2, unit `kg_ops_mlx_steel_gemm_masked`; `encodeBlockMaskedMm` in `stock_matmul_ext.zig`.
## Exactness
Math mode `mlx_stock` (`qs_mlx_steel_gemm_masked.metal.unit`). Must match stock MLX 0.33.0 bit for bit.
## Tests
- The block-masked matmul test with block sizes 32 and 64 in `src/gpu_tests/matmul.zig`. It has a batched f32 case with all three float masks and NaN planted in masked-out blocks, and a 2D bf16 case with only a left mask. Masked-out output blocks must be exactly 0. Other outputs are checked against a float32 host sum within an absolute tolerance (1e-4 for f32, 0.2 for bf16), not bit for bit.
- The mask broadcast test in `src/gpu_tests/matmul.zig` (32 by 32 f32, bool masks). A `[1, 1]` out mask is checked against a host dot product within 1e-3. Rank 0 and rank 1 masks must give the same bits as the `[1, 1]` mask. A false out mask gives all zeros. Masks with extra batch axes are refused.
- Parity rows `block_masked_mm.steel_*` in `scripts/abi/cases/matmul.tsv` and `glayout.block_masked_mm.*` in `scripts/abi/cases/layout_matmul.tsv` compare with stock MLX 0.33.0. The `block_masked_mm.gemv_*` rows take `gemv_masked`, and `block_masked_mm.nomask` takes `mlx_matmul`.
- Host only: the `stock_matmul_ext` routing test in `src/tests.zig` checks `planBlockMaskedMm` kernel names and grids. It launches no kernel.
## Limits
Runtime, `mlx_block_masked_mm`: `block != 32 and block != 64` is refused; with no mask at all it calls `mlx_matmul`. `planBlockMaskedMm` takes `gemv_masked` when `@min(call.m, call.n) == 1`. `maskedDims` returns `error.InvalidShape` when `d.m == 0 or d.n == 0 or d.k == 0 or d.batch == 0`. Compile time, in `steel_gemm_masked.h`: `static_assert` on `BM == BN` and on `BM % BK == 0`. Block masks only, no per-element mask.
