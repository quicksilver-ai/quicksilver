# nax_int8_k_fold_hooks.qkh.hpp

Activation and weight tile loaders and the K-block scale fold hooks for the Fast 8-bit NAX matrix cores. The loaders hand the core either a direct 2D int8 or BF16 tensor or an int8 weight tile. The fold hooks stage per-block scales into threadgroup memory (or read them directly) and apply `acc = fma(int32_block, scale, acc)` once per K block. They are used by every dense W8A8 and W8A16 graph whose weights are plain int8.

## Graph

The example is `graph_nax_gemm_i8_b256f_bf16` from `packages/groups/nax_int8/src/graphs.zig`, with direct activation and weight loaders and the `B256fScaleFold`:

```mermaid
flowchart LR
  subgraph G["graph nax_gemm_i8_b256f_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>Int8TileWeightLoader"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxMatmulCore<br/>BM 64, BN 128, FG 256, NSG 8"]
    st["store slot<br/>NaxStoreBf16"]
    act --> core
    pre -.-> core
    w --> core
    kf --> core
    core --> st
  end
  xq["x_q i8"] --> act
  wq["w_q i8"] --> w
  xs["x_s f32"] --> kf
  ws["w_s f32"] --> kf
  st --> yout["y_out bf16"]
```

Which slot each struct fills and the graphs that take it:

| Struct | Slot | Graphs or cores |
|---|---|---|
| `Int8DenseActLoader` | `act` | Every INT8-activation dense graph (all except the W8A16 graphs), narrow, paired, split-K, and all 10 MoE graphs (`makeNaxInt8MoeGraph`) |
| `Bf16DenseActLoader` | `act` | `graph_nax_w8a16_b256f_bf16`, `graph_nax_w8a16_b256f_bn32_ks4_bf16` |
| `Int8TileWeightLoader` | `weight` | `graph_nax_gemm_i8_b256f_bf16` and its `128x64` / `n9856_k2048` / `n12288_k2048` variants, `graph_nax_gemm_i8_br_bf16`, `graph_nax_gemm_i8_br_n2048_k4096_bf16`, `graph_nax_int8_gemm_b256f_bias_bf16`, `graph_nax_gemm_i8_narrow_b256f_bf16`, the four narrow M=16 graphs (listed in the `B256fMixedScaleFold` and `B256fBlkMajorDirectScaleFold` rows), `graph_nax_gemm_i8_b256f_splitk2` stage 1, `graph_nax_int8_moe_i8_b256f_bf16`, `graph_nax_int8_moe_i8_b256f_scatter_f32`, `graph_nax_int8_gemv_i8_b256f_m1_bf16`, `graph_nax_int8_gemv_i8_b256f_m4_bf16` |
| `Int8PairedGateUpLoader` | `weight` | `graph_nax_gemm_i8_swiglu_fwht_quant`, `graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048` |
| `W8a16Int8WeightLoader` | `weight` | `graph_nax_w8a16_b256f_bf16`, `graph_nax_w8a16_b256f_bn32_ks4_bf16` |
| `B256fScaleFold` | `k_fold` | Most W8A8 dense graphs, the split-K stage 1, MoE graphs, and the HINT4L/HINT4M graphs (the paired gate/up graph uses `B256fPairedScaleFold`, the narrow graphs use the three direct folds below) |
| `RowScaleFold` | `k_fold` | `graph_nax_gemm_i8_br_bf16`, `graph_nax_gemm_i8_br_n2048_k4096_bf16` |
| `W8a16B256fScaleFold` | `k_fold` | W8A16 graphs, `graph_nax_int8_gemv_i8_b256f_m1_bf16`, `graph_nax_int8_gemv_i8_b256f_m4_bf16`, and the HINT4L/HINT4M GEMV graphs |
| `B256fPairedScaleFold` | `k_fold` | `graph_nax_gemm_i8_swiglu_fwht_quant`, `graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048` |
| `B256fRowMajorScaleFold` | `k_fold` | `graph_nax_gemm_i8_narrow_b256f_bf16` |
| `B256fMixedScaleFold` | `k_fold` | `graph_nax_gemm_i8_narrow_m16_bn64_bf16`, `graph_nax_gemm_i8_narrow_m16_bn32_bf16` |
| `B256fBlkMajorDirectScaleFold` | `k_fold` | `graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16`, `graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16` |
| `GgufQ80InlineScaleFold` | `k_fold` | `graph_nax_int8_gemm_q8_0_bf16` |

The `HINT8` and `MXFP4` graphs use their own inline-scale folds from `nax_int8_hint_loaders.qkh.hpp` and `nax_int8_mxfp4_loader.qkh.hpp`.

## Inputs and outputs

| Struct | Reads | Writes |
|---|---|---|
| `Int8DenseActLoader` | `x_q [M, K]` int8 | int8 tiles to the core tensor or `stage_tgp` threadgroup tile |
| `Bf16DenseActLoader` | `x_rot [M, K]` bfloat16 | BF16 direct tensor for the core |
| `Int8TileWeightLoader`, `W8a16Int8WeightLoader` | `w_q [N, K]` int8 | int8 direct tensor; `load_gemv_16` reads 16 bytes; `load_gemv_scale` reads `w_s [K/FG, N]` |
| `Int8PairedGateUpLoader` | `w_gu [2 * INTER, K]` int8 | gate tensor at row `n_base`, up tensor at row `INTER + n_base` |
| `B256fScaleFold`, `RowScaleFold`, `B256fPairedScaleFold`, `GgufQ80InlineScaleFold` | `x_s [K/FG, M]` (block-major), `w_s [K/FG, N]`, `ws_gu [K/FG, 2*INTER]`, or inline scales in `w_packed` | `acc` f32 per element |
| `B256fRowMajorScaleFold`, `B256fMixedScaleFold`, `B256fBlkMajorDirectScaleFold` | `x_s` and `w_s` read directly from device memory in row-major or block-major layout | `acc` f32; no threadgroup staging |
| `W8a16B256fScaleFold` | `w_s [K/FG, N]` | `fma(c_val, w_s, acc)` |

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `act` | Direct tensor loader (`make_tensor`) or `stage_tgp` for TGP-staged weight paths; output int8 or BF16 matching the core | `packages/groups/nax_int8/src/graphs.zig` (`NAX_MATMUL_SLOT_CONTRACTS.act`) |
| `weight` | `k_quantum == FG`; direct (`make_tensor`, `make_fixed_tensor`, `data_ptr`) or TGP-staged (`stage_tgp`, `has_inline_w_scales`) | Same file (`NAX_MATMUL_SLOT_CONTRACTS.weight`) |
| `k_fold` | `uses_smem` and `uses_w_scales`; `stage_scales` with `fold_elem`, or `load_scale_prod` when `uses_smem` is false; `apply` for the CPU reference path | Same file (`NAX_MATMUL_SLOT_CONTRACTS.k_fold`) |

The `narrow_m16` graphs are not in the `GraphId` list of `dispatch.zig`; they exist as graphs and are exercised through their graph declarations and GPU tests.

## Dispatch

The hooks add no dispatch of their own. They run inside the graph's core:

- `graph_nax_gemm_i8_b256f_bf16`: 64x128x256 tile, NSG 8, `mode2_pipe = true`, `swz = 2`. `planDispatch` sets the grid to `.{ ceil(m / 64) * ceil(n / 128), 1, 1 }` and the threadgroup to `.{ 8 * 32, 1, 1 }` (256 threads).
- `graph_nax_gemm_i8_br_bf16`: 64x128x256, NSG 8, `sg_b = 8`; `graph_nax_gemm_i8_br_n2048_k4096_bf16` uses `sg_b = 16`.
- Narrow M=16: 16x64x256 or 16x32x256, NSG 4, `execution_simdgroup`. The kernel reads a 1D grid as `tm = tg_id % TM`, `tn = tg_id / TM`, with `TM = (M + 15) / 16`.
- Threadgroup memory from the `smem_bytes` functions in `nax_int8_matmul_core.qkh.hpp` (each rounded up to 16 bytes): single-weight `eff_sg_b * (BM + (uses_w_scales ? BN : 0)) * 4` when `uses_smem` (else 16), plus `2 * (BM + BN) * (tgp_bk + 16)` when the weight loader stages tiles; narrow: `max(NSG - 1, 1) * 16 * BN * 4`; W8A16: `CB_PER_TG * max(KS_PER_TG - 1, 1) * 16 * 32 * 4`. Only the TGP-staged single-weight path has `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)`; for the other paths, `validatePsoOccupancy` in dispatch.zig returns `error.ThreadgroupSramExceeded` at run time when the PSO's static threadgroup memory is above 16,384 bytes.
- Chips: Apple GPU with Metal 4.0 NAX.
- Zig dispatch: `selectGraph`, `planDispatch`, `encode` in `packages/groups/nax_int8/src/dispatch.zig`.

## Exactness

- Math mode: `mlx_safe`.
- `B256fScaleFold`, `B256fPairedScaleFold` and `GgufQ80InlineScaleFold` fold with `metal::fma(c_val, sxb[r] * swb[n], acc)`, where `sxb` and `swb` are threadgroup float32 scales staged once per `SG_B` K blocks. `RowScaleFold` folds with `metal::fma(c_val, sxb[r], acc)`. `W8a16B256fScaleFold::fold_w8a16` folds with `metal::fma(c_val, load_w_scale(b, g, col, N), acc)`.
- The direct folds (`B256fRowMajorScaleFold`, `B256fMixedScaleFold`, `B256fBlkMajorDirectScaleFold`) return `xsv * wsv` from `load_scale_prod`, read straight from the device buffer; the core applies `metal::fma(float(c), sv, acc)`. No threadgroup staging and no barriers.
- Boundaries: the staging folds clamp the row to `metal::min(m0 + (int)r, M - 1)` and the column to `metal::min(n0 + (int)col, N - 1)`. The direct folds read `xsv = 0.0f` when `m_row >= M`; `B256fRowMajorScaleFold` clamps the column to `metal::min(n_col, N - 1)`, the other two do not clamp it. `W8a16B256fScaleFold::load_w_scale` returns `0.0f` when `col >= N`. `Int8DenseActLoader::stage_tgp` stages zero for rows with `m_global >= M`.
- The zero-overhead proofs compare the generated kernel with a hand-written call to the same binding; the mutant adds `+ 1.0f` to the fold and must differ.

## Tests

- `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` in `packages/groups/nax_int8/src/root.zig`.
- `quickgroup-nax-int8: all NAX INT8 graphs bind .act source_loader, use nax_int8/ headers, and preserve ABI slots` in `packages/groups/nax_int8/src/root.zig`.
- `quickgroup-nax-int8: .tile_2d .act source_loader and MatmulCore weight_value_type` in `packages/groups/nax_int8/src/root.zig`.
- GPU tests in `src/gpu_tests/fusion_nax_int8.zig`: `gpu: nax_int8 NaxInt8MoeCore grouped-GEMM and weighted scatter-add (all 8 MoE graphs) vs f64 reference`, `gpu: nax_int8 Qwen4 narrow M16 BN32/BN64 (mixed & xsbm) 0-ULP bit-exact parity vs CPU reference`, `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)`.
- Zero-overhead proofs `metal4-air-nax-matmul-b256f`, `metal4-air-nax-int8-moe-b256f`, `metal4-air-nax-int8-gemv-b256f-m1` in `packages/groups/nax_int8/air_proofs.zig`.

## Limits

- `B256fScaleFold`, `RowScaleFold` and `GgufQ80InlineScaleFold` return `0.0f` from `load_scale_prod` and leave `acc` unchanged in `fold_direct`. `B256fPairedScaleFold` defines neither. These folds give correct results only where the core stages scales: the single-weight `if constexpr (KFold::uses_smem)` branches and the paired dispatch. The narrow M=16 dispatch (`NaxMatmulDispatch<false, true>`) always calls `KFold::load_scale_prod`, so with one of these folds it would accumulate zeros; no assert prevents that pairing.
- The direct folds (`B256fRowMajorScaleFold`, `B256fMixedScaleFold`, `B256fBlkMajorDirectScaleFold`) have empty `stage_scales` and a `fold_elem` that returns `acc`. They set `uses_smem = false`, so the single-weight core takes its `!KFold::uses_smem` branch and calls `load_scale_prod`. `NaxMatmulDispatch<false, true>` calls `load_scale_prod(b, p, m0 + (int)ids[1], n0 + (int)ids[0], (size_t)g, (size_t)nb)` with the absolute K-block index `g`.
- `W8a16Int8WeightLoader` and `Bf16DenseActLoader` have no TGP staging (`uses_tgp_staging = false`).
- `Int8TileWeightLoader::load_gemv_scale` reads `w_s[(size_t)blk_idx * (size_t)N + (size_t)n_safe]`, and `load_gemv_16` reads 16 bytes at `blk_idx * 256u + lk * 16u` in the row; other weight layouts need their own loader (see the format loader files).
- `GgufQ80InlineScaleFold` reads inline f16 scales from `w_packed` in `stage_scales_inline`; its `stage_scales` is empty.
