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
| `Int8TileWeightLoader` | `weight` | `graph_nax_gemm_i8_b256f_bf16`, `graph_nax_gemm_i8_br_bf16`, `graph_nax_gemm_b256f_bias_bf16`, narrow and split-K graphs, `moe_i8_b256f_*`, `gemv_i8_b256f_*` |
| `Int8PairedGateUpLoader` | `weight` | `graph_nax_gemm_i8_swiglu_fwht_quant`, `..._i1024_k2048` |
| `W8a16Int8WeightLoader` | `weight` | `graph_nax_w8a16_b256f_bf16`, `graph_nax_w8a16_b256f_bn32_ks4_bf16` |
| `B256fScaleFold` | `k_fold` | Most W8A8 dense graphs, the split-K stage 1, MoE graphs, and the HINT4L/HINT4M graphs (the paired gate/up graph uses `B256fPairedScaleFold`, the narrow graphs use the three direct folds below) |
| `RowScaleFold` | `k_fold` | `graph_nax_gemm_i8_br_bf16`, `graph_nax_gemm_i8_br_n2048_k4096_bf16` |
| `W8a16B256fScaleFold` | `k_fold` | W8A16 graphs and `gemv_i8_b256f_m1/m4` |
| `B256fPairedScaleFold` | `k_fold` | `graph_nax_gemm_i8_swiglu_fwht_quant*` |
| `B256fRowMajorScaleFold` | `k_fold` | `graph_nax_gemm_i8_narrow_b256f_bf16` |
| `B256fMixedScaleFold` | `k_fold` | `graph_nax_gemm_i8_narrow_m16_bn64_bf16`, `..._bn32_bf16` |
| `B256fBlkMajorDirectScaleFold` | `k_fold` | `graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16`, `..._bn32_xsbm_bf16` |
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

- `graph_nax_gemm_i8_b256f_bf16`: 64x128x256 tile, NSG 8, mode 2 pipeline, tile swizzle 2, grid 1D flattened `ceil(M/64) * ceil(N/128)`, threadgroup 256 threads.
- `graph_nax_gemm_i8_br_bf16`: 64x128x256, NSG 8, with `sg_b = 16` on the `n2048_k4096` graph.
- Narrow M=16: 16x64x256 or 16x32x256, NSG 4, execution simdgroup, grid `ceil(M/16) * ceil(N/BN)`.
- Threadgroup memory from `smem_bytes`: dense with SMEM fold `SG_B * (BM + BN) * 4`, plus `2 * (BM + BN) * (tgp_bk + 16)` when the weight loader stages tiles; narrow: `(NSG - 1) * 16 * BN * 4`; W8A16: `CB_PER_TG * (KS_PER_TG - 1) * 16 * 32 * 4`. Each core asserts at most 16,384 bytes.
- Chips: Apple GPU with Metal 4.0 NAX.
- Zig dispatch: `selectGraph`, `planDispatch`, `encode` in `packages/groups/nax_int8/src/dispatch.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Every SMEM fold uses the same one-FMA expression: `metal::fma(c_val, sxb[r] * swb[n], acc)`, where `sxb` and `swb` are threadgroup float32 scales staged once per `SG_B` K blocks. `RowScaleFold` and `W8a16B256fScaleFold` fold with `metal::fma(c_val, sxb[r], acc)` and `metal::fma(c_val, w_s[col], acc)`.
- The direct folds (`B256fRowMajorScaleFold`, `B256fMixedScaleFold`, `B256fBlkMajorDirectScaleFold`) read scales from the device buffer in the same `metal::fma(c_val, sv, acc)` form, with zero threadgroup staging and zero barriers.
- Loader boundaries clamp out-of-range row or column indices to the last valid element and stage zero for rows past `N` and `M` in TGP staging.
- The zero-overhead proofs compare the generated kernel with a hand-written call to the same binding; the mutant adds `+ 1.0f` to the fold and must differ.

## Tests

- `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` in `packages/groups/nax_int8/src/root.zig`.
- `quickgroup-nax-int8: all NAX INT8 graphs bind .act source_loader, use nax_int8/ headers, and preserve ABI slots` in `packages/groups/nax_int8/src/root.zig`.
- `quickgroup-nax-int8: .tile_2d .act source_loader and MatmulCore weight_value_type` in `packages/groups/nax_int8/src/root.zig`.
- GPU tests in `src/gpu_tests/fusion_nax_int8.zig`: `gpu: nax_int8 NaxInt8MoeCore grouped-GEMM and weighted scatter-add (all 8 MoE graphs) vs f64 reference`, `gpu: nax_int8 Qwen4 narrow M16 BN32/BN64 (mixed & xsbm) 0-ULP bit-exact parity vs CPU reference`, `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)`.
- Zero-overhead proofs `metal4-air-nax-matmul-b256f`, `metal4-air-nax-int8-moe-b256f`, `metal4-air-nax-int8-gemv-b256f-m1` in `packages/groups/nax_int8/air_proofs.zig`.

## Limits

- `B256fScaleFold`, `RowScaleFold` and `B256fPairedScaleFold` return `0.0f` from `load_scale_prod` and leave `acc` unchanged in `fold_direct`; they are only valid on the SMEM staging path.
- The direct folds (`B256fRowMajorScaleFold`, `B256fMixedScaleFold`, `B256fBlkMajorDirectScaleFold`) do nothing in `stage_scales`/`fold_elem`; their `load_scale_prod` returns `x_s * w_s` and their `fold_direct` applies `metal::fma(c_val, x_s * w_s, acc)`. They are only valid where the core reads `load_scale_prod`, i.e. `uses_smem = false` paths.
- `B256fMixedScaleFold` and `B256fBlkMajorDirectScaleFold` do nothing in `stage_scales`/`fold_elem`; they read scales directly through `load_scale_prod`, which `NaxMatmulDispatch<false, true>` calls with `m_row = m0 + id`, `n_col = n0 + id` and the absolute K-block index.
- `W8a16Int8WeightLoader` and `Bf16DenseActLoader` have no TGP staging (`uses_tgp_staging = false`).
- `Int8TileWeightLoader.load_gemv_scale` reads `w_s [blk_idx * N + n]`; other weight layouts need their own loader (see the format loader files).
- `GgufQ80InlineScaleFold` reads inline f16 scales from `w_packed`; it refuses the direct path by returning `acc` unchanged.
