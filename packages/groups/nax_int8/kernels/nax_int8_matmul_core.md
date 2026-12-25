# nax_int8_matmul_core.qkh.hpp

NAX matrix cores for the Fast 8-bit tier. `NaxMatmulCore` covers dense INT8 GEMM with one weight, paired gate/up GEMM, and the narrow M=16 GEMM; `NaxW8a16Core` covers BF16 activations with INT8 weights. All multiply through Metal 4.0 `matmul2d` and route activation, weight, scale fold and store through the graph's slot traits.

## Graph

The example is `graph_nax_gemm_i8_b256f_bf16` from `packages/groups/nax_int8/src/graphs.zig` (tile 64x128x256, NSG 8, double-buffered cooperative tensors, tile swizzle 2).

```mermaid
flowchart LR
  subgraph G["graph nax_gemm_i8_b256f_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>Int8TileWeightLoader"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxMatmulCore<br/>single-weight dispatch"]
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

The same core serves graphs with a TGP-staged weight loader (`Hint4lG16TgpWeightLoader`, `Hint4mG32TgpWeightLoader`, `Hint8PackedTgpWeightLoader`, `GgufQ80Int8TgpWeightLoader`, `Mxfp4Int8TgpWeightLoader`, `Mxfp4SplitInt8TgpWeightLoader`) and their matching fold hooks. `graph_nax_gemm_i8_swiglu_fwht_quant` selects the paired gate/up dispatch with `Int8PairedGateUpLoader` and the `NaxSwigluFwhtScale`/`NaxSwigluFwhtQuantStore` chain. The narrow graphs (`graph_nax_gemm_i8_narrow_m16_*`) select the M=16 dispatch. `graph_nax_w8a16_b256f_bf16` and `graph_nax_w8a16_b256f_bn32_ks4_bf16` select `NaxW8a16Core` with `Bf16DenseActLoader`, `W8a16Int8WeightLoader` and `W8a16B256fScaleFold`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_q` | int8 | `[M, K]` | Row-major INT8 activations. W8A16 uses BF16 `x_rot [M, K]` instead. |
| `w_q` | int8 | `[N, K]` | Row-major INT8 weights. TGP-staged formats use their packed buffers instead. |
| `x_s` | float32 | `[K/FG, M]` | Block-major activation scales, or `[M, K/FG]` for row-major folds. |
| `w_s` | float32 | `[K/FG, N]` | Block-major weight scales, or `[N, K/FG]` for row-major folds. |
| `y_out` | bfloat16 or int8 | `[M, N]` | Row-major, written by the store hook. |

`Params` holds `m_dim`, `n_dim`, `k_dim` (u32), 12 bytes.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `act` | Direct tensor loader (`is_direct_tensor`, no TGP staging): `make_tensor`, or `stage_tgp` for a TGP-staged weight path | `packages/groups/nax_int8/src/graphs.zig` (`NAX_MATMUL_SLOT_CONTRACTS`) |
| `weight` | `k_quantum == FG`; either direct (`make_tensor`) or TGP-staged (`stage_tgp`, `tgp_bk` >= 32 dividing `FG`) | Same file |
| `k_fold` | `uses_smem`, `uses_w_scales`; either `stage_scales`/`fold_elem`, or `load_scale_prod` when `uses_smem` is false | Same file |
| `store` | `store_tile` for GEMM; `store_paired_tile` for the paired dispatch | Same file |

## Dispatch

- Dense single-weight and paired: grid is 1D flattened `ceil(M/BM) * ceil(N/BN)` when the tile swizzle is above 0, else `(ceil(N/BN), ceil(M/BM), 1)`; paired dispatch returns early unless `bn == 256`.
- Narrow M=16: 1D grid `ceil(M/16) * ceil(N/BN)`, 4 simdgroups split the K blocks and reduce in threadgroup memory.
- W8A16: grid `(ceil(N / (32 * CB_PER_TG)), ceil(M / BM), 1)`, 1D threadgroup `NSG * 32`.
- Threadgroup memory: scale staging `SG_B * (BM + BN) * 4` (or `+ BN` for paired) plus, for TGP-staged weights, `2 * (BM + BN) * (tgp_bk + 16)`. Narrow: `(NSG - 1) * 16 * BN * 4`. W8A16: `CB_PER_TG * (KS_PER_TG - 1) * 16 * 32 * 4`. Every core asserts at most 16,384 bytes.
- Chips: Apple GPU with Metal 4.0 NAX; every graph is `METAL_ONLY_BACKEND`.
- Zig dispatch: `selectGraph`, `planDispatch`, `encode` and `encodeW8a16` in `packages/groups/nax_int8/src/dispatch.zig` cover the 29 graphs in its `GraphId` list. The narrow M=16, paired SwiGLU and two-stage split-K graphs are not in that list; they are built and tested through their graph declarations and GPU tests.

## Exactness

- Math mode: `mlx_safe`.
- `matmul2d` accumulates products in an int32 cooperative tensor over one `FG` block of K. The fold hook scales that block once and adds it to an f32 accumulator: `metal::fma(float(c0[i]), sv, acc[i])` or `KFold::fold_elem`.
- The default `B256fScaleFold` multiplies the activation and weight block scales first: `metal::fma(c_val, sxb[r] * swb[n], acc)`.
- If the cooperative tensor exceeds the core's capacity (`CAP`), every valid element is stored as a BF16 quiet NaN; never silently dropped.
- Stores convert f32 to BF16 with `qs_f32_to_nbf16` (hardware `bfloat(v)`) or `qs_bf16_from_f32_hw`.

## Tests

- GPU tests in `src/gpu_tests/fusion_nax_int8.zig`: the per-loader tests (HINT4L_G16, HINT8_H256, GGUF Q8_0, HINT4M_G32, B256f bias, HINT4L_G16 residual), `gpu: nax_int8 Qwen4 narrow M16 BN32/BN64 (mixed & xsbm) 0-ULP bit-exact parity vs CPU reference`, `gpu: nax_int8 Qwen4 comptime-specialized LIN-04 and MOE-11 graphs 0-ULP bit-exact parity`, and `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)`.
- Zero-overhead proofs in `packages/groups/nax_int8/air_proofs.zig` for the B256f, HINT4L, Q8_0 and MXFP4 graphs.
- `quickgroup-nax-int8: MatmulCore tile_config validation, X7 TwoStage validation, and NAX HostParams layout` in `packages/groups/nax_int8/src/root.zig`.

## Limits

- The core returns without writing for zero `M`, `N` or `K`. `planDispatch` refuses `K % k_quantum != 0` (`dispatch.zig:1075`). The core also returns when a tile starts past the matrix.
- Static assertions: narrow dispatch requires `BM == 16` and `FG == 256`; paired requires `BN == 256`; TGP-staged weights need `tgp_bk >= 32`, a multiple of 16 dividing `FG`; W8A16 requires `BM` in `{8, 16}`, `BN` in `{32, 64}` and `KS_PER_TG` in `{2, 4}`.
- Narrow dispatch returns when `n0 + BN > N`; it does not mask partial column tiles.
- The paired and narrow dispatches accept only direct weight loaders.
- Metal 4.0 NAX only; on devices without NAX the dispatch API returns `error.UnsupportedOperation`.
