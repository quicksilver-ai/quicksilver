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

The same core serves graphs with a TGP-staged weight loader (`Hint4lG16TgpWeightLoader`, `Hint4mG32TgpWeightLoader`, `Hint8PackedTgpWeightLoader`, `GgufQ80Int8TgpWeightLoader`, `Mxfp4Int8TgpWeightLoader`, `Mxfp4SplitInt8TgpWeightLoader`) and their matching fold hooks. `graph_nax_gemm_i8_swiglu_fwht_quant` selects the paired gate/up dispatch with `Int8PairedGateUpLoader` and the `NaxSwigluFwhtScale`/`NaxSwigluFwhtQuantStore` chain. The narrow graphs (`graph_nax_gemm_i8_narrow_m16_bn64_bf16`, `graph_nax_gemm_i8_narrow_m16_bn32_bf16`, `graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16`, `graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16`) select the M=16 dispatch because `BM == 16` and `PAIRED_N` is false (`NaxMatmulCore::run`). `graph_nax_w8a16_b256f_bf16` and `graph_nax_w8a16_b256f_bn32_ks4_bf16` select `NaxW8a16Core` with `Bf16DenseActLoader`, `W8a16Int8WeightLoader` and `W8a16B256fScaleFold`.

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

- Dense single-weight: `planDispatch` (dispatch.zig) sets the grid to `.{ tm * tn, 1, 1 }` when `sel.tile.swz > 0`, else `.{ tn, tm, 1 }`, with `tm = ceil(m / bm)`, `tn = ceil(n / bn)`, and the threadgroup to `.{ nsg * 32, 1, 1 }`.
- Paired gate/up: the kernel reads a 1D grid, `tm = t_idx / NB_I`, `g_inter = t_idx % NB_I`, with `NB_I = INTER >> 8` (one 256-column block per threadgroup).
- Narrow M=16: the kernel reads a 1D grid, `tm = tg_id % TM`, `tn = tg_id / TM`, with `TM = (M + 15) / 16`. The `NSG` simdgroups (4 in every narrow graph) each take `per = ceil(nb / NSG)` K blocks and reduce in threadgroup memory.
- W8A16: the kernel reads `tg_col0 = QS_BLOCK_IDX_X() * (32 * CB_PER_TG)` and `m0 = QS_BLOCK_IDX_Y() * BM_TILE`; `planDispatch` sets `.{ tn, tm, 1 }` and a 1D threadgroup `nsg * 32`.
- Threadgroup memory (the `smem_bytes` functions, each rounded up to 16 bytes):
  - Single-weight: `eff_sg_b * (BM + (uses_w_scales ? BN : 0)) * 4` for scale staging (16 bytes when `uses_smem` is false), plus `2 * (BM + BN) * (tgp_bk + 16)` for TGP-staged weights.
  - Paired: `max(eff_sg_b * (BM + 2 * BN) * 4, min(NSG, BM) * 256 * 4)`.
  - Narrow: `max(NSG - 1, 1) * 16 * BN * 4`.
  - W8A16: `CB_PER_TG * max(KS_PER_TG - 1, 1) * 16 * 32 * 4`.
  - Only the TGP-staged single-weight path asserts the limit in the kernel: `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)`. For the other paths, `validatePsoOccupancy` (dispatch.zig) checks the compiled PSO at run time and returns `error.ThreadgroupSramExceeded` when `static_tg_bytes > contract.max_static_tg_sram_bytes` (16384).
- Chips: Apple GPU with Metal 4.0 NAX; every graph is `METAL_ONLY_BACKEND`.
- Zig dispatch: `selectGraph`, `planDispatch`, `encode` and `encodeW8a16` in `packages/groups/nax_int8/src/dispatch.zig` cover the 29 graphs in its `GraphId` list. The narrow M=16, paired SwiGLU and two-stage split-K graphs are not in that list; they are built and tested through their graph declarations and GPU tests.

## Exactness

- Math mode: `mlx_safe` (`groupMathMode` in `src/backend/math_mode.zig` maps `.nax_int8` to `.mlx_safe`).
- `matmul2d` accumulates products in an int32 cooperative tensor over one `FG` block of K. The fold hook scales that block once and adds it to an f32 accumulator: `metal::fma(float(c0[i]), sv, acc[i])` or `KFold::fold_elem`.
- The default `B256fScaleFold` multiplies the activation and weight block scales first: `metal::fma(c_val, sxb[r] * swb[n], acc)`.
- If the cooperative tensor's `get_capacity()` exceeds the core's `CAP` (`qs_mpp_held_mask` sets `over`), the store writes a quiet NaN (`0x7fc00000`, converted to BF16 for BF16 stores) to every valid element. The paired SwiGLU store instead writes a NaN block scale to `act_s` (`block256_quant_scale(v, floor_s, hover)`).
- Stores convert f32 to BF16 with `qs_f32_to_nbf16` (hardware `bfloat(v)`) or `qs_bf16_from_f32_hw`.

## Tests

- GPU tests in `src/gpu_tests/fusion_nax_int8.zig`:
  - `gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs 2-pass unpack + INT8 NAX GEMM`
  - `gpu: nax_int8 swappable in-TGP HINT8_H256 packed loader bit-exact vs unpacked INT8 NAX GEMM`
  - `gpu: nax_int8 native INT8 GGUF Q8_0 (FG=32) loader vs f64 reference`
  - `gpu: nax_int8 swappable in-TGP HINT4M_G32 loader vs f64 reference`
  - `gpu: nax_int8 swappable bias-add epilogue on direct B256f vs f64 reference`
  - `gpu: nax_int8 swappable residual-add epilogue on HINT4L_G16 vs f64 reference`
  - `gpu: nax_int8 Qwen4 narrow M16 BN32/BN64 (mixed & xsbm) 0-ULP bit-exact parity vs CPU reference`
  - `gpu: nax_int8 Qwen4 comptime-specialized LIN-04 and MOE-11 graphs 0-ULP bit-exact parity`
  - `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)`
- `nax_int8 dispatch: planDispatch, planMoeDispatch, and planGemvDispatch grid math and refusals` and `nax_int8 dispatch: validatePsoOccupancy positive and negative boundary cases` in `packages/groups/nax_int8/src/dispatch.zig`.
- Zero-overhead proofs in `packages/groups/nax_int8/air_proofs.zig` for the B256f, HINT4L, Q8_0 and MXFP4 graphs.
- `quickgroup-nax-int8: MatmulCore tile_config validation, X7 TwoStage validation, and NAX HostParams layout` in `packages/groups/nax_int8/src/root.zig`.

## Limits

- Runtime returns in the kernel, without writing:
  - single-weight, narrow and W8A16: `if (M <= 0 || N <= 0 || K <= 0) return;`
  - paired: `if (M <= 0 || INTER < 256 || K <= 0) return;`
  - tiles past the matrix: `if (m0 >= M || n0 >= N || ks >= (int)SPLIT) return;` (single-weight), `if (m0 >= M || n_base >= INTER || tile_rows <= 0) return;` (paired), `if (tg_col0 >= N) return;` and `if (m_tile <= 0) return;` (W8A16).
- `planDispatch` (dispatch.zig) returns `error.InvalidShape` for `m == 0 or n == 0 or k == 0` and for `(k % sel.tile.k_quantum) != 0`. A comptime block in dispatch.zig fails the build if any graph's `k_quantum != fg`.
- Compile-time `QS_STATIC_ASSERT`s in the kernel:
  - every dispatch: `ActLoader::is_direct_tensor && !ActLoader::uses_tgp_staging`;
  - single-weight: `(WeightLoader::is_direct_tensor != WeightLoader::uses_tgp_staging) && (WeightLoader::k_quantum == T::FG)`;
  - paired, narrow and W8A16: `WeightLoader::is_direct_tensor && !WeightLoader::uses_tgp_staging && (WeightLoader::k_quantum == T::FG)`, so they accept only direct weight loaders;
  - paired: `BN == 256u`;
  - narrow: `T::BM == 16u && FG == 256u`;
  - TGP-staged weights: `BK >= 32u && (BK % 16u) == 0u && (FG % BK) == 0u` and `smem_bytes<Binding>() <= 16384u`;
  - W8A16: `BM_TILE == 8u || BM_TILE == 16u`, `CB_PER_TG == 1u || CB_PER_TG == 2u` (BN 32 or 64), `KS_PER_TG == 2u || KS_PER_TG == 4u`;
  - `qs_mpp_held_mask`: `CAP <= 64`.
- Narrow dispatch returns at run time when `n0 + (int)BN > N`; it does not mask partial column tiles.
- Metal 4.0 NAX only: `encode` and `compileAndValidatePipeline` return `error.UnsupportedOperation` when `dev.vt.kind != .metal or !dev.info.supportsNax()`.
