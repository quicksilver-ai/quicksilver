# nax_int8_hint_loaders.qkh.hpp

Weight loaders and scale folds for the HINT packed weight formats in the Fast 8-bit NAX tier: HINT4L_G16, HINT4M_G32 and HINT8_H256. Each loader unpacks the packed weights directly into padded double-buffered threadgroup int8 tiles inside the matrix core K loop, so no separate unpack pass is made. HINT8_H256 carries its float32 scale in the same block, so its fold hooks read the scale inline instead of from a separate `w_s` buffer.

## Graph

The example is `graph_nax_int8_gemm_hint8_packed_bf16` from `packages/groups/nax_int8/src/graphs.zig`, which pairs `Hint8PackedTgpWeightLoader` with `Hint8InlineScaleFold`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemm_hint8_packed_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>Hint8PackedTgpWeightLoader"]
    kf["k_fold slot<br/>Hint8InlineScaleFold"]
    core["NaxMatmulCore<br/>BM 64, BN 64, FG 256, NSG 4"]
    st["store slot<br/>NaxStoreBf16"]
    act --> core
    pre -.-> core
    w --> core
    kf --> core
    core --> st
  end
  xq["x_q i8"] --> act
  wp["w_packed u8<br/>260-byte blocks"] --> w
  xs["x_s f32"] --> kf
  st --> yout["y_out bf16"]
```

Which slot each struct fills and which graphs take it (`packages/groups/nax_int8/src/graphs.zig`):

| Struct | Slot | Graphs |
|---|---|---|
| `Hint4lG16TgpWeightLoader` | `weight` | `graph_nax_int8_gemm_hint4l_g16_bf16`, `graph_nax_int8_gemm_hint4l_g16_residual_bf16`, `graph_nax_int8_moe_hint4l_g16_bf16`, `graph_nax_int8_moe_hint4l_g16_scatter_f32`, `graph_nax_int8_gemv_hint4l_g16_m1_bf16`, `graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16` |
| `Hint4mG32TgpWeightLoader` | `weight` | `graph_nax_int8_gemm_hint4m_g32_bf16`, `graph_nax_int8_moe_hint4m_g32_bf16`, `graph_nax_int8_gemv_hint4m_g32_m1_bf16` |
| `Hint8PackedTgpWeightLoader` | `weight` | `graph_nax_int8_gemm_hint8_packed_bf16`, `graph_nax_int8_moe_hint8_packed_bf16`, `graph_nax_int8_gemv_hint8_packed_m1_bf16` |
| `Hint8InlineScaleFold` | `k_fold` | `graph_nax_int8_gemm_hint8_packed_bf16`, `graph_nax_int8_moe_hint8_packed_bf16` |
| `Hint8GemvScaleFold` | `k_fold` | `graph_nax_int8_gemv_hint8_packed_m1_bf16` |

The HINT4 loaders pair with `B256fScaleFold` (NaxMatmulCore and MoE) or `W8a16B256fScaleFold` (GEMV), which read separate `w_s` scales. The loaders also serve `NaxInt8MoeCore` and `NaxInt8GemvCore` through their `stage_tgp`/`load_gemv_16` methods.

## Inputs and outputs

| Loader | Weight buffers | Type and shape | Layout |
|---|---|---|---|
| `Hint4lG16TgpWeightLoader` | `w_packed`, `mscales` | hint4l_g16_h256 (raw bytes) `[N, K/2]` nibbles, u64 `[N, K/256]` | One nibble per weight, low nibble first; 16 four-bit moduli packed in each u64, one per 16-weight group. |
| `Hint4mG32TgpWeightLoader` | `w_packed`, `mscales` | hint4m_g32_h256 (raw bytes) `[N, K/2]` nibbles, u32 `[N, K/256]` | One nibble per weight; 8 four-bit moduli packed in each u32, one per 32-weight group. |
| `Hint8PackedTgpWeightLoader` | `w_packed` | hint8_h256 (raw bytes), 260-byte blocks `[N, K/256]` | 256 bytes int8 payload, then 4-byte float32 scale at byte offset 256. |

Each loader outputs int8 weights to the core; each fold outputs one float32 scale per K block.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `uses_tgp_staging = true`, `k_quantum == FG`, `tgp_bk` >= 32 dividing `FG`, `stage_tgp`, `load_gemv_16`, `load_gemv_scale`, and `has_inline_w_scales` | `packages/groups/nax_int8/src/graphs.zig` (`NAX_MATMUL_SLOT_CONTRACTS.weight`) |
| `k_fold` | For dense and MoE: `uses_smem = true`, `stage_scales_inline` when the loader has inline scales, `fold_elem`; for GEMV: `fold_gemv(acc, d, ws)` only | Same file (`NAX_MATMUL_SLOT_CONTRACTS.k_fold`) |

A loader with `has_inline_w_scales = true` must be paired with a fold that implements `stage_scales_inline` and reads the same packed buffer: `NaxMatmulCore` calls `KFold::stage_scales_inline` under `if constexpr (WeightLoader::has_inline_w_scales)`, so a fold without it does not compile.

## Dispatch

The hooks add no dispatch of their own. They run inside the graph's core:

- Dense HINT graphs: 64x64x256 tile, NSG 4, `sg_b = 4`, `swz = 2`. `planDispatch` sets the grid to `.{ tm * tn, 1, 1 }` and the threadgroup to `.{ nsg * 32, 1, 1 }` (128 threads).
- MoE HINT graphs: 32x64x256 tile, NSG 4, `sg_b = 4`. `planMoeDispatch` sets the grid to `.{ tn, max_m_tiles, num_experts }` with `tn = ceil(n / 64)` and `max_m_tiles = ceil(total_assignments / 32)`.
- GEMV HINT graphs: `FG = 256`, `BN = 8`, `gemv_bm = 1`. `planGemvDispatch` sets the grid to `.{ ceil(n / 8), ceil(m / 1), 1 }`.
- Threadgroup memory, from `NaxMatmulDispatch<false, false>::smem_bytes` and `NaxInt8MoeCore::smem_bytes`: scale staging `sg_b * (BM + BN) * 4` plus tiles `2 * (BM + BN) * (tgp_bk + 16)` with `tgp_bk = 32`. Dense: 2,048 + 12,288 = 14,336 bytes. MoE: 1,536 + 9,216 = 10,752 bytes. Both cores check it at compile time with `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)`.
- Chips: Apple GPU with Metal 4.0 NAX.
- Zig dispatch: `selectGraph`/`selectMoeGraph`/`selectGemvGraph` and `encode`/`encodeMoe`/`encodeGemv` in `packages/groups/nax_int8/src/dispatch.zig`; weight formats `hint4l_g16_h256`, `hint4m_g32_h256`, `hint8_h256`.

## Exactness

- Math mode: `mlx_safe`.
- HINT4 loaders map `(modulus4 << 4) | nibble` through the single-owner tables `qs_hint4_lut_g16[256]` and `qs_hint4_lut_g32[256]` in `qs_kernel.h`, which decode to exact int8 values.
- `Hint8PackedTgpWeightLoader` copies int8 bytes without changing them; `qs_hint8_h256_read_scale` reads the float32 scale at offset 256.
- Folds use `metal::fma(c_val, sxb[r] * swb[n], acc)` (FMA with a product of staged float32 scales) for dense and MoE, and `metal::fma(d, ws, acc)` for GEMV.
- Rows past `N` are staged as zero.

## Tests

- `gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs 2-pass unpack + INT8 NAX GEMM` in `src/gpu_tests/fusion_nax_int8.zig`.
- `gpu: nax_int8 swappable in-TGP HINT8_H256 packed loader bit-exact vs unpacked INT8 NAX GEMM` in the same file.
- `gpu: nax_int8 swappable in-TGP HINT4M_G32 loader vs f64 reference` in the same file.
- Zero-overhead proof `metal4-air-nax-int8-hint4l-g16` in `packages/groups/nax_int8/air_proofs.zig`.
- `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` in `packages/groups/nax_int8/src/root.zig`.

## Limits

- All three loaders set `k_quantum = 256u` and `tgp_bk = 32u`. `planDispatch`, `planMoeDispatch` and `planGemvDispatch` return `error.InvalidShape` when `(k % sel.tile.k_quantum) != 0`. In the kernels, `NaxInt8MoeCore::run` and `NaxInt8GemvCore::run` also return on `(K % (int)FG) != 0`; `NaxMatmulCore` has no such runtime check.
- `selectGraph` allows only the plain BF16 store for HINT4M_G32 and HINT8_H256, and the plain or residual-add store for HINT4L_G16; it returns `error.UnsupportedComposition` for `bias_add` on all three. `selectMoeGraph` returns `error.UnsupportedComposition` for `weighted_scatter_f32` with `hint4m_g32_h256` and `hint8_h256`.
- `selectGemvGraph` returns `error.UnsupportedComposition` for batch tile `m4` on all three HINT formats, and for `residual_add` on all but `hint4l_g16_h256`.
- The HINT8 loader reads blocks with a fixed stride of `QS_BLOCK_BYTES_HINT8_H256` (260 bytes).
