# nax_int8_mxfp4_loader.qkh.hpp

Weight loaders and scale folds for OCP MXFP4 weights on the Fast 8-bit NAX path. Each 4-bit E2M1 weight is mapped to an exact int8 value (`2 * E2M1`, in -12..12) and its E8M0 block exponent is folded as a float32 scale, so the NAX int8 tensor core multiplies straight from packed MXFP4. Two layouts are read: the interleaved 17-byte block and a zero-copy split pair of nibble buffer and UE8M0 scale buffer.

## Graph

The example is `graph_nax_int8_gemm_mxfp4_split_bf16` from `packages/groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemm_mxfp4_split_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>Mxfp4SplitInt8TgpWeightLoader"]
    kf["k_fold slot<br/>Mxfp4SplitInt8InlineScaleFold"]
    core["NaxMatmulCore<br/>BM 64, BN 64, FG 32, NSG 4"]
    st["store slot<br/>NaxStoreBf16"]
    act --> core
    pre -.-> core
    w --> core
    kf --> core
    core --> st
  end
  xq["x_q i8"] --> act
  wn["w_nibbles u8"] --> w
  wsc["w_scales u8"] --> w
  xs["x_scale f32"] --> kf
  st --> yout["y_out bf16"]
```

Which struct fills which slot and which graphs take it:

| Struct | Slot | Graphs |
|---|---|---|
| `Mxfp4Int8TgpWeightLoader` | `weight` | `graph_nax_int8_gemm_mxfp4_bf16`, `graph_nax_int8_moe_mxfp4_bf16`, `graph_nax_int8_moe_mxfp4_scatter_f32`, `graph_nax_int8_gemv_mxfp4_m1_bf16` |
| `Mxfp4Int8InlineScaleFold` | `k_fold` | Same dense and MoE graphs |
| `Mxfp4GemvScaleFold` | `k_fold` | `graph_nax_int8_gemv_mxfp4_m1_bf16` |
| `Mxfp4SplitInt8TgpWeightLoader` | `weight` | `graph_nax_int8_gemm_mxfp4_split_bf16`, `graph_nax_int8_moe_mxfp4_split_bf16`, `graph_nax_int8_moe_mxfp4_split_scatter_f32`, `graph_nax_int8_gemv_mxfp4_split_m1_bf16` |
| `Mxfp4SplitInt8InlineScaleFold` | `k_fold` | Same dense and MoE graphs |
| `Mxfp4SplitGemvScaleFold` | `k_fold` | `graph_nax_int8_gemv_mxfp4_split_m1_bf16` |

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_q` | int8 | `[M, K]` | Row-major INT8 activations, 32-element block quantized. |
| `w_packed` | mxfp4 (raw bytes) | `[N, K/32]` blocks of 17 bytes | Interleaved: 16 bytes packed E2M1 nibbles (low nibble first), byte 16 is the E8M0 scale. Loaded with an aligned 64-bit load plus funnel shift at block boundaries. |
| `w_nibbles` | mxfp4 (raw bytes) | `[N, K/2]` | Split: one nibble per weight, low nibble first. Read as 64-bit loads when 8-byte aligned, byte loop otherwise. |
| `w_scales` | uint8 | `[N, K/32]` | Split: one UE8M0 byte per 32-element block. |
| `x_scale` | float32 | `[M, K/32]` | Row-major activation scales, multiplied by `0.25f` when staged. |
| `y_out` | bfloat16 | `[M, N]` | Row-major. |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `weight` | `uses_tgp_staging = true`, `k_quantum = 32`, `tgp_bk = 32`, `has_inline_w_scales = true`, `stage_tgp`, `load_gemv_16`, `load_gemv_scale` | `packages/groups/nax_int8/src/graphs.zig` (`NAX_MATMUL_SLOT_CONTRACTS.weight`) |
| `k_fold` | `uses_w_scales = true`, `stage_scales_inline` or `stage_moe_scales` (SMEM path only), `fold_elem`, `fold_gemv` | Same file (`NAX_MATMUL_SLOT_CONTRACTS.k_fold`) |

The interleaved and split loaders produce identical int8 bytes and scales; the dense, GEMV and MoE graphs can use either pair.

## Dispatch

- Dense MXFP4 graphs: 64x64x32 tile (`FG = 32`), NSG 4, `sg_b = 4`, `swz = 2`. `planDispatch` sets the grid to `.{ tm * tn, 1, 1 }` and the threadgroup to `.{ nsg * 32, 1, 1 }` (128 threads). Threadgroup memory (`NaxMatmulDispatch<false, false>::smem_bytes`): `4 * (64 + 64) * 4 = 2,048` bytes of scales plus `2 * (64 + 64) * (32 + 16) = 12,288` bytes of tiles, 14,336 bytes, under `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)`.
- MoE MXFP4 graphs: 32x64x32, NSG 4, `sg_b = 4`. `planMoeDispatch` sets the grid to `.{ ceil(n / 64), ceil(total_assignments / 32), num_experts }`. `NaxInt8MoeCore::smem_bytes` gives 1,536 + 9,216 = 10,752 bytes.
- GEMV MXFP4 graphs: `FG = 32`, `BN = 64`, `gemv_bm = 1`. `planGemvDispatch` sets the grid to `.{ ceil(n / 64), ceil(m / 1), 1 }`; `NaxInt8GemvCore::smem_bytes` gives `2 * 1 * 32 * 2 = 128` bytes.
- Function constants or template arguments: none.
- Chips: Apple GPU with Metal 4.0 NAX.
- Zig dispatch: `admitMxfp4G32` / `admitMxfp4Split` then `selectGraph`, `encode`, `encodeMoe`, `encodeGemv` in `packages/groups/nax_int8/src/dispatch.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Nibble decode uses `qs_mxfp4_e2m1_x2_i8` (through `qs_fmt_mxfp4_u64_to_i8x16`), mapping E2M1 value x2 into exact int8 so the integer dot product is exact. The 0.5 factor of the x2 map is folded into the scale: `w_s = 2^(e8m0 - 126)` from `qs_fmt_mxfp4_e8m0_to_sw_x4`, and `x_scale` is staged times `0.25f`.
- `e8m0 == 0` gives weight scale `0.0f` (matching DAZ/FTZ); `e8m0` 1..253 gives `2^(e8m0 - 126)`; `e8m0 == 255` gives `+qNaN`. `e8m0 == 254` is refused at admission (`error.UnsupportedMxfp4Scale254`), never dispatched.
- Fold is `metal::fma(c_val * sxb[r], swb[n], acc)` for dense and MoE and `metal::fma(d * 0.25f, w_s, acc)` for GEMV; the `0.25f` scaling avoids subnormal flush-to-zero loss for `e8m0` 0 and 1.
- The split loader claims 0-ULP bit identity with the interleaved loader across dense, GEMV and MoE.

## Tests

- `gpu: nax_int8 vectorized 17B OCP MXFP4->INT8 loader (incl. e8m0=0,1 FTZ & tail u64) vs f64 reference` in `src/gpu_tests/fusion_nax_int8.zig`.
- `gpu: nax_int8 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, GEMV, and skewed MoE` in the same file.
- `gpu: nax_int8 NaxInt8MoeCore grouped-GEMM and weighted scatter-add (all 8 MoE graphs) vs f64 reference` in the same file.
- Zero-overhead proof `metal4-air-nax-int8-mxfp4` in `packages/groups/nax_int8/air_proofs.zig`.
- `nax_int8 dispatch: PD5 MXFP4 weight admission refuses e8m0 == 254 and admits all other codes` in `packages/groups/nax_int8/src/dispatch.zig`.
- `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)` in `src/gpu_tests/fusion_nax_int8.zig`.

## Limits

- Weights must be admitted on the host before encoding: the MXFP4 `WeightSpec` variants take a `Mxfp4G32Weight` or `Mxfp4SplitWeight`, which carry an admission token set only by `admitMxfp4G32` and `admitMxfp4Split`. These run `admitMxfp4Blocks` (returns `error.InvalidShape` when `blocks.len % 17 != 0`, and `error.UnsupportedMxfp4Scale254` when `blocks[off] == 254` for any scale byte) or `admitMxfp4Scales` (`error.UnsupportedMxfp4Scale254` when `e8m0 == 254`). A tensor without host-readable bytes gives `error.UnreadableMxfp4Weight`.
- `selectMoeGraph` allows both grouped BF16 and weighted scatter f32 for both MXFP4 formats.
- `selectGemvGraph` returns `error.UnsupportedComposition` for batch tile `m4` and for `residual_add` and `bias_add` on both MXFP4 formats.
- `planDispatch`, `planMoeDispatch` and `planGemvDispatch` return `error.InvalidShape` when `(k % sel.tile.k_quantum) != 0`; both loaders set `k_quantum = 32u`.
- `load_scale_prod` and `fold_direct` in `Mxfp4Int8InlineScaleFold` and `Mxfp4SplitInt8InlineScaleFold` contain `QS_STATIC_ASSERT(sizeof(Bindings) == 0u, ...)`, so any core that instantiates them fails to compile; these folds run only on the staged-scale (`uses_smem = true`) path.
- Activations are INT8 or BF16 (GEMV); FP16 is not handled.
