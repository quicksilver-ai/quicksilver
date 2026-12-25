# nax_int8_epilogues.qkh.hpp

Store hooks and one source loader for the Fast 8-bit NAX matrix cores. They convert f32 accumulators to BF16, optionally add a residual or a bias, multiply by a per-column weight scale, write split-K f32 partials, reduce those partials, or run the fused SwiGLU + SplitMix64 sign + FWHT256 + INT8 quantize tail of the paired gate/up graph.

## Graph

Each struct fills one slot of one graph in `packages/groups/nax_int8/src/graphs.zig`. The example is `graph_nax_int8_gemm_b256f_bias_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemm_b256f_bias_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>Int8TileWeightLoader"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxMatmulCore<br/>NAX INT8, BM 64, BN 64, FG 256"]
    st["store slot<br/>NaxBiasAddStoreBf16"]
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
  bias["bias bf16"] --> st
  st --> yout["y_out bf16"]
```

Slot for each struct and the graphs that take it:

| Struct | Slot | Graphs |
|---|---|---|
| `NaxStoreBf16` | `store` | Most dense GEMM and GEMV graphs, all MoE grouped-BF16 graphs |
| `NaxRowScaleStoreBf16` | `store` | `graph_nax_gemm_i8_br_bf16`, `graph_nax_gemm_i8_br_n2048_k4096_bf16` |
| `NaxResidualAddStoreBf16` | `store` | `graph_nax_int8_gemm_hint4l_g16_residual_bf16`, `graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16` |
| `NaxBiasAddStoreBf16` | `store` | `graph_nax_int8_gemm_b256f_bias_bf16` |
| `NaxStoreSplitKPartials` | `store` | `graph_nax_gemm_i8_b256f_splitk2` stage 1 |
| `SplitKReduceLoader` | `in` (stage 2 map core) | `graph_nax_gemm_i8_b256f_splitk2` stage 2 with `node_store_bf16_elem` |
| `NaxSwigluFwhtScale` | `store` | `graph_nax_gemm_i8_swiglu_fwht_quant`, `graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048` |
| `NaxSwigluFwhtQuantStore` | epilogue of `NaxSwigluFwhtScale` | Same two graphs |

## Inputs and outputs

| Struct | Read | Write | Type |
|---|---|---|---|
| `NaxStoreBf16` | accumulator tile | `y_out [M, N]` | f32 to bfloat16 |
| `NaxRowScaleStoreBf16` | accumulator, `w_s [N]` | `y_out [M, N]` | f32 times f32 to bfloat16 |
| `NaxResidualAddStoreBf16` | accumulator, `residual [M, N]` | `y_out [M, N]` | f32 + bf16 to bfloat16 |
| `NaxBiasAddStoreBf16` | accumulator, `bias [N]` | `y_out [M, N]` | f32 + bf16 to bfloat16 |
| `NaxStoreSplitKPartials` | accumulator, `ks` slice index | `y_part [SPLIT, M, N]` | f32 |
| `SplitKReduceLoader` | `part_in [split_k, M, N]` (`split_k` u32) | feeds the map core store | f32 |
| `NaxSwigluFwhtScale` | paired gate and up accumulators, `floor_s` f32 | `act_s [INTER/256, M]` (via `NaxSwigluFwhtQuantStore`) | f32 |
| `NaxSwigluFwhtQuantStore` | f32 | `act_q [M, INTER]` | int8 |

The buffer operands are declared by the nodes in `packages/groups/nax_int8/src/graphs.zig`.

## Parts that can be swapped

| Slot | What a store must provide | Owner of the list |
|---|---|---|
| `store` | `store_tile` for GEMM cores; `store_gemv_elem` for the GEMV core; `store_paired_tile` for the paired dispatch; `apply` | `packages/groups/nax_int8/src/graphs.zig` (`NAX_MATMUL_SLOT_CONTRACTS.store`) |
| `in` | `apply` at element granularity; tile 1x64x16 | Same file (`node_splitk_reduce_loader`) |
| epilogue | chained after the previous store node; output type must equal the next node's input | Same file (`node_nax_swiglu_fwht_scale.epilogue`) |

## Dispatch

The stores run inside whichever core graph selects them; they add no dispatch of their own. Grid, threadgroup and threadgroup memory for a graph are those of its core:

- `graph_nax_int8_gemm_b256f_bias_bf16`: 64x64x256 tile, NSG 4, tile swizzle 2.
- `graph_nax_gemm_i8_br_bf16`: 64x128x256, NSG 8, tile swizzle 2.
- `graph_nax_gemm_i8_b256f_splitk2`: two stages; stage 1 is a 64x128x256 NAX GEMM with `split_k = 2`; stage 2 is a `MapCore` over a 1x64x16 tile.
- `graph_nax_gemm_i8_swiglu_fwht_quant`: paired 32x256x256 tile, NSG 8, `mode2_pipe = false`; its threadgroup memory is `max(SG_B * (BM + 2 * BN) * 4, min(NSG, BM) * 256 * 4)` bytes, which is 8,704 bytes here (the store then uses the first 8,192 bytes as its output tile).
- Chips: Apple GPU with Metal 4.0 NAX.
- Zig dispatch: `selectGraph`, `encode` and `planDispatch` in `packages/groups/nax_int8/src/dispatch.zig` cover the store slots of the 29 graphs in its `GraphId` list. The two-stage split-K graph and the paired SwiGLU graph are not in that list; they are built and tested through their graph declarations and GPU tests.

## Exactness

- Math mode: `mlx_safe`.
- `NaxStoreBf16`, `NaxRowScaleStoreBf16`, `NaxResidualAddStoreBf16` and `NaxBiasAddStoreBf16` convert once at the final store with `qs_f32_to_nbf16` (hardware `bfloat(v)`). Partial tiles write only valid `(m, n)` elements; an overflowed cooperative tensor writes a BF16 quiet NaN.
- `SplitKReduceLoader` sums the partials in exact index order: `acc = part_in[idx]`, then `acc += part_in[s * M * N + idx]` for `s = 1 .. split_k - 1`.
- `NaxSwigluFwhtQuantStore` applies `qs_swiglu_turbonax(g, u)` per element, writes the tile to threadgroup memory in a swizzled layout, multiplies by the SplitMix64 sign mask for the 256-wide block, runs `qs_fwht::fwht256_in_reg`, computes the scale with `qs_fwht::block256_quant_scale` (`max(|v|) / 127` with a floor, or NaN on overflow) and rounds each value `v * inv` to int8 with `qs_round_rne_clamp_i8_turbonax` (`clamp(rint(v), -127, 127)`).
- The paired epilogue is what gives the paired graph its fused math; `gpu: nax_int8 Qwen4 comptime-specialized LIN-04 and MOE-11 graphs 0-ULP bit-exact parity` compares it against the reference.

## Tests

- `gpu: nax_int8 swappable residual-add epilogue on HINT4L_G16 vs f64 reference` in `src/gpu_tests/fusion_nax_int8.zig`.
- `gpu: nax_int8 swappable bias-add epilogue on direct B256f vs f64 reference` in the same file.
- `gpu: nax_int8 Qwen4 comptime-specialized LIN-04 and MOE-11 graphs 0-ULP bit-exact parity` in the same file.
- `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` in `packages/groups/nax_int8/src/root.zig`.
- `nax_int8 dispatch: selection tables cover all 29 graphs with exact symbols, tiles, and bundles` in `packages/groups/nax_int8/src/dispatch.zig`.

## Limits

- Every GEMV graph without a residual declares `node_nax_store_bf16`. `selectGemvGraph` (dispatch.zig) returns `error.UnsupportedComposition` for `bias_add` on every format and for `residual_add` on every format except `hint4l_g16_h256` with batch tile `m1`.
- `NaxBiasAddStoreBf16` is selected only for weight format `b256f`; `selectGraph` returns `error.UnsupportedComposition` for `bias_add` on every other format.
- `NaxRowScaleStoreBf16` is used only by the `b256f_row` graphs; `RowScaleFold` sets `uses_w_scales = false` and leaves `w_s` to this store.
- `NaxSwigluFwhtScale`: the paired core returns at run time on `INTER < 256` (`if (M <= 0 || INTER < 256 || K <= 0) return;`) and covers `NB_I = INTER >> 8` blocks of 256 columns. No check refuses an `INTER` that is not a multiple of 256; columns past the last full block are not written.
- `NaxResidualAddStoreBf16` and `NaxBiasAddStoreBf16` write BF16 only.
- The split-K partials store writes one f32 slice per `ks` at offset `ks * M * N`. `SplitKReduceLoader::apply` returns `0.0f` when `split_k == 0u`.
