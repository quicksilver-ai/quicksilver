# wave2_moe_router_scatter_core

`wave2_moe_router_scatter_core.qkh.hpp` holds the `MoeRouterScatterCore` core, its compile-time scorer specialisations `MoeRouterScorePolicy<0|1>` and `MoeRouterScatterDispatch<0..3>`, and the 9 hooks that wire the five Wave 2B family-5 graphs. The core has four compile-time modes chosen by the store hook's `kMoeOp` constant: (0) single-threadgroup MoE top-K router with CSR counting-sort pack, (1) atomic-free weighted scatter-add, (2) one-warp grouped low-rank linear projection, and (3) atomic-free fixed-order weighted gather-reduce. The `in` hook additionally selects the router scoring mode through its `kRouterMode` constant.

## Graph

The five graphs in `packages/groups/fusion/src/wave2b_graphs.zig` (`makeF32Graph(id, core_contract, smem_bytes, in_node, store_node)`):

| Graph | `kRouterMode` | `kMoeOp` | `in` slot | `store` slot | smem bytes |
|---|---|---|---|---|---|
| `wave2_q4_moe_topk_csr_pack` | 0 | 0 | `Wave2Q4MoeProbScoreHook` | `Wave2MoeCsrStoreHook` | 8704 |
| `wave2_ds41_moe_router_csr` | 1 | 0 | `Wave2Ds41MoeScoreHook` | `Wave2MoeCsrStoreHook` | 8704 |
| `wave2_ds41_weighted_scatter_add` | none | 1 | `Wave2WeightedScatterLoadF32` | `Wave2WeightedScatterStoreF32` | 0 |
| `wave2_ds41_grouped_woa` | none | 2 | `Wave2GroupedWoaLoadF32` | `Wave2GroupedWoaStoreBf16` | 0 |
| `wave2_moe_weighted_gather_reduce` | none | 3 | `Wave2MoeWeightedGatherLoadF32` | `Wave2MoeWeightedGatherStoreBf16` | 0 |

Graph `wave2_ds41_moe_router_csr`, the router plus CSR pack form:

```mermaid
flowchart LR
  subgraph G["graph wave2_ds41_moe_router_csr"]
    rb["router_bf16 buffer<br/>bf16 [m_rows, E]"]
    bias["router_bias buffer<br/>f32 [E]"]
    in_slot["in slot<br/>Wave2Ds41MoeScoreHook"]
    core["MoeRouterScatterCore<br/>kMoeOp = 0, 1 thread"]
    st["store slot<br/>Wave2MoeCsrStoreHook"]
    eo["expert_offsets, token_indices, id_indices<br/>scatter_indices, tok_sorted_slots u32"]
    rw["route_weights, tok_route_weights f32"]
    rb --> in_slot
    bias --> in_slot
    in_slot --> core
    core --> st
    st --> eo
    st --> rw
  end
```

Graph `wave2_moe_weighted_gather_reduce`, the zero-atomic gather-reduce form:

```mermaid
flowchart LR
  subgraph G2["graph wave2_moe_weighted_gather_reduce"]
    tss["tok_sorted_slots buffer<br/>u32 [m_rows * top_k]"]
    trw["tok_route_weights buffer<br/>f32 [m_rows * top_k]"]
    down["moe_down_out buffer<br/>bf16 [total_assign, d_dim]"]
    in2["in slot<br/>Wave2MoeWeightedGatherLoadF32"]
    core2["MoeRouterScatterCore<br/>kMoeOp = 3, 256 threads"]
    st2["store slot<br/>Wave2MoeWeightedGatherStoreBf16"]
    out["out_bf16 buffer<br/>bf16 [m_rows, d_dim]"]
    tss --> core2
    trw --> core2
    down --> in2
    in2 --> core2
    core2 --> st2
    st2 --> out
  end
```

Core contracts: `MOE_Q4_ROUTER_CORE_CONTRACT`, `MOE_DS41_ROUTER_CORE_CONTRACT`, `MOE_SCATTER_CORE_CONTRACT`, `MOE_WOA_CORE_CONTRACT`, `MOE_GATHER_REDUCE_CORE_CONTRACT` in `wave2b_graphs.zig`. Slot contracts: `WAVE2B_F32_IN_SLOT` and `WAVE2B_F32_STORE_SLOT`.

## Inputs and outputs

| Graph | Reads | Writes | Scalars |
|---|---|---|---|
| `wave2_q4_moe_topk_csr_pack` | `probs` bf16 `[m_rows, E]` | `expert_offsets` u32 `[E + 1]`, `token_indices`, `id_indices` (down token indices), `scatter_indices`, `tok_sorted_slots` u32 `[m_rows * K]`, `route_weights` f32 `[m_rows * K]`, `tok_route_weights` f32 `[m_rows * K]` | `m_rows`, `num_experts`, `top_k` |
| `wave2_ds41_moe_router_csr` | `router_bf16` bf16 `[m_rows, E]`, `router_bias` f32 `[E]` | same outputs as above | `m_rows`, `num_experts`, `top_k`, `n_group`, `topk_group`, `scoring_func`, `norm_topk_prob`, `routed_scaling_factor` f32, `scoring_mode`, `has_bias` |
| `wave2_ds41_weighted_scatter_add` | `down_grp` bf16 `[total_assign, d_dim]`, `scatter_indices` u32, `route_weights` f32 | `out_f32` f32 `[m_rows, d_dim]` | `m_rows`, `d_dim`, `total_assign` |
| `wave2_ds41_grouped_woa` | `o_heads` bf16 `[m_rows, og, group_in]`, `wo_a` bf16 `[og, ol, group_in]` | `o_lora` bf16 `[m_rows, og, ol]` | `m_rows`, `og`, `ol`, `group_in` |
| `wave2_moe_weighted_gather_reduce` | `moe_down_out` bf16 `[total_assign, d_dim]`, `tok_sorted_slots` u32, `tok_route_weights` f32 | `out_bf16` bf16 `[m_rows, d_dim]` | `m_rows`, `d_dim`, `top_k`, `total_assign` |

Sizes are the minimum element counts that the validators in `packages/groups/fusion/src/wave2b_ops.zig` (`validate.q4MoeTopkCsrPack`, `validate.ds41MoeRouterCsr`, `validate.ds41WeightedScatterAdd`, `validate.ds41GroupedWoa`, `validate.moeWeightedGatherReduce`) pass to `checkTensor`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | Loader `apply(ctx) -> float`. For `kMoeOp = 0` it must declare `enum { kRouterMode = 0 or 1 }`; `kMoeOp = 2` reads both heads and weights (`warp_idx` 0 or 1 selects). | Nodes and graphs: `packages/groups/fusion/src/wave2b_graphs.zig` (family 5). Encoders and CPU reference: `wave2b_ops.zig` (`pub fn Dispatcher(comptime fusion_gen: type) type`). Header list: `packages/groups/fusion/units.zig`. |
| `store` | Epilogue `apply(v, ctx)`. It must declare `enum { kMoeOp = 0..3 }`, which picks the dispatch body. `tee_store` (op 0) writes two output arrays. | Same files. |

## Dispatch

| `kMoeOp` | Grid | Threadgroup | smem | Encoder (`wave2b_ops.zig`) |
|---|---|---|---|---|
| 0 router + CSR | `(1, 1, 1)` | `(1, 1, 1)` | 8704 bytes | `encodeQ4MoeTopkCsrPack`, `encodeDs41MoeRouterCsr` |
| 1 scatter-add | `(ceilDivPos(d_dim, 256), m_rows, 1)` | `(256, 1, 1)` | 0 | `encodeDs41WeightedScatterAdd` |
| 2 grouped W_o A | `(ol, og, m_rows)` | `(32, 1, 1)` | 0 | `encodeDs41GroupedWoa` |
| 3 gather-reduce | `(ceilDivPos(d_dim, 256), m_rows, 1)` | `(256, 1, 1)` | 0 | `encodeMoeWeightedGatherReduce` |

The grids and threadgroups are the encoders' `enc.launchThreadgroups` arguments; the kernel does not check them.

- Op 0 (`MoeRouterScatterDispatch<0u>::run`) computes `tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID()` and returns when `tid != 0u`, so one thread does all the work. Its 8704-byte shared buffer is split as `counts[512]` u32, `write_pos[512]` u32 (bytes 0 to 4095), `probs[512]` f32, `sels[512]` f32 (bytes 4096 to 8191), `used[512]` u8 (from byte 8192). The core takes it through the `smem` overload `run(b, p, smem)`.
- Op 1 and op 3 map one thread per `(m, d)` with `d = QS_BLOCK_IDX_X() * 256u + tid` and `m = QS_BLOCK_IDX_Y()`. The 256 is hard-coded, so the threadgroup width must be 256. Runtime check: `if (d >= d_dim || m >= m_rows) return;` (op 3 uses `h` for `d`).
- Op 2 is one 32-lane warp per `(l_idx, g, m) = (QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y(), QS_BLOCK_IDX_Z())`. Runtime checks: `if (l_idx >= ol || g >= og || m >= m_rows) return;` and `if (lane >= 32u) return;`. It reduces `group_in` with `qs_simd32_sum_precise`; lane 0 stores.
- No function constant or template argument; the mode is the compile-time constants `kMoeOp` and `kRouterMode`. Uses `QS_METAL_MIN_ATTRS`. Tag `qwen4`, `fast_lossless`, Metal only; tests call `requireNax`.

## Exactness

- Math mode `mlx_safe` (`qwen4` tag).
- Router scoring (mode 1) reads two parameters; `encodeDs41MoeRouterCsr` sets both from its one `scoring_func` argument (`.scoring_func = scoring_func`, `.scoring_mode = scoring_func`). In `MoeRouterScorePolicy<1u>::score_token`, `p.qs__op_scoring_func == 1u` applies softmax over the row (with a max subtraction); otherwise the core takes the `k_idx = 0` value from the hook as the probability directly. In `Wave2Ds41MoeScoreHook`, `p.qs__op_scoring_mode` picks the `k_idx = 0` value: 0 sigmoid `1 / (1 + exp(-x))`, 1 the raw logit `x`, any other value (2) exact `sqrt(softplus(z))` using a `2 * atanh(y / (2 + y))` series for `y < 0.25`. In both branches the selection score is `sels[e] = probs[e] + hook(k_idx = 1)`, and the hook returns `router_bias[col_idx]` at `k_idx != 0` when `has_bias != 0u`, else 0.
- Optional DeepSeek group-top-K, in `MoeRouterScorePolicy<1u>::score_token`: it runs only when `n_group > 1u && n_group <= 64u && topk_group < n_group && (E % n_group) == 0u`. The group score is the sum of the two best `sels` in the group (`(gsize >= 2u) ? (top1 + top2) : top1`), and the groups not in the top `topk_group` get `neg_inf` in `sels`.
- `norm_topk_prob` divides the weight by `w_sum + 1e-20f`; the result is multiplied by `routed_scaling_factor`. `w_sum` sums the chosen `probs`, counting a NaN as 0; a NaN `probs` becomes 0 in `route_weight`, and a NaN score is skipped in selection. Top-K ties pick the lowest expert index.
- Mode 0 router: raw `probs` as selection score and weight, `inv_sum = 1 / w_sum` or `1 / K` when `w_sum <= 0`.
- Op 1 and op 3 accumulate with `qs_fma` in the exact order of `scatter_indices` / rank `ki = 0..top_k-1`; no atomics. Op 2 sums in `qs_simd32_sum_precise` butterfly order.
- GPU tests: CSR index buffers and grouped `o_lora` are bit-exact (`expectEqual`); weights are compared with `expectNear` `(1e-6, 1e-6)` (Q4) and `(1e-6, 1e-5)` (DS41); scatter `out_f32` and gather `out_bf16` bit-exact, with 20/20 repeat runs bit-identical for gather-reduce.

## Tests

- `gpu: wave2 family5 MoeRouterScatterCore parity (5 KGDAG graphs + 20/20 zero-atomic determinism)` in `src/gpu_tests/fusion_wave2b.zig`.
- `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` in `src/gpu_tests/fusion_wave2b.zig`.
- `fusion Wave 2B: all 23 remaining KGDAG model-op graphs validate on Metal (50 Wave 2 graphs)` and `fusion Wave 2B: CPU reference oracle self-checks (MLA pack/unpack roundtrip, RoPE norm preservation, CSR invariants)` in `packages/groups/fusion/src/root.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` (checks that `wave2_moe_weighted_gather_reduce` hits its precompiled entry).

## Limits

- Router validators (runtime, `error.InvalidShape`): `validate.q4MoeTopkCsrPack` and `validate.ds41MoeRouterCsr` refuse `m_rows == 0 or num_experts == 0 or num_experts > MOE_MAX_EXPERTS or top_k == 0 or top_k > MOE_MAX_TOP_K or top_k > num_experts`, with `MOE_MAX_EXPERTS = 512` and `MOE_MAX_TOP_K = 16`. `validate.ds41MoeRouterCsr` also refuses `scoring_func > 2 or !std.math.isFinite(routed_scaling_factor)`, and when `n_group > 0` it refuses `n_group > MOE_MAX_GROUPS or (num_experts % n_group) != 0 or topk_group == 0 or topk_group > n_group` (`MOE_MAX_GROUPS = 64`).
- Inside the kernel, op 0 returns without writing when `E == 0u || E > 512u || K == 0u || K > 16u || K > E`. It does not check `m_rows`. The group-top-K mask is skipped (not refused) unless its condition above holds, so `n_group == 1` or `topk_group == n_group` keeps all experts.
- Op 0's `tok_sorted_slots` writes `pos` at `[tok * K + k]`; `id_indices` is filled with `0..M * K - 1`.
- Op 1 uses `scatter_indices[a] == m` to pick assignments over all `a < total_assign`. `validate.ds41WeightedScatterAdd` refuses `m_rows == 0 or d_dim == 0 or total_assign == 0`.
- Op 3 skips a slot when `slot >= total_assign` (runtime check `if (slot < total_assign)`). `validate.moeWeightedGatherReduce` refuses `m_rows == 0 or d_dim == 0 or top_k == 0 or total_assign == 0`. `validate.ds41GroupedWoa` refuses `m_rows == 0 or og == 0 or ol == 0 or group_in == 0`.
- Every validator also passes each tensor through `checkTensor`, which refuses a wrong dtype, a non-row-contiguous layout and too few elements, and uses checked multiplies that refuse overflow.
- No runtime path calls these graphs today; only the GPU tests do.
