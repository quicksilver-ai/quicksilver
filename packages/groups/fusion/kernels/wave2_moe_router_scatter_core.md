# wave2_moe_router_scatter_core

`wave2_moe_router_scatter_core.qkh.hpp` holds the `MoeRouterScatterCore` core, its compile-time scorer specialisations `MoeRouterScorePolicy<0|1>` and `MoeRouterScatterDispatch<0..3>`, and the 9 hooks that wire the five Wave 2B family-5 graphs. The core has four compile-time modes chosen by the store hook's `kMoeOp` constant: (0) single-threadgroup MoE top-K router with CSR counting-sort pack, (1) atomic-free weighted scatter-add, (2) one-warp grouped low-rank linear projection, and (3) atomic-free fixed-order weighted gather-reduce. The `in` hook additionally selects the router scoring mode through its `kRouterMode` constant.

## Graph

The five graphs in `packages/groups/fusion/src/wave2b_graphs.zig` (`makeF32Graph(..., MOE_*_CORE_CONTRACT, smem_bytes, in_node, store_node)`):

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

Sizes come from the validators in `packages/groups/fusion/src/wave2b_ops.zig` (`validate.q4MoeTopkCsrPack` ... `validate.moeWeightedGatherReduce`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | Loader `apply(ctx) -> float`. For `kMoeOp = 0` it must declare `enum { kRouterMode = 0 or 1 }`; `kMoeOp = 2` reads both heads and weights (`warp_idx` 0 or 1 selects). | Nodes and graphs: `packages/groups/fusion/src/wave2b_graphs.zig` (family 5). Encoders and CPU reference: `wave2b_ops.zig` (`Dispatcher(GraphId)`). Header list: `packages/groups/fusion/units.zig`. |
| `store` | Epilogue `apply(v, ctx)`. It must declare `enum { kMoeOp = 0..3 }`, which picks the dispatch body. `tee_store` (op 0) writes two output arrays. | Same files. |

## Dispatch

| `kMoeOp` | Grid | Threadgroup | smem | Encoder (`wave2b_ops.zig`) |
|---|---|---|---|---|
| 0 router + CSR | `(1, 1, 1)` | `(1, 1, 1)` | 8704 bytes | `encodeQ4MoeTopkCsrPack`, `encodeDs41MoeRouterCsr` |
| 1 scatter-add | `(ceil(d_dim / 256), m_rows, 1)` | `(256, 1, 1)` | 0 | `encodeDs41WeightedScatterAdd` |
| 2 grouped W_o A | `(ol, og, m_rows)` | `(32, 1, 1)` | 0 | `encodeDs41GroupedWoa` |
| 3 gather-reduce | `(ceil(d_dim / 256), m_rows, 1)` | `(256, 1, 1)` | 0 | `encodeMoeWeightedGatherReduce` |

- Op 0 runs on thread 0 of threadgroup 0 only (`tid != 0` returns). Its 8704-byte shared buffer is split as `counts[512]` u32, `write_pos[512]` u32 (4096 bytes), `probs[512]` f32, `sels[512]` f32 (4096 bytes), `used[512]` u8 (512 bytes). The core takes it through the `smem` overload `run(b, p, smem)`.
- Op 1 and op 3 map one thread per `(m, d)`; `tid = warp_id * 32 + lane_id` on Metal.
- Op 2 is one 32-lane warp per `(g, l_idx, m)`, reducing `group_in` with `qs_simd32_sum_precise`; lane 0 stores.
- No function constant or template argument; the mode is the compile-time constants `kMoeOp` and `kRouterMode`. Uses `QS_METAL_MIN_ATTRS`. Tag `qwen4`, `fast_lossless`, Metal only; tests call `requireNax`.

## Exactness

- Math mode `mlx_safe` (`qwen4` tag).
- Router scoring (mode 1) has two separate parameters. The core parameter `p.qs__op_scoring_func` applies softmax over the row when it is 1 (`qkh.hpp:69-91`, with a max subtraction); otherwise the core takes the `k_idx = 0` value from the hook as the probability directly (`:93-101`). The hook parameter `p.qs__op_scoring_mode` in `Wave2Ds41MoeScoreHook` picks the `k_idx = 0` value (`:497-510`): 0 sigmoid `1 / (1 + exp(-x))`, 1 the raw logit `x`, other bytes (2) exact `sqrt(softplus(z))` using a `2 * atanh(y / (2 + y))` series for `y < 0.25`. For softmax (`scoring_func == 1`) the hook returns the bias at `k_idx = 1` and the core adds it to the probability for the selection score (`:90`). In general the selection score is `probs[e] + hook(k_idx = 1)`, which is the bias when `has_bias != 0`, else 0.
- Optional DeepSeek group-top-K: when `n_group > 1`, `n_group <= 64`, `topk_group < n_group` and `E % n_group == 0`, the group score is the sum of the two best `sels` in the group (one if `gsize == 1`), and the groups not in the top `topk_group` get `neg_inf` in `sels` (`:104-156`).
- `norm_topk_prob` divides the weight by `w_sum + 1e-20f`; the result is multiplied by `routed_scaling_factor`. `w_sum` sums the chosen `probs`, counting a NaN as 0; a NaN `probs` becomes 0 in `route_weight`, and a NaN score is skipped in selection. Top-K ties pick the lowest expert index.
- Mode 0 router: raw `probs` as selection score and weight, `inv_sum = 1 / w_sum` or `1 / K` when `w_sum <= 0`.
- Op 1 and op 3 accumulate with `qs_fma` in the exact order of `scatter_indices` / rank `ki = 0..top_k-1`; no atomics. Op 2 sums in `qs_simd32_sum_precise` butterfly order.
- GPU tests: CSR index buffers and grouped `o_lora` are bit-exact (`expectEqual`); weights are compared with `expectNear` `(1e-6, 1e-6)` (Q4) and `(1e-6, 1e-5)` (DS41); scatter `out_f32` and gather `out_bf16` bit-exact, with 20/20 repeat runs bit-identical for gather-reduce.

## Tests

- `gpu: wave2 family5 MoeRouterScatterCore parity (5 KGDAG graphs + 20/20 zero-atomic determinism)` in `src/gpu_tests/fusion_wave2b.zig`.
- `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` in `src/gpu_tests/fusion_wave2b.zig`.
- `fusion Wave 2B: all 23 remaining KGDAG model-op graphs validate on Metal (50 Wave 2 graphs)` and `fusion Wave 2B: CPU reference oracle self-checks (MLA pack/unpack roundtrip, RoPE norm preservation, CSR invariants)` in `packages/groups/fusion/src/root.zig`.
- `metal_units production getters hit precompiled metallibs under default and mlx math orders (A1)` in `src/gpu_tests/kernels.zig` (`wave2_moe_weighted_gather_reduce`).

## Limits

- Router modes: `E <= 512`, `K <= 16`, `K <= E`, `m_rows >= 1`; DS41 also needs `n_group <= 64`, `E % n_group == 0`, `topk_group <= n_group`. Inside the kernel, out-of-range `E`, `K`, `n_group <= 64` or `E % n_group != 0` silently returns or skips the group-top-K mask; the validator refuses these first.
- Op 0's `tok_sorted_slots` writes `pos` at `[tok * K + k]`; `id_indices` is filled with `0..m_rows*K-1`.
- Op 1 uses `scatter_indices[a] == m` to pick assignments; `total_assign` must equal `m_rows * top_k`.
- No runtime path calls these graphs today; only the GPU tests do.
