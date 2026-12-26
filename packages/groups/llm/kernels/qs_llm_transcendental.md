# qs_llm_transcendental.qk.hpp

Nine Metal kernels for steps of a language model that need functions such as `exp`, `sin`, `tanh` or a square root:

- `qs_llm_fused_gate_up_bf16` applies SwiGLU or GeGLU to a gate and an up projection.
- `qs_llm_moe_route_topk_bf16` and `qs_llm_moe_route_topk_bf16_out_bf16` pick the experts of each token and their weights.
- `qs_llm_rope_paged_kv_bf16` normalizes queries and keys, rotates them by their position (RoPE), and writes keys and values into the pages of the cache.
- `qs_llm_rope_positions_bf16` and `qs_llm_rope_positions_f32` apply RoPE with one position per token.
- `qs_llm_paged_gqa_attn_bf16` computes attention over a cache in pages.
- `qs_llm_dense_gqa_attn_bf16` computes attention over keys and values in one piece.
- `qs_llm_rmsnorm_residual_bf16` adds a residual and applies RMSNorm.

## Graph

Not built from the KGDAG. Each kernel stands alone.

```mermaid
flowchart LR
  gated["Step.gated"] --> gu["qs_llm_fused_gate_up_bf16"]
  topk["Step.topK"] --> rt["qs_llm_moe_route_topk_bf16"]
  route["ext.llm.moeRouteTopK<br/>with BF16 weights"] --> rtb["qs_llm_moe_route_topk_bf16_out_bf16"]
  ropepos["Step.ropePositions"] --> rp["qs_llm_rope_positions_*"]
  attention["Step.attention<br/>with a window or a soft cap"] --> dg["qs_llm_dense_gqa_attn_bf16"]
  norm["Step.rmsNormResidual"] --> rr["qs_llm_rmsnorm_residual_bf16"]
  pool["KvPool"] --> rk["qs_llm_rope_paged_kv_bf16"]
  pool --> pg["qs_llm_paged_gqa_attn_bf16"]
```

## Inputs and outputs

Buffers are row-major without gaps, except where the table says strided.

| Kernel | Inputs | Outputs |
|---|---|---|
| `qs_llm_fused_gate_up_bf16` | `gate_up` bf16 `[M, 2*I]`: the gate, then the up projection | `out` bf16 `[M, I]` |
| `qs_llm_moe_route_topk_bf16` | `logits` bf16 `[M, E]`, optional `bias` f32 `[E]` | `out_ids` i32 `[M, K]`, `out_weights` f32 `[M, K]` |
| `qs_llm_moe_route_topk_bf16_out_bf16` | the same | `out_ids` i32 `[M, K]`, `out_weights` bf16 `[M, K]` |
| `qs_llm_rope_paged_kv_bf16` | `qkv` bf16 `[M, (HQ + 2*HKV)*D]`, optional `q_norm_w` and `k_norm_w` bf16 `[D]`, `positions` and `slot_mapping` i32 `[M]` | `q_out` bf16 `[M, HQ, D]`, `k_cache` and `v_cache` bf16 `[num_pages, page_size, HKV, D]` |
| `qs_llm_rope_positions_bf16`, `qs_llm_rope_positions_f32` | `x` strided, 2 to 4 dimensions, for example `[B, H, S, D]`; `positions` i32 `[B, S]` or `[S]` | `out`, the shape of `x`; it may be `x` itself |
| `qs_llm_paged_gqa_attn_bf16` | `Q` bf16 `[B, SQ, HQ, D]`, `k_cache` and `v_cache` as above, `block_tables` i32 `[B, max_pages]`, `seq_lens` i32 `[B]` | `O` bf16 `[B, SQ, HQ, D]` |
| `qs_llm_dense_gqa_attn_bf16` | `Q` bf16 `[B, HQ, SQ, D]`, `K` and `V` bf16 `[B, HKV, SK, D]`, strided | `O` bf16 `[B, HQ, SQ, D]` |
| `qs_llm_rmsnorm_residual_bf16` | `x` and `residual` bf16 `[M, H]`, optional `w` bf16 `[H]` | `x_out` (it may be `x` itself) and `normed`, bf16 `[M, H]` |

`packages/groups/llm/qs_llm_abi.zig` defines the parameter structs, and `packages/groups/llm/kernels/qs_llm_abi.h` is generated from it.

## Parts that can be swapped

None. `TRANSCENDENTAL_ENTRIES` in `packages/groups/llm/root.zig` lists the kernels.

## Dispatch

| Kernel | Zig function | Grid | Threadgroup |
|---|---|---|---|
| `qs_llm_fused_gate_up_bf16` | `dispatchFusedGateUpImpl` | `(I, M)` threads | `min(I, 256)` |
| `qs_llm_moe_route_topk_*` | `dispatchMoeRouteTopKMetal` | `M` threadgroups | 32 |
| `qs_llm_rope_paged_kv_bf16` | `dispatchRopePagedAppend` | `(HQ + HKV, M)` threadgroups | 32 |
| `qs_llm_rope_positions_*` | `dispatchRopePositionsMetal` | `(dims/2 + D - dims, S, B*H)` threads | `x = min(dims/2 + D - dims, 64)`, `y = min(S, 256 / x)` |
| `qs_llm_paged_gqa_attn_bf16` | `dispatchPagedGqaAttention` | `(SQ, HQ, B)` threadgroups | 32 |
| `qs_llm_dense_gqa_attn_bf16` | `dispatchDenseGqaAttnMetal` | `(SQ, HQ, B)` threadgroups | 32 |
| `qs_llm_rmsnorm_residual_bf16` | `dispatchRmsNormResidualMetal` | `M` threadgroups | 256 |

- `dispatchRopePagedAppend` and `dispatchPagedGqaAttention` are in `src/kv/kernels.zig`, and `packages/quickllm/src/kv_pool.zig` calls them. The others are in `src/ext/llm.zig`.
- With fusion on, `Step.rmsNorm` right after `Step.add` also runs `qs_llm_rmsnorm_residual_bf16`.
- The router uses threadgroup memory for 512 floats and 16 ids, `qs_llm_rope_paged_kv_bf16` for 256 floats, and `qs_llm_rmsnorm_residual_bf16` for 8 floats. The others use none.
- The unit declares `metal` only. `dispatchFusedGateUpImpl` also has a route for CUDA, with its own source in `src/cuda/fused_gate_up.cu`.

## Exactness

- Math mode: `mlx_safe`.
- Router: `qs_llm_moe_route_topk_bf16` turns the logits into probabilities with softmax or a sigmoid. It ranks by probability plus `bias`. The returned weight does not contain the bias. The BF16 version ranks by logit plus `bias`, always uses softmax, and rounds each weight to BF16.
- Router, both versions: a tie goes to the expert with the lowest index. `route_scale` multiplies the weights.
- Router with `renorm`: the weights are also divided by their sum, if the sum is above 0. The F32 version divides `route_scale` by the sum first and multiplies each weight by the result. The BF16 version rounds the sum to BF16 after every addition, divides each weight by it, and then multiplies by `route_scale`.
- RoPE: sine and cosine come from `packages/groups/common/include/qs_rope_math.h`, which calculates with pairs of floats. Only the first `dims` values of a head are rotated (`rope_dims` in the cache kernel). The others pass through.
- Attention: softmax runs in fp32, one key after the other. With `softcap > 0`, a score becomes `softcap * tanh(score / softcap)`.
- `qs_llm_rmsnorm_residual_bf16` rounds the sum to BF16 first and normalizes the rounded values.

## Limits

- `moeRouteTopKDims` refuses more than 512 experts, and `K` of 0, above 16 or above the number of experts. It also refuses a sigmoid together with BF16 weights.
- The head size `D` is at most 256 in both attention kernels and in `qs_llm_rope_paged_kv_bf16`.
- `denseGqaAttnDims` refuses a window without a causal mask when there is more than one query. It also refuses negative strides, and a last stride of `K` or `V` other than 1.
- `pagedGqaAttnDims` refuses an `HQ` that is not a multiple of `HKV`.
- `qs_llm_paged_gqa_attn_bf16` writes zeros for a sequence with `seq_lens` of 0 or less. It skips a page whose number is negative or too high.
- `ropePagedKvDims` refuses an odd number of rotated dimensions, more of them than `D`, and only one of the two norm weights.
- `qs_llm_rope_paged_kv_bf16` skips keys and values whose `slot_mapping` entry is negative or past the last slot. The queries are still written.
- `ropePositionsDims` refuses an odd number of rotated dimensions, more of them than `D`, negative strides, and `positions` with another shape than the table shows.
- The router, both attention kernels and `qs_llm_rope_paged_kv_bf16` expect SIMD groups of 32 threads.
- On CUDA, `dispatchFusedGateUpImpl` refuses more than 65,535 rows.
