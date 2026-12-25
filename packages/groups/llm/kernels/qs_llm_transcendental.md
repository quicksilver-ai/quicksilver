# qs_llm_transcendental.qk.hpp

Portable C++14 `qs.llm` kernels for the transcendental and attention steps: fused gate+up SwiGLU/GeGLU, the deterministic MoE top-K router (f32 or bf16 output weights), fused QK-RMSNorm + RoPE + paged KV append, per-token-position RoPE, paged GQA flash attention, dense GQA attention and fused add-residual RMSNorm. It includes `qs_kernel.h` and `qs_rope_math.h` and is declared `metal`-only. It compiles in `mlx_safe` mode.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_llm_transcendental<br/>TRANSCENDENTAL_MSL, mlx_safe, metal only"] --> gu["qs_llm_fused_gate_up_bf16<br/>gate_up [M, 2I] -> [M, I]"]
  unit --> rt["qs_llm_moe_route_topk_bf16 / _out_bf16<br/>logits [M,E] -> ids i32, weights"]
  unit --> rk["qs_llm_rope_paged_kv_bf16<br/>QK-norm + RoPE + paged KV append"]
  unit --> rp["qs_llm_rope_positions_bf16 / _f32<br/>explicit positions [B,S]"]
  unit --> pg["qs_llm_paged_gqa_attn_bf16<br/>paged K/V"]
  unit --> dg["qs_llm_dense_gqa_attn_bf16<br/>strided K/V"]
  unit --> rr["qs_llm_rmsnorm_residual_bf16<br/>x+residual, RMSNorm"]
```

`As a KGDAG`: the SwiGLU/GeGLU step is the `store` slot of a matmul core (`nax_bf16` already has such a store hook, `NaxBf16SiluStore`). A `MatmulCore` with a plain activation loader in `act`, a dense or quantized loader in `weight`, and that SiLU/GeGLU store in `store` is the natural form of `qs_llm_fused_gate_up_bf16`. The router and `rmsnorm_residual` fit `MapCore`; attention does not fit any of the four core kinds. No fusion graph names these entries today.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: MapCore for fused_gate_up"]
    in["in slot<br/>gate + up loader (gate_up[m, 0..2I])"]
    core["MapCore<br/>one element per thread"]
    st["store slot<br/>qs_silu_mul_mlx_bf16(silu) / qs_geglu_mlx_bf16(geglu)"]
    in --> core
    core --> st
  end
  subgraph AG2["as a KGDAG: MapCore for rmsnorm_residual / moe_route_topk"]
    in2["in slot<br/>x + residual, or logits (+ bias)"]
    core2["MapCore"]
    st2["store slot<br/>x_out + normed, or ids + weights"]
    in2 --> core2
    core2 --> st2
  end
```

## Inputs and outputs

| Kernel | Inputs | Outputs |
|---|---|---|
| `qs_llm_fused_gate_up_bf16` | `gate_up` bf16 `[M, 2*I]` (split `[gate | up]`) | `out` bf16 `[M, I]` |
| `qs_llm_moe_route_topk_bf16` | `logits` bf16 `[M, E]`, `bias` f32 `[E]` | `out_ids` i32 `[M, K]`, `out_weights` f32 `[M, K]` |
| `qs_llm_moe_route_topk_bf16_out_bf16` | same | `out_ids` i32 `[M, K]`, `out_weights` bf16 `[M, K]` |
| `qs_llm_rope_paged_kv_bf16` | `qkv` bf16 `[M, (HQ + 2*HKV)*D]`, `q_norm_w`, `k_norm_w` bf16 `[D]`, `positions` i32 `[M]`, `slot_mapping` i32 `[M]` | `q_out` bf16 `[M, HQ, D]`, `k_cache`/`v_cache` bf16 `[num_pages, page_size, HKV, D]` |
| `qs_llm_rope_positions_bf16` / `_f32` | `x` `[B, H, S, D]` strided (strides `x_sb`, `x_sh`, `x_ss`), `positions` i32 `[B, S]` (or `[S]` when `pos_sb == 0`) | `out` `[B, H, S, D]` contiguous |
| `qs_llm_rmsnorm_residual_bf16` | `x`, `residual` bf16 `[M, H]`, `w` bf16 `[H]` (used when `has_weight != 0`) | `x_out` bf16 `[M, H]`, `normed` bf16 `[M, H]` |
| `qs_llm_paged_gqa_attn_bf16` | `Q` bf16 `[B, SQ, HQ, D]`, `k_cache`/`v_cache` bf16 `[num_pages, page_size, HKV, D]`, `block_tables` i32 `[B, max_pages]`, `seq_lens` i32 `[B]` | `O` bf16 `[B, SQ, HQ, D]` |
| `qs_llm_dense_gqa_attn_bf16` | `Q` bf16 `[B, HQ, SQ, D]`, `K`/`V` bf16 `[B, HKV, SK, D]` with strides `k_sb/k_sh/k_ss` and `v_sb/v_sh/v_ss` | `O` bf16 `[B, HQ, SQ, D]` |

Params structs with static size checks; Zig mirrors in `packages/groups/llm/root.zig`: `QsGateUpParams {M, I, mode, _pad}` (16 B), `QsMoeRouteParams {M, E, K, use_sigmoid, has_bias, renorm, route_scale, _pad}` (32 B), `QsRopeKvParams` (48 B), `QsRopePositionsParams` (96 B), `QsPagedAttnParams` (48 B), `QsDenseAttnParams` (96 B), `QsRmsResParams {M, H, eps, has_weight}` (16 B).

## Parts that can be swapped

None inside the file. The shapes that a future graph would put in slots have fusion predecessors: `fusion/x1_x5_extensions.qkh.hpp` has `GroupedWeightedCombineBf16` (combine, matches `qs_llm_combine_bf16`) and `nax_bf16/nax_bf16_epilogues.qkh.hpp` has `NaxBf16SiluStore`. The list of fusion nodes is in `packages/groups/nax_bf16/src/graphs.zig` and `packages/groups/fusion/src/graphs.zig`.

## Dispatch

| Kernel | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_llm_fused_gate_up_bf16` | `(I, M, 1)` threads, `tg_x = min(I, 256)` | 1-D | none |
| `qs_llm_moe_route_topk_bf16` / `_out_bf16` | `(M, 1, 1)` threadgroups, `(32, 1, 1)` | 1 simdgroup | `probs`/`rk` float[512] + `sel_ids` i32[16] |
| `qs_llm_rope_paged_kv_bf16` | `(HQ + HKV, M, 1)` threadgroups, `(32, 1, 1)` | 1 simdgroup | `buf` float[256] |
| `qs_llm_rope_positions_bf16` / `_f32` | `(total_work, S, B*H)` threads, `tg_x = min(total_work, 64)`, `tg_y = min(S, 256/tg_x)` | 1-D | none |
| `qs_llm_rmsnorm_residual_bf16` | `(M, 1, 1)` threadgroups, `(256, 1, 1)` | 8 simdgroups | `sg_sums` float[8] |
| `qs_llm_paged_gqa_attn_bf16` | `(SQ, HQ, B)` threadgroups, `(32, 1, 1)` | 1 simdgroup | none (registers `q_reg`/`acc[8]`) |
| `qs_llm_dense_gqa_attn_bf16` | `(SQ, HQ, B)` threadgroups, `(32, 1, 1)` | 1 simdgroup | none (registers `q_reg`/`acc[8]`) |

- Backends: unit `kg_llm_transcendental` declares `backends = metal`, `modes = mlx_safe`, `metal_std = metal3_2`. `groupLlmTranscendentalBundle` also sets `cuda_source` for `qs_llm_fused_gate_up_bf16` from `src/cuda/fused_gate_up.cu`; CUDA is the only other route started by `src/ext/llm.zig` (`fusedGateUpRoute`), and `M > 65535` is refused there.
- Zig dispatch: `dispatchRmsNormResidualMetal`, `dispatchFusedGateUpImpl`, `dispatchMoeRouteTopKMetal`, `dispatchRopePositionsMetal`, `dispatchDenseGqaAttnMetal` in `src/ext/llm.zig`; `dispatchRopePagedAppend`, `dispatchPagedGqaAttention` in `src/kv/kernels.zig`. Max head dim is `QS_LLM_MAX_HEAD_DIM = 256`.

## Exactness

- Math mode: `mlx_safe` from `packages/groups/llm/backends.tsv` (`TRANSCENDENTAL_MATH_MODE`). `MTLMathModeSafe` with FP contraction on, no source defines.
- `fused_gate_up`: `mode == 0` is `qs_silu_mul_mlx_bf16(g, u)` and `mode != 0` is `qs_geglu_mlx_bf16(g, u)` (the MLX per-op BF16 chain in `qs_kernel.h`, each op rounded to BF16).
- `moe_route_topk`: sigmoid path uses `qs_sigmoid_mlx_f32`; softmax path subtracts the serial max and uses `qs_exp_f32`; top-K picks with `qs_topk_simd32_pick_min_idx` and a `used_mask` (strict lowest index on ties); renorm divides by the f32 sum of the K weights. `_out_bf16` matches the MLX 4-wide virtual-thread softmax reduction tree and rounds each weight to BF16 before the renorm sum.
- `rope_paged_kv`, `rope_positions`: `qs_rope_df_rotate_pair` and `qs_rope_df_to_nbf16` from `qs_rope_math.h` (double-float IEEE-754 trig, no hardware `exp2`/`sin`/`cos`, one BF16 rounding); pass-through for `d >= dims`.
- `rmsnorm_residual`: `vec8` path when `H % 8 == 0` and pointers are 16-byte aligned; `qs_simd_sum_fast` per simdgroup, then `tid == 0` sums the 8 slots and stores `qs_rsqrt_f32(total / H + eps)`; the per-simdgroup reduction and per-H tree match unfused `add` + `rmsNorm` 0-ULP. The scalar fallback rounds the sum to BF16 with `qs_f32_to_nbf16`.
- `paged_gqa_attn`, `dense_gqa_attn`: online softmax in fp32 with `qs_fma`, `qs_simd_sum_fast`, `qs_exp_f32`, optional softcap `softcap * qs_tanh_f32(clamp(dot / softcap, -15, 15))`; `seq_len <= 0` zeroes the output in the paged form; `max_k = min(SK, causal_offset + sq + 1)` when causal; `window_size > 0` sets `min_k = max_k - window_size`.
- GPU tests require 0-ULP equality against `llm_ref`.

## Tests

- `gpu: quickgroup-llm Slice 2 single-owner parity (fusedSwiglu, fusedGeglu, moeRouteTopK)`, `gpu: quickgroup-llm Slice 3 single-owner parity (ropePagedKvAppend, ropePositions bf16/f32)` and `gpu: quickgroup-llm Slice 4 single-owner parity (rmsNormResidual, pagedGqaAttention, denseGqaAttention)` in `src/gpu_tests/llm_native.zig`.
- `gpu: #1123 qs_llm_rope_paged_kv_bf16 exact 0-ULP parity vs f64 llm_ref` and `gpu: #1123 qs_rope_math.h bf16 sin/cos exact 0-ULP across all 65,536 patterns (precise & fast)` in the same file.
- `gpu: L1.3 rmsNormResidual and fusedGeglu parity vs llm_ref`, `gpu: L1.3 moeRouteTopK parity vs llm_ref (sigmoid+bias, renorm=false, tie-break, bf16 out)`, `gpu: L1.3 ropePagedKvAppend and pagedGqaAttention parity vs llm_ref`, `gpu: L1.4 ext.llm fusedSwiglu and fusedGateUp parity vs llm_ref`, `gpu: L1.4 qs.llm.Step.rope parity vs llm_ref (bf16/f32, neox/traditional, partial dims)` in `src/gpu_tests/llm_ext.zig`.
- `gpu: llm Layer 1 explicit fusion and Layer 2 step-recording auto-fusion bit-exact vs unfused add+rmsNorm` in `src/gpu_tests/llm_native.zig`.
- Host CPU references for every kernel in `packages/groups/llm/test/conformance_tests.zig`.
- `quickgroup-llm` static-unit check and `metal_units` precompiled check in `src/gpu_tests/kernels.zig`.

## Limits

- Metal only: `backends = metal`; even `qs_llm_fused_gate_up_bf16` has only the CUDA `.cu` source declared in `src/ext/llm.zig`, and the other entries refuse CUDA/HIP.
- Head dim `D <= QS_LLM_MAX_HEAD_DIM` (256); `q_reg`/`acc` are sized `256 / 32 = 8`.
- `paged_gqa_attn` and `dense_gqa_attn` use 32-lane simdgroup intrinsics (`QS_HW_LANE_ID`, `qs_simd_sum_fast`) and one simdgroup per (sq, hq, b).
- `rope_paged_kv` loads `D` dims into `buf[256]`; `D` must be at most 256, `rope_dims` even and at most `D`.
- `moe_route_topk` allocates `probs`/`rk[512]` and `mine[16]`, so `E <= 512` and `K <= 16`. It uses one simdgroup per token.
- `rmsnorm_residual` `vec8` path requires `H <= 256 * 8` for the single-pass branch and otherwise loops `v = tid; v < H/8; v += 256`; the scalar path handles other shapes.
- No runtime path selects these as KGDAG graph nodes; they are dispatched directly from `src/ext/llm.zig` and `src/kv/kernels.zig`.
