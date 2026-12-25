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

Params structs (defined in `packages/groups/llm/qs_llm_abi.zig`, which generates `kernels/qs_llm_abi.h`): `QsGateUpParams {M, I, mode, _pad}` (16 B), `QsMoeRouteParams {M, E, K, use_sigmoid, has_bias, renorm, route_scale, _pad}` (32 B), `QsRopeKvParams` (48 B), `QsRopePositionsParams` (96 B), `QsPagedAttnParams` (48 B), `QsDenseAttnParams` (96 B), `QsRmsResParams {M, H, eps, has_weight}` (16 B).

## Parts that can be swapped

None inside the file. The shapes that a future graph would put in slots have fusion predecessors: `packages/groups/fusion/kernels/x1_x5_extensions.qkh.hpp` has `GroupedWeightedCombineBf16` (combine, matches `qs_llm_combine_bf16`) and `packages/groups/nax_bf16/kernels/nax_bf16_epilogues.qkh.hpp` has `NaxBf16SiluStore`. The list of fusion nodes is in `packages/groups/nax_bf16/src/graphs.zig` and `packages/groups/fusion/src/graphs.zig`.

## Dispatch

| Kernel | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_llm_fused_gate_up_bf16` | `launchThreads` `.{ v.dims.I, v.dims.M, 1 }` | `.{ @min(v.dims.I, 256), 1, 1 }` | none |
| `qs_llm_moe_route_topk_bf16` / `_out_bf16` | `.{ v.dims.M, 1, 1 }` threadgroups | `.{ 32, 1, 1 }` (1 simdgroup) | `QS_SHARED(float, probs, 512)` (or `rk` in `_out_bf16`) + `QS_SHARED(qs_i32, sel_ids, 16)` |
| `qs_llm_rope_paged_kv_bf16` | `.{ v.dims.total_qk_heads, v.dims.M, 1 }` threadgroups (`HQ + HKV` heads) | `.{ 32, 1, 1 }` (1 simdgroup) | `QS_SHARED(float, buf, QS_LLM_MAX_HEAD_DIM)` |
| `qs_llm_rope_positions_bf16` / `_f32` | `launchThreads` `.{ v.dims.total_work, v.dims.S, v.dims.total_bh }` | `tg_x = @min(v.dims.total_work, 64)`, `tg_y = @min(v.dims.S, 256 / tg_x)` | none |
| `qs_llm_rmsnorm_residual_bf16` | `.{ v.dims.M, 1, 1 }` threadgroups | `.{ kg_llm.TG_WIDTH, 1, 1 }` (256 threads, 8 simdgroups) | `QS_SHARED(float, sg_sums, 8)` |
| `qs_llm_paged_gqa_attn_bf16` | `.{ v.dims.SQ, v.dims.HQ, v.dims.B }` threadgroups | `.{ 32, 1, 1 }` (1 simdgroup) | none (registers `q_reg`/`acc[QS_LLM_MAX_HEAD_DIM / 32u]`) |
| `qs_llm_dense_gqa_attn_bf16` | `.{ val.dims.SQ, val.dims.HQ, val.dims.B }` threadgroups | `.{ 32, 1, 1 }` (1 simdgroup) | none (registers `q_reg`/`acc[QS_LLM_MAX_HEAD_DIM / 32u]`) |

- `dispatchRopePositionsMetal` computes `total_work = (dims >> 1) + (D - dims)` in `ropePositionsDims`, and returns without a launch when `v.dims.B == 0 or v.dims.H == 0 or v.dims.S == 0 or v.dims.D == 0 or v.dims.total_work == 0`. `dispatchFusedGateUpImpl` returns without a launch when `v.dims.M == 0`.
- Backends: unit `kg_llm_transcendental` declares `backends = metal`, `modes = mlx_safe`, `metal_std = metal3_2`. `groupLlmTranscendentalBundle` also sets `cuda_source` for `qs_llm_fused_gate_up_bf16` from `src/cuda/fused_gate_up.cu`; `fusedGateUpRoute` maps `.cuda` to the CUDA route and `.hip, .rdna4_hsa` to `UnsupportedOperation`. On the CUDA route `dispatchFusedGateUpImpl` returns `UnsupportedOperation` at run time when `v.dims.M > 65535` or when either buffer has no `mtlBuf()`.
- Zig dispatch: `dispatchRmsNormResidualMetal`, `dispatchFusedGateUpImpl`, `dispatchMoeRouteTopKMetal`, `dispatchRopePositionsMetal`, `dispatchDenseGqaAttnMetal` in `src/ext/llm.zig`; `dispatchRopePagedAppend`, `dispatchPagedGqaAttention` in `src/kv/kernels.zig`. The kernel defines `#define QS_LLM_MAX_HEAD_DIM 256u` with the compile-time check `QS_STATIC_ASSERT((QS_LLM_MAX_HEAD_DIM % 32u) == 0u, "QS_LLM_MAX_HEAD_DIM must be a multiple of 32")`; the host side uses `kg_llm.MAX_HEAD_DIM`.

## Exactness

- Math mode: `mlx_safe`, from the `modes` line of the kernel's sidecar `qs_llm_transcendental.qk.hpp.unit`. The build (`scripts/metal_flatten.zig`) generates a table from the sidecars, and `packages/groups/llm/root.zig` reads the mode into `TRANSCENDENTAL_MATH_MODE`. `MTLMathModeSafe` with FP contraction on, no source defines.
- `fused_gate_up`: `mode == 0` is `qs_silu_mul_mlx_bf16(g, u)` and `mode != 0` is `qs_geglu_mlx_bf16(g, u)` (the MLX per-op BF16 chain in `qs_kernel.h`, each op rounded to BF16).
- `moe_route_topk`: sigmoid path uses `qs_sigmoid_mlx_f32`; softmax path subtracts the serial max and uses `qs_exp_f32`; top-K picks with `qs_topk_simd32_pick_min_idx` and a `used_mask` (strict lowest index on ties); renorm divides by the f32 sum of the K weights. `_out_bf16` matches the MLX 4-wide virtual-thread softmax reduction tree and rounds each weight to BF16 before the renorm sum.
- `rope_paged_kv`, `rope_positions`: `qs_rope_df_rotate_pair` and `qs_rope_df_to_nbf16` from `qs_rope_math.h` (double-float IEEE-754 trig, no hardware `exp2`/`sin`/`cos`, one BF16 rounding); pass-through for `d >= dims`.
- `rmsnorm_residual`: `vec8` path when `((p.H & 7u) == 0u)` and `xo`, `no` (and `w` when `has_weight != 0`) are 16-byte aligned; `qs_simd_sum_fast` per simdgroup, then `tid == 0` sums the 8 slots and stores `qs_rsqrt_f32(total / H + eps)`; the per-simdgroup reduction and per-H tree match unfused `add` + `rmsNorm` 0-ULP. The scalar fallback rounds the sum to BF16 with `qs_f32_to_nbf16`.
- `paged_gqa_attn`, `dense_gqa_attn`: online softmax in fp32 with `qs_fma`, `qs_simd_sum_fast`, `qs_exp_f32`, optional softcap `softcap * qs_tanh_f32(clamp(dot / softcap, -15, 15))`; `seq_lens[b] <= 0` zeroes the output in the paged form. Dense: `max_k = (p.is_causal != 0u) ? qs_min_u32(p.SK, q_pos + 1u) : p.SK` with `q_pos = p.causal_offset + sq`; paged: the same with `seq_len` for `SK` and `q_pos = (seq_len >= p.SQ) ? (seq_len - p.SQ + sq) : sq`. Both set `min_k = (p.window_size > 0u && max_k > p.window_size) ? (max_k - p.window_size) : 0u`.
- The GPU tests compare with the CPU reference in `src/llm_ref.zig`. They ask for equal bits for GeGLU, the router's ids and its BF16 weights, the `x_out` of `rmsnorm_residual`, and `rope_paged_kv` (the `#1123` test). They allow an error bound for SwiGLU, the router's float32 weights, the `normed` of `rmsnorm_residual`, `rope_positions` and both attention kernels.

## Tests

- `gpu: quickgroup-llm Slice 2 single-owner parity (fusedSwiglu, fusedGeglu, moeRouteTopK)`, `gpu: quickgroup-llm Slice 3 single-owner parity (ropePagedKvAppend, ropePositions bf16/f32)` and `gpu: quickgroup-llm Slice 4 single-owner parity (rmsNormResidual, pagedGqaAttention, denseGqaAttention)` in `src/gpu_tests/llm_native.zig`.
- `gpu: #1123 qs_llm_rope_paged_kv_bf16 exact 0-ULP parity vs f64 llm_ref` and `gpu: #1123 qs_rope_math.h bf16 sin/cos exact 0-ULP across all 65,536 patterns (precise & fast)` in the same file.
- `gpu: L1.3 rmsNormResidual and fusedGeglu parity vs llm_ref`, `gpu: L1.3 moeRouteTopK parity vs llm_ref (sigmoid+bias, renorm=false, tie-break, bf16 out)`, `gpu: L1.3 ropePagedKvAppend and pagedGqaAttention parity vs llm_ref`, `gpu: L1.4 ext.llm fusedSwiglu and fusedGateUp parity vs llm_ref`, `gpu: L1.4 qs.llm.Step.rope parity vs llm_ref (bf16/f32, neox/traditional, partial dims)` in `src/gpu_tests/llm_ext.zig`.
- `gpu: llm Layer 1 explicit fusion and Layer 2 step-recording auto-fusion bit-exact vs unfused add+rmsNorm` in `src/gpu_tests/llm_native.zig`.
- Host CPU reference tests in `packages/groups/llm/test/conformance_tests.zig`: `quickgroup-llm: host CPU reference rmsNormResidual (weighted, unweighted, in-place)`, `quickgroup-llm: host CPU reference gated (SwiGLU & GeGLU)`, `quickgroup-llm: host CPU reference moeRouteTopK (softmax, sigmoid+bias, bf16 weights)`, `quickgroup-llm: host CPU reference ropePagedKvAppend (partial RoPE, QK-norm, negative slot skip)` and `quickgroup-llm: host CPU reference pagedGqaAttention sanity (seq_len=0 zeroing and value range)`.
- `quickgroup-llm: static MSL units match assemblePortableMsl, export all portable entries, and match quickpack.yaml endpoints` in the same file, and `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`.

## Limits

- Metal only: `backends = metal`. Only `qs_llm_fused_gate_up_bf16` has a second route, the CUDA `.cu` source named in `groupLlmTranscendentalBundle`; the other dispatchers map non-Metal backends to `UnsupportedOperation`.
- Head dim: `q_reg` and `acc` are sized `QS_LLM_MAX_HEAD_DIM / 32u` (8). The host refuses larger heads at run time with `InvalidShape`: `denseGqaAttnDims` when `sd.HQ == 0 or sd.D == 0 or sd.D > kg_llm.MAX_HEAD_DIM`, `pagedGqaAttnDims` (`src/kv/kernels.zig`) when `D > kg_llm.MAX_HEAD_DIM or (HQ % HKV) != 0`.
- `denseGqaAttnDims` also refuses `!cfg.is_causal and cfg.window_size > 0 and sd.SQ > 1`, a non-finite `scale` or `softcap`, `softcap < 0.0`, `strides[3] != 1` on `k` or `v`, and negative `k`/`v` strides.
- `paged_gqa_attn` and `dense_gqa_attn` return when `sq >= p.SQ || hq >= p.HQ || b >= p.B`, use 32-lane simdgroup intrinsics (`QS_HW_LANE_ID`, `qs_simd_sum_fast`) and run one simdgroup per (sq, hq, b). `paged_gqa_attn` stops at `page_idx >= p.max_pages` and skips pages with `phys_page < 0 || (qs_u32)phys_page >= p.num_pages`.
- `rope_paged_kv` loads `D` dims into `buf[QS_LLM_MAX_HEAD_DIM]`. `ropePagedKvDims` (`src/kv/kernels.zig`) refuses at run time `cfg.hq == 0 or cfg.hkv == 0 or cfg.head_dim == 0 or cfg.head_dim > kg_llm.MAX_HEAD_DIM`, `cfg.rope_dims > cfg.head_dim or (cfg.rope_dims & 1) != 0`, a `slot_mapping` element count that differs from `positions`, and exactly one of `q_norm_w`/`k_norm_w`. The kernel skips K/V heads when `slot < 0 || (qs_u32)slot >= p.total_slots`.
- `rope_positions`: `ropePositionsDims` refuses at run time `cfg.dims > D or (cfg.dims & 1) != 0`, `x` with `strides[ndim - 1] != 1`, negative strides, a non-finite or non-positive `base`, and `positions` shapes other than `[S]` or `[B, S]`.
- `moe_route_topk` allocates `probs`/`rk[512]`, `sel_ids[16]`, a `float mine[16]` register array and a `qs_u16 used_mask`, so `E <= 512` and `K <= 16`. `moeRouteTopKDims` refuses at run time `E > 512 or cfg.top_k == 0 or cfg.top_k > 16 or cfg.top_k > E`. It uses one simdgroup per token.
- `rmsnorm_residual`: the `vec8` path takes the single-pass branch when `h_v8 <= 256u` (`h_v8 = p.H >> 3`, so `H <= 2048`) and otherwise loops `for (uint v = tid; v < h_v8; v += QS_LLM_TG_WIDTH)`; the scalar path handles the rest. `rmsNormResidualDims` refuses `H == 0` (`checkedPosDimU32`).
- No runtime path selects these as KGDAG graph nodes; they are dispatched directly from `src/ext/llm.zig` and `src/kv/kernels.zig`.
