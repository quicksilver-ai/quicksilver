# `llm_transcendental_core.qkh.hpp`

Composable Metal 3.2+ KGDAG cores and hooks owned by `quickgroup-llm` (AOT `.mlx_safe` via `.qwen4`, requiring `qs_rope_math.h` via `// QS_REQUIRES: qs_rope_math.h`).

## Cores & Hooks

- **`LlmFusedGateUpCore`** (`MapCore`, `metal_attrs = .full`):
  - Composes `LlmGateUpSplitLoader` and `LlmNativeBf16OutStore` for split `[gate | up]` SwiGLU (`mode=0`) and GeGLU (`mode=1`).
- **`LlmMoeRouteTopKCore`** (`MapCore`, `metal_attrs = .minimal`, `smem_decls = { scratch[512] f32, sel_ids[16] i32 }`):
  - Shared parallel simdgroup register Top-K loop (`qs_topk_simd32_pick_min_idx`, lowest-index tie break) swapping policy/store hooks (`LlmMoeRouteF32Store` vs 0-ULP MLX-matched `LlmMoeRouteBf16Store`).
- **`LlmRopePagedKvCore`** (`MapCore`, `metal_attrs = .minimal`, `smem_decls = { buf[256] f32 }`):
  - Fused QK-RMSNorm + double-float RoPE + in-place paged KV append (`LlmRopePagedKvLoader` + `LlmRopePagedKvStore`), pinning `QS_LLM_MAX_HEAD_DIM = 256u`.
- **`LlmRopePositionsCore`** (`MapCore`, `metal_attrs = .full`):
  - Shared per-token position RoPE core swapping BF16 (`LlmBf16PosRopeLoader`/`Store`) and F32 (`LlmF32PosRopeLoader`/`Store`) hooks.
- **`LlmGqaFlashAttnCore`** (`MapCore`, `metal_attrs = .minimal`, 1 simdgroup / `(sq, hq, b)`):
  - Shared online FlashAttention loop (causal, sliding window, logit softcap, `QS_LLM_MAX_HEAD_DIM = 256u`) swapping KV source loader (`LlmPagedKvAttnLoader` vs `LlmDenseKvAttnLoader`).
- **`LlmRmsNormResidualCore`** (`MapCore`, `metal_attrs = .minimal_tidx`, `smem_decls = { sg_sums[8] f32 }`):
  - Fused residual add + RMSNorm with exact `vec8` / `H <= 2048` / `H > 2048` / scalar paths matching unfused `add` + `rmsNorm` at 0-ULP.

## Generated Graphs (AOT `.mlx_safe`, Metal 3.2)

| Graph ID | Entry Symbol | Core |
| --- | --- | --- |
| `llm_fused_gate_up_bf16` | `qs_fus__llm_fused_gate_up_bf16` | `LlmFusedGateUpCore` |
| `llm_moe_route_topk_bf16` | `qs_fus__llm_moe_route_topk_bf16` | `LlmMoeRouteTopKCore` |
| `llm_moe_route_topk_bf16_out_bf16` | `qs_fus__llm_moe_route_topk_bf16_out_bf16` | `LlmMoeRouteTopKCore` |
| `llm_rope_paged_kv_bf16` | `qs_fus__llm_rope_paged_kv_bf16` | `LlmRopePagedKvCore` |
| `llm_rope_positions_bf16` | `qs_fus__llm_rope_positions_bf16` | `LlmRopePositionsCore` |
| `llm_rope_positions_f32` | `qs_fus__llm_rope_positions_f32` | `LlmRopePositionsCore` |
| `llm_paged_gqa_attn_bf16` | `qs_fus__llm_paged_gqa_attn_bf16` | `LlmGqaFlashAttnCore` |
| `llm_dense_gqa_attn_bf16` | `qs_fus__llm_dense_gqa_attn_bf16` | `LlmGqaFlashAttnCore` |
| `llm_rmsnorm_residual_bf16` | `qs_fus__llm_rmsnorm_residual_bf16` | `LlmRmsNormResidualCore` |
