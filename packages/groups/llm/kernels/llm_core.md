# `llm_core.qkh.hpp`

Composable portable C++14 KGDAG cores and hooks owned by `quickgroup-llm` (AOT `.precise` via `.native_precise`, portable across Metal, CUDA, HIP, and RDNA4).

## Cores & Hooks

- **`LlmGreedyArgmaxCore`** (`MapCore`, `metal_attrs = .minimal_tidx`, `smem_decls = { tg_val[256] f32, tg_idx[256] u32 }`):
  - Swaps `.in` loader (`LlmBf16LogitsLoader` vs `LlmF32LogitsLoader`) with shared `LlmArgmaxTeeStore` (`out_arity = 2`: `out_ids i32`, `out_vals f32`).
  - Exact MLX NaN-first and lowest-index tie breaking via `QS_GREEDY_ARGMAX_REDUCE_TG256`.
- **`LlmGdnStepCore`** (`MapCore`, `metal_attrs = .minimal`, 1 simdgroup / `(dv, h, b)`):
  - Composes `LlmGdnInputsLoader` (`Q`, `K`, `V`, `decay`, `beta`) and `LlmGdnTeeStore` (`state` in-place `f32`, `out` `bf16`).
- **`LlmCombineCore`** (`MapCore`, `metal_attrs = .full`, 1 thread / output element):
  - Composes `LlmCombineRouteLoader` (`x`, `weights`) and `LlmBf16OutStore` (`out`) with deterministic route-order FMA accumulation.
- **`LlmPagedKvCopyCore`** (`MapCore`, `metal_attrs = .minimal`, 1 simdgroup / `(hkv, row)`):
  - Shared by `llm_paged_kv_append_bf16` (`.dst_index = LlmSlotMappingIndex`, `.in = LlmKvPairLoader`) and `llm_kv_cow_copy_bf16` (`.dst_index = null`, `.in = LlmKvCowSrcLoader`), with shared `LlmKvCachePairStore` (`k_cache`, `v_cache`).

## Generated Graphs (AOT `.precise`, Metal 3.2)

| Graph ID | Entry Symbol | Core |
| --- | --- | --- |
| `llm_greedy_argmax_bf16` | `qs_fus__llm_greedy_argmax_bf16` | `LlmGreedyArgmaxCore` |
| `llm_greedy_argmax_f32` | `qs_fus__llm_greedy_argmax_f32` | `LlmGreedyArgmaxCore` |
| `llm_gdn_step_bf16` | `qs_fus__llm_gdn_step_bf16` | `LlmGdnStepCore` |
| `llm_combine_bf16` | `qs_fus__llm_combine_bf16` | `LlmCombineCore` |
| `llm_paged_kv_append_bf16` | `qs_fus__llm_paged_kv_append_bf16` | `LlmPagedKvCopyCore` |
| `llm_kv_cow_copy_bf16` | `qs_fus__llm_kv_cow_copy_bf16` | `LlmPagedKvCopyCore` |
