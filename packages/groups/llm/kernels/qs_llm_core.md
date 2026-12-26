# qs_llm_core.qk.hpp

Six kernels for steps of a language model:

- `qs_llm_greedy_argmax_bf16` and `qs_llm_greedy_argmax_f32` pick the most likely token of each row.
- `qs_llm_gdn_step_bf16` updates a recurrent state (GDN, DeltaNet) by one token.
- `qs_llm_combine_bf16` adds the weighted results of several experts.
- `qs_llm_paged_kv_append_bf16` writes new keys and values into the pages of the cache.
- `qs_llm_kv_cow_copy_bf16` copies the first tokens of one cache page to another page.

## Graph

Not built from the KGDAG. Each kernel stands alone.

```mermaid
flowchart LR
  greedy["ext.llm.greedyArgmax"] --> argmax["qs_llm_greedy_argmax_bf16 / _f32"]
  recurrent["Step.recurrent"] --> gdn["qs_llm_gdn_step_bf16"]
  combine["Step.combine"] --> comb["qs_llm_combine_bf16"]
  pool["KvPool"] --> app["qs_llm_paged_kv_append_bf16"]
  pool --> cow["qs_llm_kv_cow_copy_bf16"]
```

## Inputs and outputs

All buffers are row-major without gaps. The number in brackets is the buffer slot.

| Kernel | Inputs | Outputs |
|---|---|---|
| `qs_llm_greedy_argmax_bf16`, `qs_llm_greedy_argmax_f32` | `logits` (0) bf16 or f32 `[B, V]` | `out_ids` (1) i32 `[B]`, `out_vals` (2) f32 `[B]` |
| `qs_llm_gdn_step_bf16` | `Q` (0) and `K` (1) bf16 `[B, H, DK]`, `V` (2) bf16 `[B, H, DV]`, `decay` (3) and `beta` (4) f32 `[B, H]` | `state` (5) f32 `[B, H, DV, DK]`, changed in place; `out` (6) bf16 `[B, H, DV]` |
| `qs_llm_combine_bf16` | `x` (0) bf16 `[tokens, routes, width]`, `weights` (1) f32 `[tokens, routes]` | `out` (2) bf16 `[tokens, width]` |
| `qs_llm_paged_kv_append_bf16` | `k_in` (0) and `v_in` (1) bf16 `[M, HKV, D]`, `slot_mapping` (2) i32 `[M]` | `k_cache` (3) and `v_cache` (4) bf16 `[num_pages, page_size, HKV, D]` |
| `qs_llm_kv_cow_copy_bf16` | - | `k_cache` (0) and `v_cache` (1) bf16 `[num_pages, page_size, HKV, D]`, changed in place |

The parameters are `QsArgmaxParams`, `QsGdnStepParams`, `QsPagedAppendParams` and `QsKvCowCopyParams`, in the slot after the last buffer. `packages/groups/llm/qs_llm_abi.zig` defines them, and `packages/groups/llm/kernels/qs_llm_abi.h` is generated from it. `qs_llm_combine_bf16` takes three `u32` instead: tokens, routes, width.

## Parts that can be swapped

None. `CORE_ENTRIES` in `packages/groups/llm/root.zig` lists the kernels.

## Dispatch

| Kernel | Zig function | Grid | Threadgroup |
|---|---|---|---|
| `qs_llm_greedy_argmax_*` | `dispatchGreedyArgmaxMetal` | `B` threadgroups | 256 |
| `qs_llm_gdn_step_bf16` | `dispatchGdnStepMetal` | `(DV, H, B)` threadgroups | 32 |
| `qs_llm_combine_bf16` | `dispatchCombineMetal` | `(width, tokens)` threads | `min(256, width)` |
| `qs_llm_paged_kv_append_bf16` | `dispatchPagedAppend` | `(HKV, M)` threadgroups | 32 |
| `qs_llm_kv_cow_copy_bf16` | `dispatchCowCopy` | `(HKV, copy_tokens)` threadgroups | 32 |

- The first three functions are in `src/ext/llm.zig`, the last two in `src/kv/kernels.zig`. `packages/quickllm/src/kv_pool.zig` calls those two.
- Only the argmax kernels use threadgroup memory: 256 floats and 256 `u32`.
- An empty input starts no kernel.
- The unit declares `metal`, `cuda`, `hip` and `rdna4_hsa`. The Zig functions accept Metal only and return `UnsupportedOperation` for the others.

## Exactness

- Math mode: `precise`.
- Argmax: a tie goes to the lowest index. A NaN beats every number, and the first NaN wins.
- `qs_llm_gdn_step_bf16` calculates in fp32: it scales the state by `decay`, adds `beta * (V - state · K)` times `K`, and returns the new state times `Q`. `out` is rounded to BF16 once.
- `qs_llm_combine_bf16` adds the routes in their order with fused multiply-add, and rounds to BF16 once.
- The two cache kernels copy values and calculate nothing.

## Limits

- `greedyArgmaxDims` refuses `V == 0`.
- `gdnStepDims` refuses shapes that do not match the table above. The kernel expects SIMD groups of 32 threads.
- `pagedAppendDims` refuses a head size `D` above 256, a `slot_mapping` that does not have `M` entries, and caches whose last two dimensions differ from the input.
- A `slot_mapping` entry that is negative or past the last slot is not an error. The kernel skips that token.
- `kvCowCopyDims` refuses the same page as source and target, a page out of range, more tokens than a page holds, and a head size above 256.
