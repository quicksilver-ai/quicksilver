# qs_llm_core.qk.hpp

Portable C++14 `qs.llm` core kernels: parallel greedy argmax (BF16 and F32), the GDN/DeltaNet recurrent state step, the MoE route combine, direct paged KV append, and the KV copy-on-write page prefix copy. They use only `qs_kernel.h` macros, so one source compiles for Metal 3.2+, CUDA and AMD HIP.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_llm_core<br/>CORE_MSL, precise"] --> argmax["qs_llm_greedy_argmax_bf16 / _f32<br/>1 TG of 256 per row"]
  unit --> gdn["qs_llm_gdn_step_bf16<br/>1 warp per (dv, h, b)"]
  unit --> comb["qs_llm_combine_bf16<br/>1 thread per output value"]
  unit --> app["qs_llm_paged_kv_append_bf16<br/>1 warp per (hkv, m)"]
  unit --> cow["qs_llm_kv_cow_copy_bf16<br/>1 warp per (hkv, tok)"]
  argmax --> out1["out_ids i32 [B], out_vals f32 [B]"]
  gdn --> out2["state f32 [B,H,DV,DK] in place, out bf16"]
  comb --> out3["out bf16 [tokens, width]"]
  app --> out4["k_cache, v_cache bf16"]
  cow --> out5["k_cache, v_cache bf16"]
```

`As a KGDAG`: the MoE route combine is already a fusion graph, `graph_x5_grouped_combine` (`packages/groups/fusion/src/graphs.zig`), a `MapCore` with `GroupedReduceMapCore` as its core and its own loader and store nodes. Its store node is bit-exact with `qs_llm_combine_bf16`. The same shape applies to `qs_llm_combine_bf16`:

```mermaid
flowchart LR
  subgraph G5["graph_x5_grouped_combine (MapCore)"]
    in["in slot<br/>GroupedBf16RouteLoader"]
    core["MapCore<br/>GroupedReduceMapCore"]
    st["store slot<br/>GroupedWeightedCombineBf16"]
    in --> core
    core --> st
  end
  x["x bf16 [tokens, routes, width]"] --> in
  w["weights f32 [tokens, routes]"] --> st
  st --> out["out bf16 [tokens, width]"]
```

`qs_llm_paged_kv_append_bf16` and `qs_llm_kv_cow_copy_bf16` are `MapCore` shapes whose core reads the caches directly; `qs_llm_gdn_step_bf16` would need an in-place state update over `state [B, H, DV, DK]` and `qs_llm_greedy_argmax_*` returns two values from `QS_GREEDY_ARGMAX_REDUCE_TG256` shared state. No existing KGDAG core takes those two, so only combine has a KGDAG graph today.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: MapCore for the append and copy kernels"]
    in["in slot<br/>source loader (k_in, v_in / cache page prefix)"]
    core["MapCore<br/>(slot_mapping or page offset)"]
    st["store slot<br/>cache row write"]
    in --> core
    core --> st
  end
```

## Inputs and outputs

| Kernel | Buffers | Type | Shape |
|---|---|---|---|
| `qs_llm_greedy_argmax_bf16` / `_f32` | `logits` in (0), `out_ids` (1) i32, `out_vals` (2) f32 | in `bfloat16` or `float32` | `logits [B, V]`, `out_ids [B]`, `out_vals [B]` |
| `qs_llm_gdn_step_bf16` | `Q` (0), `K` (1), `V` (2) bf16; `decay` (3), `beta` (4) f32; `state` (5) f32 rw; `out` (6) bf16 | `[B, H, DK]` for Q/K, `[B, H, DV]` for V, `[B, H]` for decay/beta, `state [B, H, DV, DK]`, `out [B, H, DV]` |
| `qs_llm_combine_bf16` | `x` (0) bf16, `weights` (1) f32, `out` (2) bf16, `dims` (3) three u32 | `x [tokens, routes, width]`, `weights [tokens, routes]`, `out [tokens, width]` |
| `qs_llm_paged_kv_append_bf16` | `k_in` (0), `v_in` (1), `slot_mapping` (2) i32, `k_cache` (3), `v_cache` (4) | `k_in/v_in [M, HKV, D]`, caches `[num_pages, page_size, HKV, D]` (`total_slots` flattened) |
| `qs_llm_kv_cow_copy_bf16` | `k_cache` (0), `v_cache` (1) rw | caches `[num_pages, page_size, HKV, D]` |

Params structs (defined in `packages/groups/llm/qs_llm_abi.zig`, which generates `kernels/qs_llm_abi.h`): `QsArgmaxParams {B, V}`, `QsGdnStepParams {B, H, DK, DV}`, `QsPagedAppendParams {M, HKV, D, total_slots}`, `QsKvCowCopyParams {src_page, dst_page, copy_tokens, page_size, HKV, D, num_pages, _pad}`.

## Parts that can be swapped

None. The six entries are listed in `CORE_ENTRIES` in `packages/groups/llm/root.zig`.

## Dispatch

| Kernel | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_llm_greedy_argmax_bf16/_f32` | `.{ v.dims.B, 1, 1 }` threadgroups | `.{ kg_llm.TG_WIDTH, 1, 1 }` (256 threads) | `QS_SHARED(float, tg_val, QS_LLM_TG_WIDTH)` + `QS_SHARED(qs_u32, tg_idx, QS_LLM_TG_WIDTH)` |
| `qs_llm_gdn_step_bf16` | `.{ v.dims.DV, v.dims.H, v.dims.B }` threadgroups | `.{ 32, 1, 1 }` | none |
| `qs_llm_combine_bf16` | `launchThreads` `.{ dims[2], dims[0], 1 }` (width, tokens) | `.{ @min(256, dims[2]), 1, 1 }` | none |
| `qs_llm_paged_kv_append_bf16` | `.{ v.dims.hkv, v.dims.M, 1 }` threadgroups | `.{ 32, 1, 1 }` | none |
| `qs_llm_kv_cow_copy_bf16` | `.{ v.dims.hkv, cow.copy_tokens, 1 }` threadgroups | `.{ 32, 1, 1 }` | none |

- Backends: unit `kg_llm_core` declares `metal,cuda,hip,rdna4_hsa`, `modes = precise`, `metal_std = metal3_2`.
- Zig dispatch: `dispatchGreedyArgmaxMetal`, `dispatchGdnStepMetal`, `dispatchCombineMetal` in `src/ext/llm.zig` get their pipeline from `getGroupLlmPso`, which uses `groupLlmCoreBundle`. `dispatchPagedAppend` and `dispatchCowCopy` in `src/kv/kernels.zig` use that file's own `getGroupLlmCorePso`. Both build the bundle from `kg_llm.CORE_MSL` and `kg_llm.CORE_MATH_MODE`.
- Early returns before launch: `dispatchGreedyArgmaxMetal` when `v.dims.B == 0`, `dispatchCombineMetal` when `v.dims.tokens == 0 or v.dims.width == 0`, `dispatchCowCopy` when `cow.copy_tokens == 0`.

## Exactness

- Math mode: `precise`, from the `modes` line of the kernel's sidecar `qs_llm_core.qk.hpp.unit`. The build (`scripts/metal_flatten.zig`) generates a table from the sidecars, and `packages/groups/llm/root.zig` reads the mode into `CORE_MATH_MODE`.
- `greedy_argmax`: one pass finds the max magnitude and the first `fv > best_v`; if any magnitude is above `0x7F800000` (a NaN) it re-runs with `qs_argmax_better_mlx`. The final reduction is `QS_GREEDY_ARGMAX_REDUCE_TG256`; ties break to the lowest index.
- `gdn_step`: fp32 state; with contraction off in `precise`, the loop is `pred = qs_fma(s_dec, k, pred)` and `out_v = qs_fma(s_new, q, out_v)` then `qs_simd_sum_fast`; `out` is rounded once with `qs_f32_to_nbf16`.
- `combine`: route order with `qs_fma`, zero atomics, one `qs_f32_to_nbf16` at the end.
- `paged_kv_append` and `kv_cow_copy` copy raw BF16 bits one scalar per lane per stride step (`for (qs_u32 d = lane; d < p.D; d += 32u) { kd[d] = ks[d]; vd[d] = vs[d]; }` at the end of both kernels).
- The GPU tests compare with the CPU reference in `src/llm_ref.zig`. They ask for equal bits for `greedy_argmax`, `paged_kv_append` and `kv_cow_copy`. For `gdn_step` they allow an error bound. `combine` has a test with equal bits (Slice 1) and one with an error bound (L1.4).

## Tests

- `gpu: quickgroup-llm Slice 1 single-owner parity (greedyArgmax bf16/f32, gdnStep, combine)` in `src/gpu_tests/llm_native.zig`.
- `gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)` in `src/gpu_tests/llm_ext.zig`.
- `gpu: L1.3 gdnStep multi-step parity vs llm_ref`, `gpu: L1.4 ext.llm greedyArgmax parity vs llm_ref (bf16 and f32, tie-break)` and `gpu: L1.4 qs.llm.Step.groupedLinear, combine, topK, recurrent parity vs llm_ref` in the same file.
- `gpu: #225 Lane A KvPool ropePagedAppend + pagedAppend + pagedAttention parity vs independent llm_ref`, `gpu: #225 Lane A KvPool GPU copy-on-write bit-exact across layers and shared page isolation`, `gpu: #225 kv kernel bounds guards (negative/OOB slot_mapping skip and negative/OOB physical page skip)` in `src/gpu_tests/llm_native.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` and `quickgroup-llm: static MSL units match assemblePortableMsl, export all portable entries, and match quickpack.yaml endpoints` in `packages/groups/llm/test/conformance_tests.zig`.

## Limits

- `greedy_argmax`: the kernel returns at run time when `tgid >= p.B || p.V == 0u`; the host side refuses `V == 0` first, because `greedyArgmaxDims` reads `V` with `op_contract.checkedPosDimU32`. One threadgroup of 256 per row regardless of `V`.
- `gdn_step`: the kernel returns when `dv >= p.DV || h >= p.H || b >= p.B`. `lane` is `QS_HW_LANE_ID()` and the loops step `dk += 32u` before `qs_simd_sum_fast`, so it assumes a 32-lane simdgroup. `state` is updated in place. `gdnStepDims` refuses at run time any `k` shape that differs from `q`, a `state` shape other than `[B, H, DV, DK]` and an `out` shape other than `[B, H, DV]`.
- `combine`: the kernel returns when `QS_GRID2_X() >= dims[2] || QS_GRID2_Y() >= dims[0]` and reads `dims[1]` as routes, with no extent checks. `combineDims` checks extents at run time: `weights` must be `[tokens, routes]` and `out` `[tokens, width]`.
- `paged_kv_append`: the kernel returns when `lane >= 32u || m >= p.M || hkv >= p.HKV`, and skips a row when `slot < 0 || (qs_u32)slot >= p.total_slots`. `pagedAppendDims` refuses at run time `head_dim > kg_llm.MAX_HEAD_DIM`, `k_in`/`v_in` or cache shape mismatches, a `slot_mapping` element count other than `M`, and `num_pages * page_size > op_contract.index_limit`.
- `kv_cow_copy`: the kernel returns when `lane >= 32u || hkv >= p.HKV || tok >= p.copy_tokens`, or when `p.src_page >= p.num_pages || p.dst_page >= p.num_pages || p.src_page == p.dst_page || p.copy_tokens > p.page_size`. `kvCowCopyDims` refuses the same page and `copy_tokens` cases at run time with `InvalidShape`, plus a `page_size` that differs from the cache shape and `head_dim > kg_llm.MAX_HEAD_DIM`.
- Only Metal dispatch is wired: `greedyArgmaxRoute` maps `.cuda, .hip, .rdna4_hsa` to `UnsupportedOperation`, and `metalOnlyRoute` maps every non-Metal backend to `UnsupportedOperation`.
