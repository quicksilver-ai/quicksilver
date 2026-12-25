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

`As a KGDAG`: the MoE route combine is already a fusion graph, `graph_x5_grouped_combine` (`packages/groups/fusion/src/graphs.zig:3904`), a `MapCore` with `GroupedReduceMapCore` as its core and its own loader and store nodes. Its store node is bit-exact with `qs_llm_combine_bf16`. The same shape applies to `qs_llm_combine_bf16`:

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

Params structs (all mirrored in `packages/groups/llm/root.zig` with comptime size/offset assertions): `QsArgmaxParams {B, V}`, `QsGdnStepParams {B, H, DK, DV}`, `QsPagedAppendParams {M, HKV, D, total_slots}`, `QsKvCowCopyParams {src_page, dst_page, copy_tokens, page_size, HKV, D, num_pages, _pad}`.

## Parts that can be swapped

None. The six entries are listed in `CORE_ENTRIES` in `packages/groups/llm/root.zig`.

## Dispatch

| Kernel | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_llm_greedy_argmax_bf16/_f32` | `(B, 1, 1)` | `(256, 1, 1)` | `tg_val float[256]` + `tg_idx u32[256]` |
| `qs_llm_gdn_step_bf16` | `(DV, H, B)` | `(32, 1, 1)` | none |
| `qs_llm_combine_bf16` | `(width, tokens, 1)` threads, `tg_x = min(256, width)` | 1-D threads | none |
| `qs_llm_paged_kv_append_bf16` | `(HKV, M, 1)` | `(32, 1, 1)` | none |
| `qs_llm_kv_cow_copy_bf16` | `(HKV, copy_tokens, 1)` | `(32, 1, 1)` | none |

- Backends: unit `kg_llm_core` declares `metal,cuda,hip,rdna4_hsa`, `modes = precise`, `metal_std = metal3_2`.
- Zig dispatch: `dispatchGreedyArgmaxMetal`, `dispatchGdnStepMetal`, `dispatchCombineMetal` in `src/ext/llm.zig`; `dispatchPagedAppend` and `dispatchCowCopy` in `src/kv/kernels.zig`. Bundles come from `groupLlmCoreBundle` (`src/ext/llm.zig`).

## Exactness

- Math mode: `precise` from `packages/groups/llm/backends.tsv` (`CORE_MATH_MODE`).
- `greedy_argmax`: one pass finds the max magnitude and the first `fv > best_v`; if any magnitude is above `0x7F800000` (a NaN) it re-runs with `qs_argmax_better_mlx`. The final reduction is `QS_GREEDY_ARGMAX_REDUCE_TG256`; ties break to the lowest index.
- `gdn_step`: fp32 state; with contraction off in `precise`, the loop is `pred = qs_fma(s_dec, k, pred)` and `out_v = qs_fma(s_new, q, out_v)` then `qs_simd_sum_fast`; `out` is rounded once with `qs_f32_to_nbf16`.
- `combine`: route order with `qs_fma`, zero atomics, one `qs_f32_to_nbf16` at the end.
- `paged_kv_append` and `kv_cow_copy` copy raw BF16 bits one scalar per lane per stride step (`for (d = lane; d < D; d += 32) kd[d] = ks[d]; vd[d] = vs[d];`, `qs_llm_core.qk.hpp:274-277` and `310-313`); `kv_cow_copy` refuses `src_page == dst_page` and `copy_tokens > page_size` by returning early.
- GPU tests compare against `llm_ref` bit for bit.

## Tests

- `gpu: quickgroup-llm Slice 1 single-owner parity (greedyArgmax bf16/f32, gdnStep, combine)` in `src/gpu_tests/llm_native.zig`.
- `gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)` in `src/gpu_tests/llm_ext.zig`.
- `gpu: L1.3 gdnStep multi-step parity vs llm_ref`, `gpu: L1.4 ext.llm greedyArgmax parity vs llm_ref (bf16 and f32, tie-break)` and `gpu: L1.4 qs.llm.Step.groupedLinear, combine, topK, recurrent parity vs llm_ref` in the same file.
- `gpu: #225 Lane A KvPool ropePagedAppend + pagedAppend + pagedAttention parity vs independent llm_ref`, `gpu: #225 Lane A KvPool GPU copy-on-write bit-exact across layers and shared page isolation`, `gpu: #225 kv kernel bounds guards (negative/OOB slot_mapping skip and negative/OOB physical page skip)` in `src/gpu_tests/llm_native.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` and `quickgroup-llm: static MSL units match assemblePortableMsl, export all portable entries, and match quickpack.yaml endpoints` in `packages/groups/llm/test/conformance_tests.zig`.

## Limits

- `greedy_argmax`: `V == 0` returns without writing; one threadgroup of 256 per row regardless of `V`.
- `gdn_step`: `lane` is `QS_HW_LANE_ID()` and the loops step `dk += 32`; it assumes a 32-lane simdgroup. `state` is updated in place.
- `combine`: reads `dims[2]` as width and `dims[1]` as routes; it does not check the tensor extents.
- `paged_kv_append`: rows with `slot < 0` or `slot >= total_slots` are skipped; there is no check on `m` or `hkv` beyond the grid bounds.
- `kv_cow_copy`: `copy_tokens == 0` or `page_size == 0` copies nothing; out-of-range pages are skipped.
- Only Metal dispatch is wired; the CUDA, HIP and RDNA4 routes return UnsupportedOperation.
