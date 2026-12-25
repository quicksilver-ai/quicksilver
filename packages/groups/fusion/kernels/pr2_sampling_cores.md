# `pr2_sampling_cores`

Three Qwen4 sampling cores in one file: `SamplingTopkShardCore` (SMP-05), `SamplingTopkMergeCore` (SMP-06) and `SamplingMassCore` (SMP-07). SMP-05 finds the top-K candidates inside one shard of a logits row; SMP-06 merges the shard lists and applies `min_p` / `top_p`; SMP-07 computes the sharded online max, exp-mass and argmax. The file also holds the loader and store hooks they use.

## Graph

All three are `MapCore` kinds built with `makePr2MapGraph` in `packages/groups/fusion/src/graphs.zig`. Each has an `in` slot with a logits loader and a `store` slot with a store hook chain. The hooks carry the served-shape policy as comptime constants (`V = 248320`, `SHARDS = 16`, `K_CAP = 64`, `W = 1` or `8`, masks off or on).

Graph `qwen4_smp05_bf16_w1_m0` (`SamplingTopkShardCore`):

```mermaid
flowchart LR
  subgraph G1["graph qwen4_smp05_bf16_w1_m0"]
    in1["in slot<br/>SampleLogitsBf16W1M0Loader<br/>(source loader)"]
    core1["MapCore<br/>SamplingTopkShardCore"]
    st1["store slot<br/>StoreShardValsF32"]
    st1b["store next<br/>StoreShardIdsI32"]
    logits["logits (ro)"] --> in1
    sup["suppress (ro)"] --> in1
    lp1["lparams (ro)"] --> in1
    in1 --> core1
    core1 --> st1
    st1 --> st1b
    st1 --> vals["shard_vals (wo)"]
    st1b --> ids["shard_ids (wo)"]
  end
```

Graph `qwen4_smp06_w1_d0` (`SamplingTopkMergeCore`):

```mermaid
flowchart LR
  subgraph G2["graph qwen4_smp06_w1_d0"]
    in2["in slot<br/>SampleMergeW1D0Loader<br/>(source loader)"]
    core2["MapCore<br/>SamplingTopkMergeCore"]
    st2["store slot<br/>StoreMergeProbsF32"]
    st2b["store next<br/>StoreMergeIdsI32"]
    sv["shard_vals (ro)"] --> in2
    si["shard_ids (ro)"] --> in2
    lp["lparams (ro)"] --> in2
    dt["draft_toks (ro)"] --> in2
    in2 --> core2
    core2 --> st2
    st2 --> st2b
    st2 --> probs["topk_probs (wo)"]
    st2 --> acc["accept_p (wo)"]
    st2b --> tids["topk_ids (wo)"]
  end
```

Graph `qwen4_smp07_bf16_w1_m0` (`SamplingMassCore`):

```mermaid
flowchart LR
  subgraph G3["graph qwen4_smp07_bf16_w1_m0"]
    in3["in slot<br/>SampleLogitsBf16W1M0Loader<br/>(source loader)"]
    core3["MapCore<br/>SamplingMassCore"]
    st3["store slot<br/>StorePmassF32"]
    logits3["logits (ro)"] --> in3
    in3 --> core3
    core3 --> st3
    st3 --> pm["pmass (wo)"]
  end
```

In the code the shard-merge loaders (`SampleMergeW1D0Loader`, `SampleMergeW8D1Loader`) declare the operand buffers `shard_vals`, `shard_ids`, `lparams` and `draft_toks`; the core reads those buffers from its bindings directly.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `logits` | `bfloat16` or `float32` | `[B * W, V]` | contiguous, stride `V` (`kStaticStride`) |
| `suppress` | `bool` (`u8` semantics) | `[V]` | one flag per column; used when the loader has `kUseMask = true` |
| `lparams` | `float32` | `[B, 4]` | one row per batch entry, shared by its W rows: `temp`, `top_k`, `top_p`, `min_p` |
| `draft_toks` | `int32` | `[B * W]` | draft token per row; used by the `W8D1` loader (`kHasDraft = true`) |
| `shard_vals` | `float32` | `[B * W, SHARDS, K_CAP]` | per shard sorted candidate values (SMP-05 output, SMP-06 input) |
| `shard_ids` | `int32` | `[B * W, SHARDS, K_CAP]` | matching token ids, `-1` for empty slots |
| `topk_ids` | `int32` | `[B * W, K_CAP]` | merged token ids (SMP-06 output) |
| `topk_probs` | `float32` | `[B * W, K_CAP]` | merged probabilities |
| `accept_p` | `float32` | `[B * W]` | acceptance probability of the draft token |
| `pmass` | `float32` | `[B * W, SHARDS, 4]` | per shard: max, exp-mass, valid count, argmax id (as float bits) |

The scalar `W` is 1 or 8 (rows per batch entry), `SHARDS = 16` and `K_CAP = 64` in every served loader in this file.

## Parts that can be swapped

| Slot | What it must provide | File that owns the list |
|---|---|---|
| `in` (SMP-05, SMP-07) | A logits loader defining `kIsBf16`, `kUseMask`, `kStaticV`, `kStaticStride`, `kStaticShards`, `kStaticW`, `kStaticKCap`, and `apply(ctx)` returning `logits[col_idx]` (as float in bf16, plus `lparams[0]` and `suppress[0]`). Four loaders in this file: `SampleLogitsBf16W1M0Loader`, `SampleLogitsBf16W8M1Loader`, `SampleLogitsF32W1M0Loader`, `SampleLogitsF32W8M1Loader`. | `node_smp_bf16_w1_m0` and siblings in `packages/groups/fusion/src/graphs.zig` |
| `in` (SMP-06) | A shard loader defining `kStaticShards`, `kStaticKCap`, `kStaticW`, `kHasDraft`, and `apply(ctx)`. Two loaders: `SampleMergeW1D0Loader`, `SampleMergeW8D1Loader`. | `node_smp06_w1_d0`, `node_smp06_w8_d1` in `packages/groups/fusion/src/graphs.zig` |
| `store` | Store hooks: `StoreShardValsF32` + `StoreShardIdsI32` (SMP-05), `StoreMergeProbsF32` + `StoreMergeIdsI32` (SMP-06), `StorePmassF32` (SMP-07). The core reads the output buffers from bindings; the hooks satisfy the graph contract and declare the write operands. | `node_smp05_store_vals`, `node_smp06_store_probs`, `node_smp07_store_pmass` in `packages/groups/fusion/src/graphs.zig` |

All nodes are Metal only (`METAL_ONLY_BACKEND`).

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `SamplingTopkShardCore` | `.{ shards, rows, 1 }` (`launchDagSmp05`) | `.{ 256, 1, 1 }` | `3056` bytes (`makeSmp05Graph` passes `3056`; compile-time `static_assert(sizeof(QsSmp05Smem) <= 3056u, "QsSmp05Smem exceeds 3056 bytes")`) |
| `SamplingTopkMergeCore` | `.{ 1, rows, 1 }` (`launchDagSmp06`) | `.{ 256, 1, 1 }` | `512` bytes (`makeSmp06Graph` passes `512`; compile-time `static_assert(sizeof(QsSmp06Smem) <= 512u, "QsSmp06Smem exceeds 512 bytes")`) |
| `SamplingMassCore` | `.{ shards, rows, 1 }` (`launchDagSmp07`) | `.{ 256, 1, 1 }` | `128` bytes (`makeSmp07Graph` passes `128`; compile-time `static_assert(sizeof(QsSmp07Smem) <= 128u, "QsSmp07Smem exceeds 128 bytes")`) |

- `rows` is `B * W` and `shards` is a launch argument. The launchers do not check `shards` against the loader's `kStaticShards = 16u`; the core reads its shard count from the loader.
- Template arguments: none. The core reads all comptime policy from `Binding::in_t` (`L`).
- Metal attributes: full set (from `makePr2MapGraph`).
- Chips: Metal only. The cores use SIMD shuffle, `simd_max`, `simd_sum` and `threadgroup_barrier`; they need a 32-lane SIMD group.
- Zig dispatch: `launchDagSmp05`, `launchDagSmp06` and `launchDagSmp07` in `packages/groups/qwen4/src/candidates_pr2.zig`.

## Exactness

- All three graphs carry the `qwen4` tag, so they compile in `mlx_safe` mode. A `comptime` block in `packages/groups/qwen4/src/candidates_pr2.zig` raises `@compileError` if any of the nine `qwen4_smp0*_metal_math_mode` values is not `.mlx_safe`.
- SMP-05 and SMP-06 both compute `k_lim = (!sampled || top_k == 1u) ? 1u : metal::min(metal::max(top_k, 1u), K_CAP)` with `sampled = temp > 0.0f`.
- SMP-05: when `sadm <= BCAP` (`BCAP = 256u`, at most 256 valid values in the shard), thread 0 sorts them directly with `qs_smp05_sort_desc`, which orders by value descending, then id ascending. Otherwise it runs up to 8 zoom rounds (`zoom < 8u`) of a 64-bin histogram (`NBINS = 64u`) over the ordered float keys (`qs_smp05_f32_to_ord`), with a tie fallback.
- SMP-05 masked shards: when `sadm == 0u || isnan(smx) || smx <= -1e30f`, the shard writes `-INFINITY` values and `-1` ids. When `k_lim == 1u`, it writes only the shard argmax in slot 0.
- SMP-06: lanes `lane < SHARDS` of SIMD group 0 each hold one shard list; a 32-lane `simd_shuffle_xor` K-way merge keeps the larger value, ties broken by smaller id, then smaller source lane. In the sampled path, `min_p_cut = (min_p > 0.0f) ? (rmax + metal::log(min_p)) : MASKED`; `top_p` applies only when `has_p = (top_p > 0.0f && top_p < 1.0f)` and stops once `cm >= top_p * topk_mass`; probabilities are `metal::exp(top_v[i] - rmax) / denom`. `accept_p` is 1 in the greedy path when the draft matches the best token, else the draft's probability if it is in the kept list, else 0.
- SMP-07: online max and sum; `pmass` stores max, sum, count and the argmax id cast through `as_type<float>`.
- Each `SMP-05`, `SMP-06` and `SMP-07` row in `packages/groups/qwen4/src/rows.zig` compares the candidate's outputs bit for bit (`h.BitCmp`) with the bespoke control.

## Tests

- `qwen4_fus: SMP-05 sampleTopkShard`, `qwen4_fus: SMP-06 sampleTopkMerge`, `qwen4_fus: SMP-07 sampleMass` in `packages/groups/qwen4/src/tests_parity.zig`.
- `qwen4_fus: #667 bespoke-owned and remaining candidate KGDAG dispatch coverage` in `packages/groups/qwen4/src/tests_parity.zig`.
- All nine `qwen4_smp05_*`, `qwen4_smp06_*`, `qwen4_smp07_*` graphs are in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` in `packages/groups/fusion/src/graphs.zig`.

## Limits

- The served shapes are fixed by the loaders' constants: `kStaticV = 248320u`, `kStaticShards = 16u`, `kStaticKCap = 64u`. Another vocabulary size needs a new loader.
- The merge core uses only SIMD group 0 (`if (sg != 0u) return;`); the other 224 threads exit at once.
- SMP-05 and SMP-07 size their per-SIMD-group arrays for 8 SIMD groups (`float tg_mx[8]`) and thread 0 reduces `for (uint s = 0u; s < 8u; ++s)`, so they rely on the `(256, 1, 1)` threadgroup with 32-lane SIMD groups. There is no assert for this.
- `pmass` packs the argmax id as float bits in slot 3; there is no separate integer output.
- Outside `__METAL_VERSION__` the bodies are empty; there is no CPU path in the cores.
