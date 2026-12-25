# `pr3b_moe_router_core`

Two `MOE-02` (`moeRouterTopK`) Qwen4 MoE router cores: `MoeRouterTopKCore` (softmax top-K over 256 experts, K = 8) and `MoeRouterTopKGateCore` (the same plus a shared-gate dot product over 2048 elements in the same launch). Both write the selected expert ids `inds` (`uint32`) and their normalized scores `scores` (`bfloat16`). The file also holds the loaders and store hooks.

## Graph

Both are `MapCore` kinds built with `makePr3bMapGraph` (`metal_attrs = .minimal`) in `packages/groups/fusion/src/graphs.zig`. The `in` slot holds a loader; the `store` slot holds a two-hook chain: the scores store (`MoeRouterStore` / `MoeRouterGateStore`) followed by `MoeRouterStoreInds`.

Graph `qwen4_moe02_router_topk_e256_k8` (`MoeRouterTopKCore`):

```mermaid
flowchart LR
  subgraph G1["graph qwen4_moe02_router_topk_e256_k8"]
    in1["in slot<br/>MoeRouterSoftmaxLoader<br/>(source loader)"]
    core1["MapCore<br/>MoeRouterTopKCore"]
    st1["store slot<br/>MoeRouterStore"]
    st1b["store next<br/>MoeRouterStoreInds"]
    logits["logits (ro)"] --> in1
    in1 --> core1
    core1 --> st1
    st1 --> st1b
    st1 --> scores["scores (wo)"]
    st1b --> inds["inds (wo)"]
  end
```

Graph `qwen4_moe02_router_topk_gate_e256_k8_gk2048` (`MoeRouterTopKGateCore`):

```mermaid
flowchart LR
  subgraph G2["graph qwen4_moe02_router_topk_gate_e256_k8_gk2048"]
    in2["in slot<br/>MoeRouterSoftmaxGateLoader<br/>(source loader)"]
    core2["MapCore<br/>MoeRouterTopKGateCore"]
    st2["store slot<br/>MoeRouterGateStore"]
    st2b["store next<br/>MoeRouterStoreInds"]
    logits2["logits (ro)"] --> in2
    gx["gx (ro)"] --> in2
    gw["gw (ro)"] --> in2
    in2 --> core2
    core2 --> st2
    st2 --> st2b
    st2 --> scores2["scores (wo)"]
    st2 --> glogit["glogit (wo)"]
    st2b --> inds2["inds (wo)"]
  end
```

The core reads every buffer from its bindings directly; the hooks exist for the graph contract and declare the write operands.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `logits` | `bfloat16` | `[M, 256]` | contiguous router logits, row = 256 experts |
| `gx` | `bfloat16` | `[M, 2048]` | gate core only: shared-gate input row |
| `gw` | `bfloat16` | `[2048]` | gate core only: shared-gate weight vector |
| `inds` | `uint32` | `[M, 8]` | top-K expert ids per row |
| `scores` | `bfloat16` | `[M, 8]` | top-K normalized scores per row |
| `glogit` | `bfloat16` | `[M]` | gate core only: shared-gate dot product per row |

No scalar operands; the served shape is in the loader constants (`kNe = 256`, `kNk = 8`, `kTg = 256`; the gate loader adds `kGk = 2048`).

## Parts that can be swapped

| Slot | What it must provide | File that owns the list |
|---|---|---|
| `in` | A loader defining `QS_STATIC_CONSTEXPR qs_u32 kNe`, `kNk`, `kTg` (and `kGk` for the gate core), and scalar `apply(ctx)` returning `logits[col_idx]`. Here `MoeRouterSoftmaxLoader` and `MoeRouterSoftmaxGateLoader`. | `node_moe02_loader`, `node_moe02_gate_loader` in `packages/groups/fusion/src/graphs.zig` |
| `store` | Store hooks with `apply(v, ctx)`: `MoeRouterStore` and `MoeRouterGateStore` write `scores[col_idx]`; `MoeRouterStoreInds` writes `inds[col_idx]`. The chain order is scores then inds. | `node_moe02_store`, `node_moe02_gate_store`, `node_moe02_store_inds` in `packages/groups/fusion/src/graphs.zig` |

Both nodes are Metal only (`METAL_ONLY_BACKEND`).

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `MoeRouterTopKCore` | `(1, M, 1)` | `(256, 1, 1)` (8 SIMD groups) | `1056` bytes (`256 * 4` for `rk` + `8 * 4` for `sel`) |
| `MoeRouterTopKGateCore` | `(1, M, 1)` | `(256, 1, 1)` (8 SIMD groups) | `1088` bytes (adds `8 * 4` for `gp`) |

- Template arguments: none at the core level; the helper `qs_moe_router_select_and_store<NE, NK, TG>` is instantiated from the loader.
- Metal attributes: minimal set (`.metal_attrs = .minimal`).
- Chips: Metal only. The helper uses `simd_max`, `simd_sum`, `simd_shuffle`, `simdgroup_barrier` and `threadgroup_barrier`.
- Zig dispatch: `launchDagMoe02` in `packages/groups/qwen4/src/candidates_pr3b.zig` (`with_gate` picks the graph).

## Exactness

- Softmax: `smax` is the max over all 256 logits (`simd_max` over SIMD-group maxima, then per-vector maxima). The normalizer `snorm = 1 / sum(exp(rk[e] - smax))` is computed in float32 with `metal::fast::exp`.
- Top-K: `qs_topk_simd32_pick_min_idx(best, lane, bslot, true, NE)` selects the highest value, breaking equal values by the **lowest expert id** (the `true` argument). Each selected lane clears its entry to `-INFINITY` and the next pick runs.
- Renormalization: the selected weights are `float(bfloat(fast::exp(logit - smax) * snorm))`, summed sequentially in `j = 0..7` with a bf16 round after each add (`tot = float(bfloat(shuffle(w, j) + tot))`); the final score is `bfloat(w / float(bfloat(tot)))`. This matches the MLX sequential bf16 renormalization.
- Gate core: SIMD groups 1..7 each accumulate `gx_row[k] * gw[k]` over their share of `k < 2048` in float32, reduce with `simd_sum`, and thread 0 sums `gp[1..7]` into `glogit[row]` rounded to `bfloat16`.
- The graphs carry the `qwen4` tag, so they compile in `mlx_safe` mode.
- Parity rows `MOE-02/topk_*` and `MOE-02/topk_gate_*` require `bits=same` against the pinned control.

## Tests

- `qwen4_fus: MOE-02 moeRouterTopK` in `packages/groups/qwen4/src/tests_parity.zig`.
- `qwen4_fus_unit: FUS2_PR3B_OWNERSHIP partitions all 10 served shapes cleanly` in `packages/groups/qwen4/src/candidates_pr3b.zig` (ownership table only).
- Both graphs are in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` in `packages/groups/fusion/src/graphs.zig`.

## Limits

- Fixed served shape: `NE = 256`, `NK = 8`, `TG = 256`, and `GK = 2048` for the gate core. `NE` must be at most `32 * EPL` with `EPL = (NE + 31) / 32`; the selection loop assumes `NK <= 32`.
- Only the first 32 threads (`tid < 32`) run the softmax/top-K helper; the others wait at the barriers.
- The gate core assumes all `TG / 32 = 8` SIMD groups exist; its reduction sums `gp[1..7]` in order `1, 2, ..., 7`.
- The store hooks' `apply()` functions are not called by the core.
- Outside `__METAL_VERSION__` the bodies are empty.
