# x1_x5_extensions

`x1_x5_extensions.qkh.hpp` holds hooks and two cores for the Class-B fusion extensions X2 to X5: `RowPrepassMapCore` (X2), `Bf16TeeStore` (X3), `IndexedGatherBf16` and `IndexedScatterBf16` (X4), and `GroupedReduceMapCore` (X5). These are portable C++14 hooks and cores that plug into `MapCore` (`map_core.qkh.hpp`) or are cores of their own, composed into KGDAG graphs in `packages/groups/fusion/src/graphs.zig`. X1 (`Block256MapCore` and its hooks) lives in `fwht256_core.qkh.hpp`; X3 also defines a horizontal two-branch graph.

## Graph

Graph `graph_x2_row_prepass_rmsnorm` (`packages/groups/fusion/src/graphs.zig`), one `MapCore` graph with a chained `in` slot:

```mermaid
flowchart LR
  subgraph G["graph x2_row_prepass_rmsnorm"]
    xin["row_x buffer<br/>bf16 [num_rows, row_len]"]
    w["rms_weight buffer<br/>bf16 [row_len]"]
    in["in slot<br/>RmsRowElemLoader + RmsWeightScalePrepass"]
    core["RowPrepassMapCore<br/>256 threads, 32 B smem"]
    st["store slot<br/>RmsRowStoreBf16"]
    out["out_buf buffer<br/>bf16 [num_rows, row_len]"]
    xin --> in
    w --> in
    in --> core
    core --> st
    st --> out
  end
```

Graph `graph_x3_tee_store` uses the smoke `MapCore` with `ScaleF32Hook` in the `in` slot and `Bf16TeeStore` in the `store` slot:

```mermaid
flowchart LR
  subgraph G2["graph x3_tee_store"]
    xin2["x_in buffer<br/>bf16 [N]"]
    in2["in slot<br/>Bf16ElemLoader + ScaleF32Hook"]
    core2["MapCore<br/>smoke contract"]
    st2["store slot<br/>Bf16TeeStore"]
    p1["out_primary buffer<br/>bf16 [N]"]
    p2["out_secondary buffer<br/>bf16 [N]"]
    xin2 --> in2
    in2 --> core2
    core2 --> st2
    st2 --> p1
    st2 --> p2
  end
```

`graph_x5_grouped_combine` is one `MapCore` graph with `GroupedBf16RouteLoader` in `in` and `GroupedWeightedCombineBf16` in `store`, both on `GroupedReduceMapCore`. `graph_x4_indexed_gather_scatter` is one `MapCore` graph with `IndexedGatherBf16` in `in` and `IndexedScatterBf16` in `store`. `graph_x3_horizontal_sibling` is a horizontal graph of two `MapCore` branches: branch 0 (`tg_offset 0`, `tg_count 1`) runs `ScaleF32Hook` into `StoreBf16Elem`, branch 1 (`tg_offset 1`, `tg_count 1`) runs `Bf16ElemLoader` into `Bf16TeeStore`; both read `x_in`.

| Hook or core | Slot or role | Graph(s) in `graphs.zig` |
|---|---|---|
| `RmsRowElemLoader`, `RmsWeightScalePrepass`, `RmsRowStoreBf16` | `in`, `store` | `graph_x2_row_prepass_rmsnorm` |
| `Bf16TeeStore` | `tee_store` | `graph_x3_tee_store`, `graph_x3_horizontal_sibling` |
| `IndexedGatherBf16`, `IndexedScatterBf16` | `indexed_gather`, `indexed_scatter` | `graph_x4_indexed_gather_scatter` |
| `GroupedBf16RouteLoader`, `GroupedWeightedCombineBf16` | `grouped_reduce` store | `graph_x5_grouped_combine` |
| `RowPrepassMapCore`, `GroupedReduceMapCore` | core bodies | `graph_x2_row_prepass_rmsnorm`, `graph_x5_grouped_combine` |

## Inputs and outputs

| Graph | Reads | Writes |
|---|---|---|
| `x2_row_prepass_rmsnorm` | `row_x` bf16 `[num_rows, row_len]`, `rms_weight` bf16 `[row_len]` | `out_buf` bf16 `[num_rows, row_len]` |
| `x3_tee_store` | `x_in` bf16 `[N]`, `scale` f32 | `out_primary`, `out_secondary` bf16 `[N]` |
| `x3_horizontal_sibling` | `x_in` bf16 `[N]`, `scale` f32 | `out_buf`, `out_primary`, `out_secondary` bf16 `[N]` |
| `x4_indexed_gather_scatter` | `src_table` bf16 `[src_table_len]`, `gather_idx` i32 `[N]`, `scatter_idx` i32 `[N]` | `dst_table` bf16 `[dst_table_len]` |
| `x5_grouped_combine` | `grouped_in` bf16 `[num_rows, num_groups, hidden_dim]`, `group_weights` f32 `[num_rows, num_groups]` | `out_combined` bf16 `[num_rows, hidden_dim]` |

Scalars: `num_rows`, `row_len`, `rms_eps` (X2); `total_elems`, `scale` (X3); `total_elems`, `src_table_len`, `dst_table_len` (X4); `num_rows`, `hidden_dim`, `num_groups` (X5).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | Loader `static float apply(ctx)`; X2 chains `RmsWeightScalePrepass` (`static float apply(float v, ctx) = v * rms_weight[col]`) behind `RmsRowElemLoader`. X4's `IndexedGatherBf16` is declared with role `indexed_gather` directly in the `in` slot. | Node and graph declarations: `packages/groups/fusion/src/graphs.zig`; units list: `packages/groups/fusion/units.zig`. |
| `store` | `static qs_bf16 apply(v, ctx)`; X3's `tee_store` writes two buffers; X5's `grouped_reduce` store writes one. | Same files. CPU reference hooks: `refX2*`, `refX3TeeStore`, `refX4*`, `refX5*` in `graphs.zig` (trace recorders only). |

## Dispatch

| Graph | Grid | Threadgroup | smem | Item in the X1-X5 test (see Tests) |
|---|---|---|---|---|
| `x2_row_prepass_rmsnorm` | `(num_rows, 1, 1)` | `(256, 1, 1)` | 32 | item 2 |
| `x3_tee_store` | `(1, 1, 1)` for `N = 64` | `(64, 1, 1)` | 0 | item 3 |
| `x3_horizontal_sibling` | `x3HorizontalSiblingGridX(N, 64)` = 2 branches x `ceil(N / 64)` | `(64, 1, 1)` | 0 | item 4 |
| `x4_indexed_gather_scatter` | `(1, 1, 1)` for `N = 64` | `(64, 1, 1)` | 0 | item 5 |
| `x5_grouped_combine` | `((total_out + 255) / 256, 1, 1)`, `total_out = num_rows * hidden_dim` | `(256, 1, 1)` | 0 | item 6 |

- Test inputs call `getOrCompileBundle` with the generated `x*_metal_fn` / `x*_metal_msl` and launch with `dispatchThreadgroups`. There is no typed dispatcher function for these graphs; the `wave2_ops.zig` and `wave2b_ops.zig` dispatchers cover Wave 2 only.
- `RowPrepassMapCore` maps one row per `blockIdx.x`. It returns on `row >= p.qs__op_num_rows`, on `row_len == 0u` and on `tid >= 256u`; it uses shared memory as `float[8]` for sub-group sums (`32` bytes).
- `GroupedReduceMapCore` flattens `idx = blockIdx.x * 256 + tid` over `num_rows * hidden_dim`; `row = idx / hidden_dim`, `col = idx % hidden_dim`. It returns on `num_rows == 0u || stride == 0u` (`stride = hidden_dim`) and on `idx >= total`.
- `MapCore` (`map_core.qkh.hpp`) flattens `idx = blockIdx.x * blockDim.x + threadIdx.x` over `total_elems`; `runPartitioned` is the horizontal branch body with `local_tg` and `branch_tgs`.
- No template argument; all graphs are tagged `smoke` in both build matrices (`PHASE1_AOT_MATRIX`, `DEVICE_SMOKE_GRAPHS`), order `fast_lossless`. `DEVICE_SMOKE_GRAPHS` has a `.backend = .metal` entry for each; `PHASE1_AOT_MATRIX` has a `.metal` and a `.cuda` entry for each. The GPU tests do not call `requireNax`.

## Exactness

- Math mode: from `math_mode.pipelineMathMode`, tag `smoke` follows `fromOrder(order)`; `fast_lossless` gives `fast` (`src/backend/math_mode.zig`).
- X2: pass 1 sums `x * x` in f32 per thread (`col = tid; col < row_len; col += 256`), reduces each 32-lane warp with `qs_simd32_sum_precise`, stores the eight sub-group sums to `sm_warp[sg32]`, sub-group 0 reduces them with `qs_simd32_sum_precise`, `inv_rms = qs_rsqrt_precise(total / row_len + rms_eps)`; pass 2 stores `bf16_rne(x * inv_rms * rms_weight[col])`.
- X3: `Bf16TeeStore` rounds `f32_to_bf16_rne(v)` once and writes the same value to both outputs.
- X4: `IndexedGatherBf16` returns `0.0f` when `raw_idx < 0` or `>= src_table_len`; `IndexedScatterBf16` skips the store when `raw_idx < 0` or `>= dst_table_len`. Non-atomic scatter assumes injective live indices.
- X5: `sum = qs_fma(x_g, group_weights[route], sum)` for `g = 0; g < num_groups; ++g`, then `qs_bf16_from_f32_hw(sum)`; the test requires 0-ULP equality with `qs.ext.llm.combine` and the CPU FMA reference.
- X3 `ScaleF32Hook` computes `x * scale`; `StoreBf16Elem` rounds once with RNE. In `fusion_x.zig` all X1-X5 outputs are compared bit-exact (`expectEqual`) against the CPU references; X2 compares against a CPU reference that replays the 8x32 butterfly tree and the `bf16_rne(x * inv_rms * weight)` formula.

## Tests

- `fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine` in `src/gpu_tests/fusion_x.zig` (items 1 to 6).
- `fusion Class-B extensions X1-X5: fail-closed contract refusals and Horizontal validation` in `packages/groups/fusion/src/root.zig`.

## Limits

- X4 indexes are `int32`. `IndexedGatherBf16` returns `0.0f` on `raw_idx < 0 || (qs_u32)raw_idx >= src_table_len`; `IndexedScatterBf16` stores only when `raw_idx >= 0 && (qs_u32)raw_idx < dst_table_len`. So out-of-range indices do not alias index 0. Duplicate live scatter indices are not supported by the non-atomic `IndexedScatterBf16`.
- X5 has no bounds validation inside the hook; the caller passes `num_rows`, `hidden_dim`, `num_groups` matching the buffers. `GroupedReduceMapCore` returns without writing on `num_rows == 0u || stride == 0u` (the test checks this with an empty launch).
- X2 returns at once on `row_len == 0u` (`RowPrepassMapCore`).
- X5 does not check `num_groups`; with `num_groups == 0` the loop does not run and the store writes `qs_bf16_from_f32_hw(0.0f)`.
- These graphs run only in GPU tests; no runtime path selects them.
