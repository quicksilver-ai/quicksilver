# x8_x17_extensions

`x8_x17_extensions.qkh.hpp` holds Metal-only hooks and four cores for the Class-B fusion extensions X8, X9, X11 to X16: `IntMapCore` with a route histogram (X8), `FixedPointScatterU32` (X9), `MaskedRowSoftmaxCore` with `TreeWindowMaskHook` (X11), `CausalConvStencilLoader` (X12), `DualStreamLoaderBf16` (X13), `RowArgmaxMapCore` (X14), `RowBoundedTopKMapCore` (X15), and `Int8PerChannelDequantLoader` (X16). The file name also contains X17, but no X17 struct is present. X8, X11, X14 and X15 use cores from this file (`IntMapCore`, `MaskedRowSoftmaxCore`, `RowArgmaxMapCore`, `RowBoundedTopKMapCore`). X9, X12, X13 and X16 use the smoke `MapCore` contract. All are Metal only.

## Graph

Graph `graph_x11_tree_window_mask` (`packages/groups/fusion/src/graphs.zig`):

```mermaid
flowchart LR
  subgraph G["graph x11_tree_window_mask"]
    xin["row_x buffer<br/>bf16 [num_rows, row_width]"]
    ld["RmsRowElemLoader"]
    m["attn_mask buffer<br/>u8 [num_rows, row_width]"]
    in["in slot<br/>TreeWindowMaskHook"]
    core["MaskedRowSoftmaxCore<br/>256 threads, 256 B smem"]
    st["store slot<br/>RmsRowStoreBf16"]
    out["out_buf buffer<br/>bf16 [num_rows, row_width]"]
    xin --> ld
    ld --> in
    m --> in
    in --> core
    core --> st
    st --> out
  end
```

Graph `graph_x14_row_argmax` uses `RmsRowElemLoader` in the `in` slot and `RowArgmaxStore` in the `store` slot; graph `graph_x15_bounded_topk` uses the same loader and `BoundedTopKStore`. The remaining graphs:

| Graph | Core | `in` slot (role) | `store` slot |
|---|---|---|---|
| `graph_x8_route_histogram` | `IntMapCore` | `RouteHistogramLoader` | `RouteHistogramStore` |
| `graph_x9_fixed_point_scatter` | smoke `MapCore` | `Bf16ElemLoader` | `FixedPointScatterU32` |
| `graph_x12_causal_conv_stencil` | smoke `MapCore` | `CausalConvStencilLoader` | `StoreBf16Elem` |
| `graph_x13_dual_stream_loader` | smoke `MapCore` | `DualStreamLoaderBf16` | `StoreBf16Elem` |
| `graph_x16_int8_per_channel` | smoke `MapCore` | `Int8PerChannelDequantLoader` | `StoreBf16Elem` |

## Inputs and outputs

| Graph | Reads | Writes |
|---|---|---|
| `x8_route_histogram` | `route_ids` i32 `[total_elems]` | `expert_counts` u32 `[num_experts]`, incremented atomically |
| `x9_fixed_point_scatter` | `x_in` bf16 `[total_elems]`, `scatter_idx` i32 `[total_elems]` | `dst_fp_acc` u32 `[dst_table_len]` (atomic add), `dst_fp_hi` u32 same (atomic add), `dst_ovf_flags` u32 `[1]` (atomic or), `dst_row_ovf` u32 `[ceil(rows / 32)]` (atomic or) |
| `x11_tree_window_mask` | `row_x` bf16 `[num_rows, row_width]`, `attn_mask` u8 `[num_rows, row_width]` | `out_buf` bf16 `[num_rows, row_width]` |
| `x12_causal_conv_stencil` | `x_in` bf16 `[C]`, `conv_w` bf16 `[C, 4]`, `conv_state` bf16 `[3, C]` | `out_buf` bf16 `[C]`, `conv_state` shifted in place |
| `x13_dual_stream_loader` | `stream_a`, `stream_b` bf16 `[total_elems]`, scalars `alpha`, `beta` f32 | `out_buf` bf16 `[total_elems]` |
| `x14_row_argmax` | `row_x` bf16 `[num_rows, row_width]` | `argmax_ids` i32 `[num_rows]` |
| `x15_bounded_topk` | `row_x` bf16 `[num_rows, row_width]`, `row_k_bounds` u32 `[num_rows]`, scalar `max_k` | `topk_ids` i32 `[num_rows, max_k]` |
| `x16_int8_per_channel` | `q_i8` i8 `[total_elems]`, `ch_scales` f32 `[num_heads * head_dim]`, `ch_means` f32 same; scalars `head_dim`, `num_heads` | `out_buf` bf16 `[total_elems]` |

The `x1_x5` hooks `RmsRowElemLoader` and `RmsRowStoreBf16` live in `x1_x5_extensions.qkh.hpp` and serve the `in` and `store` slots of X11, X14 and X15.

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | Loader hook `static apply(ctx)`; its result type is fixed per graph (`qs_i32` for X8, `float` for the rest). X11, X14 and X15 use `RmsRowElemLoader` chained ahead of their own hook and read `row_x` at `(row_idx, col_idx)`. | Nodes and graphs: `packages/groups/fusion/src/graphs.zig`; units list: `packages/groups/fusion/units.zig`. |
| `store` | Hook `static apply(v, ctx)`; X8 returns `qs_u32` from a `qs_i32` input; X9 returns `qs_u32` from a `float`; the rest return `qs_bf16`. | Same files. CPU reference hooks: `refX8RouteHistogram` .. `refX16Int8Dequant` in `graphs.zig` (trace recorders). |

## Dispatch

| Graph | Grid | Threadgroup | smem | Test item in `fusion_x.zig` |
|---|---|---|---|---|
| `x8_route_histogram` | `(ceil(total_elems / 256), 1, 1)`; test uses `(1, 1, 1)` for 18 routes | `(256, 1, 1)` | 0 | X8 |
| `x9_fixed_point_scatter` | `(ceil(total_elems / blockDim.x), 1, 1)` via `MapCore`; test uses `(1, 1, 1)` | `(32, 1, 1)` | 0 | X9 |
| `x11_tree_window_mask` | `(num_rows, 1, 1)` | `(256, 1, 1)` | 256 | X11 |
| `x12_causal_conv_stencil` | `(ceil(total_elems / blockDim.x), 1, 1)` via smoke `MapCore`; test uses `(1, 1, 1)` for `C = 32` | `(32, 1, 1)` | 0 | X12 |
| `x13_dual_stream_loader` | `(ceil(total_elems / 32), 1, 1)` in test | `(32, 1, 1)` | 0 | X13 |
| `x14_row_argmax` | `(num_rows, 1, 1)` | `(256, 1, 1)` | 2048 | X14 |
| `x15_bounded_topk` | `(num_rows, 1, 1)` | `(256, 1, 1)` | 2048 | X15 |
| `x16_int8_per_channel` | `(ceil(total_elems / 32), 1, 1)` in test | `(32, 1, 1)` | 0 | X16 |

- X8 `IntMapCore`: `idx = QS_BLOCK_IDX_X() * 256u + tid`, `if (idx >= p.qs__op_total_elems) return;`; sets `coord.col_idx = idx`, `coord.row_len = total_elems`.
- X11 `MaskedRowSoftmaxCore`: shared memory holds `sm_vals[0..8]` at offset 0, `sm_any[0..8]` (`u32`) at offset 64, `sm_sums[0..8]` at offset 128. Three passes with `QS_BARRIER_TG()`.
- X14 `RowArgmaxMapCore` and X15 `RowBoundedTopKMapCore`: shared memory is `float[256] + u32[256]` and `u32 ord[256] + u32 idx[256]` respectively (2048 bytes each).
- No template argument or function constant. Graphs tagged `smoke` in `PHASE1_AOT_MATRIX` and `DEVICE_SMOKE_GRAPHS` (Metal only; no CUDA entry). Tests launch `MapCore`-based graphs directly through `getOrCompileBundle`; there is no typed dispatcher for these graphs.

## Exactness

- Math mode: `smoke` tag follows `fromOrder(order)`; `fast_lossless` gives `fast`.
- X8: atomic add `qs_atomic_add_u32(&expert_counts[route_id], 1)` only for `0 <= route_id < num_experts`; out-of-range routes return 0 and write nothing.
- X9: out-of-range `raw_idx` is skipped. For `|v| < 32.0f`: `qs_atomic_add_u32(dst_fp_acc[idx], (u32)(i32)qs_rint_rne(v * 4194304.0f))`. Otherwise clamp `v` to `[-2147483648, 2147483648]` with `qs_clamp_f32`, `hi = (i32)(fc * 0.03125f)`, `lo = (i32)qs_rint_rne((fc - (f32)hi * 32.0f) * 4194304.0f)`, add `lo` and `hi` atomically, OR `1` into `dst_ovf_flags[0]`, and set bit `row_idx & 31` of `dst_row_ovf[row_idx >> 5]` where `row_idx = idx / n_out`.
- X11: `TreeWindowMaskHook` returns `v` when the mask byte is nonzero, else `-inf` (`0xFF800000`). The softmax ignores `-inf` entries; masked keys get weight `0.0f`; a fully masked row writes `0.0f`; an unmasked NaN propagates.
- X12: `acc` starts at `0.0f` and accumulates `f32(s0) * w0 + acc`, then `f32(s1) * w1 + acc`, `f32(s2) * w2 + acc`, `x_cur * w3 + acc`; it shifts `conv_state` rows 1 to 0, 2 to 1, and writes the exact `x_cur` BF16 bits to row 2 in place. `StoreBf16Elem` rounds the returned float with `qs_f32_to_bf16_rne`.
- X13: `a * alpha + b * beta` in f32, one `bf16_rne` store.
- X14: `qs_argmax_better_mlx(fv, col, best_v, best_i)` over `col = tid; col < width; col += 256`, then `QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx)`; thread 0 stores `(i32)win`. Lowest index wins on a tie; NaNs follow the MLX order.
- X15: for each `slot < max_k` that is below `k` (see Limits): skip NaN and `-inf`, order `qs_f32_to_ord(cur)`, tie-break by lowest `j`, keep only entries below `(prev_ord, prev_idx)`; 256-thread reduction with `QS_BARRIER_TG()` per stride; pads with `-1` when `slot >= k` or no candidate is left.
- X16: `qs_int8_per_channel_dequant_f32(q_i8[idx], ch_scales[stat_idx], ch_means[stat_idx])` with `ch = idx % head_dim`, `head = (idx / head_dim) % num_heads`, `stat_idx = head * head_dim + ch`.
- Tests: X8, X9, X12, X13, X14, X15, X16 outputs are bit-exact (`expectEqual`) against the CPU reference or production `qs.ext.llm.*`; X11 checks BF16 floors (`expectBf16Floors`, 1 ULP relative tolerance for finite rows), `0x0000` for fully masked rows, and `expectAllNan` for the NaN sub-case.

## Tests

- `fusion X8-X16: Metal GPU parity for RouteHistogram, FixedPointScatter, MaskedSoftmax, CausalConv, DualLoader, Argmax, BoundedTopK, Int8PerChannel` in `src/gpu_tests/fusion_x.zig`.
- `fusion Class-B extensions X8, X9, X11-X16: fail-closed contract refusals` in `packages/groups/fusion/src/root.zig`.

## Limits

- X8 is non-deterministic only in atomic order; the sum of increments is deterministic. `IntMapCore` has no stride loop: each thread handles one `idx`, so the grid must have at least `ceil(total_elems / 256)` threadgroups of 256.
- X9 computes `row_idx = (ctx.qs__op_n_out > 0u) ? (idx / ctx.qs__op_n_out) : 0u`, so with `n_out == 0` every overflow sets bit 0 of `dst_row_ovf[0]`. It always writes `dst_ovf_flags[0]`; nothing checks the buffer sizes.
- X11 reduces with `qs_simd_max_fast` and `qs_simd_sum_fast`, which on Metal are `metal::simd_max` and `metal::simd_sum` (`qs_kernel.h`), not the fixed-order precise butterflies. The core loops `col = tid; col < width; col += 256`, so any `row_width` works; it returns on `width == 0u`. Rows are independent.
- X12 is a fixed `k = 4` stencil on one token position; it has no time length parameter and reads `x_in[ch]` for the current position.
- X15 computes `cap_k = (max_k <= 64) ? max_k : 64` (`kMaxBoundedK = 64`) and `k = (req_k < cap_k) ? req_k : cap_k` with `req_k = row_k_bounds[row]`. The loop runs `slot = 0; slot < max_k`; for `slot >= k` it stores `-1`, so for `max_k > 64` the slots from 64 up to `max_k - 1` are written as `-1` even if the row has more candidates. For large vocab or large `k` the comment points to `SamplingTopkShardCore`.
- No runtime path calls these graphs today; only the GPU tests do.
