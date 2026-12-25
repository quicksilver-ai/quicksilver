# wave2_elem_hooks

`wave2_elem_hooks.qkh.hpp` holds 12 portable element-wise and gating hooks for `MapCore`. It has no core and no standalone kernel: each hook fills the `in` or `store` slot of a Wave 2A family-1 graph in `packages/groups/fusion/src/wave2_graphs.zig`. They cover SiLU, two-sigmoid activation, split and clamped SwiGLU, shared-expert gate add, row broadcast (f32 and bf16), GDN gate precompute in compact and Hugging Face-packed form, and an f32 element store. The walk order is `in` hook, then `MapCore`, then `store` hook.

## Graph

A file of hooks: the table shows which slot each hook fills and the graph that takes it.

| Hook | Slot | Graph (`wave2_graphs.zig`) |
|---|---|---|
| `Wave2SiluF32Hook` | `in` (hook_prologue after `ScaleF32Hook` <- `Bf16ElemLoader`) | `wave2_silu_bf16` |
| `Wave2TwoSigmoidF32Hook` | `in` (prologue chain) | `wave2_hc_inj_act_bf16` |
| `Wave2SwigluSplitLoader` | `in` (source_loader) | `wave2_swiglu_split_bf16` |
| `Wave2ClampedSwigluLoader` | `in` (source_loader) | `wave2_clamped_swiglu_bf16` |
| `Wave2SharedExpertGateAddLoader` | `in` (source_loader) | `wave2_shared_expert_gate_add_bf16` |
| `Wave2BroadcastRowF32Loader` | `in` (source_loader) | `wave2_broadcast_row_scale_f32` |
| `Wave2BroadcastRowBf16Loader` | `in` (source_loader) | `wave2_broadcast_row_bf16` |
| `Wave2GdnCompactALoader` | `in` (source_loader) | `wave2_gdn_gates_compact` |
| `Wave2GdnHfBetaLoader` | `in` (source_loader) | `wave2_gdn_hf_gates` |
| `Wave2StoreF32Elem` | `store` (hook_epilogue) | `wave2_broadcast_row_scale_f32` |
| `Wave2GdnCompactTeeStore` | `store` (tee_store, 2 outputs) | `wave2_gdn_gates_compact` |
| `Wave2GdnHfGatesTeeStore` | `store` (tee_store, 2 outputs) | `wave2_gdn_hf_gates` |

Two of the nine graphs in detail. Graph `wave2_silu_bf16`, prologue chain then the SiLU hook:

```mermaid
flowchart LR
  subgraph G["graph wave2_silu_bf16"]
    x["x_in buffer<br/>bf16 [total_elems]"]
    l["Bf16ElemLoader<br/>in prologue"]
    sc["ScaleF32Hook<br/>in prologue"]
    h["Wave2SiluF32Hook<br/>in slot"]
    core["MapCore<br/>256 threads"]
    st["StoreBf16Elem<br/>store slot"]
    out["out_buf buffer<br/>bf16 [total_elems]"]
    x --> l
    l --> sc
    sc --> h
    h --> core
    core --> st
    st --> out
  end
```

Graph `wave2_gdn_gates_compact`, two inputs and two outputs, TeeStore:

```mermaid
flowchart LR
  subgraph G2["graph wave2_gdn_gates_compact"]
    a["a_raw buffer<br/>bf16 [count]"]
    in2["in slot<br/>Wave2GdnCompactALoader"]
    core2["MapCore<br/>256 threads"]
    st2["store slot<br/>Wave2GdnCompactTeeStore"]
    b["b_raw buffer<br/>bf16 [count]"]
    g["g_out buffer<br/>f32 [count]"]
    beta["beta_out buffer<br/>f32 [count]"]
    a --> in2
    in2 --> core2
    core2 --> st2
    b --> st2
    st2 --> g
    st2 --> beta
  end
```

Wiring: `graphs.zig` calls `wave2_graphs_mod.build(graph_smoke_map_identity.single.map.contract, &node_scale_f32_hook, &node_store_bf16_elem)`. The nodes are declared in `wave2_graphs.zig` (`node_wave2_*`); the `in` slot contract is `WAVE2_ELEM_IN_SLOT` (BF16 to F32 or F32 to F32), the `store` slot contract `WAVE2_ELEM_STORE_SLOT` (F32 to BF16 or F32 to F32).

## Inputs and outputs

| Graph | Reads | Writes | Scalars |
|---|---|---|---|
| `wave2_silu_bf16` | `x_in` bf16 `[count]` | `out_buf` bf16 `[count]` | `scale` f32 |
| `wave2_hc_inj_act_bf16` | `x_in` bf16 `[count]` | `out_buf` bf16 `[count]` | `scale` f32 |
| `wave2_swiglu_split_bf16` | `gate_up` bf16 `[m_rows, 2 * inter]` | `out_buf` bf16 `[m_rows * inter]` | `inter`, `total_elems` |
| `wave2_clamped_swiglu_bf16` | `gate`, `up` bf16 `[count]` | `out_buf` bf16 `[count]` | `limit` f32 |
| `wave2_shared_expert_gate_add_bf16` | `routed`, `shared_down` bf16 `[s_len * hidden]`, `sg_logit` bf16 `[s_len]` | `out_buf` bf16 `[s_len * hidden]` | `hidden` |
| `wave2_broadcast_row_scale_f32` | `s_row` f32 `[m_rows]` | `s_blk` f32 `[nb * m_rows]` | `m_rows` |
| `wave2_broadcast_row_bf16` | `src_row` bf16 `[cols]` | `out_buf` bf16 `[rows * cols]` | `cols` |
| `wave2_gdn_gates_compact` | `a_raw`, `b_raw` bf16 `[count]` | `g_out`, `beta_out` f32 `[count]` | none |
| `wave2_gdn_hf_gates` | `a_or_ba` (or `a_or_ba` + `b_sep`) bf16, `a_log` f32 `[hv]`, `dt_bias` bf16 `[hv]` | `g_out`, `beta_out` f32 `[s_len * hv]` | `hv`, `packed_ba` |

Shapes are the minimum element counts that the validators in `packages/groups/fusion/src/wave2_ops.zig` (`validate.siluBf16`, `validate.hcInjActBf16`, `validate.swigluSplitBf16`, `validate.clampedSwigluBf16`, `validate.sharedExpertGateAddBf16`, `validate.broadcastRowScaleF32`, `validate.broadcastRowBf16`, `validate.gdnGatesCompact`, `validate.gdnHfGates`) pass to `checkTensor`. `s_row` in `broadcast_row_scale_f32` is indexed as `s_row[col_idx % m_rows]`, so `encodeBroadcastF32(src, dst, rows, cols)` passes `m_rows = cols` and `total = rows * cols`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader `apply(ctx) -> float` (optionally chained behind `hook_prologue` hooks whose `apply(v, ctx) -> float` runs first). The hook's Ctx has only the operands and coordinates it declares. | Nodes and graphs: `packages/groups/fusion/src/wave2_graphs.zig` (family 1, `ALL_WAVE2_GRAPHS`). Encoders and CPU reference: `wave2_ops.zig` (`pub fn Dispatcher(comptime fusion_gen: type) type`, whose struct holds the `GraphId` enum; `cpu_ref`). Header list: `packages/groups/fusion/units.zig`. |
| `store` | An epilogue `apply(v, ctx) -> value`; `tee_store` nodes write two output buffers. | Same files. |

## Dispatch

- Every encoder launches `.{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 }` (`count` in place of `total` where the encoder takes a count), with `ceilDivPos(a, b) = ((a - 1) / b) + 1`. Threadgroup memory 0, for all nine graphs. Encoders: `encodeSiluBf16`, `encodeHcInjActBf16`, `encodeSwigluSplitBf16`, `encodeClampedSwigluBf16`, `encodeSharedExpertGateAddBf16`, `encodeBroadcastRowScaleF32`, `encodeBroadcastF32`, `encodeBroadcastRowBf16`, `encodeGdnGatesCompact`, `encodeGdnHfGates` in `packages/groups/fusion/src/wave2_ops.zig` (called as `kg_fusion.wave2_ops.Dispatcher(fusion_gen)`).
- No function constants or template arguments. `MapCore` uses `QS_METAL_ATTRS`. Each encoder first calls its `validate.*` function, then `validateGraph`, which calls `qs.op_contract.validate` (row-contiguous layout for every bound tensor), before encoding.
- Tag `qwen4`, `fast_lossless` order, Metal only (`METAL_ONLY_BACKEND`); the tests call `requireNax` before running.

## Exactness

- Math mode `mlx_safe` for the `qwen4` tag (`math_mode.groupMathMode`).
- All transcendentals use the precise owners in `qs_kernel.h`: `qs_silu_precise_f32`, `qs_sigmoid_precise_f32`, `qs_softplus_thresh20_precise_f32`, `qs_exp_precise_f32`. BF16 outputs round once with `qs_f32_to_bf16_rne`.
- Per hook: `Wave2SiluF32Hook` returns `silu(x)`; `Wave2TwoSigmoidF32Hook` returns `2 * sigmoid(x)`; `Wave2SwigluSplitLoader` returns `silu(g) * u` from `gate_up[row * 2 * inter + col]` and `+ inter`; `Wave2ClampedSwigluLoader` clamps `g = min(g, limit)` and `u = clamp(u, -limit, limit)` when `limit > 0`, then `silu(g) * u`; `Wave2SharedExpertGateAddLoader` returns `routed + sigmoid(sg_logit[s]) * shared_down`; `Wave2GdnCompactALoader` returns `-(softplus(a) + 0.05)` and `Wave2GdnCompactTeeStore` writes `beta = sigmoid(b)`; `Wave2GdnHfBetaLoader` returns `b_sep` and `Wave2GdnHfGatesTeeStore` writes `g = -exp(a_log[h]) * softplus(a + dt_bias[h])` and `beta = sigmoid(b)`.
- GPU tests: SiLU, two-sigmoid, split and clamped SwiGLU, shared-expert gate add allow 1 BF16 ULP (`expectUlp`); the f32 broadcast, bf16 broadcast are bit-exact (`expectEqual`); GDN compact and HF gates compare f32 within `(1e-6, 1e-5)` (`expectNear`).

## Tests

- `gpu: wave2 family1 elementwise/gating MapCore parity (9 KGDAG graphs, 10 legacy helpers)` in `src/gpu_tests/fusion_wave2.zig`.
- `gpu: wave2 families 1-3 fail-closed InvalidShape probes (MapCore, StridedLayoutCore, RowNormQuantCore)` in `src/gpu_tests/fusion_wave2.zig`.
- `fusion Wave 2A: all 27 KGDAG model-op graphs validate on Metal and emit clean C++14` in `packages/groups/fusion/src/root.zig`.
- `fusion Wave 2A: CPU reference oracle self-checks (involution, roundtrips, exact quant/norm)` in `packages/groups/fusion/src/root.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` (checks that `wave2_silu_bf16` hits its precompiled entry).

## Limits

- All checks are runtime checks in the `validate.*` functions and return `error.InvalidShape`:
  - `siluBf16`, `hcInjActBf16`: `count == 0 or !std.math.isFinite(scale)`. `clampedSwigluBf16`: `count == 0 or !std.math.isFinite(limit)`. `gdnGatesCompact`: `count == 0`.
  - `swigluSplitBf16`: `m_rows == 0 or inter == 0`. `sharedExpertGateAddBf16`: `s_len == 0 or hidden == 0`. `gdnHfGates`: `s_len == 0 or hv == 0`. `broadcastRowScaleF32`: `m_rows == 0 or nb == 0`. `broadcastRowBf16`: `rows == 0 or cols == 0`.
  - Shape products use `checkedMulU32` / `checkedMulU64`, which refuse overflow.
  - Every tensor goes through `checkTensor(t, expected_dtype, min_elems)`, which refuses a wrong dtype, a layout that is not `.row_contiguous`, fewer than `min_elems` elements, and a null buffer when `min_elems > 0`.
- `gdn_hf_gates` with `packed_ba = 1`: `Wave2GdnHfBetaLoader` still reads `b_sep[col_idx]`, and `encodeGdnHfGates` binds `a_or_ba` to the `b_sep` slot so that read stays in bounds. `Wave2GdnHfGatesTeeStore` ignores that value and reads `b = a_or_ba[t * 2 * hv + h]` and `a = a_or_ba[t * 2 * hv + hv + h]`. When `packed_ba = 0`, it uses `a = a_or_ba[col_idx]` and `b = b_sep[col_idx]`.
- These graphs are Metal-only; the CUDA and HIP nodes are absent in `METAL_ONLY_BACKEND`.
- No runtime path calls these graphs today; only the GPU tests do.
