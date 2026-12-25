# smoke_bf16_hooks

`smoke_bf16_hooks.qkh.hpp` holds three portable element-wise hooks for `MapCore`: `Bf16ElemLoader` (reads one BF16 element from `x_in[col_idx]` as float), `ScaleF32Hook` (multiplies a float by the `scale` scalar), and `StoreBf16Elem` (rounds a float to BF16 with RNE and writes `out_buf[col_idx]`). They are the smoke graphs' parts: `Bf16ElemLoader` and `StoreBf16Elem` build the identity map and `ScaleF32Hook` builds the scaled map, and the same hooks are reused by Wave 2A and several extension graphs.

## Graph

The three hooks fill `in` and `store` slots of `MapCore`. A file of hooks has no core of its own. Graphs in `packages/groups/fusion/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G1["graph smoke_map_identity"]
    x1["x_in buffer<br/>bf16 [total_elems]"]
    in1["in slot<br/>Bf16ElemLoader"]
    c1["MapCore<br/>64 threads"]
    st1["store slot<br/>StoreBf16Elem"]
    y1["out_buf buffer<br/>bf16 [total_elems]"]
    x1 --> in1
    in1 --> c1
    c1 --> st1
    st1 --> y1
  end

  subgraph G2["graph smoke_map_scaled"]
    x2["x_in buffer"]
    in2["in slot<br/>ScaleF32Hook"]
    pro2["prologue<br/>Bf16ElemLoader"]
    c2["MapCore<br/>64 threads"]
    st2["store slot<br/>StoreBf16Elem"]
    y2["out_buf buffer"]
    sc["scale scalar f32"]
    x2 --> pro2
    sc --> in2
    pro2 --> in2
    in2 --> c2
    c2 --> st2
    st2 --> y2
  end
```

`ScaleF32Hook` is a `hook_prologue` node whose `prologue` field points at `Bf16ElemLoader`, so the `in` slot holds the chain loader then scale. Cores that take them: `MapCore` (`map_core.qkh.hpp`) in `smoke_map_identity`, `smoke_map_scaled`, `graph_x3_tee_store`, `graph_x3_horizontal_sibling`, the Wave 2A elementwise graphs, and several extension graphs (`x3` tee store, `x12`, `x13`, `x16`); `TypedSmemMapCore` in `smoke_map_typed_smem_tidx`. `StoreBf16Elem` also fills the `store` slot of the GEMV graph `linear_rms_scale` (`graph_linear_rms_scale` is a `GemvCore` graph).

## Inputs and outputs

| Hook | Slot | Reads | Writes |
|---|---|---|---|
| `Bf16ElemLoader` | `in` (source_loader) | `x_in` bf16 element at `col_idx` | float |
| `ScaleF32Hook` | `in` prologue hook | float value, scalar `scale` f32 | `x * scale` |
| `StoreBf16Elem` | `store` (hook_epilogue) | float value | `out_buf` bf16 buffer rw at `col_idx` |

No node context beyond `col_idx`; the loader declares `col_idx`, the store declares `row_idx` and `col_idx`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | Loader `apply(ctx) -> float` from BF16 (type pair BF16 to F32) and optional `hook_prologue` chain `apply(v, ctx) -> float`. | Nodes: `packages/groups/fusion/src/graphs.zig` (`node_bf16_elem_loader`, `node_scale_f32_hook`, `node_store_bf16_elem`). Graphs and matrices: same file. Header list: `packages/groups/fusion/units.zig`. |
| `store` | Epilogue `apply(float, ctx) -> qs_bf16` that writes `out_buf`. | Same files. |

## Dispatch

- The hooks add no launch of their own; the graph's `MapCore` sets grid and threadgroup. The smoke GPU test launches `.{ (n + 63) / 64, 1, 1 }, .{ 64, 1, 1 }`; the Wave 2A dispatchers in `wave2_ops.zig` launch `.{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 }` (or `count` in place of `total`).
- No function constants or template arguments. Attributes `QS_METAL_ATTRS`.
- Tag `smoke` in both matrices; backends Metal and CUDA in `PHASE1_AOT_MATRIX`. `DEVICE_SMOKE_GRAPHS_HEAD` is Metal only.

## Exactness

- `fast_lossless` order maps to math mode `fast` for the `smoke` tag.
- `Bf16ElemLoader` uses `qs_bf16_to_f32`. `ScaleF32Hook` is one float multiply `x * scale`; `StoreBf16Elem` rounds once with `qs_f32_to_bf16_rne` and returns the stored value.
- The `smoke_map_scaled` test expects subnormal inputs to follow the probed FP32 subnormal mode of the device (flush to zero or IEEE); normal values and `+0.0`/`-0.0` are exact.

## Tests

- `gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)` in `src/gpu_tests/fusion.zig`.
- `gpu: #667 quickgroup-fusion qs_fus__smoke_map_typed_smem_tidx 0-ULP vs CPU ref` in `src/gpu_tests/fusion.zig`.
- Zero-overhead proof for `smoke_map_identity`: `packages/groups/fusion_zero_overhead_check.zig`.
- `fusion: emitRootHeaderBody, collectUniqueHeaders, and emitDeviceKernelBody are unit-ready` in `packages/groups/fusion/src/root.zig` (checks `collectUniqueHeaders` returns `map_core.qkh.hpp` then `smoke_bf16_hooks.qkh.hpp`).
- `gpu: wave2 family1 elementwise/gating MapCore parity (9 KGDAG graphs, 10 legacy helpers)` in `src/gpu_tests/fusion_wave2.zig` (uses `StoreBf16Elem` for 6 of the 9 graphs).
- `fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine` in `src/gpu_tests/fusion_x.zig`.

## Limits

- `StoreBf16Elem` writes exactly one element per thread at `col_idx`; it is not a tiled or strided store.
- `ScaleF32Hook` ignores all coordinates; it only multiplies by `scale`.
- `StoreBf16Elem` also fills the `store` slot of the GEMV graph `linear_rms_scale`, whose comment names `RmsScalePrologue` and `Bf16Loader`; those two are other nodes (`node_rms_scale_prologue`, `node_bf16_weight_loader`), not in this file.
