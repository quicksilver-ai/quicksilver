# map_core

`MapCore` is the flat elementwise core of the fusion kernel group: one thread reads one element through the `in` slot and writes one element through the `store` slot. `TypedSmemMapCore` is a smoke core that also exercises every typed threadgroup shared-memory element type.

## Graph

One real graph, `graph_smoke_map_identity` (`packages/groups/fusion/src/graphs.zig`): `MapCore` with `.in = Bf16ElemLoader` and `.store = StoreBf16Elem`.

```mermaid
flowchart LR
  xin["x_in buffer<br/>bf16"] --> in["in slot<br/>Bf16ElemLoader"]
  in --> core["MapCore<br/>run"]
  p["total_elems<br/>u32"] --> core
  core --> store["store slot<br/>StoreBf16Elem"]
  store --> out["out_buf buffer<br/>bf16"]
```

Other graphs use the same core with other slots: `graph_smoke_map_scaled` (`ScaleF32Hook <- Bf16ElemLoader`), `graph_drf04_swiglu` (`SplitGateUpSwigluLoader` / `StoreBf16HwElem`), `graph_x3_tee_store`, both branches of `graph_x3_horizontal_sibling`, `graph_map_hint8_to_bf16`, and the Wave 2A family 1 elementwise graphs (9 graphs). `graph_smoke_map_typed_smem_tidx` uses `TypedSmemMapCore` with `Bf16ElemLoader` and `StoreBf16Elem`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_in` (example) | bf16 | any 1-D stream, `total_elems` elements | flat, indexed by `col_idx` |
| `out_buf` (example) | bf16 | same count as the input | flat, indexed by `col_idx` |
| `total_elems` | u32 scalar | one value, in Params | field `qs__op_total_elems` |

The core sets `col_idx = idx`, `row_len = total_elems`, all other coordinates zero, `lane_idx` and `warp_idx` from the hardware. Each graph's buffers are the union of its slot operands.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | a loader or prologue chain (`in_arity = 0` source, or `x -> x` hook) producing the value type the slot contract accepts (bf16 -> f32 or f32 -> f32 in most graphs) | slot contracts in `packages/groups/fusion/src/graphs.zig` (`SMOKE_MAP_SLOT_CONTRACTS`, `PR1B_IN_SLOT_BF16`, `graph_map_hint8_to_bf16`) and `packages/groups/fusion/src/wave2_graphs.zig` (`WAVE2_ELEM_IN_SLOT`) |
| `store` | an epilogue chain taking the core value and writing the output buffer | the matching `store` contracts in the same files |

The C++ hooks for these slots are in `smoke_bf16_hooks.qkh.hpp`, `drf04_hooks.qkh.hpp`, `x1_x5_extensions.qkh.hpp`, `wave2_elem_hooks.qkh.hpp` and the other group hook files.

## Dispatch

- Grid: 1-D, one thread per element; the threadgroup size is chosen by the caller. The smoke test in `src/gpu_tests/fusion.zig` launches `((n + 63) / 64, 1, 1)` x `(64, 1, 1)`; `launchDrf04` launches `((total + 255) / 256, 1, 1)` x `(256, 1, 1)`; the Wave 2A family 1 encoders launch `(ceilDivPos(count, 256), 1, 1)` x `(256, 1, 1)` (or `total` in place of `count`). `MapCore::run` returns at runtime on `if (idx >= p.qs__op_total_elems) return;`.
- `TypedSmemMapCore`: the GPU test launches `((n + 31) / 32, 1, 1)` x `(32, 1, 1)`; nine typed shared arrays of 32 entries each (`SMOKE_TYPED_SMEM_DECLS`), no other shared memory. Emits `QS_METAL_MIN_TIDX_ATTRS`.
- `MapCore` has no function constants. The generated entry point is `qs_fus__<graph id>`; `Binding` is generated per graph.
- `runPartitioned` is called by the horizontal composite entry point for `graph_x3_horizontal_sibling`; it loops with stride `(qs_u64)branch_tgs * (qs_u64)bdx`.
- Dispatch callers: `packages/groups/qwen4/src/candidates_pr1b.zig` (`launchDrf04`), `packages/groups/fusion/src/wave2_ops.zig` (the `encode*` functions of `pub fn Dispatcher(comptime fusion_gen: type) type` for the 9 family 1 graphs) and the GPU tests in `src/gpu_tests/fusion.zig` and `src/gpu_tests/fusion_x.zig`.
- Backends: `MapCore` is registered with `ALL_BACKENDS` in the smoke graphs and `METAL_ONLY_BACKEND` in `graph_drf04_swiglu` and the Wave 2A graphs (`makeMapGraph` in `wave2_graphs.zig`). `graph_smoke_map_typed_smem_tidx` is registered with `ALL_BACKENDS`; its atomic store uses `atomic_store_explicit` on Metal and a plain store elsewhere.

## Exactness

`MapCore` does no arithmetic: it passes the value from `eval_in` to `eval_store`. Rounding and math order belong to the hooks and to the generated compile mode (`pipelineMathMode` in `src/backend/math_mode.zig`): graphs tagged `smoke` use `fast` for `fast_lossless`, graphs tagged `qwen4` use `mlx_safe`. `MapCore` passes `idx` and the other `Coord` fields through unmodified; nothing is rounded or clamped here.

## Tests

- `packages/groups/fusion/src/root.zig`: `fusion: recursive zero-default check across all pub structs, nested types, and unions`, `fusion: single-check refusal tests for every rule, root role/arity, identifiers, and buffer dtypes`, `fusion: emitRootHeaderBody, collectUniqueHeaders, and emitDeviceKernelBody are unit-ready`.
- `packages/groups/fusion_zero_overhead_check.zig`: zero-overhead proofs for `smoke_map_identity` (generated body equals a direct `::qs_cores::MapCore::run` call, with a `+ 1.0f` mutant).
- `src/gpu_tests/fusion.zig`: `gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)`, `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)`, `gpu: #667 quickgroup-fusion qs_fus__smoke_map_typed_smem_tidx 0-ULP vs CPU ref`.
- `src/gpu_tests/fusion_x.zig`: `fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine` (X3 tee store and horizontal sibling).
- `src/gpu_tests/fusion_wave2.zig`: `gpu: wave2 family1 elementwise/gating MapCore parity (9 KGDAG graphs, 10 legacy helpers)`.

## Limits

- One element per thread per launch; no tiling or register blocking.
- `total_elems` is `u32`, so a single launch covers at most 2^32 - 1 elements.
- `TypedSmemMapCore` computes `idx = QS_BLOCK_IDX_X() * 32u + tid` (with `peer = (tid ^ 1u) & 31u` always hitting a written slot, since only `if (tid < 32u)` threads fill the arrays). No code checks the threadgroup size; with a threadgroup larger than 32, threadgroups overlap in `idx` and write the same outputs more than once.
- `runPartitioned` returns at runtime on `if (stride == 0ull) return;`, with `stride = branch_tgs * bdx`.
- The type-pair and context checks are on the Zig node contracts. A hook that reads a context field its node did not declare fails to compile, because the generated `<Sym>__Ctx` (`codegen.zig`) holds only the declared fields.
