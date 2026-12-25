# rope_core

`rope_core.qkh.hpp` holds the `RopeCore` core. It is an element-wise map over one BF16 array: each thread reads `q_in[idx]`, passes it through the optional `epilogue` slot, and writes `q_out[idx]`. The core itself does no rotation; the slot decides what happens. It is the smoke and proof core for the optional `epilogue` slot: in the one graph built from it, `smoke_rope_empty`, the slot is empty, so the core is the identity on its input. `rope_append_kv` puts `AppendKvEpilogue` in the epilogue slot but names `rope_core.qk.hpp`; this core is not built for it.

## Graph

Graph `smoke_rope_empty` (`graph_smoke_rope_empty` in `packages/groups/fusion/src/graphs.zig`), an empty optional slot:

```mermaid
flowchart LR
  subgraph G["graph smoke_rope_empty"]
    qin["q_in buffer<br/>bf16 [total_elems]"]
    core["RopeCore<br/>64 threads"]
    epi["epilogue slot<br/>(empty)"]
    qout["q_out buffer<br/>bf16 [total_elems]"]
    qin --> core
    core --> epi
    epi --> qout
  end
```

Graph `rope_append_kv` (`graph_rope_append_kv` in `packages/groups/fusion/src/graphs.zig`) puts `AppendKvEpilogue` in the epilogue slot but names `rope_core.qk.hpp`; this core is not built for it. Its core contract declares `qk_in`, `cos_sin_table` and the scalars `head_dim`, `seq_len`, `pos_offset`. Its node `node_append_kv` declares `kv_cache_dst` and `slot_mapping`, and needs the context fields `row_idx`, `col_idx`, `batch_idx` and `head_idx`. `AppendKvEpilogue` is defined only in the host checks `packages/groups/fusion_gen_verify.cpp` and `packages/groups/fusion_neg_matrix_hook_mismatch.cpp`.

`smoke_rope_empty` is the only graph built from this core.

## Inputs and outputs

| Graph | Reads | Writes | Scalars |
|---|---|---|---|
| `smoke_rope_empty` | `q_in` bf16 `[total_elems]` | `q_out` bf16 `[total_elems]` | `total_elems` u32 |
| `rope_append_kv` (not this core; host ABI row only) | core: `qk_in` bf16, `cos_sin_table` f32; node `node_append_kv`: `slot_mapping` i32, `kv_cache_dst` bf16 rw | `kv_cache_dst` | `head_dim` u32, `seq_len` u32, `pos_offset` i32 |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `epilogue` (optional) | A hook `eval_epilogue(v, b, p, coord)` taking `qs_bf16` and returning `qs_bf16`, or empty. Type pair BF16 to BF16, granularity element, tiles `1x64x16` and `16x16x16`. For `smoke_rope_empty` the slot provides `row_idx, col_idx, lane_idx, warp_idx, row_len` and takes at most 2 buffers; the core sets `batch_idx = 0` and `head_idx = 0` itself. `batch_idx` and `head_idx` are provided only by `rope_append_kv`. | Nodes and graphs: `packages/groups/fusion/src/graphs.zig` (`graph_rope_append_kv`, `graph_smoke_rope_empty`). Build matrices: same file. Header list: `packages/groups/fusion/units.zig`. |

## Dispatch

- The core does not fix the grid. The GPU test launches grid `((n + 63) / 64, 1, 1)` with threadgroup `(64, 1, 1)`. Threadgroup memory 0. No function constants or template arguments. Uses `QS_METAL_ATTRS`.
- `RopeCore::run` computes `idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X()` and has one runtime check, `if (idx >= p.qs__op_total_elems) return;`.
- The core fills `Coord` itself (`row_idx = 0`, `col_idx = idx`, `batch_idx = 0`, `group_idx = 0`, `k_idx = 0`, `head_idx = 0`, `row_len = total_elems`, `lane_idx`, `warp_idx`).
- Zig: the GPU test in `src/gpu_tests/fusion.zig` encodes `qs_fus__smoke_rope_empty` directly with `fusionBufSlot`/`fusionParamsSlot`. No dispatch API function exists for these graphs; only the GPU test and the generator zero-overhead check run them.

## Exactness

- Graph `smoke_rope_empty` is tagged `smoke`; `fast_lossless` maps to math mode `fast`. With an empty slot the generated `eval_epilogue` returns the input unchanged, so every BF16 bit pattern passes through unchanged.
- `rope_append_kv` (not this core) is tagged `smoke` too (`fast_lossless`); it is only a host ABI row today.
- The zero-overhead check compares the generated kernel's AIR with the core called directly; a `+1.0f` mutant must differ.

## Tests

- `gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)` in `src/gpu_tests/fusion.zig` (bit-exact `expectEqual` against the input for 1000 elements).
- Zero-overhead proof: `packages/groups/fusion_zero_overhead_check.zig` (`smoke_rope_empty` direct kernel and mutant).

## Limits

- The core only maps one BF16 element in and one out; it does not rotate, index heads or read `cos_sin_table` itself. Any such work must be in the epilogue hook.
- No aliasing check between `q_in` and `q_out`; the core writes the same `idx` it reads.
- Only the `smoke_rope_empty` graph is in the device build matrix (`DEVICE_SMOKE_GRAPHS_HEAD`). `PHASE1_AOT_MATRIX_HEAD` lists `rope_append_kv` (metal, hip) and `smoke_rope_empty` (metal, cuda). No runtime path calls either graph.
