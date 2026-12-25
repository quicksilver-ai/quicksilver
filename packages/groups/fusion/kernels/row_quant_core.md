# row_quant_core

`row_quant_core.qkh.hpp` holds the `RowQuantCore` core plus its two ATT-04 hooks, `PooledKLoader` and `StoreQuantI8`. It computes a symmetric INT8 per-row quantization of 128-wide BF16 rows: for each row it takes the max absolute value over 128 elements, computes `sc = max(amax, eps) / 127`, rounds each `x / sc` to INT8 with RNE and clamp, and writes the f32 scale. It serves one graph, `graph_att04_row_quant_i8` (`att04_row_quant_i8`), which the Qwen4 candidate suite uses for the ATT-04 row (`qsaQuantPooledK`).

## Graph

Graph `att04_row_quant_i8` (`packages/groups/fusion/src/graphs.zig`):

```mermaid
flowchart LR
  subgraph G["graph att04_row_quant_i8"]
    x["x_in buffer<br/>bf16 [num_rows * 128]"]
    in_slot["in slot<br/>PooledKLoader"]
    core["RowQuantCore<br/>one 32-lane subgroup per row"]
    st["store slot<br/>StoreQuantI8"]
    sc["scales buffer<br/>f32 [num_rows]"]
    q["q_out buffer<br/>i8 [num_rows * 128]"]
    eps["eps, use_divide, num_rows"]
    x --> in_slot
    eps --> core
    in_slot --> core
    core --> st
    core --> sc
    st --> q
  end
```

The core writes `scales` directly from lane 0 of each row; the store hook writes `q_out` and receives the already scaled value.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_in` | bf16 | `[num_rows, 128]` | row-major, element indexed `row_idx * 128 + col_idx` |
| `scales` | f32 | `[num_rows]` | one scale per row |
| `q_out` | i8 | `[num_rows, 128]` | row-major |

Scalars: `num_rows` u32, `use_divide` u32, `eps` f32.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader `eval_in(b, p, coord) -> float` that reads BF16 as float. Type pair BF16 to F32, element granularity, context `row_idx` and `col_idx`. | Nodes and graphs: `packages/groups/fusion/src/graphs.zig` (`node_pooled_k_loader`, `node_store_quant_i8`, `graph_att04_row_quant_i8`). Header list: `packages/groups/fusion/units.zig`. |
| `store` | An epilogue `eval_store(float, b, p, coord) -> qs_i8` with type pair F32 to I8; optional enum constant `kUseDivideOnly` (the store hook declares `kUseDivideOnly = 1`) to force the divide path. | Same files. |

The core reads `Binding::store_t::kUseDivideOnly`: when it is true, or when `p.qs__op_use_divide != 0`, it stores `v / sc` (exact division); otherwise it computes `inv = 1.0f / sc` and stores `v * inv`.

## Dispatch

- The core does not fix the grid; the caller picks it. Threadgroup memory 0. The GPU test uses 4 sub-groups: `.dispatchThreadgroups(.{ (num_rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 })`. The Qwen4 launcher `launchAtt04` sets `sg: u32 = 8`, `tgs = (num_blk + sg - 1) / sg` and launches `.{ tgs, 1, 1 }, .{ sg * 32, 1, 1 }`. Before that, `validateAtt04Shape` returns `error.InvalidShape` at run time when `num_blk <= 0`.
- `RowQuantCore::run` computes `sg_per_tg = QS_BLOCK_DIM_X() >> 5u` and `id = QS_BLOCK_IDX_X() * sg_per_tg + <sub-group id>`, one row per 32-lane sub-group. Each lane handles 4 elements (`col0 = lane << 2u`), so one sub-group covers 128 columns. The only runtime check is `if (id >= p.qs__op_num_rows) return;`.
- On Metal the core uses `QS_HW_WARP_ID`, `QS_HW_LANE_ID` and `qs_simd_max_fast`; elsewhere fixed 32-lane sub-groups and `qs_simd32_max_precise`.
- No function constant; uses `QS_METAL_ATTRS`. Matrix tag `qwen4`, Metal only.
- Encoded by `packages/groups/qwen4/src/candidates_pr1b.zig` (`launchAtt04`) through the generated `qs_fus__att04_row_quant_i8` kernel; the GPU test encodes it directly with `fusionBufSlot`.

## Exactness

- Math mode `mlx_safe` (`qwen4` tag, `math_mode.groupMathMode`).
- Row max: `amax = max |v|` in float; on Metal the 32-lane max uses `qs_simd_max_fast`. `sc = qs_fmax(amax, eps) / 127.0f`.
- Quantized value: `qs_round_rne_clamp_i8(v / sc)` when the divide path is taken; the non-divide path multiplies by `1.0f / sc` instead.
- The GPU test `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)` compares `scales` f32 and `q_out` i8 bit-exact (`expectEqual`) against the CPU reference, including an all-zero row for the `eps` floor.

## Tests

- `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)` in `src/gpu_tests/fusion.zig` (item 3, ATT-04).
- `qwen4_fus: ATT-04 qsaQuantPooledK` in `packages/groups/qwen4/src/tests_parity.zig` (`qwen4-fus-parity`) and `packages/groups/qwen4/src/tests_bench.zig` (`qwen4-fus-bench`), both through `launchAtt04` in `packages/groups/qwen4/src/candidates_pr1b.zig`.

## Limits

- Row width is fixed at 128 elements by the code, not by a check: the core sets `col0 = lane << 2u` and `coord.row_len = 128u`, and both hooks index `ctx.row_idx * 128ull + ctx.col_idx`. A wider row would need a new core.
- The threadgroup width must be a multiple of 32; the core does not check it (`sg_per_tg = QS_BLOCK_DIM_X() >> 5u`).
- Writes `scales[id]` from lane 0 only (`if (lane == 0u)`); `scales` must have at least `num_rows` f32 elements.
- No aliasing check between `x_in` and `q_out`; they are different dtypes.
