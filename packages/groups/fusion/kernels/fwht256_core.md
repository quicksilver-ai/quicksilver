# fwht256_core

This file holds two FWHT-256 cores and four hooks. `Block256MapCore` applies a SplitMix64 sign flip, an orthonormal 256-point Walsh-Hadamard transform per 256-element block, an in-block absmax INT8 scale, and an RNE INT8 store. `Fwht256Core` applies the same transform and stores each element with a caller-supplied store hook. The hooks are the sign, block-encoder, INT8 store and BF16 row-store stages.

## Graph

One real graph, `graph_x1_fwht256_quant_i8` (`packages/groups/fusion/src/graphs.zig`): `Block256MapCore` with `.in = SplitmixBlockSignHook <- Bf16ElemLoader` and `.store = Fwht256BlockEncoder -> QuantI8Block256Store`.

```mermaid
flowchart LR
  xin["x_in buffer<br/>bf16, total_elems"] --> ld["Bf16ElemLoader<br/>(x1_bf16_block_loader)"]
  ld --> in["in slot<br/>SplitmixBlockSignHook<br/>(prologue)"]
  in --> core["Block256MapCore<br/>1 warp per 256-block"]
  p["total_elems, floor_s,<br/>blocks_per_row"] --> core
  core --> scales["out_scales buffer<br/>f32 per block"]
  core --> store["store slot<br/>Fwht256BlockEncoder"]
  store --> q["QuantI8Block256Store"]
  q --> out["out_i8 buffer<br/>i8, total_elems"]
```

`Fwht256Core` is the core of `graph_epi01_attn_gate_mul_rot`. Its `in` slot holds `splitmix_sign_hook`, chained after `transposed_attn_gate_loader`, and its `store` slot holds `StoreBf16RowElem` (`packages/groups/fusion/src/graphs.zig`).

## Inputs and outputs

| Graph | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| X1 | `x_in` | bf16 | `total_elems`, any count; blocks are 256 elements | flat, element index |
| X1 | `out_scales` | f32 | `ceil(total_elems / 256)` | one scale per block, `out_scales[blk]` |
| X1 | `out_i8` | i8 | `total_elems` | flat |
| X1 | `total_elems` | u32 scalar | | |
| X1 | `floor_s` | f32 scalar | | |
| X1 | `blocks_per_row` | u32 scalar | | `0` means block 0 of every row |
| EPI-01 | `attn_out`, `q_proj` | bf16 | `h * m_rows * 256`, `m_rows * q_stride` | flat |
| EPI-01 | `x_rot` | bf16 | `m_rows * h_count * 256` | `[m][h][k]` |
| EPI-01 | `m_rows`, `h_count`, `q_stride` | u32 scalar | | |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` (X1) | a block-1d chain at granularity `tile 1x256`; the first node reads 8 elements per lane, `SplitmixBlockSignHook` takes and returns f32 | `packages/groups/fusion/src/graphs.zig`: nodes `node_x1_bf16_block_loader`, `node_x1_splitmix_sign`, and the `in` contract of `graph_x1_fwht256_quant_i8` |
| `store` (X1) | a block-1d chain of f32 -> f32 then f32 -> i8; the last node writes `out_i8` | `packages/groups/fusion/src/graphs.zig`: `node_x1_fwht_block_encoder`, `node_x1_quant_i8_store`, `node_x1_fwht_scale` |
| `in` (EPI-01) | an element chain bf16 -> f32 (`TransposedAttnGateLoader`, then `SplitmixSignHook`) | `packages/groups/fusion/src/graphs.zig`: `graph_epi01_attn_gate_mul_rot` |
| `store` (EPI-01) | an element epilogue f32 -> bf16 | `packages/groups/fusion/src/graphs.zig`: `node_store_bf16_row_elem` |

The shared helpers (`splitmix64_sign`, `fwht256_in_reg`, `block256_quant_scale`, `isfinite_f32`, `qnan_f32`, `qs_round_rne_clamp_i8_turbonax`) live in `packages/groups/common/include/qs_kernel.h` under `namespace qs_fwht` and at file scope.

## Dispatch

- X1 (`Block256MapCore`, `graph_x1_fwht256_quant_i8`): one threadgroup per 256-element block (`blk = QS_BLOCK_IDX_X()`), threadgroup `(32, 1, 1)`. The test in `src/gpu_tests/fusion_x.zig` dispatches `(n_blocks, 1, 1)` with `total_elems = n_blocks * 256`. One simdgroup of 32 lanes holds 8 elements each in registers (`float v[8]`), with zero threadgroup memory and no barrier. Metal attributes are the minimal profile (`QS_METAL_MIN_ATTRS`: threadgroup id, simdgroup lane, simdgroup index). No function constants.
- EPI-01 (`Fwht256Core`): grid `(h_count, m_rows, 1)`, threadgroup `(32, 1, 1)`, attributes `QS_METAL_ATTRS`. Dispatched by `launchEpi01` in `packages/groups/qwen4/src/candidates_pr1b.zig`.
- X1 is registered with `ALL_BACKENDS`; `PHASE1_AOT_MATRIX_TAIL` has a Metal and a CUDA row and `DEVICE_SMOKE_GRAPHS_TAIL` a Metal row (`packages/groups/fusion/src/graphs.zig`). EPI-01 is `METAL_ONLY_BACKEND`.

## Exactness

- Compile mode: `pipelineMathMode` (`src/backend/math_mode.zig`) picks it. X1 is tagged `smoke`, for which `groupMathMode` returns `null`, so `fromOrder(.fast_lossless)` gives `fast`. EPI-01 is tagged `qwen4`, for which `groupMathMode` returns `mlx_safe`.
- FWHT-256 is the same in-register butterfly (`fwht256_in_reg`) followed by a multiply by `0.0625` (`inv_s256 = 0x3D800000`). The sign flip is SplitMix64 bit 0 of `k_global`: X1 uses `k_in_row = (blk % blocks_per_row) * 256 + k_idx`, EPI-01 uses `h * 256 + k_idx`.
- Scale (X1, `block256_quant_scale`): `sv = force_qnan ? qnan_f32() : metal::max(metal::precise::divide(a, 127.0f), floor_s)` with `a = simd_max(amax)`, then `inv = metal::precise::divide(1.0f, sv)`. `force_qnan` is true when any element of the block is non-finite (`qs_simd32_or_u32_precise` across the simdgroup); `sv` is then the canonical qNaN `0x7FC00000` and lane 0 writes it to `out_scales[blk]`.
- INT8 store: round-to-nearest-even, clamp to `[-127, 127]` (`QuantI8Block256Store`). NaN handling follows the shared helper's Metal policy (`clamp(rint(v), -127, 127)`).
- EPI-01: `attn_out * sigmoid(q_proj)` via `qs_sigmoid_turbonax`, sign flip, FWHT-256, then BF16 RNE store. The GPU test checks BF16 results against a floor-bounded reference and X1 against exact scale and byte values.

## Tests

- `src/gpu_tests/fusion_x.zig`: `fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine` (X1: exact scales and INT8 bytes, non-finite scale policy, two identical rows).
- `src/gpu_tests/fusion.zig`: `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)` (EPI-01).
- `packages/groups/fusion/src/root.zig`: `fusion Class-B extensions X1-X5: fail-closed contract refusals and Horizontal validation` (X1 contract refusals, CPU reference trace and FWHT involution, minimal attribute profile).
- `packages/groups/qwen4/src/tests_parity.zig`: `qwen4_fus: EPI-01 attnGateMulRot` (parity against the bespoke control).

## Limits

- X1 needs a threadgroup of one 32-lane simdgroup; no code checks the threadgroup size (the only lane guard in `Block256MapCore::run` is `if (lane >= 32u) return;`). The kernel returns on `if (blk_base >= p.qs__op_total_elems) return;` and loads `(idx < p.qs__op_total_elems) ? Binding::eval_in(b, p, coord) : 0.0f`.
- The CPU reference `refX1SplitmixSign` refuses a row stride that is not a multiple of 256 at runtime: `if ((row_stride % 256) != 0) return error.InvalidShape;`.
- X1's store writes `out_i8` directly at `col_idx`; the core calls it only `if (idx < p.qs__op_total_elems)`.
- `SplitmixBlockSignHook` computes `blk_in_row = (blocks_per_row != 0u) ? (group_idx % blocks_per_row) : 0u`, so `blocks_per_row == 0` treats every block as block 0.
- EPI-01's store writes `x_rot` at `row_idx * (group_idx * 256) + head_idx * 256 + col_idx`. The core takes m_rows and h_count from Params and passes them to the hooks in k_idx and group_idx.
- `Fwht256Core` and `Block256MapCore` have no mask or window; every element of a block is transformed.
