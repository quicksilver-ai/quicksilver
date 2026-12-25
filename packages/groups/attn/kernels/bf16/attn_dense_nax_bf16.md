# attn_dense_nax_bf16.metal

Hand-written dense BF16 scaled dot-product attention for Apple Metal 4.0 NAX matrix units. It holds the template `dense_nax_bf16_impl` and the macro `QS_ATTN_DEFINE_DENSE_NAX`, and instantiates two kernel entries: `qs_attn_dense_nax_bf16_dk192_dv128_wn2` and `qs_attn_dense_nax_bf16_dk256_dv256_wn2`. These two shapes stay hand-written as speed exceptions. The other three dense shapes (`dk128_dv128_wn1`, `dk128_dv128_wn2`, `dk192_dv128_wn1`) come from the KGDAG graphs on the [attn_dense_nax_bf16_core](attn_dense_nax_bf16_core.md) page. The core follows `dense_nax_bf16_impl` step for step. No test compares the two paths with each other.

The kernel computes `O = softmax(scale * Q K^T + mask) V` with optional causal or sliding-window masking, learned sinks, and a multi-pass state handoff over key-block ranges. `packages/groups/attn/msl.zig` builds the unit source `DENSE_NAX_UNIT_MSL`: `attn_tiles.h` (after `qs_kernel.h`), then `attn_score_hooks.h`, then the generated `QsAttnDenseNaxParams` struct from `packages/groups/attn/qs_attn_abi.zig`, then this file.

## Graph

Not built from the KGDAG. It is the standalone unit `kg_attn_dense_nax_bf16`, declared by its sidecar `attn_dense_nax_bf16.metal.unit` (`modes = precise`, `metal_std = metal4_0`, `source = kg_attn_msl.DENSE_NAX_UNIT_MSL`).

```mermaid
flowchart LR
  sel["denseNaxSdpaPass<br/>selectDenseNaxVariant"] -->|"dk128 wn1/wn2, dk192 wn1"| kg["KGDAG graphs<br/>attn_dense_nax_bf16_core.qkh.hpp"]
  sel -->|"dk192 wn2, dk256 wn2"| hw["this file<br/>qs_attn_dense_nax_bf16_dk192_dv128_wn2<br/>qs_attn_dense_nax_bf16_dk256_dv256_wn2"]
  hw --> o["O bf16 or state_out f32"]
  kg --> o
```

## Inputs and outputs

| Buffer | Index | Type | Shape | Layout |
|---|---|---|---|---|
| `Q` | 0 | bfloat16 | `[B, H, qL, DK]` | Strides in `q_str[3]`; last stride must be 1. |
| `K` | 1 | bfloat16 | `[B, HKV, kL, DK]` | Strides in `k_str[3]`; last stride must be 1. |
| `V` | 2 | bfloat16 | `[B, HKV, kL, DV]` | Strides in `v_str[3]`; last stride must be 1. |
| `sinks` | 3 | bfloat16 | `[H]` | Optional; the dispatcher binds `Q` when absent. |
| `state_in` | 4 | float32 | `[B, H, NQ, BQ, DV + 2]` row-contiguous | Optional; `DV` accumulators, then max and sum per row. |
| `O` | 5 | bfloat16 | `[B, H, qL, DV]` | Strides in `o_str[3]`. |
| `state_out` | 6 | float32 | same as `state_in` | Optional. |
| `params` | 7 | `QsAttnDenseNaxParams` | struct | Generated from `packages/groups/attn/qs_attn_abi.zig`. |

## Parts that can be swapped

Not built from the KGDAG, so no slots. The macro fixes the score hook to `qs_attn::CausalWindowScoreHook` from `packages/groups/attn/kernels/shared/attn_score_hooks.h`. The tile primitives (`NAXTile`, `Exp2SubOp`, `SumOp`, `MulOp`) come from `packages/groups/attn/kernels/shared/attn_tiles.h`.

## Dispatch

- Zig owner: `dispatchDenseNaxStandalone` in `packages/groups/attn/src/bf16.zig`, called by `denseNaxSdpaPass` for the variants `dk192_dv128_wn2` and `dk256_dv256_wn2`. It compiles `msl.DENSE_NAX_UNIT_MSL` in `precise` mode and fills `shared.QsAttnDenseNaxParams` from the plan.
- Grid: `.{ nq, h, b }` threadgroups. `validateDenseNaxMeta` sets `wm = 4 / wn`, `bq = 16 * wm`, `nq = ceilDiv(qL, bq)`. Both entries use `WM = 2, WN = 2`.
- Threadgroup: `.{ shared.DENSE_THREADS, 1, 1 }` (128 threads).
- Threadgroup memory: `threadgroup float xchg[(WN) == 2 ? (WM) * 2 * 16 * 32 : 1]`, so 8,192 B for both entries.
- Template parameters: `DK`, `DV`, `WM`, `WN`, score hook; `BK = 32`, `TQ = 1`.
- Before launch, `checkPsoOccupancy` refuses a pipeline whose thread execution width is not 32, whose thread limit is below 128, or whose static threadgroup memory is above `shared.TGP_SRAM_LIMIT_BYTES`.
- Chips: Apple GPU with Metal 4.0 NAX. `denseNaxSdpaPass` returns `UnsupportedOperation` when `!dev.info.supportsNax()`.

## Exactness

- Math mode: `precise` (sidecar `modes = precise`, and `dispatchDenseNaxStandalone` passes `.precise`). The KGDAG variants run in `precise` too (group tag `attn_precise`).
- Scores use `scale * log2(e)` and `qs_fast_exp2_f32`. The online softmax rescale factor is 1 when the new max is at or below `-1e30`, else `qs_fast_exp2_f32(old - new)`. Sinks start the running max at `sinks[h] * log2(e)` with sum 1.
- The GPU test compares both entries with the f64 reference `refDenseSdpaF64` inside a per-element bound. For the `dk256_dv256_wn2` entry it also checks the two-pass handoff bit for bit against the single-pass result. No test compares this file with the KGDAG core.

## Tests

- The dense test in `src/gpu_tests/attn.zig` (`gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL`) calls `denseNaxSdpaPass` with `wn_override = 2`. Two of its six cases reach this file:
  - `dk192_dv128_wn2_win_sinks` (causal, window 64, sinks) runs `qs_attn_dense_nax_bf16_dk192_dv128_wn2`.
  - `dk256_dv256_wn2_twopass` (causal, sinks) runs `qs_attn_dense_nax_bf16_dk256_dv256_wn2`.
  - Each output element must be within `1.5 * bound + 1e-3` of `refDenseSdpaF64` in `packages/groups/attn/src/shared.zig`. The reference gives the per-element bound.
  - In the `dk256` case only, the test runs two passes (key blocks `[0, nk/2)` then `[nk/2, nk)`) with `state_out`/`state_in`. The output must equal the single-pass output bit for bit. Then it flips one value of `k` and requires the output to change (planted control).
  - The test needs NAX.
- In `packages/groups/attn/test/conformance_tests.zig` (host only): the generated-unit and standalone-unit test parses `DENSE_NAX_UNIT_MSL` and requires exactly these two entries, each with 8,192 B of threadgroup memory and 8 buffers; the ABI struct test requires that this file does not define `QsAttnDenseNaxParams` itself.
- `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` in `src/tests.zig` (host only) checks that `kg_attn_dense_nax_bf16` is precompiled in `precise` mode and inlines `qs_kernel.h`.

## Limits

- Only the two shapes above: `(DK, DV)` = `(192, 128)` and `(256, 256)`, both at `wn = 2`.
- Compile-time `static_assert`s in `dense_nax_bf16_impl`: `WN == 1 || WN == 2`, `TD * kU * WN == DK`, `TDV * kU * WN == DV`, `TDV % 2 == 0`.
- The run-time checks in `validateDenseNaxMeta` are shared with the KGDAG variants; see the [attn_dense_nax_bf16_core](attn_dense_nax_bf16_core.md) page.
