# attn_dense_nax_bf16.metal

Dense BF16 scaled dot-product attention for Apple Metal 4.0 NAX matrix units. It computes `O = softmax(scale * Q K^T + mask) V` for `DK` in {128, 192, 256} and `DV` in {128, 256}, with optional causal or sliding-window masking, learned sinks, and a two-pass state handoff for long key ranges. The Zig dispatch `denseNaxSdpaPass` in `packages/groups/attn/src/bf16.zig` records it. The file expects `attn_tiles.h` and `attn_score_hooks.h` to be prepended (`packages/groups/attn/msl.zig` builds the unit source).

## Graph

Not built from the KGDAG yet. It is a standalone Metal unit registered in `src/metal_units.zig` as `kg_attn_dense_nax_bf16` and precompiled in `precise` mode.

```mermaid
flowchart LR
  q["Q bf16 [B, H, qL, DK]"] --> tile
  k["K bf16 [B, HKV, kL, DK]"] --> tile
  v["V bf16 [B, HKV, kL, DV]"] --> tile
  sinks["sinks bf16 [H] (optional)"] --> pass
  sin["state_in f32 (optional)"] --> pass
  tile["dense_nax_bf16_impl<br/>load Q tile, loop K blocks"] --> pass["score scale, mask via CausalWindowScoreHook,<br/>online softmax (Exp2SubOp, SumOp, MulOp)"]
  pass --> out{"last_pass?"}
  out -->|"no"| sout["state_out f32"]
  out -->|"yes"| o["O bf16 [B, H, qL, DV]"]
```

As a KGDAG:

```mermaid
flowchart LR
  subgraph K["As a KGDAG: attention core (proposed; no attention core kind exists yet)"]
    pre["act_prepass slot<br/>(empty)"] -.-> core["attention core kind<br/>(not in tree.Root)"]
    act["act slot<br/>Q tile loader"] --> core
    w["weight slot<br/>K/V tile loader, score mask hook"] --> core
    kf["k_fold slot<br/>(empty)"] -.-> core
    core --> st["store slot<br/>O output, pass state_in/state_out"]
  end
```

The KGDAG core kinds (`GemvCore`, `MapCore`, `RopeCore`, `MatmulCore`) do not describe attention yet, so the kernel is not composed of KGDAG nodes.

## Inputs and outputs

| Buffer | Index | Type | Shape | Layout |
|---|---|---|---|---|
| `Q` | 0 | bfloat16 | `[B, H, qL, DK]` | Strides in `q_str[3]`; last stride must be 1. |
| `K` | 1 | bfloat16 | `[B, HKV, kL, DK]` | Strides in `k_str[3]`; last stride must be 1. |
| `V` | 2 | bfloat16 | `[B, HKV, kL, DV]` | Strides in `v_str[3]`; last stride must be 1. |
| `sinks` | 3 | bfloat16 | `[H]` | Optional; unused slots bind `Q`. |
| `state_in` | 4 | float32 | `[B, H, NQ, BQ, DV + 2]` row-contiguous | Optional; `DV` accumulators then max and sum per row. |
| `O` | 5 | bfloat16 | `[B, H, qL, DV]` | Strides in `o_str[3]`. |
| `state_out` | 6 | float32 | same as `state_in` | Optional. |
| `params` | 7 | `QsAttnDenseNaxParams` | 176 bytes | `packages/groups/attn/src/shared.zig`. |

## Parts that can be swapped

| Slot | What it must provide | Owner |
|---|---|---|
| Score mask | `ScoreHook::apply(score, q_pos, k_pos, window)` | `qs_attn::CausalWindowScoreHook` in `packages/groups/attn/kernels/shared/attn_score_hooks.h`; selected directly in `QS_ATTN_DEFINE_DENSE_NAX` |
| Tile primitives | `NAXTile<T, rows, cols>` load, store, row reduce, mma | `packages/groups/attn/kernels/shared/attn_tiles.h` |
| Kernel variants | Five fixed instantiations (`dk128_dv128_wn1`, `_wn2`, `dk192_dv128_wn1`, `_wn2`, `dk256_dv256_wn2`) | `attn_dense_nax_bf16.metal` and `DENSE_NAX_ENTRIES` in `packages/groups/attn/src/bf16.zig` |

## Dispatch

- Grid: `(NQ, H, B)` threadgroups, where `NQ = ceil(qL / BQ)`, `BQ = 16 * (4 / WN)` (`WM = 4 / WN`).
- Threadgroup: 128 threads.
- Threadgroup memory `xchg`: `WM * 2 * 16 * 32` floats = 8,192 bytes when `WN == 2`; 4 bytes when `WN == 1`.
- Template parameters: `DK`, `DV`, `WM`, `WN`, and the score hook; `BK = 32`, `TQ = 1`.
- Chips: Apple GPU with Metal 4.0 NAX (`supportsNax()`); `denseNaxSdpaPass` refuses without NAX.
- Zig dispatch: `denseNaxSdpaPass` and `validateDenseNaxMeta` in `packages/groups/attn/src/bf16.zig`; variants chosen by `selectDenseNaxKernel`.

## Exactness

- Math mode: `precise` (unit sidecar `attn_dense_nax_bf16.metal.unit`).
- Scores use `scale * log2(e)` and `qs_fast_exp2_f32`; online softmax rescales with an inline guard (factor 1 when the new max <= -1e30, else `qs_fast_exp2_f32(old - new)`) and rescales accumulators with `MulOp`. Sinks start the running max at `sinks[h] * log2(e)` with sum 1.
- The GPU test compares against the f64 reference `refDenseSdpaF64` (`shared.zig`) inside an analytical per-element bound, and checks the two-pass handoff bit for bit against the single-pass result.

## Tests

- `gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL` in `src/gpu_tests/attn.zig` (listed in the skip allowlist for non-NAX runners).
- `quickgroup-attn: manifests, NOTICE attributions, and exact entry bijection`, `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31`, `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)` in `packages/groups/attn/test/conformance_tests.zig`.
- Metal unit checks for `kg_attn_dense_nax_bf16` in `src/tests.zig`.

## Limits

- `DK`/`DV` limited to the five instantiated pairs; other shapes return `UnsupportedOperation`.
- `WN == 1 || WN == 2`; `DK` and `DV` must split evenly over `WN * 16`; `TDV % 2 == 0`.
- Window requires causal; causal requires `kL >= qL`; `kb_begin <= kb_end <= NK`.
- `state_in` is required when `first_pass` is false and `state_out` when `last_pass` is false; both must be row-contiguous f32 of at least the state size.
- Handles `kL` not a multiple of 32 in the last block (`align_K` false) and `qL` not a multiple of `BQ` (`align_Q` false) with bounds-checked rows.
