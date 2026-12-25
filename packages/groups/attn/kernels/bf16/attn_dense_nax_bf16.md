# attn_dense_nax_bf16.metal

Dense BF16 scaled dot-product attention for Apple Metal 4.0 NAX matrix units. It computes `O = softmax(scale * Q K^T + mask) V` for `DK` in {128, 192, 256} and `DV` in {128, 256}, with optional causal or sliding-window masking, learned sinks, and a two-pass state handoff for long key ranges. The Zig dispatch `denseNaxSdpaPass` in `packages/groups/attn/src/bf16.zig` records it. The file expects `attn_tiles.h` and `attn_score_hooks.h` to be prepended (`packages/groups/attn/msl.zig` builds the unit source).

## Graph

Not built from the KGDAG yet. It is a standalone Metal unit declared by its sidecar `attn_dense_nax_bf16.metal.unit` (id `kg_attn_dense_nax_bf16`, `modes = precise`); `scripts/metal_flatten.zig` generates the unit table that `src/metal_units.zig` imports.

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

- Grid: `denseNaxSdpaPass` launches `.{ plan.nq, plan.h, plan.b }` threadgroups. `validateDenseNaxMeta` computes `wm = 4 / wn`, `bq = 16 * wm` and `nq = shared.ceilDiv(qL, bq)`; `wn` defaults to `if (DK == 256) 2 else 1`.
- Threadgroup: `.{ shared.DENSE_THREADS, 1, 1 }`, with `DENSE_THREADS = 128`.
- Threadgroup memory: the kernel macro `QS_ATTN_DEFINE_DENSE_NAX` declares `threadgroup float xchg[(WN) == 2 ? (WM) * 2 * 16 * 32 : 1]`: 8,192 bytes at `WN == 2` (`WM == 2`), 4 bytes at `WN == 1`.
- Template parameters: `DK`, `DV`, `WM`, `WN`, and the score hook; `BK = 32`, `TQ = 1`.
- Chips: Apple GPU with Metal 4.0 NAX. `denseNaxSdpaPass` returns `UnsupportedOperation` at run time when `!dev.info.supportsNax()`.
- Zig dispatch: `denseNaxSdpaPass` and `validateDenseNaxMeta` in `packages/groups/attn/src/bf16.zig`; variants chosen by `selectDenseNaxKernel`.

## Exactness

- Math mode: `precise` (unit sidecar `attn_dense_nax_bf16.metal.unit`).
- Scores use `scale * log2(e)` and `qs_fast_exp2_f32`; online softmax rescales with an inline guard (factor 1 when the new max <= -1e30, else `qs_fast_exp2_f32(old - new)`) and rescales accumulators with `MulOp`. Sinks start the running max at `sinks[h] * log2(e)` with sum 1.
- The GPU test compares against the f64 reference `refDenseSdpaF64` (`shared.zig`) inside an analytical per-element bound, and checks the two-pass handoff bit for bit against the single-pass result.

## Tests

- `gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL` in `src/gpu_tests/attn.zig` (listed in the skip allowlist for non-NAX runners).
- `quickgroup-attn: manifests, NOTICE attributions, and exact entry bijection`, `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31`, `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)` in `packages/groups/attn/test/conformance_tests.zig`.
- `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` in `src/tests.zig` checks that `kg_attn_dense_nax_bf16` is precompiled in `precise` mode and inlines `qs_kernel.h`.

## Limits

- Run-time check in `selectDenseNaxKernel`: only `(DK, DV, wn)` = `(128, 128, 1|2)`, `(192, 128, 1|2)` and `(256, 256, 2)` select a kernel; anything else returns `UnsupportedOperation`.
- Compile-time `static_assert`s in `dense_nax_bf16_impl`: `WN == 1 || WN == 2`, `TD * kU * WN == DK`, `TDV * kU * WN == DV` and `TDV % 2 == 0`.
- Run-time checks in `validateDenseNaxMeta`, each returning `InvalidShape`: `wn != 1 and wn != 2`; `window > 0 and !causal`; `causal and kL < qL`; `kb_begin > kb_end or kb_end > nk`; `H % HKV != 0`; any of `q`, `k`, `v`, `out` with `strides[3] != 1`.
- `validateDenseNaxMeta` also requires `state_in` when `!first_pass` and `state_out` when `!last_pass`: dtype float32 (else `InvalidDType`), `isRowContiguous()` and `elemCount() >= B * H * nq * bq * (DV + 2)` (else `InvalidShape`).
- Partial tiles: `validateDenseNaxMeta` sets `ALIGN_Q` only when `qL % bq == 0` and `ALIGN_K` only when `kL % shared.DENSE_BK == 0`; without them the kernel uses `load_rows`/`store_rows` with `qL_rem` and `kL_rem`.
