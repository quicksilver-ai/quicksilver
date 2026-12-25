# attn_lane_bf16.metal

Hand-written prefix kernel of split-KV lane attention for `D = 256` on Apple Metal 4.0 NAX matrix units. The file has one kernel entry, `qs_attn_lane_partial_d256_bf16`. It stays hand-written as a speed exception. It computes online-softmax partials over the committed prefix (the first `PT` keys, `PT` = committed length rounded down to 64) in chunks of `CK = 512` keys. The other two steps of lane attention come from KGDAG graphs: the verify-tree tail `attn_lane_tail_d256_bf16` (page [attn_lane_bf16_core](attn_lane_bf16_core.md)) and the merge `attn_lane_merge_d256_bf16` (`packages/groups/attn/kernels/shared/attn_merge_core.qkh.hpp`).

`packages/groups/attn/msl.zig` builds the unit source `LANE_UNIT_MSL`: `attn_tiles.h` (after `qs_kernel.h`), then `attn_score_hooks.h`, then the generated `QsAttnLanePartialParams` struct from `packages/groups/attn/qs_attn_abi.zig`, then this file.

## Graph

Not built from the KGDAG. It is the standalone unit `kg_attn_lane_bf16`, declared by its sidecar `attn_lane_bf16.metal.unit` (`modes = mlx_safe`, `metal_std = metal4_0`, `source = kg_attn_msl.LANE_UNIT_MSL`).

```mermaid
flowchart LR
  q["q bf16 [1, H, W, 256]"] --> partial["qs_attn_lane_partial_d256_bf16<br/>(this file)"]
  kv["k, v bf16 [1, HKV, L, 256]<br/>strided"] --> partial
  partial --> poa["poa, pma, pla f32"]
  poa --> tail["attn_lane_tail_d256_bf16<br/>(KGDAG)"]
  kv --> tail
  tail --> pob["pob, pmb, plb f32"]
  poa --> merge["attn_lane_merge_d256_bf16<br/>(KGDAG)"]
  pob --> merge
  merge --> out["out bf16 [1, H, W, 256]"]
```

## Inputs and outputs

| Buffer | Index | Type | Shape | Layout |
|---|---|---|---|---|
| `Qp` | 0 | bfloat16 | `[HKV, GQA * W, 256]` | Row-contiguous; head `hk` starts at `hk * gqa * nq * 256`. |
| `K`, `V` | 1, 2 | bfloat16 | `[1, HKV, L, 256]` | Head stride `k_sh`/`v_sh`, row stride `k_ss`/`v_ss`; last stride 1. |
| `PO` | 3 | float32 | `[HKV, nch, rp, 256]` | Partial output per head and chunk, `rp = 16 * sga` rows. |
| `PM`, `PL` | 4, 5 | float32 | `[HKV, nch, rp]` | Partial max and sum. |
| `p` | 6 | `QsAttnLanePartialParams` | struct | `L`, `nch`, `nq`, `sga`, `gqa`, `sg`, `scale`, `k_sh`, `k_ss`, `v_sh`, `v_ss`; generated from `packages/groups/attn/qs_attn_abi.zig`. |

## Parts that can be swapped

Not built from the KGDAG, so no slots. The softmax helpers `qs_softmax_rescale_tile_fast_f32` and `qs_softmax_prob_fast_f32` come from `packages/groups/common/include/qs_kernel.h`.

## Dispatch

- Zig owner: `laneAttnSdpaD256` in `packages/groups/attn/src/bf16.zig`. It records this kernel only when `geo.ca > 0` (at least one full 64-key block is committed), with grid `.{ geo.hkv, geo.ca, ceilDiv(geo.sga, geo.sg) }` and threadgroup `.{ geo.sg * 32, 1, 1 }`. It compiles `msl.LANE_UNIT_MSL` in `mlx_safe` mode. A buffer barrier follows, then the tail and merge graphs.
- `computeLaneGeometry` sets `sga = ceilDiv(gqa * w, 16)` and `sg = min(sga, shared.LANE_TILES_PER_GROUP)` (16). A simdgroup whose `tile >= p.sga` returns at once.
- Threadgroup memory: 0 B.
- Kernel constants: `D = 256`, `CK = 512`, `TK = 64`; no function constants.
- Before launch, `checkPsoOccupancy` refuses a pipeline whose thread execution width is not 32, whose thread limit is below `sg * 32`, or whose static threadgroup memory is above `shared.TGP_SRAM_LIMIT_BYTES`.
- Chips: Apple GPU with Metal 4.0 NAX. `laneAttnSdpaD256` returns `UnsupportedOperation` when `!dev.info.supportsNax()`.

## Exactness

- Math mode: `mlx_safe` (sidecar `modes = mlx_safe`, and `laneAttnSdpaD256` passes `.mlx_safe`). The tail and merge graphs also run in `mlx_safe` (group tag `attn`).
- Scores are `S * scale`; rows past `gqa * nq` score `-INFINITY`. P @ V accumulates in fp32 with `multiply_accumulate`, after rescaling with `qs_softmax_rescale_tile_fast_f32`. Probabilities go to the P input as half.
- The GPU test checks the output of the whole chain (this partial, the tail, the merge) against the f64 row reference `refLaneRowF64` inside a per-element bound, and `W = 16` against `W = 1` row invariance bit for bit. No test checks this kernel's `PO`, `PM`, `PL` on their own.

## Tests

- The lane test in `src/gpu_tests/attn.zig` (`gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance`). It calls `laneAttnSdpaD256` with `committed = 580`, so `ca = 2` and this kernel runs, in both the `W = 16` and the `W = 1` run. K and V have row stride `256 + 64` with NaN in the gaps. Every output row must be within `1.5 * bound + 1e-3` of `refLaneRowF64` in `packages/groups/attn/src/shared.zig`, and the `W = 1` run must match row 0 of the `W = 16` run bit for bit. Its planted control changes a tree-slot key, which only the tail reads. The test needs NAX.
- In `packages/groups/attn/test/conformance_tests.zig` (host only): the generated-unit and standalone-unit test parses `LANE_UNIT_MSL` and requires exactly this one entry, with 0 B of threadgroup memory and 7 buffers; the ABI struct test requires that this file does not define `QsAttnLanePartialParams` itself; `quickgroup-attn: launch geometry and multi-pass edge partitioning` checks `computeLaneGeometry`, which sets this kernel's grid.
- `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` in `src/tests.zig` (host only) checks that `kg_attn_lane_bf16` is precompiled in `mlx_safe` mode and inlines `qs_kernel.h`.

## Limits

- `D = 256` only.
- The run-time checks in `validateLaneMeta` and `computeLaneGeometry` are shared with the tail; see the [attn_lane_bf16_core](attn_lane_bf16_core.md) page.
