# attn_merge.qk.hpp

Split-KV online-softmax merge kernels for Apple Metal 3.2 and later. They take fp32 partial outputs, max and sum buffers from split attention kernels and combine them into a BF16 output. Three kernels are defined: `qs_attn_lane_merge_d256_bf16` merges the two-part lane attention scratch (`poa/pob` chunks from `attn_lane_bf16.metal`), and `qs_attn_split_merge_d128_bf16` and `qs_attn_split_merge_d256_bf16` merge split partials from packed-page KV attention (`attn_qkv_packed_bf16.metal`) or any caller with the same layout. Zig records them through `packages/groups/attn/src/bf16.zig` (`laneAttnSdpaD256` and `qkvPackedAttn`).

## Graph

Not built from the KGDAG yet. It is the standalone Metal unit `kg_attn_merge` in `src/metal_units.zig`, precompiled in `mlx_safe` mode.

```mermaid
flowchart LR
  poa["poa, pma, pla f32"] --> lane["qs_attn_lane_merge_d256_bf16<br/>merge lane partial chunks"]
  pob["pob, pmb, plb f32"] --> lane
  lane --> out1["out bf16"]
  po["po, pm, pl f32 splits"] --> split["qs_attn_split_merge_d128/d256_bf16<br/>merge split partials"]
  split --> out2["out bf16"]
```

As a KGDAG:

```mermaid
flowchart LR
  subgraph K["As a KGDAG: MapCore kind (proposed)"]
    in["in slot<br/>partial loader: po, pm, pl rows"] --> core["MapCore<br/>online-softmax merge over splits"]
    core --> st["store slot<br/>bfloat out"]
  end
```

The merge is a one-input, one-output map over rows, so it fits the `MapCore` kind (`in` and `store` slots); no fusion graph uses it yet.

## Inputs and outputs

| Kernel | Buffer | Index | Type | Shape | Layout |
|---|---|---|---|---|---|
| lane merge | `poa`, `pma`, `pla` | 0, 1, 2 | float32 | `PO`: `[HKV*CA, RPA, 256]`; `PM`/`PL`: `[HKV*CA, RPA]` | Row-contiguous; row computed from `p.ca`, `p.rpa`, `p.w`. |
| | `pob`, `pmb`, `plb` | 3, 4, 5 | float32 | `PO`: `[HKV, NCB, W, 16, 256]`; `PM`/`PL`: `[HKV, NCB, W, 16]` | Row-computed; indexed below `attn_lane_bf16.metal`. |
| | `out` | 6 | bfloat16 | `[H, W, 256]` | Row-contiguous. |
| | `params` | 7 | `QsAttnLaneMergeParams` | 32 bytes. | `packages/groups/attn/src/shared.zig`. |
| split merge | `po` | 0 | float32 | `[HKV * nsplit, m_pad, D]` | Row-contiguous. |
| | `pm`, `pl` | 1, 2 | float32 | `[HKV * nsplit, m_pad]` | Row-contiguous. |
| | `out` | 3 | bfloat16 | `[HKV * GQA, TQ, D]` | Row-contiguous. |
| | `params` | 4 | `QsAttnSplitMergeParams` | 32 bytes. | Same file. |

## Parts that can be swapped

Fixed kernels; no slots. Callers supply the partial buffers in the layouts above.

## Dispatch

- Lane merge: grid `(HKV, GQA * W, 1)`, threadgroup 32 threads (one simdgroup); one thread per lane, output column `D / 32 = 8` elements per lane.
- Split merge: grid `(HKV, GQA * TQ, 1)`, threadgroup 32 threads; one row of `D` per lane group.
- Threadgroup memory: 0 bytes in all three kernels (no `threadgroup` declarations).
- Template parameters: `D = 256` or `128` chosen per kernel; `DP = D / 32`; no function constants.
- Chips: any Metal GPU with Metal 3.2 or later (`metal_std = metal3_2` in the unit sidecar); no NAX requirement.
- Zig dispatch: `laneAttnSdpaD256` (lane merge) and `qkvPackedAttn` (split merge) in `packages/groups/attn/src/bf16.zig`; `qkv_merge_contract` and `lane_merge_contract` in the same file.

## Exactness

- Math mode: `mlx_safe` (unit sidecar `attn_merge.qk.hpp.unit`).
- Lane merge uses `fast::exp` and `qs_softmax_rescale_zero_fast_f32`, skipping rows whose max is `-INFINITY`; split merge uses `metal::exp` and `qs_softmax_rescale_zero_mode_f32`, skipping rows with sum `<= 0`. Both divide by the final sum (0 when sum is not positive) and round once to BF16 with `static_cast<bfloat>`.
- The lane and qkv GPU tests in `src/gpu_tests/attn.zig` compare merged outputs against f64 references inside per-element bounds.

## Tests

- `gpu: quickgroup-attn BF16 QKV packed-page affine 4/8-bit KV f64 parity + planted control` (uses the split merge kernels) and `gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance` (uses the lane merge kernel) in `src/gpu_tests/attn.zig`.
- `quickgroup-attn: manifests, NOTICE attributions, and exact entry bijection`, `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31`, `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)` in `packages/groups/attn/test/conformance_tests.zig`.
- Metal unit checks for `kg_attn_merge` in `src/tests.zig`.

## Limits

- Lane merge handles only `D = 256`; split merge only `D = 128` and `D = 256`.
- Lane merge skips threads with `hk >= hkv` or `r >= gqa * w`; split merge skips `hk >= hkv` or `row_idx >= gqa * tq`.
- The kernels rely on the caller's partial layouts and parameter strides (`ca`, `rpa`, `pt`, `ck`, `ncb`, `w`) matching what the producer kernels wrote.
- Output indexing in lane merge assumes `node = r / gqa` and `g = r % gqa` order.
