# attn_lane_bf16.metal

Split-KV lane attention for `D = 256` on Apple Metal 4.0 NAX matrix units, built for speculative decoding with a verify tree. Two kernels compute online-softmax partials: `qs_attn_lane_partial_d256_bf16` handles the committed prefix in chunks of `CK = 512`, and `qs_attn_lane_tail_d256_bf16` handles the tail of committed keys plus one verify-tree node per threadgroup, resolving logical keys to physical slots through `TreePathResolver`. The Zig dispatch `laneAttnSdpaD256` in `packages/groups/attn/src/bf16.zig` records partial, tail and the lane merge kernel from `attn_merge.qk.hpp`. The file expects `attn_tiles.h` and `attn_score_hooks.h` prepended.

## Graph

Not built from the KGDAG yet. It is the standalone unit `kg_attn_lane_bf16` in `src/metal_units.zig`, precompiled in `mlx_safe` mode.

```mermaid
flowchart LR
  q["q bf16 [1, H, W, 256]"] --> partial["qs_attn_lane_partial_d256_bf16<br/>committed prefix, CK 512 chunks"]
  k["k, v bf16 [1, HKV, L, 256]<br/>strided"] --> partial
  k --> tail["qs_attn_lane_tail_d256_bf16<br/>tail + verify tree"]
  v --> tail
  paths["paths i32 [W, max_depth+1],<br/>depths i32 [W]"] --> tail
  partial --> poa["poa, pma, pla f32"]
  poa --> tail
  tail --> pob["pob, pmb, plb f32"]
  poa --> merge["qs_attn_lane_merge_d256_bf16<br/>(in attn_merge.qk.hpp)"]
  pob --> merge
  merge --> out["out bf16 [1, H, W, 256]"]
```

As a KGDAG:

```mermaid
flowchart LR
  subgraph K["As a KGDAG: attention core (proposed; no attention core kind exists yet)"]
    pre["act_prepass slot<br/>(empty)"] -.-> core["attention core kind<br/>(not in tree.Root)"]
    act["act slot<br/>Q tile loader (partial or verify-tree node)"] --> core
    w["weight slot<br/>strided K/V tile loader, TreePathResolver, softmax hook"] --> core
    kf["k_fold slot<br/>(empty)"] -.-> core
    core --> st["store slot<br/>poa/pob partials, pma, pla"]
  end
```

The KGDAG core kinds (`GemvCore`, `MapCore`, `RopeCore`, `MatmulCore`) do not describe attention yet, so the kernel is not composed of KGDAG nodes.

## Inputs and outputs

| Kernel | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| partial | `Qp` | bfloat16 | `[HKV, GQA * W, 256]` | Row-contiguous; head offset `hk * gqa * nq * 256`. |
| | `K`, `V` | bfloat16 | `[1, HKV, L, 256]` | Head stride `k_sh`/`v_sh`, row stride `k_ss`/`v_ss`; last stride 1. |
| | `PO`, `PM`, `PL` | float32 | partial scratch | Per-head chunk `(hk, c)`, `rpa = 16 * sga` rows, `256` fp32 each for `PO` plus max and sum. |
| tail | `QB` | bfloat16 | `[HKV, GQA, W, 256]` | Row-contiguous; node `z` offset `(hk * gqa * W + node) * 256`. |
| | `K`, `V` | bfloat16 | as partial | As partial. |
| | `paths` | int32 | `[W, max_depth + 1]` | Physical key slot per tree depth. |
| | `depths` | int32 | `[W]` | Tree depth per node. |
| | `POA`, `PMA`, `PLA` | float32 | partial scratch | Inputs. |
| | `PO`, `PM`, `PL` | float32 | `[HKV, ncb, W, 16, 256]` fp32 for `PO`, `[HKV, ncb, W, 16]` for `PM`, `PL` | Tail scratch output. |

## Parts that can be swapped

| Slot | What it must provide | Owner |
|---|---|---|
| Key-slot policy | `TreePathResolver::resolve(logical_k, committed_prefix, nmax, node, max_depth, paths)` | `packages/groups/attn/kernels/shared/attn_score_hooks.h` |
| Merge kernel | Online-softmax merge of `po/pm/pl` partials into BF16 output | `packages/groups/attn/kernels/shared/attn_merge.qk.hpp` (`qs_attn_lane_merge_d256_bf16`) |
| Softmax helpers | `qs_softmax_rescale_tile_fast_f32`, `qs_softmax_prob_fast_f32` | `packages/groups/common/include/qs_kernel.h` |

## Dispatch

- partial grid: `(HKV, CA, ceil(SGA / SG))`, threadgroup `SG * 32`; each threadgroup covers `SG` tiles of 16 query rows; `CK = 512`, `TK = 64`.
- tail grid: `(HKV, NCB, W)`, threadgroup `4 * 32 = 128` threads; `tsg = 4` simdgroups stage K and V into threadgroup memory.
- Threadgroup memory: partial 0 bytes; tail `myP[16*64]` half (2 KiB) plus `KV[16*256]` bfloat (8 KiB) = 10 KiB, under 16,384 bytes.
- Template constants: `D = 256`, `CK = 512`, `TK = 64`, `K_STAGE_ROWS = 16`, `V_STAGE_ROWS = 32`; no function constants.
- Chips: Apple GPU with Metal 4.0 NAX (`supportsNax()`); `laneAttnSdpaD256` refuses without NAX.
- Zig dispatch: `laneAttnSdpaD256`, `validateLaneMeta`, `computeLaneGeometry` in `packages/groups/attn/src/bf16.zig`; `shared.LANE_CK`, `LANE_TK`, `LANE_TAIL_SG`, `LANE_MAX_GQA`.

## Exactness

- Math mode: `mlx_safe` (unit sidecar `attn_lane_bf16.metal.unit`).
- Partials accumulate in fp32 with `mul = multiply` then `multiply_accumulate` for P @ V, scaling by `qs_softmax_rescale_tile_fast_f32` and converting probabilities to half for the P input.
- The tail node reads committed keys and physical tree slots; masked keys (key past the node depth) yield `-INFINITY` scores.
- The GPU test requires the strided chain and verify tree within the f64 row-reference bound (`refLaneRowF64`) and `W = 16` vs `W = 1` row invariance bit for bit.

## Tests

- `gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance` in `src/gpu_tests/attn.zig` (listed in the skip allowlist for non-NAX runners).
- `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31` (checks partial 0 B and tail SRAM) and host validation test in `packages/groups/attn/test/conformance_tests.zig`.
- Metal unit checks for `kg_attn_lane_bf16` in `src/tests.zig`.

## Limits

- `D` must be 256 (`validateLaneMeta` refuses any other); `GQA <= 16` (`LANE_MAX_GQA`); batch size must be 1.
- `K` and `V` length must be at least `committed + max_depth + 1`; `paths` shape `[W, max_depth + 1]`; `depths [W]`.
- Scratch buffers must be row-contiguous float32 and at least the computed sizes; the caller allocates them (`LaneScratch`).
- The tail kernel launches 4 simdgroups (`tsg = 4`); all four stage K and V into threadgroup memory, and only `tsg == 0` computes scores, probabilities and output.
- Metal 4.0 only.
