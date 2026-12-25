# attn_lane_bf16.metal

Split-KV lane attention for `D = 256` on Apple Metal 4.0 NAX matrix units, built for speculative decoding with a verify tree. Two kernels compute online-softmax partials: `qs_attn_lane_partial_d256_bf16` handles the committed prefix in chunks of `CK = 512`, and `qs_attn_lane_tail_d256_bf16` handles the tail of committed keys plus one verify-tree node per threadgroup, resolving logical keys to physical slots through `TreePathResolver`. The Zig dispatch `laneAttnSdpaD256` in `packages/groups/attn/src/bf16.zig` records partial, tail and the lane merge kernel from `attn_merge.qk.hpp`. The file expects `attn_tiles.h` and `attn_score_hooks.h` prepended.

## Graph

Not built from the KGDAG yet. It is the standalone unit `kg_attn_lane_bf16`, declared by its sidecar `attn_lane_bf16.metal.unit` (`modes = mlx_safe`); `scripts/metal_flatten.zig` generates the unit table that `src/metal_units.zig` imports.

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

- partial: `laneAttnSdpaD256` records it only when `geo.ca > 0`, with grid `.{ geo.hkv, geo.ca, shared.ceilDiv(geo.sga, geo.sg) }` and threadgroup `.{ geo.sg * 32, 1, 1 }`. `computeLaneGeometry` sets `sga = shared.ceilDiv(gqa * w, 16)` and `sg = @min(sga, shared.LANE_TILES_PER_GROUP)` (16). A simdgroup whose `tile >= p.sga` returns at once.
- tail: grid `.{ geo.hkv, geo.ncb, geo.w }`, threadgroup `.{ shared.LANE_TAIL_SG * 32, 1, 1 }` (`LANE_TAIL_SG = 4`, 128 threads).
- merge: grid `.{ geo.hkv, geo.gqa * geo.w, 1 }`, threadgroup `.{ 32, 1, 1 }`.
- Threadgroup memory: partial 0 bytes; tail `threadgroup half myP[16 * 64]` (2,048 B) plus `threadgroup bfloat KV[16 * 256]` (8,192 B) = 10,240 B. The conformance test checks these values from the parsed MSL.
- Kernel constants: `D = 256`, `CK = 512`, `TK = 64`, `K_STAGE_ROWS = 16`, `V_STAGE_ROWS = 32`; no function constants.
- Chips: Apple GPU with Metal 4.0 NAX. `laneAttnSdpaD256` returns `UnsupportedOperation` at run time when `!dev.info.supportsNax()`.
- Zig dispatch: `laneAttnSdpaD256`, `validateLaneMeta`, `computeLaneGeometry` in `packages/groups/attn/src/bf16.zig`; `shared.LANE_CK`, `LANE_TK`, `LANE_TAIL_SG`, `LANE_MAX_GQA`.

## Exactness

- Math mode: `mlx_safe` (unit sidecar `attn_lane_bf16.metal.unit`).
- Partials accumulate in fp32 with `mul = multiply` then `multiply_accumulate` for P @ V, scaling by `qs_softmax_rescale_tile_fast_f32` and converting probabilities to half for the P input.
- The tail node reads committed keys and physical tree slots; masked keys (key past the node depth) yield `-INFINITY` scores.
- The GPU test requires the strided chain and verify tree within the f64 row-reference bound (`refLaneRowF64`) and `W = 16` vs `W = 1` row invariance bit for bit.

## Tests

- `gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance` in `src/gpu_tests/attn.zig` (listed in the skip allowlist for non-NAX runners).
- In `packages/groups/attn/test/conformance_tests.zig`: `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31` (partial 0 B, tail 10,240 B), `quickgroup-attn: launch geometry and multi-pass edge partitioning` (`computeLaneGeometry`) and `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)`.
- `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` in `src/tests.zig` checks that `kg_attn_lane_bf16` is precompiled in `mlx_safe` mode.

## Limits

All checks below are run-time checks that return `InvalidShape` (or `InvalidDType` for a wrong dtype).

- `validateLaneMeta`: `q.shape[3] != 256 or k.shape[3] != 256 or v.shape[3] != 256 or out.shape[3] != 256` is refused; so is `shape[0] != 1` on `q`, `k`, `v` or `out`. `q` and `out` must be `isRowContiguous()`; `k` and `v` need `strides[3] == 1`.
- `computeLaneGeometry`: refuses `h == 0 or hkv == 0 or h % hkv != 0 or w == 0`, `gqa > shared.LANE_MAX_GQA` (16), and `committed + max_depth > std.math.maxInt(u32) - 1`.
- `validateLaneMeta`: `k.shape[2] < committed + max_depth + 1` is refused; `paths` must be 2-D, row-contiguous, shape `[W, max_depth + 1]`; `depths` must be 1-D, row-contiguous, shape `[W]`.
- `validateLaneMeta`: every scratch buffer must be float32 and row-contiguous, with `poa >= a_rows * 256`, `pma, pla >= a_rows`, `pob >= b_rows * 256` and `pmb, plb >= b_rows` elements, where `a_rows = hkv * @max(ca, 1) * rpa` and `b_rows = hkv * ncb * w * 16`. The caller allocates them (`LaneScratch`).
- The tail kernel runs 4 simdgroups; all four stage K and V into threadgroup memory, and only `tsg == 0` computes scores, probabilities and output (`if (tsg != 0) return;` before the store).
- Metal 4.0 only (`metal_std = metal4_0` in the sidecar).
