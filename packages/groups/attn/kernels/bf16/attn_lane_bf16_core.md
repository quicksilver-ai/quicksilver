# attn_lane_bf16_core.qkh.hpp

The verify-tree tail of split-KV lane attention for `D = 256` on Apple Metal 4.0 NAX matrix units, as a KGDAG core. It serves speculative decoding with a verify tree. One threadgroup handles one KV head, one key chunk and one tree node. It reads the committed keys past the last full `TK` block plus the node's tree path, resolves each logical key to a physical slot through `TreePathResolverHook`, and writes online-softmax partials. The Zig dispatch `laneAttnSdpaD256` in `packages/groups/attn/src/bf16.zig` records three kernels in order: the hand-written `qs_attn_lane_partial_d256_bf16` from `attn_lane_bf16.metal`, this tail, and the lane merge graph from `packages/groups/attn/kernels/shared/attn_merge_core.qkh.hpp`.

## Graph

Built from the KGDAG. The graph `graph_attn_lane_tail_d256_bf16` (id `attn_lane_tail_d256_bf16`) is in `packages/groups/attn/src/graphs.zig`. It is a `core_map` graph with core `AttnLaneTailBf16Core`, Metal 4.0 (`metal4_0`), attribute profile `minimal_tidx`. The build matrix (`DEVICE_SMOKE_GRAPHS`, also `PHASE1_AOT_MATRIX`) lists it with math order `fast_lossless`, backend `metal` and group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the `attn` tag to `mlx_safe`.

```mermaid
flowchart LR
  partial["qs_attn_lane_partial_d256_bf16<br/>(hand-written, attn_lane_bf16.metal)"] --> poa["poa, pma, pla f32"]
  subgraph G["KGDAG: AttnLaneTailBf16Core"]
    pro["in prologue<br/>AttnNaxTilePrologue"] --> ld["in slot<br/>AttnLaneTailLoaderD256"]
    ld --> epi["in epilogue<br/>TreePathResolverHook"]
    epi --> core["AttnLaneTailBf16Core"]
    core --> st["store slot<br/>AttnLanePartialStore"]
  end
  poa --> ld
  q["q bf16, k/v bf16 strided,<br/>paths, depths i32"] --> ld
  st --> pob["po, pm, pl f32"]
  poa --> merge["attn_lane_merge_d256_bf16"]
  pob --> merge
  merge --> out["out bf16 [1, H, W, 256]"]
```

## Inputs and outputs

| Operand | Type | Shape | Layout |
|---|---|---|---|
| `q` | bfloat16 | `[1, H, W, 256]` read as `[HKV, GQA, W, 256]` | Row-contiguous; node `z` starts at `(hk * gqa * W + node) * 256`. |
| `k`, `v` | bfloat16 | `[1, HKV, L, 256]` | Head stride `k_sh`/`v_sh`, row stride `k_ss`/`v_ss`; last stride 1. |
| `paths` | int32 | `[W, max_depth + 1]` | Physical key slot per tree depth. |
| `depths` | int32 | `[W]` | Tree depth per node, clamped to `[0, maxd - 1]`. |
| `poa`, `pma`, `pla` | float32 | partial scratch | Inputs: the hand-written partial kernel's output. The first chunk (`cb == 0`) seeds its running state from them when `PT` is not a multiple of `CK`. |
| `po`, `pm`, `pl` | float32 | `[HKV, ncb, W, 16, 256]` for `po`, `[HKV, ncb, W, 16]` for `pm`, `pl` | Tail outputs. The dispatcher binds `pob`, `pmb`, `plb` here. |

Params: `AttnLaneTailParams`, derived by `HostParamsType` from the graph: `P` (committed length), `PT`, `W`, `ncb`, `ca`, `rpa`, `gqa`, `maxd` (`max_depth + 1`), `tsg` (4), `scale`, and `k_sh`, `k_ss`, `v_sh`, `v_ss` as `_lo`/`_hi` u32 pairs. A comptime assert in `bf16.zig` pins the params slot at buffer 11.

## Parts that can be swapped

- `.in` prologue: `AttnNaxTilePrologue` (`unpack_i64`) from `packages/groups/attn/kernels/shared/attn_tiles.qkh.hpp`.
- `.in`: `AttnLaneTailLoaderD256` (`kD = 256`, `kCK = 512`, `kTK = 64`, `kKStageRows = 16`, `kVStageRows = 32`).
- `.in` epilogue: `TreePathResolverHook::resolve` from `packages/groups/attn/kernels/shared/attn_score_hooks.qkh.hpp`.
- `.store`: `AttnLanePartialStore`.

## Dispatch

- Grid: `.{ hkv, ncb, w }` threadgroups of `.{ shared.LANE_TAIL_SG * 32, 1, 1 }` (4 simdgroups, 128 threads).
- Threadgroup memory: 10,240 B, the graph's `smem_bytes`: `half myP[16 * 64]` (2,048 B) then `bfloat KV[16 * 256]` (8,192 B).
- All 4 simdgroups stage K and V rows into `KV`. Only simdgroup 0 runs the matmuls, the softmax and the store. Simdgroup 0 loads Q once into a register `cooperative_tensor` (`qT`) before the key loop, so `opS.run(qT, tK16, S)` never mixes a device operand with a threadgroup operand.
- `computeLaneGeometry` sets `pt = (committed / 64) * 64`, `ca = ceilDiv(pt, 512)`, `ncb = (committed + max_depth) / 512 - pt / 512 + 1`, `sga = ceilDiv(gqa * w, 16)` and `rpa = 16 * sga`.
- Before launch, `checkPsoOccupancy` refuses a pipeline whose thread execution width is not 32, whose thread limit is below 128, or whose static threadgroup memory is above `shared.TGP_SRAM_LIMIT_BYTES`. Buffer barriers separate partial, tail and merge.
- Chips: Apple GPU with Metal 4.0 NAX. `laneAttnSdpaD256` returns `UnsupportedOperation` when `!dev.info.supportsNax()`.

## Exactness

- Math mode: `mlx_safe` (group tag `attn`). The conformance test checks the generated math mode.
- Scores are `S * scale`; keys at or past the node's limit `P + depth + 1` score `-INFINITY`. Rescale uses `qs_softmax_rescale_tile_fast_f32` and probabilities use `qs_softmax_prob_fast_f32`. Probabilities go to `myP` as half; P @ V accumulates in fp32 with `multiply_accumulate`.
- Unresolved key slots (`resolve` returns a negative slot) stage as zero.
- The GPU test checks the output of the whole chain (partial, tail, merge) against the f64 row reference `refLaneRowF64` inside a per-element bound, and `W = 16` against `W = 1` row invariance bit for bit.

## Tests

- The lane test in `src/gpu_tests/attn.zig` (`gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance`). It calls `laneAttnSdpaD256`, which records the hand-written partial, this tail and the lane merge. It checks only the final BF16 output, so it checks the three kernels together. It needs NAX.
  - Shape: `H = 8`, `HKV = 2`, `committed = 580` (so `pt = 576`, `ca = 2`, `ncb = 1`), `W = 16`, `max_depth = 7`, a branching verify tree, and K and V with row stride `256 + 64` and NaN in the gaps.
  - Every output row must be within `1.5 * bound + 1e-3` of `refLaneRowF64` in `packages/groups/attn/src/shared.zig`, over the committed keys plus the node's tree path. The reference gives the per-element bound.
  - A `W = 1` run of node 0 must match row 0 of the `W = 16` run bit for bit.
  - Planted control: it flips one value of V at node 0's tree slot (a key that only this tail reads) and requires node 0's output to change.
- In `packages/groups/attn/test/conformance_tests.zig` (host only, no GPU): the manifest and KGDAG header test checks the core source text for `opS.run(qT, tK16, S)` and the absence of `opS.run(tQ, tK16`; the generated-unit test pins `smem_bytes` at 10,240 and the `mlx_safe` math mode; `quickgroup-attn: launch geometry and multi-pass edge partitioning` checks `computeLaneGeometry` results and refusals; `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)` checks that `validateLaneMeta` refuses a short `k`, mismatched `v` and `out`, bad `paths` and `depths` shapes, and short or wrong-dtype scratch.

## Limits

All checks below run at run time and return `InvalidShape` (or `InvalidDType` for a wrong dtype).

- `validateLaneMeta`: `q`, `k`, `v`, `out` must be 4-D BF16 with `shape[0] == 1` and `shape[3] == 256`. `q` and `out` must be row-contiguous; `k` and `v` need `strides[3] == 1`. `k.shape[2]` must be at least `committed + max_depth + 1`.
- `computeLaneGeometry`: refuses `h == 0 or hkv == 0 or h % hkv != 0 or w == 0`, `gqa > shared.LANE_MAX_GQA` (16), and `committed + max_depth > maxInt(u32) - 1`.
- `paths` must be 2-D int32, row-contiguous, shape `[W, max_depth + 1]`; `depths` 1-D int32, row-contiguous, shape `[W]`.
- Every scratch buffer must be float32 and row-contiguous, with `poa >= a_rows * 256`, `pma, pla >= a_rows`, `pob >= b_rows * 256` and `pmb, plb >= b_rows` elements, where `a_rows = hkv * max(ca, 1) * rpa` and `b_rows = hkv * ncb * w * 16`. The caller allocates them (`LaneScratch`).
- `D = 256` only.
