# attn_merge_core.qkh.hpp

Split-KV online-softmax merge cores and hooks for `quickgroup-attn`. They read fp32 partial outputs, row maxima and row sums from a split attention pass and combine them into one BF16 output. The file has two cores: `AttnLaneMergeCore` merges the two lane attention scratch sets, and `AttnSplitMergeCore` merges split partials from packed-page KV attention or from the batched sparse block attention. Zig dispatches all four graphs from `packages/groups/attn/src/bf16.zig`. The lane merge code is adapted from TensorFold (MIT); see `packages/groups/attn/NOTICE`.

## Graph

Built from the KGDAG. The graph file is `packages/groups/attn/src/graphs.zig`. Every graph is a `MapCore` with an `in` slot (partial loader) and a `store` slot (`AttnMergeBf16Store`). The build matrix (`DEVICE_SMOKE_GRAPHS`, also `PHASE1_AOT_MATRIX`) lists all four graphs with math order `fast_lossless`, backend `metal` and group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the `attn` tag to math mode `mlx_safe`. All four graphs use `metal_std = metal3_2` and 0 bytes of threadgroup memory.

```mermaid
flowchart LR
  subgraph G["KGDAG: MapCore (4 graphs)"]
    in["in slot<br/>AttnLaneMergeD256Loader /<br/>AttnSplitMergeD128Loader / AttnSplitMergeD256Loader /<br/>AttnPmlSplitMergeD256Loader"]
    core["AttnLaneMergeCore /<br/>AttnSplitMergeCore"]
    st["store slot<br/>AttnMergeBf16Store"]
    in --> core --> st
  end
  p["fp32 partials: o, m, l"] --> in
  st --> out["out bf16"]
```

## Inputs and outputs

| Graph (`qs_fus__<id>`) | Core | Inputs (fp32) | Output (bf16) | Params |
|---|---|---|---|---|
| `attn_lane_merge_d256_bf16` | `AttnLaneMergeCore` | `poa`, `pma`, `pla` (chunk partials) and `pob`, `pmb`, `plb` (tail partials) | `out` `[H, W, 256]` | `gqa`, `ck`, `pt`, `w`, `ncb`, `ca`, `rpa`, `hkv` (i32) |
| `attn_split_merge_d128_bf16`, `attn_split_merge_d256_bf16` | `AttnSplitMergeCore` | `po` `[HKV * nsplit, m_pad, D]`, `pm`, `pl` `[HKV * nsplit, m_pad]` | `out` `[HKV * gqa, tq, D]` | `hkv`, `m_pad`, `gqa`, `tq`, `nsplit`, `head_dim` (i32) |
| `attn_pml_split_merge_d256_bf16` | `AttnSplitMergeCore` | `pacc` `[H, M_chunk, NS, 256]`, `pml` `[H, M_chunk, NS, 2]` (interleaved `m`, `l`) | `out` `[H, M_chunk, 256]` | `h_total`, `m_chunk`, `nsplit` (i32) |

- Buffer slots follow the graph operand order. Lane merge: `poa` to `plb` at 0 to 5, `out` at 6, params at 7. Split merge: `po`, `pm`, `pl` at 0 to 2, `out` at 3, params at 4. PML merge: `pacc` 0, `pml` 1, `out` 2, params 3. A comptime block at the end of `bf16.zig` asserts the params slots 7, 4 and 3.
- Lane merge rows: chunk row `(hk * ca + c) * rpa + g * w + node` for `c < pt / ck`; tail row `((hk * ncb + c) * w + node) * 16 + g`.
- The params structs are `AttnLaneMergeParams`, `AttnSplitMergeParams` and `AttnPmlSplitMergeParams`, derived from the graphs with `HostParamsType` in `graphs.zig`.

## Parts that can be swapped

- `.in`: `AttnLaneMergeD256Loader` (lane merge only); `AttnSplitMergeD128Loader`, `AttnSplitMergeD256Loader` (separate `pm`, `pl`, `kInterleavedPml = false`); `AttnPmlSplitMergeD256Loader` (interleaved `pml`, `kInterleavedPml = true`).
- `.store`: `AttnMergeBf16Store`.
- `AttnSplitMergeCore` picks its mode at compile time from `Loader::kInterleavedPml`. A new split loader must give `kD`, `kInterleavedPml`, `po_ptr`, `load_m` and `load_l`.

## Dispatch

| Graph | Zig function | Grid (threadgroups) | Threadgroup |
|---|---|---|---|
| `attn_lane_merge_d256_bf16` | `laneAttnSdpaD256` | `(hkv, gqa * w, 1)` | `(32, 1, 1)` |
| `attn_split_merge_d128_bf16`, `_d256_bf16` | `qkvPackedAttn` through `dispatchSplitMergeGraph` | `(hkv, gqa * tq, 1)` | `(32, 1, 1)` |
| `attn_pml_split_merge_d256_bf16` | `pmlSplitMergeD256`, called by `sparseBlockBatchB10Attn` and `sparseBlockBatchB5StridedAttn` | `(h_total, m_chunk, 1)` | `(32, 1, 1)` |

- One simdgroup per output row. Each lane writes `D / 32` elements.
- Each dispatch first runs `op_contract.validate` (`lane_merge_contract`, `qkv_merge_contract` or `pml_merge_contract`), then `checkPsoOccupancy` with 32 threads.
- Chips: the merge graphs themselves are Metal 3.2 and use no NAX. But the lane merge is reached only through `laneAttnSdpaD256` and the split merges only through `qkvPackedAttn`. Both return `UnsupportedOperation` without NAX (`!dev.info.supportsNax()`). Only the PML merge runs without NAX: `pmlSplitMergeD256` and the sparse block batch dispatchers do not check for NAX.

## Exactness

- Math mode `mlx_safe`. The conformance test checks the generated math mode of the lane merge and PML merge graphs.
- Lane merge: `qs_softmax_rescale_zero_fast_f32` and `qs_fast_exp_f32`. It skips rows whose max is `-INFINITY`.
- Split merge (separate `pm`, `pl`): `qs_softmax_rescale_zero_mode_f32` and `metal::exp`. It skips rows whose sum is `<= 0`.
- PML merge: base-2 log domain. A first pass finds the max over splits with sum `> 0`. A second pass weights each split with `qs_softmax_rescale_zero_exp2_f32` and accumulates with `metal::fma`.
- All modes walk splits in a fixed order, use no atomics, divide by the final sum (0 when the sum is not positive) and round once to BF16 with `static_cast<bfloat>`.

## Tests

No test runs a merge graph alone. Each GPU test below checks only the final BF16 output of a whole chain, so it checks the merge together with the kernels before it.

- Lane merge: the lane test in `src/gpu_tests/attn.zig` (`gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance`). `laneAttnSdpaD256` records the partial, the tail and the lane merge. Every output row must be within `1.5 * bound + 1e-3` of `refLaneRowF64`. The `W = 1` run must match row 0 of the `W = 16` run bit for bit. Needs NAX.
- Split merge, `D = 128` and `256`: the QKV packed test (`gpu: quickgroup-attn BF16 QKV packed-page affine 4/8-bit KV f64 parity + planted control`). `qkvPackedAttn` records the packed-page core and the split merge. The output must be within `1.5 * bound + 1e-3` of `refDenseSdpaF64` on the dequantized K and V. Needs NAX.
- PML merge: the sparse block batch test. Both sparse dispatchers call `pmlSplitMergeD256`. The b10 output must be within `1.5 * bound + 1e-3` of `refSparseBlockRowF64`; the b5 output must match the b10 output bit for bit. Does not need NAX.
- `packages/groups/attn/test/conformance_tests.zig` (host only): the manifest test validates every graph (`attn/` headers, buffer limit) and counts them. The generated-unit test pins 0 bytes of threadgroup memory for all four merge graphs, and the `mlx_safe` math mode for the lane merge and the PML merge only. The sparse block batch and INT8 validation test calls `validatePmlSplitMergeMeta` with good sizes and with short `pacc`, `pml`, `out` and a zero `h_total`.

## Limits

- Instantiated head sizes only: lane merge `D = 256`; split merge `D = 128` and `256`; PML merge `D = 256`.
- `validateQkvPackedMeta` refuses `m_pad != 16` and `gqa * tq > m_pad`, and returns `UnsupportedOperation` unless `dk` is 128 or 256 with 4 or 8 bits. It picks the d128 merge when `dk == 128`, else the d256 merge.
- `validatePmlSplitMergeMeta` refuses zero or over-`i32` sizes, non-fp32 inputs, non-bf16 output, non-contiguous buffers and buffers smaller than the computed element counts.
- Lane merge hard-codes 16 rows per tail block in its tail index. This matches `LANE_MAX_GQA = 16` in `packages/groups/attn/src/shared.zig`.
- Early returns: lane merge returns when `hk >= hkv` or `r >= gqa * w`; split merge when `hk >= hkv` or `row_idx >= gqa * tq`; PML merge when `head >= h_total` or `s_idx >= m_chunk`.
