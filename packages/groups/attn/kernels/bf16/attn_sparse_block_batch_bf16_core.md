# attn_sparse_block_batch_bf16_core.qkh.hpp

Batched BF16 sparse-plus-dense block attention partials for `D = 256` and `GQA = 8`, as a KGDAG core. One launch serves a batch of up to 10 request lanes. Each query row reads a selected list of history key blocks (`blkb`), the history tail, and its new keys (`nkb`, `nvb`); in tree mode it also reads ancestor keys from an ancestor bit mask. A lane with `KB == 0` reads its whole history densely. Each threadgroup writes one key split of online-softmax partials (`pacc`, `pml`). The Zig dispatchers `sparseBlockBatchB10Attn` and `sparseBlockBatchB5StridedAttn` in `packages/groups/attn/src/bf16.zig` record it, then call `pmlSplitMergeD256` to merge the splits into BF16 with the `attn_pml_split_merge_d256_bf16` graph from `packages/groups/attn/kernels/shared/attn_merge_core.qkh.hpp`.

## Graph

Built from the KGDAG. The 2 graphs are in `packages/groups/attn/src/graphs.zig`: `graph_attn_sparse_block_batch_b10_d256_bf16` and `graph_attn_sparse_block_batch_b5_strided_d256_bf16`. Each one is a `core_map` graph with core `AttnSparseBlockBatchBf16Core`, Metal 3.2 (`metal3_2`), attribute profile `minimal_tidx`. The build matrix (`DEVICE_SMOKE_GRAPHS`, also `PHASE1_AOT_MATRIX`) lists them with math order `fast_lossless`, backend `metal` and group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the `attn` tag to `mlx_safe`.

```mermaid
flowchart LR
  subgraph G["KGDAG: AttnSparseBlockBatchBf16Core"]
    ld["in slot<br/>AttnSparseBlockB10Loader /<br/>AttnSparseBlockB5StridedLoader"] --> core["AttnSparseBlockBatchBf16Core<br/>gather 8 keys per step, q.k, online softmax, p.v"]
    core --> st["store slot<br/>AttnSparseBlockPmlStore"]
  end
  in["qb, nkb, nvb bf16; blkb, metab i32;<br/>history K/V bf16 (ancb u32 for b5)"] --> ld
  st --> part["pacc [H, M_chunk, NS, 256] f32<br/>pml [H, M_chunk, NS, 2] f32"]
  part --> merge["attn_pml_split_merge_d256_bf16"]
  merge --> out["out bf16 [H, M_chunk, 256]"]
```

## Inputs and outputs

| Operand | Type | Shape | Layout |
|---|---|---|---|
| `qb` | bfloat16 | `[H, M_tot, 256]` | Row-contiguous; `H = hkv * 8`. |
| `nkb`, `nvb` | bfloat16 | `[HKV, M_tot, 256]` | New keys and values of the batch; row-contiguous. |
| `blkb` | int32 | per row, `KB` block ids, row stride `bl_s2` | Selected history blocks, ended by `0x7fffffff`. |
| `metab` | int32 | `8 + b_cap * stride` | Header: `RATIO`, `scale` bits, `M_chunk`, `bl_s2`, `n_act`, `chunk_row0`, `M_tot`. Then one record per lane (stride 20 for b10, 16 for b5): row offset, `qL`, `p0`, block limit, history strides, new-key length, tree mode, `KB`, and (b10) ancestor masks. |
| `tk0..tk9`, `tv0..tv9` (b10) | bfloat16 | per-lane history K and V | The loader assumes row stride 256 and element stride 1; the dispatcher does not check this. Head stride comes from `metab`. |
| `ancb`, `hk0..hk4`, `hv0..hv4` (b5) | uint32, bfloat16 | per-row ancestor mask; per-lane history K and V | History row and element strides come from `metab`. |
| `pacc` | float32 | `[H, M_chunk, NS, 256]` | Partial output. |
| `pml` | float32 | `[H, M_chunk, NS, 2]` | Partial max and sum; an empty split writes `-INFINITY` and 0. |

Params: `AttnSparseBlockBatchParams` (`ns`, `ch`), derived by `HostParamsType` from the graph. Comptime asserts in `bf16.zig` pin the params slot at buffer 27 for b10 and 18 for b5.

## Parts that can be swapped

- `.in`: `AttnSparseBlockB10Loader` (`kBCap = 10`, `kMetaLaneStride = 20`, ancestor mask packed in `metab`, contiguous history KV) or `AttnSparseBlockB5StridedLoader` (`kBCap = 5`, `kMetaLaneStride = 16`, ancestor mask in `ancb`, strided history KV). Both set `kGqa = 8`.
- `.store`: `AttnSparseBlockPmlStore` (`pacc`, `pml` pointers).

## Dispatch

- Grid: `.{ ns, hkv, m_chunk }` threadgroups of `.{ 8 * 32, 1, 1 }` threads. Each of the 8 simdgroups is one query head of the GQA group.
- Each split covers `ch` key positions (`j_lo = split * ch`). The core walks them 8 keys at a time.
- Threadgroup memory: 8,288 B, the graph's `smem_bytes`: `uint4 k_tg[8][32]`, `uint4 v_tg[8][32]`, `int anc_pos[16]`, two counters and `uchar tok_ok_tg[8]`. Two `static_assert`s keep the struct at or below 8,288 B and 16 KiB.
- Before launch, `checkPsoOccupancy` refuses a pipeline whose thread execution width is not 32, whose thread limit is below 256, or whose static threadgroup memory is above `shared.TGP_SRAM_LIMIT_BYTES`.
- Merge: after a buffer barrier, `pmlSplitMergeD256` launches `.{ h_total, m_chunk, 1 }` threadgroups of `.{ 32, 1, 1 }`.
- Chips: any Metal 3.2 Apple GPU. The dispatchers do not check for NAX.

## Exactness

- Math mode: `mlx_safe` (group tag `attn`). The conformance test checks the generated math mode for both graphs.
- Q is pre-scaled by `scale * log2(e)`. Each lane owns 8 of the 256 dims. For each of the 8 staged keys, a lane sums its own 8 dims with two `fma` chains and adds the two chains. `reduce8` then reduces these 8 partial sums across the 32 lanes with a fixed `simd_shuffle_xor` butterfly. After it, each group of 4 lanes holds the full dot product of one key.
- The running max starts at `-3.0e38f`. Rescale and weights use `qs_softmax_rescale_zero_exp2_f32`. V accumulates with `fma` in fp32.
- Every reduction has a fixed order; the core uses no atomics.
- The GPU test compares only the b10 loader with the f64 row reference `refSparseBlockRowF64`. The b5 loader is compared bit for bit with the b10 output of the same lanes.

## Tests

- The sparse block batch GPU test in `src/gpu_tests/attn.zig` (`b_cap<=10 & b_cap<=5 strided`). It does not require NAX. It has three parts:
  - `sparseBlockBatchB10Attn` runs 10 lanes that mix tree mode, non-tree mode, `KB = 6` and `KB = 0`, with `ch = 32` and 4 splits. Every row of every head must be within `1.5 * bound + 1e-3` of `refSparseBlockRowF64` in `packages/groups/attn/src/shared.zig`. The bound comes from the reference.
  - `sparseBlockBatchB5StridedAttn` runs the first 5 lanes. Their history K and V use a row stride of `256 + 64`, with NaN in the gaps. The output must match the b10 output of those rows bit for bit. It is not compared with the reference.
  - Planted control: it flips one value in lane 0's history K (`tk0_bad`) and reruns only b10. Row 0 of head 0 must change.
- Both dispatchers also record `attn_pml_split_merge_d256_bf16`, so the test checks this core and the merge together.
- In `packages/groups/attn/test/conformance_tests.zig` (host only, no GPU): the generated-unit test pins `smem_bytes` at 8,288 and the `mlx_safe` math mode for both graphs. The sparse block batch and INT8 validation test calls `validateSparseBlockBatchMeta`: it accepts b10 and b5, and refuses `b_cap = 8`, a missing `ancb` for b5, a short `metab` and a short `pml`. That test has no CPU reference check for this core; its CPU reference checks are for the INT8 kernels.

## Limits

All checks below run at run time in `validateSparseBlockBatchMeta` and the dispatchers.

- `b_cap` must be 10 or 5, else `UnsupportedOperation`.
- `hkv`, `m_chunk`, `ns` and `ch` must be non-zero, and `hkv * 8`, `m_chunk`, `ns`, `ch` must fit in `i32`, else `InvalidShape`.
- Dtypes: `qb`, `nkb`, `nvb`, `out` and every history buffer BF16; `blkb`, `metab` int32; `pacc`, `pml` float32; `ancb` uint32 (b5). Else `InvalidDType`.
- `qb`, `nkb`, `nvb`, `blkb`, `metab`, `pacc`, `pml`, `out` and (b5) `ancb` must be row-contiguous. The history buffers are checked only for dtype: no layout or size check. The b10 loader reads them with row stride 256 and element stride 1. The b5 loader reads the row and element strides from `metab`. `metab` needs at least `8 + b_cap * stride` elements. `pacc` needs `H * m_chunk * ns * 256`, `pml` needs `H * m_chunk * ns * 2`, `out` and `qb` need `H * m_chunk * 256`, `nkb` and `nvb` need `hkv * m_chunk * 256`. For b5, `ancb` needs at least `m_chunk` elements.
- `D = 256` and `GQA = 8` are fixed. Tree mode reads at most 16 ancestor positions per row.
- The core runs `ch >> 3` steps of 8 keys per split. When `ch` is not a multiple of 8, the last `ch % 8` keys of each split are skipped. The validator does not check this; callers pass a multiple of 8 (the GPU test uses `ch = 32`).
