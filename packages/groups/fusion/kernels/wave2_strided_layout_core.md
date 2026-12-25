# wave2_strided_layout_core

`wave2_strided_layout_core.qkh.hpp` holds the `StridedLayoutCore` core and 23 hooks. The core walks a flat index `gid` over `(dim0, dim1, dim2)`, splits it into `i0 = gid / (dim1 * dim2)`, `i1 = (gid / dim2) % dim1`, `i2 = gid % dim2`, and calls `Binding::eval_store(Binding::eval_in(b, p, coord), b, p, coord)`. The `in` and `store` hooks decide the source and destination layout: the core is a gather-map-scatter over a 3-D index space. Layout-preserving graphs return BF16 values unchanged, so all bit patterns pass through; graphs with an element transform (`Wave2AttnGateSigmoidMulHook`, `Wave2HcWriteLoadF32`) compute in float and round once to BF16. Wave 2A family 2 uses it for 11 layout, transpose, ring-write and head-write graphs, and Wave 2B family 4A for 4 DeepSeek-V4.1 split and MLA pack/unpack graphs.

## Graph

Graph `wave2_ds41_split_kv` (`graph_wave2_ds41_split_kv` in `packages/groups/fusion/src/wave2b_graphs.zig`), a `tee_store` graph:

```mermaid
flowchart LR
  subgraph G["graph wave2_ds41_split_kv"]
    kva["kv_a buffer<br/>bf16 [m_rows, in_stride]"]
    in["in slot<br/>Wave2SplitKvLoadBf16"]
    core["StridedLayoutCore<br/>256 threads"]
    st["store slot<br/>Wave2SplitKvTeeStoreBf16"]
    ckv["c_kv_raw buffer<br/>bf16 [m_rows, kvr]"]
    kpe["k_pe_raw buffer<br/>bf16 [m_rows, dr]"]
    kva --> in
    in --> core
    core --> st
    st --> ckv
    st --> kpe
  end
```

Graph `wave2_transpose_bshd_to_bhsd` (`packages/groups/fusion/src/wave2_graphs.zig`) is the plain layout form:

```mermaid
flowchart LR
  subgraph G2["graph wave2_transpose_bshd_to_bhsd"]
    src["src_buf buffer<br/>bf16 [M * N * D]"]
    in2["in slot<br/>Wave2FlatLoadBf16"]
    core2["StridedLayoutCore<br/>256 threads"]
    st2["store slot<br/>Wave2BhsdStoreBf16"]
    dst["dst_buf buffer<br/>[B, H, S, D] view"]
    src --> in2
    in2 --> core2
    core2 --> st2
    st2 --> dst
  end
```

Hooks in this file and the slot they fill:

| Hook | Slot | Graph(s) in `wave2_graphs.zig` and `wave2b_graphs.zig` |
|---|---|---|
| `Wave2FlatLoadBf16`, `Wave2FlatStoreBf16`, `Wave2BhsdLoadBf16`, `Wave2BhsdStoreBf16` | `in` or `store` | transpose BSHD to BHSD, BHSD to BSHD, `wave2_ds41_pack_q_mla`, `wave2_ds41_unpack_o_mla` |
| `Wave2FlatStoreF32ToBf16`, `Wave2BhsdLoadF32`, `Wave2AttnGateSigmoidMulHook` | `in` (prologue chain), `store` | `wave2_attn_gate_mul_bhsd_to_bshd`, `wave2_hc_write_bf16` |
| `Wave2Stream0LoadBf16`, `Wave2Stream0StoreBf16`, `Wave2BroadcastDim1LoadBf16`, `Wave2TapRowsStoreBf16` | `in`, `store` | extract stream 0, write stream 0, hc4 expand, copy tap rows |
| `Wave2Df2KvRingTeeStoreBf16`, `Wave2KvStridedLoadBf16`, `Wave2RowOffsetLoadBf16`, `Wave2RowOffsetStoreBf16` | `in`, `store` | df2 kv ring write, kv gather contiguous, write cache rows |
| `Wave2HcWriteLoadF32` | `in` | `wave2_hc_write_bf16` |
| `Wave2SplitKvLoadBf16`, `Wave2SplitKvTeeStoreBf16`, `Wave2PackQMlaLoadBf16`, `Wave2PackKvMlaLoadBf16`, `Wave2PackKvMlaTeeStoreBf16`, `Wave2UnpackOMlaLoadBf16`, `Wave2UnpackOMlaStoreBf16` | `in`, `store` | `wave2_ds41_split_kv`, `wave2_ds41_pack_q_mla`, `wave2_ds41_pack_kv_mla`, `wave2_ds41_unpack_o_mla` |

## Inputs and outputs

All buffers are BF16 except where the table says otherwise. A buffer's logical shape is the 3-D `(dim0, dim1, dim2)` view the graph passes in its `Params`; sizes below are the flat element counts from the validators in `packages/groups/fusion/src/wave2_ops.zig` and `wave2b_ops.zig`.

| Graph | Reads | Writes |
|---|---|---|
| `wave2_transpose_bshd_to_bhsd` | `src_buf` `[S * H * D]` (flat) | `dst_buf` `[S * H * D]` viewed `(H, S, D)` |
| `wave2_transpose_bhsd_to_bshd` | `src_buf` viewed `(H, S, D)` | `dst_buf` flat `[S * H * D]` |
| `wave2_attn_gate_mul_bhsd_to_bshd` | `attn_bhsd`, `gate_bshd` `[S * H * D]` | `dst_buf` `[S * H * D]` |
| `wave2_extract_stream0_bf16` | `h_streams` `[S, hc, hidden]` | `dst_buf` `[S * hidden]` |
| `wave2_write_stream0_bf16` | `src_buf` `[S * hidden]` | `h_streams` `[S, hc, hidden]` |
| `wave2_hc4_expand_bf16` | `src_buf` `[m_rows, d_dim]` | `dst_buf` `[m_rows * hc * d_dim]` |
| `wave2_copy_tap_rows_bf16` | `src_buf` `[s_len, hidden]` | `dst_buf` `[pos_offset + s_len, n_taps, hidden]` |
| `wave2_df2_kv_ring_write_bf16` | `src_k`, `src_v` `[hkv, delta, d_head]` | `dst_k`, `dst_v` `[hkv, cap, d_head]` |
| `wave2_kv_gather_contiguous_bf16` | `src_cache` `[hkv, cap, d_head]` | `dst_contig` `[hkv, kv_len, d_head]` |
| `wave2_write_cache_rows_bf16` | `src_buf` `[src_row_off + l_b, dim]` | `dst_buf` `[dst_pos_off + l_b, dim]` |
| `wave2_hc_write_bf16` | `h_cur` `[s_len, hc, hidden]`, `branch_out` `[s_len, hidden]`, `inj` `[s_len, hc]` | `h_next` `[s_len, hc, hidden]` |
| `wave2_ds41_split_kv` | `kv_a` `[m_rows, in_stride]` | `c_kv_raw` `[m_rows, kvr]`, `k_pe_raw` `[m_rows, dr]` |
| `wave2_ds41_pack_q_mla` | `q_absorb` `[end_row, h_cnt, kvr]`, `q_pe` `[end_row, h_cnt, dr]` | `dst_buf` `[h_cnt, l_b, kvr + dr]` |
| `wave2_ds41_pack_kv_mla` | `src_kv` `[kv_len, kvr]`, `src_pe` `[kv_len, dr]` | `k_mla` `[kv_len, kvr + dr]`, `v_mla` `[kv_len, kvr + dr]` |
| `wave2_ds41_unpack_o_mla` | `o_mla` `[h_cnt, l_b, dk_mla]` | `o_lat` `[end_row, h_cnt, kvr]` |

The HINT4XL loader in `wave2_table_lookup_gate_core.qkh.hpp` and the row-norm hooks in `wave2_row_norm_quant_core.qkh.hpp` are other files.

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader hook with `static qs_bf16 apply(ctx)` for BF16 graphs, or `static float apply(ctx)` for float graphs; may have a `prologue` chain. It reads `coord.k_idx` (flat index) or `row_idx`, `head_idx`, `col_idx`. | Node declarations and graphs: `packages/groups/fusion/src/wave2_graphs.zig` (family 2, `ALL_WAVE2_GRAPHS`) and `wave2b_graphs.zig` (family 4A). Build matrices: `packages/groups/fusion/src/graphs.zig`. Header list: `packages/groups/fusion/units.zig`. |
| `store` | A hook with `static qs_bf16 apply(v, ctx)` (taking `qs_bf16` or `float`) returning the stored value. Role is `tee_store` when it writes two or more output buffers. | Same files. CPU references: `cpu_ref` in `wave2_ops.zig` and `wave2b_ops.zig`. |

The core sees the generated `Binding::eval_in` and `Binding::eval_store`; the generated entry point calls `apply` on the hook named in each node's `cpp_symbol`.

## Dispatch

| Graph family | Grid | Threadgroup | Threadgroup memory | Encoders in `wave2_ops.zig` / `wave2b_ops.zig` |
|---|---|---|---|---|
| All `StridedLayoutCore` graphs | `(ceilDivPos(total, 256), 1, 1)`, where `total` is the count the validator returns, equal to `dim0 * dim1 * dim2` of the params | `(256, 1, 1)` | 0 | `encodeTransposeBshdToBhsd`, `encodeTransposeBhsdToBshd`, `encodeAttnGateMulBhsdToBshd`, `encodeExtractStream0Bf16`, `encodeWriteStream0Bf16`, `encodeHc4ExpandBf16`, `encodeCopyTapRowsBf16`, `encodeDf2KvRingWriteBf16`, `encodeKvGatherContiguousBf16`, `encodeWriteCacheRowsBf16`, `encodeHcWriteBf16`, and in `wave2b_ops.zig` `encodeDs41SplitKv`, `encodeDs41PackQMla`, `encodeDs41PackKvMla`, `encodeDs41UnpackOMla` |

- In the core: `tid = warp_id * warp_size + lane_id`, `gid64 = blockIdx.x * 256 + tid`; it returns on `d0 == 0u || d1 == 0u || d2 == 0u` and on `gid64 >= total`.
- No template argument or function constant. Uses `QS_METAL_MIN_ATTRS`. Wave 2A graphs are tagged `qwen4` in the matrices and Wave 2B family 4A too; the GPU tests call `requireNax`, though the core body has no chip-specific instruction.
- The `Meta` params of a graph are its `dim0`, `dim1`, `dim2` scalars plus the hook operands listed in `graphs.zig` and `wave2b_graphs.zig`. The encoders are members of `pub fn Dispatcher(comptime fusion_gen: type) type` in both `wave2_ops.zig` and `wave2b_ops.zig`; only the GPU tests call them.

## Exactness

- Math mode: `mlx_safe`. `pipelineMathMode` in `src/backend/math_mode.zig` takes it from `groupMathMode(.qwen4)`, which wins over the matrix math order `fast_lossless`.
- BF16-only graphs (`Wave2Flat*`, `Wave2BhsdLoadBf16/StoreBf16`, `Wave2Stream0*`, `Wave2SplitKv*`, `Wave2Pack*`, `Wave2Unpack*`, `Wave2Df2*`, `Wave2KvStrided*`, `Wave2RowOffset*`, `Wave2TapRows*`, `Wave2BroadcastDim1*`) copy `qs_bf16` bits unchanged through the core, so all 65,536 bit patterns pass through.
- Float graphs round once with `qs_f32_to_bf16_rne` at the store hook. `Wave2AttnGateSigmoidMulHook` computes `av * qs_sigmoid_precise_f32(gate)`. `Wave2HcWriteLoadF32` computes `f32(h) + f32(branch_out) * f32(inj)`.
- `Wave2Df2KvRingTeeStoreBf16` writes `src_v[k_idx]` into `dst_v` at the same ring position and `kv` into `dst_k`.
- `Wave2PackKvMlaTeeStoreBf16` writes `v_mla = v` for `col_idx < v_kvr`, else a bit-pattern-zero BF16.
- The GPU tests compare against CPU references: bit-exact (`expectEqual`) for the layout graphs, and up to the tolerance stated in each test for the float graphs.

## Tests

- `gpu: wave2 family2 StridedLayoutCore ND layout/transpose/ring-write parity (11 KGDAG graphs, 13 legacy helpers)` in `src/gpu_tests/fusion_wave2.zig`.
- `gpu: wave2 family4 Split/Norm/RoPE/MLA-Pack parity (11 KGDAG graphs)` in `src/gpu_tests/fusion_wave2b.zig` (items for `wave2_ds41_split_kv`, `pack_q_mla`, `pack_kv_mla`, `unpack_o_mla`).
- `gpu: wave2 families 1-3 fail-closed InvalidShape probes (MapCore, StridedLayoutCore, RowNormQuantCore)` in `src/gpu_tests/fusion_wave2.zig`.
- `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` in `src/gpu_tests/fusion_wave2b.zig`.
- `wave2_ops: fail-closed InvalidShape validation across Families 1-3 (MapCore, StridedLayoutCore, RowNormQuantCore)` in `packages/groups/fusion/src/wave2_ops.zig`.
- `wave2b_ops: fail-closed InvalidShape validation across Families 4-7 (PROBE-A, PROBE-B, all kernel limits)` in `packages/groups/fusion/src/wave2b_ops.zig`.

## Limits

- Runtime checks in the `validate` functions of `wave2_ops.zig` and `wave2b_ops.zig`, called first by each encoder. Every validator returns `InvalidShape` when one of its size arguments is 0, and calls `checkTensor` on each tensor (dtype, `row_contiguous` layout, element count at least the formula); products use the checked multiply and add helpers, so overflow is refused. Graph-specific refusals:
  - `copyTapRowsBf16`: `tap_idx >= n_taps`.
  - `df2KvRingWriteBf16`: `delta > cap`, and `sync_from + (delta - 1)` must not overflow u32.
  - `kvGatherContiguousBf16`: `kv_len > cap`.
  - `ds41SplitKv`: `in_stride < kvr`; and when `in_stride < kvr + dr`, `kvr < dr` (then `pe_off = kvr - dr`).
  - `ds41UnpackOMla`: `dk_mla < kvr`.
- `Wave2HcWriteLoadF32` reads `h_cur[k_idx]`, `branch_out` at `(row, col)` and `inj` at `(row, head_idx)`.
- No runtime path calls these graphs today; only the GPU tests do.
