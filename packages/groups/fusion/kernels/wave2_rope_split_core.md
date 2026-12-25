# wave2_rope_split_core

`wave2_rope_split_core.qkh.hpp` holds the `RopeSplitCore` core and four hooks. The core applies rotary position embedding (RoPE) in half-split pairs to rows of a BF16 query tensor: for each token row and head, column `i` and column `i + dr/2` of the rotary part are rotated by `cos(pos * inv_freq[i])` and `sin(pos * inv_freq[i])`. When the store hook sets `kHasNope = 1`, the core first splits the tensor into a `q_nope` part (the first `dn` columns, zero-padded to `dst_stride`) and a `q_pe` part (the `dr` rotary columns). Two graphs use it: `wave2_ds41_split_q_yarn_rope` (split Q_nope plus YaRN RoPE on Q_pe) and `wave2_ds41_yarn_rope_1h` (single-head YaRN RoPE, in-place safe, no split).

## Graph

Graph `wave2_ds41_split_q_yarn_rope` (`graph_wave2_ds41_split_q_yarn_rope` in `packages/groups/fusion/src/wave2b_graphs.zig`):

```mermaid
flowchart LR
  subgraph G["graph wave2_ds41_split_q_yarn_rope"]
    qb["q_b buffer<br/>bf16 [m_rows, h_cnt, dn + dr]"]
    pos["pos_ids buffer<br/>u32 [m_rows]"]
    inv["inv_freq buffer<br/>f32 [dr / 2]"]
    in["in slot<br/>Wave2SplitQYarnRopeLoadF32"]
    core["RopeSplitCore<br/>kHasNope = 1"]
    st["store slot<br/>Wave2SplitQYarnRopeTeeStoreBf16"]
    nope["q_nope buffer<br/>bf16 [m_rows, h_cnt, dst_stride]"]
    pe["q_pe buffer<br/>bf16 [m_rows, h_cnt, dr]"]
    qb --> in
    in --> core
    pos --> core
    inv --> core
    core --> st
    st --> nope
    st --> pe
  end
```

Graph `wave2_ds41_yarn_rope_1h` (`graph_wave2_ds41_yarn_rope_1h`) uses the same core with the split stage compiled out:

```mermaid
flowchart LR
  subgraph G2["graph wave2_ds41_yarn_rope_1h"]
    src["src_buf buffer<br/>bf16 [m_rows, dr]"]
    pos2["pos_ids buffer<br/>u32 [m_rows]"]
    inv2["inv_freq buffer<br/>f32 [dr / 2]"]
    in2["in slot<br/>Wave2YarnRope1hLoadF32"]
    core2["RopeSplitCore<br/>kHasNope = 0"]
    st2["store slot<br/>Wave2YarnRope1hStoreBf16"]
    dst["dst_buf buffer<br/>bf16 [m_rows, dr]"]
    src --> in2
    in2 --> core2
    pos2 --> core2
    inv2 --> core2
    core2 --> st2
    st2 --> dst
  end
```

Both graphs are single `MapCore` graphs with slots `in` and `store`. The core reads `pos_ids` and `inv_freq` directly as its own operands.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q_b` (split graph) | bf16 | `[m_rows, h_cnt, dn + dr]` | row-major, head stride `dn + dr` |
| `src_buf` (1h graph) | bf16 | `[m_rows, dr]` | row-major |
| `pos_ids` | u32 | `[m_rows]` | one position per row |
| `inv_freq` | f32 | `[dr / 2]` | one frequency per rotary pair |
| `dst_buf` (1h graph, in/out) | bf16 | `[m_rows, dr]` | row-major; may alias `src_buf` |
| `q_nope` (split graph, out) | bf16 | `[m_rows, h_cnt, dst_stride]` | row-major, row stride `dst_stride` |
| `q_pe` (split graph, out) | bf16 | `[m_rows, h_cnt, dr]` | row-major |

Scalars in `Params`: `m_rows`, `n_heads`, `dn`, `dr`, `dst_stride`.

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader hook with `static float apply(ctx)`. The split loader reads `q_b` at `(row, head)` with column `k_idx` = 0 (nope) or the `q_pe` part; the 1h loader reads `src_buf`. | Node and graph definitions: `packages/groups/fusion/src/wave2b_graphs.zig` (`ALL_WAVE2B_GRAPHS`, family 4C). Graph order: `packages/groups/fusion/src/graphs.zig`. Header list: `packages/groups/fusion/units.zig`. |
| `store` | A store hook with `static qs_bf16 apply(float v, ctx)` and enum constant `kHasNope` (1 compiles in `RopeSplitNopeStage<1>`, 0 compiles it out). It writes the BF16 value to the output buffer. | Same files. CPU reference oracles: `cpu_ref` in `packages/groups/fusion/src/wave2b_ops.zig`. |

## Dispatch

| | `wave2_ds41_split_q_yarn_rope` | `wave2_ds41_yarn_rope_1h` |
|---|---|---|
| Grid | `.{ ceilDivPos(x_dim, 64), h_cnt, m_rows }`, where `x_dim = @max(dst_stride, half_dr)` | `.{ ceilDivPos(half_dr, 64), 1, m_rows }` |
| Threadgroup | `(64, 1, 1)` | `(64, 1, 1)` |
| Threadgroup memory | 0 | 0 |
| Zig encoder | `encodeDs41SplitQYarnRope` | `encodeDs41YarnRope1h` |

- Zig encoder and dispatch: `pub fn Dispatcher(comptime fusion_gen: type) type` in `packages/groups/fusion/src/wave2b_ops.zig`. The encoders launch the grids above with `enc.launchThreadgroups`; `ceilDivPos(a, b)` is `((a - 1) / b) + 1`. The `qwen4` build-matrix entries in `packages/groups/fusion/src/graphs.zig` are `.backend = .metal` only.
- Thread mapping in the core: `i = blockIdx.x * 64 + tid`, `h = blockIdx.y`, `m = blockIdx.z`. `tid` is warp id times warp size plus lane id. Work stops when `m >= m_rows` or `h >= n_heads`.
- Template choice: `RopeSplitNopeStage<StoreNode::kHasNope>`. The `0` specialisation is empty, so the 1h kernel has no nope code.
- GPU tests call `requireNax` before running these graphs. The kernel body itself uses minimal Metal attributes (`QS_METAL_MIN_ATTRS`); no chip-specific instruction appears in the core.

## Exactness

- Math mode: `mlx_safe`. `pipelineMathMode` in `src/backend/math_mode.zig` takes it from `groupMathMode(.qwen4)`, which wins over the matrix math order `fast_lossless`.
- Angle: `ang = float(pos) * inv_freq[i]` in f32; `c = qs_cos_f32(ang)`, `s = qs_sin_f32(ang)` (`packages/groups/common/include/qs_kernel.h`).
- Rotation in f32: `x0 * c - x1 * s` and `x1 * c + x0 * s`. Loads and stores convert BF16 with `qs_bf16_to_f32` and `qs_f32_to_bf16_rne` (round to nearest even).
- The nope stage stores `0.0f` for columns `dn <= i < dst_stride` and the loaded value for `i < dn`.
- The GPU test requires `q_nope` bit-exact against the CPU reference and allows at most 1 BF16 ULP for `q_pe` and the 1h output.

## Tests

- `gpu: wave2 family4 Split/Norm/RoPE/MLA-Pack parity (11 KGDAG graphs)` in `src/gpu_tests/fusion_wave2b.zig` (items 10 and 11: split with `dst_stride > dn`, 1h out-of-place and in-place, all against `cpu_ref.ds41SplitQYarnRope` and `cpu_ref.ds41YarnRope1h`).
- `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` in `src/gpu_tests/fusion_wave2b.zig`.
- `wave2b_ops: fail-closed InvalidShape validation across Families 4-7 (PROBE-A, PROBE-B, all kernel limits)` in `packages/groups/fusion/src/wave2b_ops.zig`.
- `fusion Wave 2B: all 23 remaining KGDAG model-op graphs validate on Metal (50 Wave 2 graphs)` in `packages/groups/fusion/src/root.zig`.

## Limits

- Runtime checks in `validate.ds41SplitQYarnRope` (`packages/groups/fusion/src/wave2b_ops.zig`), called by `encodeDs41SplitQYarnRope`: `m_rows == 0 or h_cnt == 0 or dn == 0 or dr == 0 or (dr & 1) != 0 or dst_stride < dn` returns `InvalidShape`. `validate.ds41YarnRope1h` refuses `m_rows == 0 or dr == 0 or (dr & 1) != 0`. Both then call `checkTensor` (in `wave2_ops.zig`) on every tensor: the dtype must match, the layout must be `row_contiguous`, and the element count must be at least the formula (for example `m_rows * h_cnt * (dn + dr)` for `q_b`, `dr / 2` for `inv_freq`). Products go through `checkedMulU64`/`checkedAddU32`, so overflow is refused too.
- `encodeDs41YarnRope1h` sets `.n_heads = 1`, `.dn = 0`, `.dst_stride = 0` in the params.
- Out-of-range `pos_ids` values are not checked. `inv_freq` is read only for `i < dr / 2`.
- The split loader zero-pads `q_nope` columns from `dn` to `dst_stride - 1`; it does not clear anything beyond `dst_stride`.
- No runtime path calls these graphs today; only the GPU tests do.
