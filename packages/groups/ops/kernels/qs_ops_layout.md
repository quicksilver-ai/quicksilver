# qs_ops_layout.qk.hpp

Single-owner foundation elementwise, sigmoid, KV append, concat-place and strided-copy kernels. It holds the native-BF16 elementwise add/mul and SiLU-mul kernels (scalar and 8-wide), the broadcast elementwise kernels, the sigmoid kernels (BF16 and f32), KV append and KV append pair, n-way concat-place, and the vectorized strided copies including the 32x32 shared-memory transpose.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_layout<br/>LAYOUT_MSL, precise / mlx_stock"] --> ew["qs_elemwise_bf16 / _v8<br/>qs_elemwise_gate_mul_bf16 / _v8"]
  unit --> bc["qs_elemwise_bcast_bf16<br/>_gate_mul_bf16 / _f32"]
  unit --> sg["qs_sigmoid_bf16 / qs_sigmoid_mlx_bf16<br/>qs_ops_sigmoid_f32 / qs_sigmoid_mlx_f32"]
  unit --> kva["qs_kv_append_bf16, qs_kv_append_pair_bf16"]
  unit --> cp["qs_concat_place_u8/u16/u32/vec16"]
  unit --> cs["qs_copy_strided_2d/nd_* , qs_transpose_tiled_u16"]
```

`As a KGDAG`: the elementwise add/mul kernels match the `MapCore` kind with an `in` loader over two operands and a `store` hook; `fusion/kernels/smoke_bf16_hooks.qkh.hpp` already has a smoke map. KV append already exists as a graph slot: `graph_rope_append_kv` in `packages/groups/fusion/src/graphs.zig` binds `node_append_kv` to the `RopeCore` epilogue slot. The kernels in this file are standalone entries and are not composed from the KGDAG.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: MapCore"]
    in["in slot<br/>a[oa], b[ob] loader"]
    core["MapCore<br/>add / mul / silu_mul"]
    st["store slot<br/>native BF16 store"]
    in --> core
    core --> st
  end
  a["a bf16"] --> in
  b["b bf16"] --> in
  st --> out["out bf16"]
```

## Inputs and outputs

| Kernel | Buffers | Type / shape |
|---|---|---|
| `qs_elemwise_bf16`, `_v8` | `a` (0), `b` (1), `out` (2), `QsElemParams` (3) | bf16 `[count]`; `op == 0u` add, any other `op` mul |
| `qs_elemwise_gate_mul_bf16`, `_v8` | same | bf16; `out = qs_silu_mul_mlx_bf16(a, b)` |
| `qs_elemwise_bcast_bf16` | `a` (0), `b` (1), `out` (2), `QsBcastElemParams` (3) | bf16; `op` 0 add, 1 mul, 3 sub, else div |
| `qs_elemwise_bcast_gate_mul_bf16` | same | bf16; `out = qs_silu_mul_mlx_bf16(a[oa], b[ob])` |
| `qs_elemwise_bcast_f32` | same | f32; `op` 0 add, 1 mul, 2 silu_mul, 3 sub, else div |
| `qs_sigmoid_bf16`, `qs_sigmoid_mlx_bf16` | `src` (0), `dst` (1), `QsElemParams` (2) | bf16 `[count]` |
| `qs_ops_sigmoid_f32`, `qs_sigmoid_mlx_f32` | same | f32 `[count]` |
| `qs_kv_append_bf16` | `src` (0), `dst` (1), `QsKvAppendParams` (2) | bf16 `[B, HKV, S_new, D]` -> `[B, HKV, Cap, D]` at `step` |
| `qs_kv_append_pair_bf16` | `k_src`, `v_src` (0, 1), `k_dst`, `v_dst` (2, 3), params (4) | same for K and V in one launch |
| `qs_concat_place_*` | `src` (0), `dst` (1), `QsConcatPlaceParams` (2) | u8/u16/u32/uint4 |
| `qs_copy_strided_2d_bf16x4` | `src` (0), `dst` (1), `QsCopyStrided2dParams` (2) | bf16, 4 elements/thread (uint2) |
| `qs_copy_strided_nd_bf16x4` | `src` (0), `dst` (1), `QsStridedCopyParams` (2) | bf16, innermost dim multiple of 4 |
| `qs_copy_strided_2d_vec16`, `_nd_vec16` | same | 1-, 2- or 4-byte dtypes (`DTYPE_124_BYTES` in `src/ops.zig`), 16 bytes/thread |
| `qs_transpose_tiled_u16` | `src` (0), `dst` (1), `QsTransposeTiledU16Params` (2) | u16/bf16/f16 `[B, R, C]` over `stride_b`, `stride_c` |
| `qs_copy_strided_2d_u16`, `_3d_u16` | `src` (0), `dst` (1), `QsCopyStrided2dGenParams` / `3dGenParams` (2) | u16/bf16/f16 |

The Zig mirrors of the parameter structs are defined in `packages/groups/ops/qs_ops_abi.zig` and re-exported by `src/ops.zig`.

## Parts that can be swapped

None inside the file. The fusion `store` and `in` hooks that cover some of its shapes live in `packages/groups/fusion/kernels/` (`x1_x5_extensions.qkh.hpp`, `x8_x17_extensions.qkh.hpp`); the list of fusion nodes is in `packages/groups/nax_bf16/src/graphs.zig` and `packages/groups/fusion/src/graphs.zig`.

## Dispatch

- Grid and threadgroup as each dispatcher in `src/ops.zig` launches them (every launch returns early when its element or row count is 0):
  - elementwise (`dispatchElemwiseBf16Metal`): the `.metal_v8` route launches `n_v8 = (count + 7) >> 3` threads with `tg_x = min(n_v8, 256)`; the scalar route launches `count` threads with `tg_x = min(count, 256)`.
  - broadcast (`dispatchElemwiseBroadcastMetal`): `(total, 1, 1)` threads, `tg_x = min(total, 256)`.
  - sigmoid (`dispatchSigmoidMetal`): `(count, 1, 1)` threads, `tg_x = min(count, 256)`.
  - `qs_kv_append_bf16` (`dispatchKvAppendMetal`): `(d_vecs, S_new, bh_total)` threads with `d_vecs = ceilDiv(D, 8)`, `tg_x = min(d_vecs, 256)`, `tg_y = min(S_new, 256 / tg_x)`. `qs_kv_append_pair_bf16` (`dispatchKvAppendPairFused`): `(d_vecs, total_rows, 1)` threads, `tg_x = min(d_vecs, 256)`, `tg_y = min(total_rows, 256 / tg_x)`.
  - concat-place (`dispatchConcatAxisPlace`), one launch per non-empty input with `rows = outer * src_dim`: vec16 launches `(inner_v, rows, 1)` threads with `tg_x = min(inner_v, 256)`; the scalar kernels launch `(inner, rows, 1)` with `tg_x = min(inner, 256)`; both use `tg_y = min(rows, 256 / tg_x)`.
  - `qs_copy_strided_2d_vec16`, `_nd_vec16`, `_2d_bf16x4`, `_nd_bf16x4` (`dispatchCopyStridedMetal`): `(cols_vec, rows, 1)` threads, `tg_x = min(cols_vec, 256)`, `tg_y = min(rows, 256 / tg_x)`.
  - `qs_transpose_tiled_u16`: threadgroups `((R + 31) >> 5, (C + 31) >> 5, B)` of `(32, 8, 1)` threads, `threadgroup ushort tile[32][33]` (2112 bytes).
  - `qs_copy_strided_2d_u16`: `(cols, rows, 1)` threads, `tg_x = min(cols, 256)`, `tg_y = min(rows, max(1, 256 / tg_x))`.
  - `qs_copy_strided_3d_u16`: `(d2, d1, d0)` threads, `tg_x = min(d2, 256)`, `tg_y = min(d1, max(1, 256 / tg_x))`.
  - The `.generic_nd` route of `dispatchCopyStridedMetal` runs `qs_copy_strided_u8/u16/u32` from `qs_ops_copy.qk.hpp` (through `getGroupOpsCopyPso`), not a kernel in this file.
- Backends: unit `kg_ops_layout` declares `backends = metal`, `modes = precise, mlx_stock`, `metal_std = metal3_2`.
- Zig dispatch: `dispatchElemwiseBf16Metal`, `dispatchElemwiseBroadcastMetal`, `dispatchSigmoidMetal`, `dispatchKvAppendMetal`, `dispatchKvAppendPairFused`, `dispatchConcatAxisPlace`, `dispatchCopyStridedMetal` in `src/ops.zig`; the public entry for KV append is `kvAppendBf16`.

## Exactness

- Math mode: primary `precise`; `.mlx_stock` for `mlx_abi` callers (`groupOpsLayoutBundle` in `src/ops.zig`). The `.unit` sidecar records the Stock MLX kernels whose rounding is reproduced for `qs_sigmoid_bf16` / `qs_sigmoid_mlx_bf16` and `native_only` for the gate-mul kernels.
- `qs_elemwise_bf16` / `_v8`, `qs_elemwise_bcast_bf16`: native `bfloat16_t` `+`, `*`, `-`, `/` with no runtime float->bfloat conversion (0 fptrunc).
- `qs_sigmoid_*` and `qs_elemwise_gate_mul_*`: call the single-owner `qs_sigmoid_mlx_bf16` / `qs_sigmoid_mlx_f32` / `qs_silu_mul_mlx_bf16` in `qs_kernel.h`; the file's comment states `qs_sigmoid_mlx_bf16` is bit-for-bit exact to MLX `Sigmoid<bfloat16_t>` across all 65,536 BF16 patterns.
- Copy kernels move raw bits; the aligned fast paths use 8/16-byte vector loads with a scalar fallback.
- `qs_kv_append_bf16` copies 8 BF16s (16 bytes) per thread when `d_base + 8u <= p.D` and both pointers are 16-byte aligned, else per element.

## Tests

All in `src/gpu_tests/copy_elem.zig` unless noted.

Sigmoid (`ops.sigmoid`; `fast_lossless` runs `qs_sigmoid_bf16` / `qs_ops_sigmoid_f32`, `.mlx` runs `qs_sigmoid_mlx_bf16` / `qs_sigmoid_mlx_f32`):

- `gpu: Wave 5 sigmoid MathOrder.mlx exact across all 65,536 BF16 bit patterns`: runs `qs_sigmoid_mlx_bf16` twice on every BF16 bit pattern. Checks the runs are bit-identical and match a CPU reference that follows the GPU's FP32 subnormal mode. NaN inputs must give a NaN.
- `gpu: #667 qs_ops_layout sigmoid fast_lossless (bf16 + f32) exact + guard tail`: runs `qs_sigmoid_bf16` and `qs_ops_sigmoid_f32` on 12 values from -100 to 100. Checks bf16 bit-exact against a CPU model of the MLX rounding steps, f32 within 3 ULP, and f32 exactly 0.0 and 1.0 at the saturated ends.
- `gpu: #667 qs_ops_mlx12 sigmoid_mlx_f32 bit-exact vs Stock MLX 0.33.0` in `src/gpu_tests/ops_mlx_parity.zig`: runs `qs_sigmoid_mlx_f32` on 32 inputs and checks exact bits against recorded Stock MLX output.

Elementwise and broadcast:

- `gpu: ops.elemwiseBf16 v8 tail and scalar parity (#856 PD5)`: runs `elemwiseBf16` add, mul and `silu_mul` on N = 37 (8-wide route with a tail) and N = 5 (scalar route). Checks add and mul bit-exact and `silu_mul` within 1 ULP of `llm_ref.elemwise`.
- `gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)`: its second and third sections run `qs_elemwise_bcast_bf16`, `qs_elemwise_bcast_gate_mul_bf16` and `qs_elemwise_bcast_f32` on strided inputs for every op. Checks exact bits, except `silu_mul` (1 ULP for bf16) and f32 `div` and `silu_mul` (4 ULP). Its first section tests `qs_tile_bf16` in `qs_ops_copy.qk.hpp`.
- `gpu: #667 qs_ops_layout elemwiseBroadcast 3D asymmetric bf16/f32 bit-exact + guard tail`: `sub` on strided `a [2, 1, 5]` and `b [1, 3, 5]`, bf16 and f32, checked bit-exact.
- `gpu: #1328 bf16 zero-fptrunc ops.zig kernels (fill, elemwise, elemwise_bcast, gate_mul) edge bits`: the elementwise, broadcast and gate-mul parts reach this file. They check edge bits, and check `silu_mul` against `sigmoid(.mlx)` followed by two `mul` calls. The fill part tests `qs_ops_copy.qk.hpp`.
- `gpu: #922 PR R A04/A01/A02/A11 red-first: sigmoid f16/strided-f32, SwiGLU, and GeGLU vs stock MLX 0.33.0` in `src/gpu_tests/codec_edge_red.zig`: only A02 reaches this file. It runs `ops.elemwiseBroadcast(.silu_mul)` on f32 (`qs_elemwise_bcast_f32`) and checks g = -100 gives -0.0 and g = -85 gives `0x855bd723`, as stock MLX does. A04 calls `mlx_sigmoid`; A01 and A11 call the `llm` fused SwiGLU and GeGLU.

Concat, strided copy and KV append:

- `gpu: #667 qs_ops_layout concatAxis 3-way concat_place u8/u16/u32/vec16 bit-exact + guard tail`: three inputs, so `concatAxis` takes the `.place` route. Runs the u8, u16, u32 and vec16 kernels along axis 1 and checks exact bits.
- `gpu: #667 qs_ops_layout copyStrided bf16x4/nd_vec16/transpose_tiled/2d_u16/3d_u16 bit-exact + guard tail`: one strided view per route (`nd_vec16`, `2d_bf16x4`, `nd_bf16x4`, 2-D and batched transpose, `2d_u16`, `3d_u16`). Checks exact bits.
- `gpu: #667 quickgroup-ops qs_copy_strided_2d_vec16 and qs_kv_append_bf16 bit-exact vs CPU ref`: `qs_copy_strided_2d_vec16` on bf16 and f32 views with a padded row stride, and `qs_kv_append_bf16` with D = 72 and D = 19. Checks exact bits, including that the cache rows outside the append stay unchanged.
- `gpu: op_contract stride-capable copyStrided accepts strided inputs bit-exact`: copies a transposed 9x11 bf16 view (tiled transpose route) and a second strided bf16 view into outputs, and checks exact bits.

Unit checks:

- `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`: checks that each name in `LAYOUT_ENTRIES` is unique and has a kernel definition in `LAYOUT_MSL`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`: compiles `qs_elemwise_bf16` in every declared unit mode and checks that the precompiled metallib is used.

The concat test in `src/gpu_tests/runtime.zig` calls `mlx_concatenate_axis`, which uses the stock copy kernels, not this file.

## Limits

- `QsStridedCopyParams` and `QsBcastElemParams` hold fixed `[8]` shape and stride arrays, matching `op_contract.MAX_DIMS = 8`. The strided-copy contract takes `Rank.range(1, op_contract.MAX_DIMS)`, and `planCopyStrided` returns `error.InvalidShape` for `sf.ndim == 0 or sf.ndim > op_contract.MAX_DIMS` (run time).
- Strided-copy route choice is a run-time check in `planCopyStrided` (src/ops.zig), after it merges contiguous dims. The vec16 routes need `c_strides[last] == 1` and `row_bytes >= 16 and (row_bytes & 15) == 0`. The bf16x4 routes need a 2-byte dtype with `c_strides[last] == 1 and cols_i >= 4 and (cols_i & 3) == 0`. Otherwise a 2-byte dtype goes to the transpose, `gen_2d_u16` or `gen_3d_u16` route only when the merged rank `c_ndim` is 2 or 3. Every other case goes to `.generic_nd`.
- `qs_transpose_tiled_u16` is chosen only for `c_ndim == 2 and c_strides[0] == 1 and c_shape[0] >= 8 and c_shape[1] >= 8`, or `c_ndim == 3 and c_strides[1] == 1 and c_shape[1] >= 8 and c_shape[2] >= 8` (`planCopyStrided`). The kernel guards partial tiles with `r_in < p.R && c_in < p.C` and `r_out < p.R && c_out < p.C`.
- `qs_kv_append_bf16` and `qs_kv_append_pair_bf16` take the `uint4` path only when `d_base + 8u <= p.D` and every pointer satisfies `(ptr & 15ul) == 0ul` (checked per thread in the kernel); otherwise they copy per element. `computeKvAppendSingleDims` returns `error.InvalidShape` when `step > Cap or S_new > Cap - step`, or when B, HKV or D differ between `src` and `dst`.
- The unit declares `backends = metal` only in its `.unit` sidecar; the strided-copy routes return `error.UnsupportedOperation` on `.cuda, .hip, .rdna4_hsa`.
