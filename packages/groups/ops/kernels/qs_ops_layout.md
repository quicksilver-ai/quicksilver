# qs_ops_layout.qk.hpp

Single-owner foundation elementwise, sigmoid, slice-update, KV append, concat-place and strided-copy kernels, moved verbatim from `src/metal/qs_ops.metal`. It holds the native-BF16 elementwise add/mul and SiLU-mul kernels (scalar and 8-wide), the broadcast elementwise kernels, the sigmoid kernels (BF16 and f32), the in-place slice update (128-bit vector and scalar), KV append and KV append pair, n-way concat-place, and the vectorized strided copies including the 32x32 shared-memory transpose.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_layout<br/>LAYOUT_MSL, precise / mlx_stock"] --> ew["qs_elemwise_bf16 / _v8<br/>qs_elemwise_gate_mul_bf16 / _v8"]
  unit --> bc["qs_elemwise_bcast_bf16<br/>_gate_mul_bf16 / _f32"]
  unit --> sg["qs_sigmoid_bf16 / qs_sigmoid_mlx_bf16<br/>qs_ops_sigmoid_f32 / qs_sigmoid_mlx_f32"]
  unit --> su["qs_slice_update_vec16 / _u8 / _u16 / _u32"]
  unit --> kva["qs_kv_append_bf16, qs_kv_append_pair_bf16"]
  unit --> cp["qs_concat_place_u8/u16/u32/vec16"]
  unit --> cs["qs_copy_strided_2d/nd_* , qs_transpose_tiled_u16"]
```

`As a KGDAG`: the elementwise add/mul kernels match the `MapCore` kind with an `in` loader over two operands and a `store` hook; `fusion/kernels/smoke_bf16_hooks.qkh.hpp` already has a smoke map. `slice_update` and `kv_append` write into a destination at computed offsets, which no current slot expresses, so the file is not composed from the KGDAG.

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
| `qs_elemwise_bf16`, `_v8` | `a` (0), `b` (1), `out` (2), `QsElemParams` (3) | bf16 `[count]`; `op` 0 add, 1 mul |
| `qs_elemwise_gate_mul_bf16`, `_v8` | same | bf16; `out = qs_silu_mul_mlx_bf16(a, b)` |
| `qs_elemwise_bcast_bf16` | `a` (0), `b` (1), `out` (2), `QsBcastElemParams` (3) | bf16; `op` 0 add, 1 mul, 3 sub, else div |
| `qs_elemwise_bcast_gate_mul_bf16` | same | bf16; `out = qs_silu_mul_mlx_bf16(a[oa], b[ob])` |
| `qs_elemwise_bcast_f32` | same | f32; `op` 0 add, 1 mul, 2 silu_mul, 3 sub, else div |
| `qs_sigmoid_bf16`, `qs_sigmoid_mlx_bf16` | `src` (0), `dst` (1), `QsElemParams` (2) | bf16 `[count]` |
| `qs_ops_sigmoid_f32`, `qs_sigmoid_mlx_f32` | same | f32 `[count]` |
| `qs_slice_update_vec16` | `update` (0) uint4, `dst` (1) uint4, `QsSliceUpdateParams` (2) | 16-byte units, grid `(inner_len, outer_rows)` |
| `qs_slice_update_u8/u16/u32` | `update` (0), `dst` (1), `QsSliceUpdateParams` (2) | 1/2/4-byte elements, `total` threads |
| `qs_kv_append_bf16` | `src` (0), `dst` (1), `QsKvAppendParams` (2) | bf16 `[B, HKV, S_new, D]` -> `[B, HKV, Cap, D]` at `step` |
| `qs_kv_append_pair_bf16` | `k_src`, `v_src` (0, 1), `k_dst`, `v_dst` (2, 3), params (4) | same for K and V in one launch |
| `qs_concat_place_*` | `src` (0), `dst` (1), `QsConcatPlaceParams` (2) | u8/u16/u32/uint4 |
| `qs_copy_strided_2d_bf16x4` | `src` (0), `dst` (1), `QsCopyStrided2dParams` (2) | bf16, 4 elements/thread (uint2) |
| `qs_copy_strided_nd_bf16x4` | `src` (0), `dst` (1), `QsStridedCopyParams` (2) | bf16, innermost dim multiple of 4 |
| `qs_copy_strided_2d_vec16`, `_nd_vec16` | same | any dtype, 16 bytes/thread |
| `qs_transpose_tiled_u16` | `src` (0), `dst` (1), `QsTransposeTiledU16Params` (2) | u16/bf16/f16 `[B, R, C]` over `stride_b`, `stride_c` |
| `qs_copy_strided_2d_u16`, `_3d_u16` | `src` (0), `dst` (1), `QsCopyStrided2dGenParams` / `3dGenParams` (2) | u16/bf16/f16 |

## Parts that can be swapped

None inside the file. The fusion `store` and `in` hooks that cover some of its shapes live in `packages/groups/fusion/kernels/` (`x1_x5_extensions.qkh.hpp`, `x8_x17_extensions.qkh.hpp`); the list of fusion nodes is in `packages/groups/nax_bf16/src/graphs.zig` and `packages/groups/fusion/src/graphs.zig`.

## Dispatch

- Grid and threadgroup as dispatched by `src/ops.zig` (`getGroupOpsLayoutPso`):
  - elementwise: `_v8` routes launch `ceil(count/8)` threads, scalar routes `count` threads, `tg_x = min(n, 256)`.
  - broadcast: `(total, 1, 1)` threads, `tg_x = min(total, 256)`.
  - sigmoid: `(count, 1, 1)` threads, `tg_x = min(count, 256)`.
  - `qs_slice_update_vec16`: `(inner_v, outer_rows, 1)` threads, `tg_x = min(inner_v, 256)`, `tg_y = 256 / tg_x`. Scalar: `(total, 1, 1)` threads, `tg_x = min(total, 256)`.
  - `qs_kv_append_bf16`: `(ceil(D/8), S_new, B*HKV)` threads, `tg_x = min(ceil(D/8), 256)`, `tg_y = 256 / tg_x`. `qs_kv_append_pair_bf16`: `(ceil(D/8), rows, 1)` threads, `tg_x = min(ceil(D/8), 256)`, `tg_y = min(rows, 256 / tg_x)`.
  - concat-place: `(inner, rows, 1)` threads, `tg_x = min(inner, 256)`, `tg_y = 256 / tg_x`.
  - `qs_copy_strided_2d_vec16`, `_nd_vec16`, `_2d_bf16x4`, `_nd_bf16x4`: `(cols_vec, rows, 1)` threads, `tg_x = min(cols_vec, 256)`, `tg_y = 256 / tg_x`.
  - `qs_transpose_tiled_u16`: threadgroups `((R+31)/32, (C+31)/32, B)`, `(32, 8, 1)`, `threadgroup ushort tile[32][33]` (2112 bytes).
  - `qs_copy_strided_2d_u16`: `(cols, rows, 1)` threads, `tg_x = min(cols, 256)`, `tg_y = max(1, 256 / tg_x)`.
  - `qs_copy_strided_3d_u16`: `(d2, d1, d0)` threads, `tg_x = min(d2, 256)`, `tg_y = max(1, 256 / tg_x)`.
  - generic N-D: `(total, 1, 1)` threads, `tg_x = min(total, 256)`.
- Backends: unit `kg_ops_layout` declares `backends = metal`, `modes = precise, mlx_stock`, `metal_std = metal3_2`.
- Zig dispatch: `dispatchElemwiseBf16Metal`, `dispatchElemwiseBroadcastMetal`, `dispatchSigmoidMetal`, `dispatchSliceUpdateMetal`, `dispatchKvAppendMetal`, `dispatchKvAppendPairFused`, `dispatchConcatAxisPlace`, `dispatchCopyStridedMetal` in `src/ops.zig`; `src/ops.zig` also starts `kvAppendBf16` and `sliceUpdateInplace`.

## Exactness

- Math mode: primary `precise`; `.mlx_stock` for `mlx_abi` callers (`groupOpsLayoutBundle` in `src/ops.zig`). The `.unit` sidecar records the Stock MLX kernels whose rounding is reproduced for `qs_sigmoid_bf16` / `qs_sigmoid_mlx_bf16` and `native_only` for the gate-mul kernels.
- `qs_elemwise_bf16` / `_v8`, `qs_elemwise_bcast_bf16`: native `bfloat16_t` `+`, `*`, `-`, `/` with no runtime float->bfloat conversion (0 fptrunc).
- `qs_sigmoid_*` and `qs_elemwise_gate_mul_*`: call the single-owner `qs_sigmoid_mlx_bf16` / `qs_sigmoid_mlx_f32` / `qs_silu_mul_mlx_bf16` in `qs_kernel.h`; the file's comment states `qs_sigmoid_mlx_bf16` is bit-for-bit exact to MLX `Sigmoid<bfloat16_t>` across all 65,536 BF16 patterns.
- Copy kernels move raw bits; the aligned fast paths use 8/16-byte vector loads with a scalar fallback.
- `qs_slice_update_*` writes `dst[dst_off] = update[src_off]`; `qs_kv_append_bf16` copies 8 BF16s (16 bytes) per thread when aligned (`d_base + 8 <= D`), else per element.

## Tests

- `gpu: #667 qs_ops_layout sigmoid fast_lossless (bf16 + f32) exact + guard tail`, `gpu: #667 qs_ops_layout elemwiseBroadcast 3D asymmetric bf16/f32 bit-exact + guard tail`, `gpu: #667 qs_ops_layout sliceUpdate scalar u8/u16/u32 bit-exact + guard tail`, `gpu: #667 qs_ops_layout concatAxis 3-way concat_place u8/u16/u32/vec16 bit-exact + guard tail`, `gpu: #667 qs_ops_layout copyStrided bf16x4/nd_vec16/transpose_tiled/2d_u16/3d_u16 bit-exact + guard tail` in `src/gpu_tests/copy_elem.zig`.
- `gpu: ops.elemwiseBf16 v8 tail and scalar parity (#856 PD5)` and `gpu: #1328 bf16 zero-fptrunc ops.zig kernels (fill, elemwise, elemwise_bcast, gate_mul) edge bits` in the same file.
- `gpu: Wave 5 sigmoid MathOrder.mlx exact across all 65,536 BF16 bit patterns` and `gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)` in the same file.
- `gpu: #667 quickgroup-ops qs_copy_strided_2d_vec16 and qs_kv_append_bf16 bit-exact vs CPU ref` in the same file; `gpu: Wave 3B ConcurrentBarrierTracker RAW/WAW/WAR + concatAxis vec16 + mlx_full/mlx_pad + ensureHostReadable 0-ULP vs serial` in `src/gpu_tests/runtime.zig`.
- `gpu: #922 PR R A04/A01/A02/A11 red-first: sigmoid f16/strided-f32, SwiGLU, and GeGLU vs stock MLX 0.33.0` in `src/gpu_tests/codec_edge_red.zig`.
- `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.

## Limits

- `QsSliceUpdateParams`, `QsStridedCopyParams` and `QsBcastElemParams` cap `ndim` at 8 (`shape[8]`, `strides[8]`).
- `qs_copy_strided_nd_bf16x4` requires the innermost dim to be a multiple of 4 bf16; `qs_copy_strided_nd_vec16` requires it to be a multiple of 16 bytes. `ops.zig` chooses the generic scalar path otherwise.
- `qs_slice_update_vec16` requires 16-byte aligned inner span and starts (`sliceUpdateDims` returns `InvalidShape` otherwise).
- `qs_transpose_tiled_u16` handles only 2-D or batched 3-D with `R, C` up to the grid size; partial 32x32 tiles are bounds-checked.
- `qs_kv_append_bf16` checks alignment at run time per thread (`d_base + 8 <= D` and 16-byte pointers) and falls back to scalar per element.
- The unit declares `metal` only; no CUDA or RDNA compile is listed in its `.unit` sidecar.
