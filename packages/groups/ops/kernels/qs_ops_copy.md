# qs_ops_copy.qk.hpp

Single-owner foundation copy, embed, slice, concat, fill, cast and tile kernels, moved verbatim from `src/metal/qs_ops.metal`. It holds the embedding lookup (`qs_embed_take_bf16`, `qs_embed_take_f32`), the vectorized axis-0 gather (`qs_take_axis_vec16_bf16`), the 3-D strided slice copy, 2-input concat along an axis, the fill kernels, the scalar cast kernels, the tile kernel and the generic N-D strided copies. The runtime dispatches it from `src/ops.zig`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_copy<br/>COPY_MSL, precise / mlx_stock"] --> take["qs_embed_take_bf16 / _f32<br/>qs_take_axis_vec16_bf16"]
  unit --> slice["qs_strided_slice_copy_bf16"]
  unit --> cat["qs_concat2_u8/u16/u32/vec16"]
  unit --> fill["qs_fill_bf16 / _u32 / _f32<br/>+ _vec8 / _vec4 / _vec16"]
  unit --> cast["qs_cast_* (7 dtype pairs)"]
  unit --> tile["qs_tile_bf16"]
  unit --> strided["qs_copy_strided_u8/u16/u32"]
  take --> out["out buffer"]
  slice --> out
  cat --> out
  fill --> out
  cast --> out
  tile --> out
  strided --> out
```

`As a KGDAG`: a pure copy or cast per element is a `MapCore` (`in` loader reading the source element, `store` hook writing it). The one-to-many repeat of `qs_embed_take_bf16` (`tile_copies`) and the 8/16-wide vector writes are shapes `MapCore`'s single-value store hook does not express, so this file is not composed from the KGDAG.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: MapCore"]
    in["in slot<br/>read src element (or table[id[m], h])"]
    core["MapCore<br/>copy / cast / tile"]
    st["store slot<br/>write dst element"]
    in --> core
    core --> st
  end
  src["src / table"] --> in
  st --> dst["dst"]
```

## Inputs and outputs

| Kernel | Buffers | Type |
|---|---|---|
| `qs_embed_take_bf16` / `_f32` | `table` (0) `[V, H]`, `ids` (1) i32 `[M]`, `out` (2) `[M, tile_copies * H]`, `QsEmbedParams` (3) | dtype per kernel |
| `qs_take_axis_vec16_bf16` | `table` (0) `[V, inner]` bf16, `ids_raw` (1) u32 or i32 `[M]`, `out` (2), `QsTakeAxisVec16Params` (3) | bf16 |
| `qs_strided_slice_copy_bf16` | `src` (0) `[B, Q, H]`, `dst` (1) `[B*E_d, H]`, `QsSliceCopyParams` (2) | bf16 |
| `qs_concat2_u8/u16/u32/vec16` | `a` (0), `b` (1), `out` (2), `QsConcatParams` (3) | u8 / u16 / u32 / uint4 |
| `qs_fill_*` | `out` (0), `QsElemParams` (1) | bf16, u32, f32 |
| `qs_cast_*` | `src` (0), `dst` (1), `QsElemParams` (2) | bf16->f32, f32->bf16, u32->u32, i32->f32, f32->i32, i32->bf16, bf16->i32 |
| `qs_tile_bf16` | `src` (0), `dst` (1), `QsTileParams` (2) | bf16, `[outer, reps, inner]` |
| `qs_copy_strided_u8/u16/u32` | `src` (0), `dst` (1), `QsStridedCopyParams` (2) | u8 / u16 / u32 |

`QsEmbedParams {M, H, V, tile_copies}`, `QsTakeAxisVec16Params {M, inner_v16, V, idx_is_u32}`, `QsSliceCopyParams {B, Q, q_start, E_d, H, _pad}`, `QsConcatParams {outer, a_dim, b_dim, inner}`, `QsElemParams {count, op, val_f, val_u}`, `QsTileParams {outer, inner, reps, _pad}`, `QsStridedCopyParams {total, ndim, shape[8], strides[8]}`. Zig mirrors are in `packages/groups/ops/root.zig`.

## Parts that can be swapped

None. The 26 entries are listed in `COPY_ENTRIES` in `packages/groups/ops/root.zig`.

## Dispatch

| Kernel | Grid | Threadgroup |
|---|---|---|
| `qs_embed_take_bf16` (scalar) / `_f32` | `(ceil(H/8), M, 1)` for bf16 (8 per thread); `(H, M, 1)` for f32 | `tg_x = min(h_vecs or H, 256)`, `tg_y = 1` |
| `qs_take_axis_vec16_bf16` | `(inner_v16, M, 1)` threads | `tg_x = min(inner_v16, 256)`, `tg_y = min(M, 256 / tg_x)` |
| `qs_strided_slice_copy_bf16` | `(ceil(H/8), B*E_d, 1)` threads | 256 max |
| `qs_concat2_*` | `(inner, outer * (a_dim + b_dim), 1)` for vec16; `(total, 1, 1)` scalar | `tg_x = min(inner, 256)`, `tg_y = 256 / tg_x` for vec16 |
| `qs_fill_bf16` / `_vec8`, `qs_fill_u32` / `_vec4` / `_vec16`, `qs_fill_f32` / `_vec4` | 1-D: `count` or `count / 8`, `4`, `16` | `min(n, 256)` |
| `qs_cast_*` | `(count, 1, 1)` | `min(count, 256)` |
| `qs_tile_bf16` | `(outer * reps * inner, 1, 1)` | `min(total, 256)` |
| `qs_copy_strided_*` | `(total, 1, 1)` | `min(total, 256)` |

- Threadgroup memory: none.
- Backends: unit `kg_ops_copy` declares `backends = metal`, `modes = precise, mlx_stock`, `metal_std = metal3_2`. Under `MathCaller.mlx_abi` the bundle resolves to `mlx_stock`; native callers compile the primary mode `precise`.
- Zig dispatch: `src/ops.zig` PSO helper `getGroupOpsCopyPso`; `dispatchEmbedTakeTileVec16`, `dispatchEmbedTakeTileScalar`, `dispatchTakeAxisVec16Metal`, `dispatchStridedSliceCopyMetal`, `dispatchConcatAxis2Vec16`, `dispatchConcatAxis2Scalar`, `dispatchFillBf16Metal`, `dispatchFillU32Metal`, `dispatchFillF32Metal`, `dispatchCastMetal`, `dispatchTileBf16Metal`, `dispatchCopyStridedMetal` (`.generic_nd`).

## Exactness

- Math mode: `precise` (primary) or `mlx_stock` for `mlx_*` ABI callers (`groupOpsCopyBundle` in `src/ops.zig`).
- Copy kernels move raw bits (`uint4` 16-byte path when aligned, scalar fallback otherwise); negative `int32` ids wrap by `V` (`id += int(V)`) and out-of-range ids read row 0 in `qs_embed_take_*` and `qs_take_axis_vec16_bf16`.
- `qs_fill_bf16` / `_vec8` write `qs_f32_to_bf16_mlx_qnan_bits(p.val_f)`, so a NaN value becomes the canonical MLX BF16 NaN (0x7FC0).
- `qs_cast_f32_to_bf16` and `qs_cast_i32_to_bf16` convert with `qs_f32_to_nbf16` / `qs_i32_to_nbf16`; `qs_cast_f32_to_i32` truncates with `int(src[tid])`.
- GPU tests require bit-exact equality against CPU references, including the tail guards (`tid >= total`).

## Tests

- `gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact` in `src/gpu_tests/copy_elem.zig`.
- `gpu: stridedSliceCopyBf16 & concatAxis2 0-ULP exact` and `gpu: #667 qs_ops_copy concat2 u8/u16/u32/vec16 bit-exact + guard tail` in the same file.
- `gpu: #667 qs_ops_copy fill bf16/u32/f32 scalar and vec4/vec8/vec16 bit-exact + guard tail`, `gpu: #667 qs_ops_copy copyStrided u8/u16/u32 generic N-D bit-exact + guard tail`, `gpu: #667 qs_ops_copy cast all 7 dtype pairs bit-exact + guard tail`, `gpu: #667 qs_ops_copy takeAxisVec16Bf16 negative wrap and int32/uint32 OOB clamp bit-exact` in the same file.
- `gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)` and `gpu: #1328 bf16 zero-fptrunc ops.zig kernels (fill, elemwise, elemwise_bcast, gate_mul) edge bits` in the same file.
- `gpu: Lane D1 (16-entry epoch ring, NativeDirectSession, NativeGraph, mlx_slice_update_inplace, TinyConstRing, takeAxisVec16Bf16)` in `src/gpu_tests/runtime.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`; `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.

## Limits

- `qs_concat2_vec16` takes `inner` as a count of `uint4` (16-byte) units; the scalar variants take elements. Its out-of-bounds guard is `vx >= inner || row >= outer * sum_dim`.
- `qs_take_axis_vec16_bf16` requires `inner` to be a multiple of 16 bf16 (32-byte rows); alignment is tested at run time and falls back to scalar.
- `qs_copy_strided_*` read `ndim <= 8` (`shape[8]`, `strides[8]`).
- `qs_strided_slice_copy_bf16` copies only `gid.x` up to `ceil(H/8)`; rows shorter than 8 are handled per element.
- `qs_cast_u32_to_u32` copies raw bits (used for int32/uint32 casts); it does no range check.
- Only Metal backends are declared; the unit is not compiled for CUDA or RDNA.
