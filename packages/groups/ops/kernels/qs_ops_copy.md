# qs_ops_copy.qk.hpp

Single-owner foundation copy, embed, slice, concat, fill, cast and tile kernels. It holds the embedding lookup (`qs_embed_take_bf16`, `qs_embed_take_f32`), the vectorized axis-0 gather (`qs_take_axis_vec16_bf16`), the 3-D strided slice copy, 2-input concat along an axis, the fill kernels, the scalar cast kernels, the tile kernel and the generic N-D strided copies. The runtime dispatches it from `src/ops.zig`.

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

`QsEmbedParams {M, H, V, tile_copies}`, `QsTakeAxisVec16Params {M, inner_v16, V, idx_is_u32}`, `QsSliceCopyParams {B, Q, q_start, E_d, H, _pad}`, `QsConcatParams {outer, a_dim, b_dim, inner}`, `QsElemParams {count, op, val_f, val_u}`, `QsTileParams {outer, inner, reps, _pad}`, `QsStridedCopyParams {total, ndim, shape[8], strides[8]}`. The Zig `extern struct` mirrors are defined in `packages/groups/ops/qs_ops_abi.zig` and re-exported by `src/ops.zig`.

## Parts that can be swapped

None. The 26 entries are listed in `COPY_ENTRIES` in `packages/groups/ops/root.zig`.

## Dispatch

| Kernel | Grid | Threadgroup |
|---|---|---|
| `qs_embed_take_bf16` / `_f32` (`dispatchEmbedTakeTileScalar`) | bf16: `(h_vecs, M, 1)` threads with `h_vecs = ceilDiv(H, 8)`; f32: `(H, M, 1)` | bf16: `(min(h_vecs, 256), 1, 1)`; f32: `(min(H, 256), 1, 1)` |
| `qs_take_axis_vec16_bf16` (`dispatchTakeAxisVec16Metal`, `dispatchEmbedTakeTileVec16`) | `(inner_v16, M, 1)` threads | `tg_x = min(inner_v16, 256)`, `tg_y = min(M, 256 / tg_x)` |
| `qs_strided_slice_copy_bf16` (`dispatchStridedSliceCopyMetal`) | `(h_vecs, out_rows, 1)` threads with `h_vecs = ceilDiv(H, 8)` | `(min(h_vecs, 256), 1, 1)` |
| `qs_concat2_vec16` (`dispatchConcatAxis2Vec16`) | `(inner_v, total_rows, 1)` threads, `inner_v = inner_bytes >> 4`, `total_rows = outer * (a_dim + b_dim)` | `tg_x = min(inner_v, 256)`, `tg_y = min(total_rows, 256 / tg_x)` |
| `qs_concat2_u8/u16/u32` (`dispatchConcatAxis2Scalar`) | `(total, 1, 1)` | `(min(total, 256), 1, 1)` |
| `qs_fill_*` (`dispatchFillBf16Metal`, `dispatchFillU32Metal`, `dispatchFillF32Metal`) | `n_threads` = `count` (scalar), `ceilDiv(count, 8)` (bf16 `.vec8`), `ceilDiv(count, 4)` (`.vec4`), `ceilDiv(count, 16)` (`.vec16`; the f32 fill's `.vec16` route runs `qs_fill_u32_vec16` with the bit pattern in `val_u`) | `(min(n_threads, 256), 1, 1)` |
| `qs_cast_*` (`dispatchCastMetal`) | `(count, 1, 1)` | `(min(count, 256), 1, 1)` |
| `qs_tile_bf16` (`dispatchTileBf16Metal`) | `(total, 1, 1)`, `total = outer * reps * inner` | `(min(total, 256), 1, 1)` |
| `qs_copy_strided_u8/u16/u32` (`.generic_nd` route of `dispatchCopyStridedMetal`) | `(total, 1, 1)` | `(min(total, 256), 1, 1)` |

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

All in `src/gpu_tests/copy_elem.zig` unless noted.

- `gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact`: `embedTakeTile` with `tile_copies` = 4 (H = 2048) and 3 (H = 19), so it runs `qs_embed_take_bf16` on its `uint4` path and its per-element path. Ids include negative values that wrap by `V`. Checks exact bits.
- `gpu: stridedSliceCopyBf16 & concatAxis2 0-ULP exact`: `qs_strided_slice_copy_bf16` on `[4, 7, 64]` with a non-zero `q_start`, and a 2-input concat with inner 8 bf16 (16 bytes). Checks exact bits.
- `gpu: #667 qs_ops_copy concat2 u8/u16/u32/vec16 bit-exact + guard tail`: one `concatAxis2` call per kernel (`qs_concat2_u8`, `_u16`, `_u32` on the scalar route and `qs_concat2_vec16` with 3 vectors per row). Checks exact bits.
- `gpu: #667 qs_ops_copy fill bf16/u32/f32 scalar and vec4/vec8/vec16 bit-exact + guard tail`: every fill route. The bf16 values round differently under RNE and truncation. Checks exact bits.
- `gpu: #667 qs_ops_copy copyStrided u8/u16/u32 generic N-D bit-exact + guard tail`: a 4-D u16 view that does not merge to a lower rank, and 3-D u8 and u32 views. All have an innermost stride other than 1, so `copyStrided` takes `.generic_nd` and runs `qs_copy_strided_u8/u16/u32`. Checks exact bits.
- `gpu: #667 qs_ops_copy cast all 7 dtype pairs bit-exact + guard tail`: every `qs_cast_*` kernel. The reference uses RNE for conversions to f32 and bf16 and truncation toward zero for conversions to i32. Checks exact bits.
- `gpu: #667 qs_ops_copy takeAxisVec16Bf16 negative wrap and int32/uint32 OOB clamp bit-exact`: `qs_take_axis_vec16_bf16` with int32 and uint32 ids, and with an unaligned table that forces the in-kernel scalar loop. Checks negative wrap and that out-of-range ids read row 0.
- `gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)`: its first section runs `qs_tile_bf16` (outer 2, reps 3, inner 4) and checks exact bits. The other sections test `qs_ops_layout.qk.hpp`.
- `gpu: #1328 bf16 zero-fptrunc ops.zig kernels (fill, elemwise, elemwise_bcast, gate_mul) edge bits`: its fill part runs `qs_fill_bf16` (N = 5) and `qs_fill_bf16_vec8` (N = 16). Checks exact bits for +-0, a subnormal, the smallest normal, and that a payload NaN or -NaN becomes `0x7FC0`. The other parts test `qs_ops_layout.qk.hpp`.
- `gpu: op_contract embedTakeTile refuses strided views on contiguous-only routes`: a strided table is refused with `InvalidShape`, and the contiguous call runs.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`: compiles `qs_embed_take_bf16` in every declared unit mode and checks that the precompiled metallib is used.
- `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`: checks that each name in `COPY_ENTRIES` is unique and has a kernel definition in `COPY_MSL`.

The take-axis section of the Lane D1 test in `src/gpu_tests/runtime.zig` calls `mlx_take_axis`, which goes through `mlx_gather`, not this file.

## Limits

- `qs_concat2_vec16` takes `inner` as a count of `uint4` (16-byte) units; the scalar variants take elements. Its out-of-bounds guard is `vx >= p.inner || row >= total_rows` with `total_rows = p.outer * sum_dim`. `concatAxis2Route` (run time) picks `.vec16` only when all three buffers are Metal buffers with 16-byte-aligned byte offsets and `inner_bytes >= 16 and (inner_bytes & 15) == 0`; otherwise `.scalar`.
- `qs_take_axis_vec16_bf16`: `takeAxisVec16Dims` returns `error.InvalidShape` at run time when `inner_elems == 0 or (inner_elems & 15) != 0` (inner row not a multiple of 16 bf16); there is no scalar fallback on that path. Through `embedTakeTile`, `embedTakeTileRoute` picks it only when `tile_copies == 1 and table.ndim == 2 and table.shape[1] >= 16 and (table.shape[1] & 15) == 0` and both tensors are Metal buffers, else `qs_embed_take_bf16`. Inside the kernel, pointer alignment `(table & 15) == 0 && (out & 15) == 0` selects two `uint4` copies, else a 16-element loop.
- `qs_embed_take_bf16` and `qs_strided_slice_copy_bf16` return when `h_base >= p.H` and take the `uint4` path only when `h_base + 8u <= p.H`, `(p.H & 7u) == 0u` and both pointers are 16-byte aligned; otherwise they copy per element.
- `qs_copy_strided_u8/u16/u32` read fixed `shape[8]` / `strides[8]` arrays; `planCopyStrided` returns `error.InvalidShape` when `sf.ndim == 0 or sf.ndim > op_contract.MAX_DIMS` (8).
- `qs_cast_u32_to_u32` copies raw bits; it does no range check.
- The `.unit` sidecar declares `backends = metal` only; `embedTakeTileRoute` and `concatAxis2Route` return `error.UnsupportedOperation` on `.cuda, .hip, .rdna4_hsa`.
