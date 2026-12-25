# attn_tiles.h

Generic Apple Metal 4.0 NAX 16x16 cooperative tile primitives for the attention kernels. It provides the fragment type `BaseNAXFrag` and `NAXTile<T, rows, cols>` that load, store, reduce and multiply tiles with `mpp::tensor_ops::matmul2d` (16 x 32 x 16 descriptors), plus small compile-time helpers and macros. It is a header only: no kernels and no launch of its own. `attn_dense_nax_bf16.metal`, `attn_lane_bf16.metal` and `attn_qkv_packed_bf16.metal` are compiled with it prepended by `packages/groups/attn/msl.zig`.

## Graph

Not built from the KGDAG yet. It is a shared header composed into the attention units at comptime.

```mermaid
flowchart LR
  tiles["attn_tiles.h<br/>BaseNAXFrag, NAXTile, MaxOp/SumOp/MulOp, Exp2SubOp"] --> dense["attn_dense_nax_bf16.metal<br/>uses NAXTile, mma, row_reduce, row_bin_op"]
  tiles --> lane["attn_lane_bf16.metal<br/>uses qs_attn namespace constants and helpers"]
  tiles --> qkv["attn_qkv_packed_bf16.metal<br/>uses QS_ATTN_FOR_HELD macros and descriptors"]
  common["qs_kernel.h"] --> tiles
```

As a KGDAG: these would be act/store parts of an attention core; no attention core kind exists yet.

## Inputs and outputs

No buffers of its own. It defines types and helpers over caller pointers:

| Definition | Purpose |
|---|---|
| `BaseNAXFrag` | 16 x 16 fragment: `load`, `load_rows`, `store`, `store_rows`, `row_reduce<Op>`, `row_bin_op<Op>`, and `mma` (16 x 32 x 16 `matmul2d`, multiply-accumulate, 2 fragments per lane). |
| `NAXTile<T, kTileRows, kTileCols, NAXFrag_>` | Array of fragments with `clear()`, `load`, `load_rows`, `store`, `store_rows`, `row_reduce<Op>`, `row_bin_op<Op>`, and accessors `frag_at`, `elems`. |
| `MaxOp`, `SumOp`, `MulOp`, `Exp2SubOp` | Reduction/binary operators; `Exp2SubOp` returns 0 when `y <= -1e30f`, else `qs_fast_exp2_f32(x - y)`. |
| `QS_ATTN_FOR_HELD`, `QS_ATTN_FOR_HELD_V` | Macros iterating valid cooperative-tensor elements with `(row, col)`. |
| `pointer_element`, `integral_constant`, `const_for_loop`, `finite_min` | Small helpers used by the tile code. |

## Parts that can be swapped

Header of fixed primitives; there are no slots. The operator types passed to `row_reduce` and `row_bin_op` are chosen by the calling kernel.

## Dispatch

- No own launch; compiled into the dense, lane and QKV attention units (`packages/groups/attn/msl.zig`).
- Threadgroup memory: none declared; caller kernels declare their own.
- Template arguments: tile element type and `kTileRows`, `kTileCols` at each call site; fragment size is fixed at 16 x 16 (8 elements per lane, `kElemRows = 2`, `kElemCols = 4`).
- Chips: Apple GPU with Metal 4.0 NAX; `#include <metal_tensor>` and `MetalPerformancePrimitives/MetalPerformancePrimitives.h` are included at the top of the file.
- Zig dispatch: none directly; the units are `kg_attn_dense_nax_bf16`, `kg_attn_lane_bf16` and `kg_attn_qkv_packed_bf16`, declared by their `.unit` sidecars beside the `.metal` files (`scripts/metal_flatten.zig` generates the unit table that `src/metal_units.zig` imports).

## Exactness

- Pure tile load/store and `matmul2d` wrappers; there is no rounding rule of its own. `Exp2SubOp` uses `qs_fast_exp2_f32`; `mma` uses fp32 accumulators (`multiply_accumulate`) with `transpose_a`/`transpose_b` flags.
- `row_reduce` combines four lane values then two `simd_shuffle_xor` steps (offsets 1 and 8); the order is fixed.
- Exactness of results is checked by the dense, lane and QKV GPU tests in `src/gpu_tests/attn.zig`.

## Tests

- `quickgroup-attn: manifests, NOTICE attributions, and exact entry bijection` and `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31` in `packages/groups/attn/test/conformance_tests.zig` (parse the composed units that prepend this header).
- No unit test of `attn_tiles.h` alone: No test found.

## Limits

- Requires Metal 4.0 and `mpp::tensor_ops::matmul2d` (Apple NAX); it does not compile for Metal 3.2 or non-Metal backends. `attn_merge.qk.hpp` does not include it.
- `Exp2SubOp::apply` has the compile-time check `static_assert(metal::is_same_v<T, float>, "Exp2SubOp requires float tile (qs_fast_exp2_f32)")`.
- `BaseNAXFrag::load_rows` and `store_rows` test each row with `if (r < lx)`, where `lx = lim_x - sc.y`: `load_rows` writes `T(0)` for rows that fail, `store_rows` skips them. There is no per-column bounds check.
- Attribution: `NAXTile` primitives adapt Apple MLX `steel/{attn,gemm}/nax.h` and oMLX (see `packages/groups/attn/NOTICE`).
