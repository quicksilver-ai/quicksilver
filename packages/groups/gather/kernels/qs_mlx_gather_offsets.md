# qs_mlx_gather_offsets.metal

`gather_mm_offsets` finds where the rows of each expert start. Its input is a sorted list with the expert of each row. For expert `g` it searches the first position whose value is `g` or higher.

The runtime does not use this file. It runs the kernel with the same name from `packages/groups/ops/kernels/qs_mlx_gather_mm_offsets.metal`, before the matrix kernels that need sorted rows.

## Graph

Not built from the KGDAG. The kernel is copied from `packages/mlx_stock_metal/mlx/backend/metal/kernels/gather_mm_offsets.metal`. The two files differ only in one comment line.

```mermaid
flowchart LR
  idx["indices u32 [M], sorted"] --> s["one binary search per expert"]
  s --> off["offsets i32 [E]"]
```

## Inputs and outputs

| Buffer | Type | Shape |
|---|---|---|
| `indices` (0) | uint32 | `[M]`, sorted from low to high |
| `offsets` (1) | int32 | `[E]` |
| `M` (2) | int | one number: the length of `indices` |

## Parts that can be swapped

None.

## Dispatch

- No Zig code starts the unit of this file, `kg_gather_offsets`. It needs Metal 3.2, and its math mode is `mlx_safe`.
- `encodeGatherMmOffsets` in `src/mlx_compat/stock_matmul_ext.zig` starts the copy in the `ops` group with `E` threads.

## Limits

- The kernel does not check that `indices` is sorted.
- `offsetsDims` in `src/mlx_compat/stock_matmul_ext.zig` refuses `M == 0` and `E == 0` for the copy in `ops`.
