# qs_mlx_copy.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/copy.metal` (MLX v0.33.0, unmodified). It holds the stock copy, cast, fill and dynamic-offset copy kernels for 13 dtypes.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_copy / mlx_astype / mlx_full"] --> plan["stock_copy.planCopy"] --> enc["encodeCopyInplace / encodeCopyDynamicInplace / encodeFillScalar"] --> unit["kg_ops_mlx_copy<br/>Metal 3.2, mlx_stock"] --> v["vendored copy.metal"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `src`, `dst` | `T`, `U` | any shape, strided | Buffers 0, 1; for fill, buffer 0 is an inline u64 of scalar bits. |
| `size` / `shape`, `strides`, `ndim` / dynamic offsets | u32 or i64 / i32[], i64[] / i64 | up to 8 dims | Buffers 2 to 7. |

`T`, `U`: bool, u8–u64, i8–i64, f16, f32, bf16, complex64 (complex64 same-type only; u64 and i64 base forms only).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_copy.zig` (`planCopy`, `dispatchCopyAuthorized`); complex64 names: `stock_fft.zig:343`.

## Dispatch
- Contiguous: grid `{ceil(total / wpt), 1, 1}`, threadgroup `{min(nthreads, max_tg), 1, 1}`; `wpt = 1` below 65,536 elements, else `max(1, 8 / sizeof(U))`. Large: 2-D grid from `get_2d_grid_dims_divisor`. General: grid `{dim0, dim1, rest}` of the collapsed dims, threadgroup from `get_block_dims_common(..., log2(max_tg))`.
- Unit `kg_ops_mlx_copy`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_copy.encodeCopyInplace`, `encodeCopyDynamicInplace`, `encodeFillScalar`.

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on). Same-dtype copies move raw bits; casts use stock `cast_to<U>`.

## Tests
`stock_copy.planCopy and mapStockCopyUnit match Stock MLX 0.33.0 copy.cpp routing (#1369)` (`src/tests.zig:15272`); `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` (`src/gpu_tests/mlx_compat.zig:9362`); `gpu: #1445 cross-dtype mlx_full and mlx_pad convert scalars in Stock GPU copy kernel` (`src/gpu_tests/copy_elem.zig:4234`).

## Limits
`GeneralGeneral` needs equal dtypes; dynamic offsets need `GeneralGeneral`; ranks above `MAX_DIMS` are refused (`stock_copy.zig:70` to `:72`). No KGDAG core or slots.
