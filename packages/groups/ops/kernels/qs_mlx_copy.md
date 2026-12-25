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

`T`, `U`: bool, u8–u64, i8–i64, f16, f32, bf16, complex64. Every input dtype has kernels to every output dtype. When the output is u64, i64 or complex64, only the base forms exist (no `sn_`/`vn_` work-per-thread forms). The `gg*` (two strided sides) and dynamic forms exist only for same-dtype copies.

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_copy.zig` (`planCopy`, `dispatchCopyAuthorized`); complex64 names: `comptimeCopyComplexKernelNames` in `stock_fft.zig`.

## Dispatch
Set at run time by `dispatchCopyAuthorized` (`stock_copy.zig`):
- Contiguous: grid `{nthreads, 1, 1}` with `nthreads = ceil(total / wpt)`, threadgroup `@min(nthreads, pso.max_tg_threads)`; `get_work_per_thread` gives `wpt = 1` below 65,536 elements, else `@max(1, 8 / out_dt.byteSize())`. Large: 2-D grid `plan.grid_2d` (refused with `InvalidShape` if either side is 0), threadgroup `@min(grid[0], pso.max_tg_threads)`. General: grid `{dim0, dim1, rest}` of the collapsed dims (`dim0` divided by `wpt` only when there are more than 3), threadgroup `get_block_dims_common(dim0, dim1, rest, max_pow2)` with `max_pow2 = 10` when `max_tg_threads >= 1024`, else `log2(max_tg_threads)`.
- Unit `kg_ops_mlx_copy`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_copy.encodeCopyInplace`, `encodeCopyDynamicInplace`, `encodeFillScalar`.

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on). Same-dtype copies move raw bits; casts use stock `cast_to<U>`.

## Tests
- A routing test in `src/tests.zig` checks the names `planCopy` picks (for example `v_copyfloat32bfloat16`, `vn_copyfloat32float16`, `sn_copybfloat16bfloat16`, `g2_copyfloat16float16`) and the work per thread. This is a host check; it does not run the kernel.
- A cross-dtype fill test in `src/gpu_tests/copy_elem.zig` runs `mlx_full`, `mlx_copy` of a lazy fill, and constant-mode `mlx_pad` from a `float32` scalar into `bfloat16` on the GPU, for 1.5, -0.0, +0.0 and a quiet NaN. It checks each result bit for bit against GPU `mlx_astype` of the same scalar, which also runs a kernel of this unit. It does not compare with stock MLX.
- A stock-port test in `src/gpu_tests/mlx_compat.zig` has a cumsum of a strided `bool` slice. That case copies the slice to `int32` with a general copy kernel of this unit, then scans it. It checks exact prefix sums computed on the host. The other cases in that test do not target this unit.

## Limits
Run-time checks in `planCopy` (`stock_copy.zig`): `ctype == .GeneralGeneral and in_dt != out_dt` returns `InvalidDType`; `dynamic and ctype != .GeneralGeneral` returns `UnsupportedOperation`; `data_shape.len > ext.types.MAX_DIMS` returns `InvalidShape`. No KGDAG core or slots.
