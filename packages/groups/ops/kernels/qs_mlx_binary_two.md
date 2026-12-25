# qs_mlx_binary_two.metal

Holds the whole of MLX 0.33.0 `binary_two.metal`: the two-output `DivMod` binary kernels for all MLX dtypes. Source for `mlx_divmod`. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/binary_two.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["stock_binary_two (KernelsFor, encodeDivMod)"] --> unit["unit kg_ops_mlx_binary_two"]
  unit --> vendor["packages/mlx_stock_metal/.../binary_two.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a`, `b` | any MLX dtype | same shape (broadcast) | Buffer slots 0, 1; layout picked by `get_binary_op_type`. |
| `outs[0]`, `outs[1]` | same dtype | broadcast shape | Buffer slots 2, 3; quotient and remainder. |

## Parts that can be swapped
None. One op (`DivMod`) per dtype and layout class; names by `stock_binary.get_kernel_name` (`src/mlx_compat/stock_binary.zig`), prefixes in `name_prefixes` and `narrow_prefixes` (`src/mlx_compat/stock_binary_two.zig`).

## Dispatch and exactness
- Zig dispatch: `decideDivMod` and `encodeDivMod` (`src/mlx_compat/stock_binary_two.zig`). General case: grid `{dim0, dim1, rest}` with `get_block_dims_common(grid[0], grid[1], grid[2], 10)`; otherwise grid `{nthreads, 1, 1}` with threadgroup `@min(bound.max_threads, nthreads)`; when `large` is set, the grid is 2-D from `sk.get_2d_grid_dims_divisor`. In the general case `encodeDivMod` returns `ThreadgroupSizeExceeded` at run time if `bound.max_threads != 1024`.
- Unit `kg_ops_mlx_binary_two`: `mlx_stock` (`stock_kernel.zig` binds every `sk.Kernels` unit with `.mlx_stock`), Metal 3.2 (`qs_mlx_binary_two.metal.unit`). The wrapper only includes `binary_two.metal`, which is MLX v0.33.0 verbatim.

## Tests
- `src/tests.zig` checks the names `decideDivMod` picks for scalar, row, column, permuted and large operands (`ss_`, `sv_`, `vs_`, `vv_`, `g2_`, `vvn_`). This is a host check of names and output layout; it does not run the kernel.
- A compiled-elementwise test in `src/gpu_tests/mlx_compile.zig` runs `mlx_divmod` on the GPU on two `int32` `[4, 6]` arrays, directly and through `mlx_compile`. It checks that the compiled outputs equal the direct ones. It does not compare with stock MLX or with a host reference.
- No GPU test checks DivMod results for other dtypes.

## Limits
- Only `DivMod` is here; single-output binary ops are in `qs_mlx_all_binary.metal`. In `mlx_divmod` (`src/mlx_compat/mlx.zig`), a `float64` operand takes the host path, which fails unless `isCpuStream(s)` and refuses a complex64 partner. 8-byte dtypes have no narrow (`svn_`/`vsn_`/`vvn_`) kernels: `KernelsFor` adds `narrow_prefixes` only when `dt.byteSize() < 8` (compile time).
