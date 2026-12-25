# qs_mlx_binary_two.metal

Holds the whole of MLX 0.33.0 `binary_two.metal`: the two-output `DivMod` binary kernels for all MLX dtypes. Source for `mlx_divmod`. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/binary_two.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["stock_binary_two (src/mlx_compat/stock_binary_two.zig:73)"] --> unit["unit kg_ops_mlx_binary_two"]
  unit --> vendor["packages/mlx_stock_metal/.../binary_two.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a`, `b` | any MLX dtype | same shape (broadcast) | Buffer slots 0, 1; layout picked by `get_binary_op_type`. |
| `outs[0]`, `outs[1]` | same dtype | broadcast shape | Buffer slots 2, 3; quotient and remainder. |

## Parts that can be swapped
None. One op (`DivMod`) per dtype and layout class; names by `stock_binary.get_kernel_name` (`src/mlx_compat/stock_binary.zig:337`), prefixes in `src/mlx_compat/stock_binary_two.zig:64-69`.

## Dispatch and exactness
- Zig dispatch: `decideDivMod` and `encodeDivMod` (`src/mlx_compat/stock_binary_two.zig:27`, `:78`). General case: grid `{dim0, dim1, rest}` with `get_block_dims_common`; otherwise 1-D `{nthreads, 1, 1}`; when `large` is set, the grid is 2-D from `sk.get_2d_grid_dims_divisor` (`stock_binary_two.zig:118-122`). The general case requires `max_threads == 1024` (`:111`).
- Unit `kg_ops_mlx_binary_two`: `mlx_stock` (`stock_binary.pipelineKey`, `src/mlx_compat/stock_binary.zig:635`), Metal 3.2 (`qs_mlx_binary_two.metal.unit`). `binary_two.metal` is MLX v0.33.0 verbatim; kernel names match stock's routing (`src/tests.zig:14909`).

## Tests
- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig:14909`).
- `gpu: #1295 compiled float64 CPU ops match stock with no host work during tracing` (`src/gpu_tests/mlx_compile.zig:1659`) covers `mlx_divmod` on the CPU stream and compiled.
- No GPU test runs a DivMod kernel; only the kernel-name test checks this unit.

## Limits
- Only `DivMod` is here; single-output binary ops are in `qs_mlx_all_binary.metal`. `float64` DivMod runs on the CPU host path and complex64 divmod is refused (`src/mlx_compat/mlx.zig:32817`). `uint64`/`int64` have no narrow (`svn_`/`vsn_`/`vvn_`) kernels (`stock_binary_two.zig:72`).
