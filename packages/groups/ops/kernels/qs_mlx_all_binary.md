# qs_mlx_all_binary.metal

Holds the whole of MLX 0.33.0 `binary.metal`: the elementwise binary, comparison and logical kernels for all MLX dtypes. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/binary.metal`. It is the source for `mlx_*` binary calls and complex64 binary operations.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_* binary call (stock_binary.pipelineKey)"] --> unit["unit kg_ops_mlx_all_binary"]
  fft["complex64 binary (stock_fft.gpuBinaryComplex64Inplace)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../binary.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a`, `b` | inputs | same shape (broadcast) | Buffer slots 0, 1; layout by `get_binary_op_type` (contiguous, row/col or general). |
| `out` | result | broadcast shape | Buffer slot 2; contiguous unless an input gives the output its strides. |

## Parts that can be swapped
None. One kernel per (op, dtype, layout class): `ss_<Op><type>`, `sv_`, `vs_`, `vv_`, `svn_`, `vsn_`, `vvn_`, `gn2_`, `g1_`, `g2_`, `g3_`, `gn4large_` (`get_kernel_name` in `src/mlx_compat/stock_binary.zig`). Op set: `BinaryOp` in the same file.

## Dispatch and exactness
- Grid and threadgroup, set at run time by `encodeBinaryWithContract`: general layout uses grid `{dim0, dim1, rest}` with `get_block_dims_common(dim0, dim1, rest, 10)`; scalar-scalar uses `tg = @min(total32, 1024)`; large inputs use a 2-D grid with `tg_x = @min(plan.grid_2d[0], pso.maxTotalThreadsPerThreadgroup())`; the rest use `tg = @min(nthreads, 1024)`. A size that does not fit `u32` returns `InvalidShape`.
- Zig dispatch: `stock_binary.encodeBinary` (`src/mlx_compat/stock_binary.zig`). Unit `kg_ops_mlx_all_binary`: `mlx_stock` for `mlx_*` calls, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_binary.metal.unit`). `binary.metal` is MLX v0.33.0 verbatim; tests require bit-exact output.
- Fused `mlx_compile` activations use `qs_mlx_compiled_act.metal` / `qs_mlx_compiled_extra.metal`; two-output `divmod` uses `qs_mlx_binary_two.metal`.

## Tests
- `stock_binary (#1362): routing contract matches Stock MLX v0.33.0` (`src/tests.zig`).
- `gpu: #1468 class D2 complex64 binary ops and unary negative (GPU and CPU)` (`src/gpu_tests/mlx_compat.zig`).
- `gpu: #1441 copy, compare, logical, and reduce preserve Stock MLX layout on transposed/broadcast/reversed inputs` (`src/gpu_tests/mlx_compat.zig`).

## Limits
- Only single-output binary ops; `divmod` and fused compiled activations are separate units. Metal only.
