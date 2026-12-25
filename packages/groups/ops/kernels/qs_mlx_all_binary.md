# qs_mlx_all_binary.metal

Holds the whole of MLX 0.33.0 `binary.metal`: the elementwise binary, comparison and logical kernels for all MLX dtypes. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/binary.metal`. It is the source for `mlx_*` binary calls and complex64 binary operations.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_* binary call (src/mlx_compat/stock_binary.zig:637)"] --> unit["unit kg_ops_mlx_all_binary"]
  fft["complex64 binary (src/mlx_compat/stock_fft.zig:1720)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../binary.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a`, `b` | inputs | same shape (broadcast) | Buffer slots 0, 1; layout by `get_binary_op_type` (contiguous, row/col or general). |
| `out` | result | broadcast shape | Buffer slot 2; contiguous unless an input gives the output its strides. |

## Parts that can be swapped
None. One kernel per (op, dtype, layout class): `ss_<Op><type>`, `sv_`, `vs_`, `vv_`, `svn_`, `vsn_`, `vvn_`, `gn2_`, `g1_`, `g2_`, `g3_`, `gn4large_` (`stock_binary.get_kernel_name`, `src/mlx_compat/stock_binary.zig:337`). Op set: `BinaryOp` (`:23`).

## Dispatch and exactness
- Grid and threadgroup: `stock_binary.get_block_dims_common` (`stock_binary.zig:307`) in the general case; 1-D with up to 1024 threads otherwise (`encodeBinaryWithContract`, `:643`).
- Zig dispatch: `stock_binary.encodeBinary` (`src/mlx_compat/stock_binary.zig:753`). Unit `kg_ops_mlx_all_binary`: `mlx_stock` for `mlx_*` calls, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_binary.metal.unit`). `binary.metal` is MLX v0.33.0 verbatim; tests require bit-exact output.
- Fused `mlx_compile` activations use `qs_mlx_compiled_act.metal` / `qs_mlx_compiled_extra.metal`; two-output `divmod` uses `qs_mlx_binary_two.metal`.

## Tests
- `stock_binary (#1362): routing contract matches Stock MLX v0.33.0` (`src/tests.zig:14985`).
- `gpu: #1468 class D2 complex64 binary ops and unary negative (GPU and CPU)` (`src/gpu_tests/mlx_compat.zig:12931`).
- `gpu: #1441 copy, compare, logical, and reduce preserve Stock MLX layout on transposed/broadcast/reversed inputs` (`src/gpu_tests/mlx_compat.zig:11811`).

## Limits
- Only single-output binary ops; `divmod` and fused compiled activations are separate units. Metal only.
