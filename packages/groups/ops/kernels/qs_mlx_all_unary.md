# qs_mlx_all_unary.metal

Holds the whole of MLX 0.33.0 `unary.metal`: the elementwise unary kernels (`Abs`, `Negative`, `Exp`, `Log`, `Sqrt`, `Rsqrt`, `Sigmoid`, `Tanh`, `Erf`, `Round`, `Floor`, `Ceil`, `Square`, `Sign`, `Cos`, `Sin`, and others, contiguous and strided) for all MLX dtypes. Source for `mlx_*` unary calls and complex64 unary operations. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/unary.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["stock_unary (src/mlx_compat/stock_unary.zig:298)"] --> unit["unit kg_ops_mlx_all_unary"]
  fft["complex64 unary (src/mlx_compat/stock_fft.zig:1283)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../unary.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` | any MLX dtype | input shape | Buffer slot 0; contiguous or strided (shape/strides in buffers 2/3 when strided). |
| `out` | same, or `uint8` (ToFP8) / input `uint8` (FromFP8) | same shape | Buffer slot 1. |

## Parts that can be swapped
None. Names `v_<Op><in><out>`, `v2_`, `vn_`, `gn1_`, `gn4large_` (vendored file), selected by `stock_unary.planUnary` (`src/mlx_compat/stock_unary.zig:127`). Op set: `UnaryOp` (`:16`).

## Dispatch and exactness
- Zig dispatch: `stock_unary.encodeUnary` (`src/mlx_compat/stock_unary.zig:255`); grid and threadgroup from `planUnaryPair` (`:141`) and `stock_binary.get_block_dims_common`. Fused compiled activations use `kg_ops_mlx_compiled_act` / `kg_ops_mlx_compiled_extra` (`stock_unary.zig:298`).
- Unit `kg_ops_mlx_all_unary`: `mlx_stock`, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_unary.metal.unit`); prewarm proves `v_Sigmoidfloat16float16` (`src/mlx_compat/prewarm.zig:134`). `unary.metal` is MLX v0.33.0 verbatim; GPU tests require bit-exact output against Stock MLX 0.33.0.

## Tests
- `#1468 stock_unary planUnaryPair: ToFP8 and FromFP8 kernel names and wpt` (`src/tests.zig:17961`).
- `gpu: #1468 mlx_to_fp8 and mlx_from_fp8 via MLX unary kernels (contiguous, strided, empty)` (`src/gpu_tests/matmul.zig:2447`).
- `gpu: #1468 class D2 complex64 binary ops and unary negative (GPU and CPU)` (`src/gpu_tests/mlx_compat.zig:12931`).

## Limits
- Dtype support per op: `UnaryOp.supports` (`src/mlx_compat/stock_unary.zig:85`); `LogicalNot` is `bool` only, `BitwiseInvert` integer only. Fused `mlx_compile` activations are separate units.
