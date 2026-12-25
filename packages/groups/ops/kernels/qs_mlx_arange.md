# qs_mlx_arange.metal

Builds a 1-D sequence `start + index * step` in the output dtype. Wrapper only: it includes the vendored MLX 0.33.0 `packages/mlx_stock_metal/mlx/backend/metal/kernels/arange.metal`, which instantiates `arange` for 11 dtypes.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_arange (src/mlx_compat/mlx.zig)"] --> ma["materializeArange (mlx.zig)"]
  ma --> enc["stock_arange.encodeArange (src/mlx_compat/stock_arange.zig)"]
  enc --> unit["unit kg_ops_mlx_arange"]
  unit --> vendor["packages/mlx_stock_metal/.../arange.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `start`, `step` | scalar in output dtype | 1 | Buffer slots 0 and 1; `step` is `(start + step) - start` rounded to the output dtype. |
| `out` | output dtype | `[n]` | Buffer slot 2; `n` is the thread count. |

## Parts that can be swapped
None. One kernel per dtype, `arange<dtype>` (`stock_arange.kernelName`).

## Dispatch and exactness
- `encodeArange` launches grid `{ n, 1, 1 }` with threadgroup `{ @min(n, bound.max_threads), 1, 1 }`, where `n = out.elemCount()`. Dtypes: `uint8`, `uint16`, `uint32`, `uint64`, `int8`, `int16`, `int32`, `int64`, `float16`, `float32`, `bfloat16`.
- Zig dispatch: `stock_arange.encodeArange` (`src/mlx_compat/stock_arange.zig`), called from `materializeArange` (`src/mlx_compat/mlx.zig`). Unit `kg_ops_mlx_arange`: `mlx_stock` only, Metal 3.2, no prewarm (`qs_mlx_arange.metal.unit`).
- The wrapper only includes `arange.metal`, which is MLX v0.33.0 verbatim.

## Tests
- `gpu: arange refuses bool and a length above INT_MAX, and takes an infinite step as stock does` (`src/gpu_tests/copy_elem.zig`). The two refusals fail on the host. The infinite-step cases run the kernel for one element and check it equals `start` in the output dtype.
- Two exact tests in `src/gpu_tests/copy_elem.zig` run `mlx_arange` on the GPU: one for `bfloat16`, `float16`, `int32` and `uint32`, one for `int8`, `int16`, `int64`, `uint8`, `uint16` and `uint64`. Each compares every element bit for bit with a host reference computed in the output dtype, not with stock MLX on the device.
- `src/tests.zig` checks that `stock_arange.kernelName(.uint8)` is `arangeuint8`. This is a host check of the name; it does not run the kernel.

## Limits
- Run-time checks. `mlx_arange` (`src/mlx_compat/mlx.zig`) refuses `bool_` ("bool not supported for arange."), and `encodeArange` returns `InvalidDType` for it. `float64` and `complex64` fail unless `isCpuStream(s)`, and then run on the host. `real_size > std.math.maxInt(i32)` is refused ("[arange] Maximum size exceeded."), as are a non-finite `start` or `stop`, a NaN `step`, and `step == 0.0`. No KGDAG core or slots.
