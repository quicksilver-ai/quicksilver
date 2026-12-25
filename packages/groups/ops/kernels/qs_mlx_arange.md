# qs_mlx_arange.metal

Builds a 1-D sequence `start + index * step` in the output dtype. Wrapper only: it includes the vendored MLX 0.33.0 `packages/mlx_stock_metal/mlx/backend/metal/kernels/arange.metal`, which instantiates `arange` for 11 dtypes.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_arange (src/mlx_compat/mlx.zig:17255)"] --> ma["materializeArange (:17241)"]
  ma --> enc["stock_arange.encodeArange (src/mlx_compat/stock_arange.zig:17)"]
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
- Grid `{n, 1, 1}`, threadgroup `{min(n, max_threads), 1, 1}` (`stock_arange.zig:27`). Dtypes: `uint8`, `uint16`, `uint32`, `uint64`, `int8`, `int16`, `int32`, `int64`, `float16`, `float32`, `bfloat16`.
- Zig dispatch: `stock_arange.encodeArange` (`src/mlx_compat/stock_arange.zig:17`), called from `materializeArange` (`src/mlx_compat/mlx.zig:17245`). Unit `kg_ops_mlx_arange`: `mlx_stock` only, Metal 3.2, no prewarm (`qs_mlx_arange.metal.unit`).
- `arange.metal` is MLX v0.33.0 verbatim; tests require bit-exact results against the in-dtype reference (`src/gpu_tests/copy_elem.zig:2624`, `:3076`).

## Tests
- `gpu: arange refuses bool and a length above INT_MAX, and takes an infinite step as stock does` (`src/gpu_tests/copy_elem.zig:2580`).
- `gpu: #667 qs_elem_slice2 arange (bf16, f16, i32, u32) + fill (u8, u16) exact` (`src/gpu_tests/copy_elem.zig:2624`); `gpu: #667 qs_elem_tail arange (i8, i16, i64, u8, u16, u64) positive/negative/stepped exact` (`:3076`).
- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig:14909`).

## Limits
- `bool_` is refused (`stock_arange.zig:20`); `float64` and `complex64` run on a CPU stream only (`src/mlx_compat/mlx.zig:17256`, `:17298`). A length above `INT_MAX` is refused; no KGDAG core or slots.
