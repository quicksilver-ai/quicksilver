# qs_mlx_all_dot.metal

Holds the whole of MLX 0.33.0 `dot.metal`: `dot_product`, which multiplies two vectors of length `n` into one float32 partial sum per threadgroup, for `float32`, `float16` and `bfloat16`. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/dot.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_dot<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../dot.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a`, `b` | same float type | `[n]` | Buffer slots 0 and 1; contiguous. |
| `output` | float32 | `[threadgroups]` | Buffer slot 2; one partial sum per threadgroup. |
| `n` | int | scalar | Buffer slot 3. |

## Parts that can be swapped
None. Names `dot_product_<type>_it32_tg512_sg16`; template `dot.h` (`packages/mlx_stock_metal/mlx/backend/metal/kernels/dot.h:9`).

## Dispatch
- In `dot.h`: `TG_SIZE = 512`, `ITEMS_PER_THREAD = 32`, 16 simdgroups. `dotPartials` (`src/mlx_compat/stock_route.zig:1608`) returns `ceil(ceil(K / 32) / 512)` partials; `DOT_GROUP_THREADS = 512` (`:1604`).
- The live `dot_product` path uses unit `kg_ops_dot` (`src/mlx_compat/stock_route.zig:1628`, `encodeDot` at `:1620`). No Zig caller of `kg_ops_mlx_all_dot` found.
- Unit `kg_ops_mlx_all_dot`: `mlx_stock`, Metal 3.2, no prewarm (`qs_mlx_all_dot.metal.unit`).

## Exactness
`mlx_stock` (`qs_mlx_all_dot.metal.unit`). `dot.metal` is MLX v0.33.0 verbatim.

## Tests
- The live dot path is tested through `kg_ops_dot`: `gpu: #667 qs_ops_matmul_mlx15 dot_product (K=1031) bit-exact vs Stock MLX 0.33.0` (`src/gpu_tests/ops_matmul_mlx_parity.zig:365`). No test found that dispatches `kg_ops_mlx_all_dot`.

## Limits
- Whole-file wrapper not selected by `stock_route.encodeDot` today.
