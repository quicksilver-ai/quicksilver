# qs_mlx_all_fence.metal

Holds the whole of MLX 0.33.0 `fence.metal`: three system-scope memory-fence kernels (`input_coherent`, `fence_update`, `fence_wait`). Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fence.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_fence<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../fence.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `input` (`input_coherent`) | device uint | `[size]` | Buffer slot 0; each thread re-reads and writes its own element, then a system-scope fence. |
| `timestamp` (`fence_update`, `fence_wait`) | device uint | `[1]` | Buffer slot 0; writer stores `value`, waiter spins until `timestamp[0] >= value`. |
| `size` / `value` | uint | scalar | Buffer slot 1, constant by reference. |

## Parts that can be swapped
None. Three fixed kernels in the vendored file.

## Dispatch
- No Zig dispatcher found: `kg_ops_mlx_all_fence` appears only in its `.unit` sidecar.
- Unit `kg_ops_mlx_all_fence`: `mlx_stock`, Metal 3.2, no prewarm (`qs_mlx_all_fence.metal.unit`).

## Exactness
`mlx_stock`. `fence.metal` is MLX v0.33.0 verbatim; kernels use `metal::atomic_thread_fence` with `memory_order_seq_cst`, `thread_scope_system`.

## Tests
No test found.

## Limits
- `fence_wait` spins without a bound until `timestamp[0] >= value`; no Zig caller found, the unit is compiled because every `.unit` under the group is flattened.
