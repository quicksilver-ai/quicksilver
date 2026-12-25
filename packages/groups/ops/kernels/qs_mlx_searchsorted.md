# qs_mlx_searchsorted.metal

Binary-searches a 1-D sorted sequence for each query value, backing `mlx_searchsorted`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/searchsorted.metal`, which instantiates `searchsorted` for 12 dtypes plus `complex64`.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_searchsorted"] --> enc["encodeSearchSorted (src/mlx_compat/stock_searchsorted.zig:42)"]
  enc --> unit["unit kg_ops_mlx_searchsorted"]
  unit --> vend["kernels/searchsorted.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a` (0) | bool, u8..u64, i8..i64, f16, f32, bf16, complex64 | 1-D sequence of length `n` | any `a_stride` |
| `v` (1), `out` (2) | same as `a`; uint32 | query shape | row-contiguous |
| constants (3-4) | uint32, int64_t | scalar | `n`, `a_stride` |
## Parts that can be swapped

None. Names `searchsorted_<type>_left` / `_right`, and `searchsorted_complex64_left` / `_right` (`stock_searchsorted.zig:12-18`).
## Dispatch

- Grid from `sk.get_2d_grid_dims(out.shape, out.strides)`; threadgroup `{min(max_threads, out.elemCount()), 1, 1}` (`stock_searchsorted.zig:36-38`).
- Unit `kg_ops_mlx_searchsorted`: Metal 3.2, mode `mlx_stock`, flattened source. Callers `encodeSearchSorted` (`:42`) and `encodeSearchSortedComplex64` (`:22`).
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. `LessThan<T>` comparison: `left` finds the first `m >= v`, `right` the first `m > v` (`searchsorted.h:10-17`); NaN and ties follow stock MLX.
## Tests

- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig:14909`); `gpu: #547 remaining f64 mlx_empty and complex64 ops (...)` (`src/gpu_tests/mlx_compat.zig:16492`).
## Limits

- `n` and the output count must fit uint32 (`stock_searchsorted.zig:29,52`); `v` and `out` row-contiguous and non-empty (`:41`); `a` must be 1-D (`:53`).
