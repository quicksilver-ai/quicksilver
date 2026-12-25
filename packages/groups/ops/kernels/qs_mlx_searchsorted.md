# qs_mlx_searchsorted.metal

Binary-searches a 1-D sorted sequence for each query value, backing `mlx_searchsorted`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/searchsorted.metal`, which instantiates `searchsorted` for 12 dtypes plus `complex64`.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_searchsorted"] --> enc["encodeSearchSorted (src/mlx_compat/stock_searchsorted.zig)"]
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

None. Names `searchsorted_<type>_left` / `_right` (`kernelName`), and `searchsorted_complex64_left` / `_right` (`kernelNameComplex64`, `stock_searchsorted.zig`).
## Dispatch

- `encodeSearchSorted` and `encodeSearchSortedComplex64` (runtime): grid `sk.get_2d_grid_dims(out.shapeSlice(), out.stridesSlice())`; threadgroup `{@min(bound.max_threads, out.elemCount()), 1, 1}`.
- Unit `kg_ops_mlx_searchsorted`: Metal 3.2, mode `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. `LessThan<T>` comparison: `left` finds the first `m >= v`, `right` the first `m > v` (`searchsorted.h`); NaN and ties follow stock MLX.
## Tests

- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig`).
- `gpu: #547 remaining f64 mlx_empty and complex64 ops (diff, tri, searchsorted, slice_update*, dynamic slice, CPU inverse hyp/arange/argreduce)` (`src/gpu_tests/mlx_compat.zig`).
## Limits

- Runtime checks in `mlx_searchsorted` (`src/mlx_compat/mlx.zig`): `side` must be `"left"` or `"right"`; the sequence needs `ndim == 1` and `elemCount() <= maxInt(u32)`. An empty `values` returns an empty output and an empty sequence returns zeros, with no launch. Both inputs are cast to the promoted dtype and `values` is made contiguous. `float64` is refused on a GPU stream.
- Both encoders return `InvalidShape` if `a.elemCount()` does not fit `u32`.
