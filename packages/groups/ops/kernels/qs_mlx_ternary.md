# qs_mlx_ternary.metal

Verbatim wrapper of MLX v0.33.0 `ternary.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates the `Select` kernels for every dtype. `stock_ternary.encodeSelect` dispatches them for `mlx_where`.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `decideSelect` picks kernel family, layout and grid; `encodeSelect` binds the kernel in unit `kg_ops_mlx_ternary` and launches it.
```mermaid
flowchart LR
  call["mlx_where (mlx.zig)"] --> dec["stock_ternary.decideSelect"]
  dec --> enc["stock_ternary.encodeSelect"]
  enc --> unit["unit kg_ops_mlx_ternary"]
  unit --> vendor["vendored ternary.metal"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a` (0) | bool | broadcast to output | Condition. |
| `b` (1), `c` (2) | T: bool, ints, float16/32, bfloat16, complex64 | broadcast to output | Selected when the condition is true or false. |
| `out` (3) | T | output shape | Vector: `out_data_size` in slot 4; `g1`-`g3`: strides in slots 4-6; `gn`: shape 4, strides 5-7, ndim 8. |
## Parts that can be swapped
None. Families `v`/`v2`/`vn`, `vs`/`vs2`/`vsn`, `sv`/`sv2`/`svn`, `g1`/`g2`/`g3`, `g*large`, `gn2`, `gn4large`. Names: `name_prefixes`, `narrow_prefixes`, `KernelsFor` in `stock_ternary.zig`.
## Dispatch
- `encodeSelect` (runtime). Vector kernels: threadgroup `@min(bound.max_threads, nthreads)` with `nthreads = ceil(out_data_size / work_per_thread)`; grid `{nthreads, 1, 1}`, or `sk.get_2d_grid_dims_divisor(..., work_per_thread)` when `large` (`out_data_size > maxInt(i32)`). General kernels: grid `{dim0, dim1, rest}` (`dim0` divided by `work_per_thread` for `gn`), threadgroup `get_block_dims_common(grid[0], grid[1], grid[2], 10)`, and `ThreadgroupSizeExceeded` unless `bound.max_threads == 1024`.
- No function constants. Metal 3.2, unit `kg_ops_mlx_ternary`, mode `mlx_stock`. `decideSelect` names `g<ndim>` kernels for up to 3 collapsed dims and `gn<work_per_thread>` beyond.
## Exactness
Math mode `mlx_stock`; `Select` is a bitwise pick of `b` or `c`, no arithmetic. Must match stock MLX 0.33.0 (parity rows using `mlx_where`, `movement.tsv` `layout.ternary.*`).
## Tests
- `stock_ternary (#1369): Select picks MLX 0.33.0's kernel, layout and grid` in `src/tests.zig`.
- `gpu: #667 qs_elem_slice2 where (u8, u16, u64) contiguous + 3-way broadcast exact` and `gpu: #667 qs_elem_tail movement & tile (where_u32, pad_u32, tile_general_u32) exact` in `src/gpu_tests/copy_elem.zig`.
- `gpu: #1441 where keeps a transposed layout; slice_update over the whole array is the update itself (ops.cpp:910-913)` in `src/gpu_tests/mlx_compat.zig`.
## Limits
`mlx_where` refuses a `float64` operand on a GPU stream (`any_f64 and !isCpuStream(s)`); `complex64` runs as a `uint64` carrier (`decideSelectComplex64`).
