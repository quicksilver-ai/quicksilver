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
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a` (0) | bool | broadcast to output | Condition. |
| `b` (1), `c` (2) | T: bool, ints, float16/32, bfloat16, complex64 | broadcast to output | Selected when the condition is true or false. |
| `out` (3) | T | output shape | Vector: `out_data_size`; general: collapsed shape and strides in slots 4..8. |
## Parts that can be swapped
None. Families `v`/`v2`/`vn`, `vs`/`vs2`/`vsn`, `sv`/`sv2`/`svn`, `g1`/`g2`/`g3`, `g*large`, `gn2`, `gn4large`. Names: `name_prefixes`, `narrow_prefixes`, `KernelsFor` in `stock_ternary.zig`.
## Dispatch
- Threadgroup: `min(max_threads, nthreads)` for vector kernels; general kernels need `max_threads == 1024` and use `get_block_dims_common(grid, 10)`.
- Grid: vector `{ceil(out_data_size / work_per_thread), 1, 1}` or a 2-D divisor grid when `large`; general `{dim0, dim1, rest}`. No function constants. Metal 3.2, unit `kg_ops_mlx_ternary`; `encodeSelect` in `stock_ternary.zig`, mode `mlx_stock`.
## Exactness
Math mode `mlx_stock`; `Select` is a bitwise pick of `b` or `c`, no arithmetic. Must match stock MLX 0.33.0 (parity rows using `mlx_where`, `movement.tsv` `layout.ternary.*`).
## Tests
- `stock_ternary (#1369): Select picks MLX 0.33.0's kernel, layout and grid` in `src/tests.zig`; `gpu: #667 qs_elem_slice2 where (u8, u16, u64) contiguous + 3-way broadcast exact` and `gpu: #667 qs_elem_tail movement & tile (...)` in `src/gpu_tests/copy_elem.zig`; `gpu: #1441 where keeps a transposed layout; ...` in `src/gpu_tests/mlx_compat.zig`.
## Limits
`float64` on the GPU stream is refused; `complex64` runs as a `uint64` carrier. General kernels handle up to 4 collapsed dimensions.
