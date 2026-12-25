# qs_mlx_random.metal

Generates random bits from a pair of uint32 keys with the Threefry-2x32-20 hash, backing `mlx_random_bits` and every random op built on it. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/random.metal`, which defines `rbitsc` and `rbits`.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_random_bits"] --> enc["encodeRandomBits (src/mlx_compat/stock_random.zig)"]
  enc --> unit["unit kg_ops_mlx_random"]
  unit --> vend["kernels/random.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `keys` (0) | uint32 | `[num_keys, 2]` | row-contiguous (`rbitsc`) or strided (`rbits`, buffers 5-6) |
| `out` (1) | u8, u16, u32 | requested shape | same dtype |
| constants (2-4) | bool, uint64, int | scalar | `odd`, `bytes_per_key`, key rank |
## Parts that can be swapped

None. Two kernels: `rbitsc` for row-contiguous keys and `rbits` for strided keys (`kernelName`, `stock_random.zig`).
## Dispatch

- `encodeRandomBits` (runtime): `num_keys = keys.elemCount() / 2`, `bytes_per_key = out.nbytes() / num_keys`, `out_per_key = (bytes_per_key + 4 - 1) / 4`, `rows = out_per_key / 2 + @intFromBool(odd)`. Grid `{num_keys, rows, 1}`; threadgroup `get_block_dims_common(grid[0], grid[1], 1, 10)`. Unit `kg_ops_mlx_random` (`qs_mlx_random.metal.unit`): Metal 3.2, `modes = mlx_stock`, flattened source. Zig caller `randomBits` (`src/mlx_compat/mlx.zig`).
## Exactness

- Math mode `mlx_stock` only; integer hash, body MLX 0.33.0 verbatim. Uniform and normal tests compare exact bits against stock MLX.
## Tests

- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig`).
- `gpu: #667 qs_elem_slice4b threefry_gen (bits, uniform, normal finite, randint) exact vs CPU Threefry2x32-20`, `gpu: #1187 random uniform bf16/f16 all forms exact vs stock MLX 0.33.0`, `gpu: #667 qs_elem_slice4b threefry_gen normal (mlx_random_normal) exact vs Stock MLX 0.33.0` and `gpu: #667 qs_elem_slice4b random_categorical (f32 + bf16, axis_len > 256 + 3D stride) exact vs CPU Gumbel-max` (`src/gpu_tests/mlx_compat.zig`).
## Limits

- `encodeRandomBits` returns `InvalidDType` unless the output is uint8, uint16 or uint32. `randomBits` (`mlx.zig`) returns an empty output with no launch if any dim is 0, and copies a key with a negative non-singleton stride (`hasNegativeNonSingletonStride`) to contiguous first. Only `RandomBits` runs here; other random ops compose it.
