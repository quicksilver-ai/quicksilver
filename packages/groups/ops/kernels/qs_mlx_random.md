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

- Math mode `mlx_stock` only; integer hash, body MLX 0.33.0 verbatim. The uniform and normal tests compare exact bits against values recorded from stock MLX 0.33.0.
## Tests

All GPU tests below are in `src/gpu_tests/mlx_compat.zig` and reach this unit through `randomBits`.
- The Threefry test runs `mlx_random_bits` (uint8, uint16 and uint32, odd lengths), `mlx_random_uniform`, `mlx_random_normal` and `mlx_random_randint`. It checks the bits exactly against a host Threefry-2x32-20.
- The bfloat16/float16 uniform test checks exact bits against values recorded from stock MLX 0.33.0, and the upper clamp below 1.0.
- The normal test checks exact bits against values recorded from stock MLX 0.33.0. It runs only on a host family that has a recording.
- The categorical test (float32 and bfloat16 logits, sampled along the middle axis of length 300 of a 3-D input) checks the samples exactly against a host Gumbel-max reference.
- Host test (no GPU) in `src/tests.zig`: checks the `rbitsc` and `rbits` kernel names.
## Limits

- `encodeRandomBits` returns `InvalidDType` unless the output is uint8, uint16 or uint32. `randomBits` (`mlx.zig`) returns an empty output with no launch if any dim is 0, and copies a key with a negative non-singleton stride (`hasNegativeNonSingletonStride`) to contiguous first. Only `RandomBits` runs here; other random ops compose it.
