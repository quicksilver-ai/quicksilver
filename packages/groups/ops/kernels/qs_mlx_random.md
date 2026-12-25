# qs_mlx_random.metal

Generates random bits from a pair of uint32 keys with the Threefry-2x32-20 hash, backing `mlx_random_bits` and every random op built on it. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/random.metal`, which defines `rbitsc` and `rbits`.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_random_bits"] --> enc["encodeRandomBits (src/mlx_compat/stock_random.zig:16)"]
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

None. Two kernels: `rbitsc` for row-contiguous keys and `rbits` for strided keys (`stock_random.zig:12-14`).
## Dispatch

- Grid `{num_keys, rows, 1}`, `rows = ceil(out_per_key / 2)`; threadgroup `get_block_dims_common(num_keys, rows, 1, 10)` (`stock_random.zig:17-37`). Unit `kg_ops_mlx_random`: Metal 3.2, `mlx_stock`, flattened source. Zig caller `randomBits` (`src/mlx_compat/mlx.zig:31615`).
## Exactness

- Math mode `mlx_stock` only; integer hash, body MLX 0.33.0 verbatim. Uniform and normal tests compare exact bits against stock MLX.
## Tests

- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig:14909`); `gpu: #667 qs_elem_slice4b threefry_gen (bits, uniform, normal finite, randint) exact vs CPU Threefry2x32-20` (`src/gpu_tests/mlx_compat.zig:2663`); `gpu: #1187 random uniform bf16/f16 all forms exact vs stock MLX 0.33.0` (`:2874`); `gpu: #667 qs_elem_slice4b threefry_gen normal (mlx_random_normal) exact vs Stock MLX 0.33.0` (`:2958`); `gpu: #667 qs_elem_slice4b random_categorical` (`:3146`).
## Limits

- Output must be u8, u16 or u32 (`stock_random.zig:39`); a negative key stride is copied first (`mlx.zig:31619-31624`). Only `RandomBits` runs here (`stock_random.zig:3-4`).
