# qs_mlx_rope.metal

Rotates feature pairs by the token angle `theta = scale * (pos + offset) * inv_freq`, backing `mlx_fast_rope` and `mlx_fast_rope_dynamic`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/rope.metal`, which instantiates `rope`, `rope_freqs`, `rope_single` and `rope_single_freqs` for float16, bfloat16 and float32.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_rope"] --> run["RopeDispatch.runAlloc (src/mlx_compat/mlx.zig:29937)"]
  run --> unit["unit kg_ops_rope_mlx"]
  unit --> vend["kernels/rope.metal (vendored)"]
  run -.-> copy["stock_copy.encodeCopyInplace (partial rotary tail)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | f16, bf16, f32 | `[B, N, T, D]` (single: `[B*N, D]`) | strided; strides in constants 4-6 |
| `offset` (2) | int or int32 tensor | scalar or per batch | dynamic offset pointer, or static offset value |
| `freqs` (10) | float32 | `[dims / 2]` | else buffer holds `base` and `inv_freq = exp2(-d * log2(base))` |
| constants (3-7, 11) | float, int64_t, int | scalar | `scale`, strides, offset stride, heads, freq stride; fc 1-3 forward/traditional/transpose |
## Parts that can be swapped

None. Kernel names `rope[_freqs][_large]_<type>` and `rope_single[_freqs]_<type>` (`mlx.zig:29530-29562`).
## Dispatch

- Single-token: grid `{half_dims, B*N, 1}`, threadgroup `{min(half_dims, 64), min(B*N, 256 / tg_x), 1}`; general: grid `{half_dims, T, B * ceil(N / 4)}`, threadgroup `{min(half_dims, 64), min(T, 256 / tg_x), 1}` (`mlx.zig:29963-29980`).
- Unit `kg_ops_rope_mlx`: Metal 3.2, flattened source, prewarmed. The unit is built in both modes; dispatch uses mlx_stock (`mlx.zig:29944`).
## Exactness

- Body MLX 0.33.0 verbatim. Angle uses `metal::fast::cos` and `metal::fast::sin` (`rope.metal:25-26`). Partial rotary copies the unrotated tail with the stock copy kernel (`mlx.zig:29864-29892`).
## Tests

- `gpu: #1356 f16 mlx_fast_rope zero-cast single-dispatch (stock MLX rope.metal)` (`src/gpu_tests/norm_reduce.zig:3901`); `gpu: mlx_fast_rope partial rotary 0.75 and 0.5 runs out-of-place and copies only tail [dims..D)` (`src/gpu_tests/mlx_compat.zig:10296`); `src/gpu_tests/mlx_compat.zig:10969,4233`.
## Limits

- `dims` must be even and positive; only one of `base` or `freqs` (`mlx.zig:29580-29584`). `float64` runs on the CPU stream only (`:29578`). Other non-contiguous layouts are copied first (`:29855-29859`).
