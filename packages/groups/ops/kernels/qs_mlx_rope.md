# qs_mlx_rope.metal

Rotates feature pairs by the token angle `theta = scale * (pos + offset) * inv_freq`, backing `mlx_fast_rope` and `mlx_fast_rope_dynamic`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/rope.metal`, which instantiates `rope`, `rope_freqs`, `rope_single` and `rope_single_freqs` for float16, bfloat16 and float32.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_rope"] --> run["RopeDispatch.runAlloc in runRopeImpl (src/mlx_compat/mlx.zig)"]
  run --> unit["unit kg_ops_rope_mlx"]
  unit --> vend["kernels/rope.metal (vendored)"]
  run -.-> copy["stock_copy.encodeCopyInplace (partial rotary tail)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | f16, bf16, f32 | `[B, N, T, D]` (single: `[B*N, D]`) | strided; strides in constants 4-6 |
| `offset` (2) | int or int32 tensor | scalar or per batch | dynamic offset pointer, or static offset value |
| `freqs` (10) | float32 | `[dims / 2]` | without `freqs`, buffer 10 holds `log2(base)` (`base` defaults to 10000) |
| constants (3-7, 11) | float, int64_t, int | scalar | `scale`, strides, offset stride, heads, freq stride; fc 1-3 forward/traditional/transpose |
## Parts that can be swapped

None. Kernel names `rope[_freqs][_large]_<type>` and `rope_single[_freqs]_<type>` (`stockRopeKernelName`, `src/mlx_compat/mlx.zig`).
## Dispatch

- `RopeDispatch.runAlloc` (runtime): `tg_x = @min(gx, 64)`, `tg_y = @min(gy, @max(1, 256 / tg_x))`. Single-token: grid `{half_dims, B * N, 1}`; general: grid `{half_dims, T, B * ceilDiv(N, 4)}`. `single` needs `!large`, a row-contiguous input, `T == 1` and at most one offset element.
- Unit `kg_ops_rope_mlx` (`qs_mlx_rope.metal.unit`): `modes = mlx_safe, mlx_stock`, Metal 3.2, flattened source, `prewarm = mlx_stock`. `runAlloc` compiles the pipeline with `.mlx_stock`.
## Exactness

- Body MLX 0.33.0 verbatim. Angle uses `metal::fast::cos` and `metal::fast::sin` (`rope.metal`). Partial rotary (`dims < D`) copies the unrotated tail `[dims..D)` with the stock `GeneralGeneral` copy kernel (`stock_copy.planCopy` in `runRopeImpl`).
## Tests

- The f16 zero-cast rope test (`src/gpu_tests/norm_reduce.zig`) runs float16 `mlx_fast_rope` and `mlx_fast_rope_dynamic`, prefill and single-token, with `base` and with `freqs`. It checks one dispatch per call and a float16 output. It does not check values.
- The partial rotary test (`src/gpu_tests/mlx_compat.zig`) runs float16 RoPE with `dims` 48 and 32 of `D` 64: prefill, single-token, transposed, strided and reversed inputs. It checks bit for bit that the rotated part equals a full RoPE of the sliced head, that the tail equals the input, and that the input is not changed.
- The optional-array validation test (`src/gpu_tests/mlx_compat.zig`) checks that bad `freqs` and bad dynamic offsets are refused. It also runs float32 RoPE with valid `freqs`, static and per-batch dynamic offsets, and checks every element within 1e-5 of an f64 host reference.
- Parity rows in `scripts/abi/cases/rope.tsv` (`mlx_fast_rope` and `mlx_fast_rope_dynamic`; float32, float16 and bfloat16; partial, `freqs`, traditional and transposed forms): `parity.py` compares them bit for bit with stock MLX on the same device.
## Limits

- Runtime checks in `runRopeImpl` (`mlx.zig`): non-float `x` refused; refused on empty storage, `ndim < 2`, `dims <= 0` or `@rem(dims, 2) != 0`, and `dims > D`; `freqs` needs `ndim == 1` and `shape[0] == @divExact(dims, 2)`; a dynamic offset needs `ndim <= 1`, an integer dtype, and 1 or `B` elements. A partial rotary input with a negative last-axis stride is copied to contiguous first. A `float64` `x` goes to `runRopeHostF64`, which refuses a GPU stream and also refuses both or neither of `base` and `freqs`; a `float64` `freqs` is refused on a GPU stream. A non-row-contiguous input that is neither a 3-D strided view nor the 4-D head/sequence transpose is copied to contiguous first.
