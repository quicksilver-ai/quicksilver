# qs_mlx_fft.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/fft.metal` (MLX v0.33.0, unmodified). For threadgroup memory sizes 256 to 4096 it instantiates `fft`, `rader_fft`, `bluestein_fft` and both `four_step_fft` steps over `float -> float2`, `float2 -> float` and `float2 -> float2`, plus `generate_bluestein_twiddles`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fft_fftn / rfftn / irfftn"] --> plan["stock_fft.planFft"] --> enc["ndFftOpGpu runner (stock_fft.zig:2520)"] --> unit["kg_ops_mlx_fft<br/>Metal 3.2, mlx_stock"] --> v["vendored fft.metal"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in`, `out` | float32 or complex64 (`float2`) | `[..., N, ...]` | Buffers 0, 1; strided along the transform axis. |
| `aux0` (w_q), `aux1` (w_k) | complex64 | twiddle tables | Buffers 2, 3. `n`, `batch_size`, `threads_per_fft` int32, buffers 4 to 6. |

## Parts that can be swapped
Not built from the KGDAG; no slots. Names and function constants: `src/mlx_compat/stock_fft.zig` (`FFT_KERNEL_NAMES`, runner at `:2520`).

## Dispatch
- Grid `{batch_size, threadgroup_batch_size, threads_per_fft}`, threadgroup `{1, threadgroup_batch_size, threads_per_fft}` (`stock_fft.zig:2499`); threadgroup memory `nextPowerOf2(threadgroup_batch_size * fft_size)`, at most 4096.
- Function constants (`fft.h:23-50`): `inv_` (0), `is_power_of_2_` (1), `elems_per_thread_` (2), `rader_m_` (3), `radix_*_steps_` (4 to 12), `rader_*_steps_` (13 to 21), `use_bluestein_twiddle_table_` (22), `do_strided_load` (50).
- Unit `kg_ops_mlx_fft`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_fft.zig` (`fftImpl`, runner at `:2520`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on). Stock limits (`stock_fft.zig:42`): Stockham 4096, Rader and Bluestein 2048, radices 13, 11, 8, 7, 6, 5, 4, 3, 2.

## Tests
`stock_fft: planFft covers Stockham, Rader, Bluestein, four-step pow2, and multi-upload Bluestein` (`src/tests.zig:17624`); `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` (`src/gpu_tests/mlx_compat.zig:9362`, item 6). No other GPU value test found.

## Limits
Sizes above the limits use auxiliary kernels, not one kernel. No KGDAG core or slots.
