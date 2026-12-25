# qs_mlx_fft.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/fft.metal` (MLX v0.33.0, unmodified). For threadgroup memory sizes 256 to 4096 it instantiates `fft`, `rader_fft`, `bluestein_fft` and both `four_step_fft` steps over `float -> float2`, `float2 -> float` and `float2 -> float2`, plus `generate_bluestein_twiddles`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fft_fftn / rfftn / irfftn"] --> plan["stock_fft.planFft"] --> enc["fftOpAlloc runner (stock_fft.zig)"] --> unit["kg_ops_mlx_fft<br/>Metal 3.2, mlx_stock"] --> v["vendored fft.metal"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in`, `out` | float32 or complex64 (`float2`) | `[..., N, ...]` | Buffers 0, 1; strided along the transform axis. |
| `aux0` (w_q), `aux1` (w_k) | complex64 | twiddle tables | Buffers 2, 3. `n`, `batch_size`, `threads_per_fft` int32, buffers 4 to 6. |

## Parts that can be swapped
Not built from the KGDAG; no slots. Names and function constants: `src/mlx_compat/stock_fft.zig` (`FFT_KERNEL_NAMES`, runner in `fftOpAlloc`).

## Dispatch
- `fftOpAlloc` (`stock_fft.zig`): grid `{batch_size, threadgroup_batch_size, threads_per_fft}`, threadgroup `{1, threadgroup_batch_size, threads_per_fft}`, with `threads_per_fft = (fft_size + elems_per_thread - 1) / elems_per_thread` and `threadgroup_batch_size = max(MIN_THREADGROUP_MEM_SIZE / fft_size, 1)` (raised to `min(MIN_COALESCE_WIDTH, MAX_STOCKHAM_FFT_SIZE / fft_size)` for four-step or strided loads). Threadgroup memory `nextPowerOf2(threadgroup_batch_size * fft_size)`; `std.debug.assert(threadgroup_mem_size <= MAX_STOCKHAM_FFT_SIZE)` checks it in debug builds only.
- Function constants (`fft.h`): `inv_` (0), `is_power_of_2_` (1), `elems_per_thread_` (2), `rader_m_` (3), `radix_*_steps_` (4 to 12), `rader_*_steps_` (13 to 21), `use_bluestein_twiddle_table_` (22), `do_strided_load` (50).
- Unit `kg_ops_mlx_fft`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_fft.zig` (`fftImpl`, then `ndFftOpGpu` or `fftOpAlloc`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on). Stock limits (`stock_fft.zig` constants): `MAX_STOCKHAM_FFT_SIZE = 4096`, `MAX_RADER_FFT_SIZE = 2048`, `MAX_BLUESTEIN_FFT_SIZE = 2048`; `SUPPORTED_RADICES = { 13, 11, 8, 7, 6, 5, 4, 3, 2 }`.

## Tests
- `stock_fft: planFft covers Stockham, Rader, Bluestein, four-step pow2, and multi-upload Bluestein` (`src/tests.zig`). It checks the radix steps, Rader and Bluestein sizes and the four-step choice that become this unit's function constants. This is a host check of the plan; it does not run the kernel.
- A stock-port test in `src/gpu_tests/mlx_compat.zig` runs `mlx_fft_rfftn` on a `float32` `[2, 4099]` input on the GPU, which takes the multi-upload Bluestein path. It checks the output strides, the DC terms of the ortho transform within 1e-2 of a host sum, and an `mlx_fft_irfftn` round trip within 1e-3 of the input. These are tolerance checks, not a bit-for-bit comparison with stock MLX. The other cases in that test do not target this unit.
- No other GPU value test found.

## Limits
Sizes above the limits use auxiliary kernels, not one kernel. No KGDAG core or slots.
