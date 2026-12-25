# qs_mlx_nax_splitk_accum.metal

Second-pass reduction for the split-K NAX BF16 GEMM. The one kernel `qs_mlx_gemm_splitk_accum_bf16_f32` sums `k_partitions` FP32 partial outputs and writes one BF16 element per `(row, col)`. It is launched right after `qs_mlx_nax_gemm_splitk` by `src/mlx_nax_gemm.zig`.

## Graph
A modified copy of the `gemm_splitk_accum` kernel in MLX v0.33.0 `steel/gemm/kernels/steel_gemm_splitk.h`, not stock MLX. The header comment names the changes as "packed QsMlxSplitKAccumParams struct and bounds guard for bf16/f32". Compared with `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h`:
- One `QsMlxSplitKAccumParams` buffer replaces the three `int` buffers `k_partitions`, `partition_stride` and `ldd`, and adds `M`.
- Threads with `gid.x >= ldd` or `gid.y >= M` return. Stock MLX has no bounds check.
- Input is fixed to `float` and output to `bfloat`; the result is `static_cast<bfloat>(out)` instead of `Epilogue::apply(out)`.
```mermaid
flowchart LR
  c["C_split f32 [k_partitions, M, N]"] --> sum["sum partitions 0..k_partitions-1<br/>in f32"]
  sum --> conv["cast to bfloat"]
  conv --> d["D bf16 [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `C_split` (`buffer(0)`) | float | `[k_partitions, M, N]` | Row-major; partition stride `partition_stride = M * N` elements |
| `D` (`buffer(1)`) | bfloat | `[M, N]` | Row-major, `ldd = N` |
| `p` (`buffer(2)`) | `constant QsMlxSplitKAccumParams&` | `k_partitions, partition_stride, ldd, M` (16 bytes; Zig comptime `@sizeOf` check) | Passed by value |
## Parts that can be swapped
Not built from the KGDAG, so no slots. `QsMlxSplitKAccumParams` is a Zig `extern struct` in `packages/groups/nax/qs_nax_gemm_abi.zig`. `SPLITK_ACCUM_MSL` in `packages/groups/nax/root.zig` puts `QS_KERNEL_HEADER` and the generated struct (`SPLITK_ACCUM_MSL_HEADER`) in front of this file. The file itself holds no struct definition (`packages/groups/nax/test/conformance_tests.zig` checks this). The shared header `qs_mlx_nax_gemm.metal` does not get this struct.
## Dispatch
- `dispatchBf16GemmMlxNaxSplitKWithTile` in `src/mlx_nax_gemm.zig` launches it right after the split-K pass: `enc.launchThreads(t, .{ N, M, 1 }, tg)` with `tg = getBlockDims2d(N, M, accum_pso.max_tg_threads)`. `getBlockDims2d` doubles `bx` then `by` while `dim0 >= bx * 2` (or `dim1 >= by * 2`) and the product stays `<= @min(max_threads, 1024)`. One thread computes one output element.
- No threadgroup memory, no function constants. Chips: `metal_std = metal3_2` in `qs_mlx_nax_splitk_accum.metal.unit`; no NAX instructions inside.
## Exactness
- Math mode: `qs_mlx_nax_splitk_accum.metal.unit` lists `modes = precise, mlx_stock`; `bundle` uses `resolvePrimaryMode(caller, PRIMARY_MODE)` (native `precise`, `mlx_abi` `mlx_stock`).
- The sum runs in order `i = 0 .. k_partitions - 1` in float32 starting from `0.0f`, then one `static_cast<bfloat>` (round-to-nearest-even). Stock `gemm_splitk_accum` sums in the same order.
## Tests
- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`: every split-K case (32 tile variants through `dispatchSplitkTileForTest`, two shapes through `bf16GemmMlxNax`) ends with this kernel (2 partitions in the tile variants). Each case runs twice and the outputs must be bit-identical. Each output must be within `2 * gamma_K * sum|x*w|` plus 2 BF16 ULP (relative) of a host reference (`hostRefBf16Gemm`, f32 FMA sums).
## Limits
- Threads with `int(gid.x) >= p.ldd || int(gid.y) >= p.M` return without writing (run-time check in the kernel). Writes BF16 only.
- The kernel does not zero the scratch. Between the two passes the dispatcher calls `enc.memoryBarrierBuffers()` when `enc.recorder == null`; under ReplayGraph capture `replay.zig` tracks the buffer RAW edge instead.
