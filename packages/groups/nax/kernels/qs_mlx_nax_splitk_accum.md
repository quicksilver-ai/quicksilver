# qs_mlx_nax_splitk_accum.metal

Second-pass reduction for the split-K NAX BF16 GEMM. The one kernel `qs_mlx_gemm_splitk_accum_bf16_f32` sums `k_partitions` FP32 partial outputs and writes one BF16 element per `(row, col)`. It is launched right after `qs_mlx_nax_gemm_splitk` by `src/mlx_nax_gemm.zig`.

## Graph
Stock MLX, kept as it is on purpose.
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
Not built from the KGDAG, so no slots. The struct and the kernel are self-contained in this file (it does not use the `QsMlxSplitKAccumParams` declared in `qs_mlx_nax_gemm.metal`).
## Dispatch
- `dispatchBf16GemmMlxNaxSplitKWithTile` in `src/mlx_nax_gemm.zig` launches it right after the split-K pass: `enc.launchThreads(t, .{ N, M, 1 }, tg)` with `tg = getBlockDims2d(N, M, accum_pso.max_tg_threads)`. `getBlockDims2d` doubles `bx` then `by` while `dim0 >= bx * 2` (or `dim1 >= by * 2`) and the product stays `<= @min(max_threads, 1024)`. One thread computes one output element.
- No threadgroup memory, no function constants. Chips: `metal_std = metal3_2` in `qs_mlx_nax_splitk_accum.metal.unit`; no NAX instructions inside.
## Exactness
- Math mode: `qs_mlx_nax_splitk_accum.metal.unit` lists `modes = precise, mlx_stock`; `bundle` uses `resolvePrimaryMode(caller, PRIMARY_MODE)` (native `precise`, `mlx_abi` `mlx_stock`).
- The sum runs in order `i = 0 .. k_partitions - 1` in float32 starting from `0.0f`, then one `static_cast<bfloat>` (round-to-nearest-even). Matches MLX `steel_gemm_splitk_accum`.
## Tests
- the GPU test in `src/gpu_tests/device_nax.zig` that checks all 81 thin, fused and split-K `qs_mlx_nax_gemm` kernels against a CPU f64 reference; `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.
## Limits
- Threads with `int(gid.x) >= p.ldd || int(gid.y) >= p.M` return without writing (runtime check in the kernel). Writes BF16 only.
- The kernel does not zero the scratch. Between the two passes the dispatcher calls `enc.memoryBarrierBuffers()` when `enc.recorder == null`; under ReplayGraph capture `replay.zig` tracks the buffer RAW edge instead.
