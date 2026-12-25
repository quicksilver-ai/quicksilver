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
| `C_split` (`buffer(0)`) | float | `[k_partitions, M, N]` | Row-major; partition stride `partition_stride` elements |
| `D` (`buffer(1)`) | bfloat | `[M, N]` | Row-major, `ldd = N` |
| `p` (`buffer(2)`) | `constant QsMlxSplitKAccumParams&` | `k_partitions, partition_stride, ldd, M` (16 bytes) | Passed by value |

## Parts that can be swapped

Not built from the KGDAG, so no slots. The struct and the kernel are self-contained in this file.

## Dispatch

- Grid and threadgroup: launched with `enc.launchThreads(t, .{ N, M, 1 }, tg)` where `tg = getBlockDims2d(N, M, accum_pso.max_tg_threads)` (a 2D thread block clamped to `max_tg_threads`). One thread computes one output element.
- Threadgroup memory: none.
- Function constants: none.
- Chips: Metal 3.2-compatible (`metal_std = metal3_2` in `qs_mlx_nax_splitk_accum.metal.unit`); no NAX instructions inside.
- Zig dispatch: `dispatchBf16GemmMlxNaxSplitKWithTile` in `src/mlx_nax_gemm.zig` (after the split-K pass and `enc.memoryBarrierBuffers()`).

## Exactness

- Math mode: `precise` is the primary mode in `qs_mlx_nax_splitk_accum.metal.unit` (`mlx_stock` for the `mlx_abi` caller).
- The sum runs in order `i = 0 .. k_partitions - 1` in float32 starting from `0.0f`, then one `static_cast<bfloat>` (round-to-nearest-even). Matches MLX `steel_gemm_splitk_accum`.

## Tests

- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.

## Limits

- Threads past `ldd` or `M` return without writing (the kernel clamps with `gid.x >= ldd || gid.y >= M`), so the grid must be at least `(N, M)`.
- Writes BF16 only; no other output type is instantiated.
- It does not zero or fence the scratch buffer; the caller must insert a barrier between the partial write and this pass.
