# qs_mlx_nax_gemm_fused.metal

Entry-point template for the MLX-order NAX BF16 GEMM with compile-time alignment specialization: `qs_mlx_gemm_fused_nax_impl<T, BM, BN, BK, WM, WN, transpose_a, transpose_b, kAlignM, kAlignN, AccumType>`. The template computes `D[M, N] = A @ B` (NN or NT) with a tile of `BM x BN` and `BK` reduction, tiled over the grid and iterated over K by `gemm_loop` from `qs_mlx_nax_gemm.metal`, which is always prepended to this file when `src/mlx_nax_gemm.zig` builds `FUSED_SOURCE`. It is the MLX `steel_gemm_fused_nax.h` case (`selectKind == .fused`) for BF16 `MathOrder.mlx` matmul and batched matmul on NAX.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  a["A bf16 [M, K] or [N, K] transposed"] --> tile["NAXTile load<br/>kAlignedM / kAlignedN"] 
  b["B bf16 [K, N] or [N, K]"] --> tileb["NAXTile load"]
  tile --> mma["gemm_loop<br/>NAX 16x32x16 MMA"]
  tileb --> mma
  mma --> st["Dtile store or store_safe<br/>f32 to bf16"]
  st --> d["D bf16 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (`buffer(0)`) | T (bfloat) | `[M, K]`; `[K, M]` when `transpose_a` | `lda` |
| `B` (`buffer(1)`) | T (bfloat) | `[N, K]` when `transpose_b`; `[K, N]` otherwise | `ldb` |
| `D` (`buffer(2)`) | T (bfloat) | `[M, N]` | `ldd` |
| `params` (`buffer(3)`) | `constant QsMlxGemmParams*` | 72 bytes | see `qs_mlx_nax_gemm.metal` |

Batched (`tid.z`) offsets are `batch_stride_a`, `batch_stride_b`, `batch_stride_d` from `QsMlxGemmParams`.

## Parts that can be swapped

Not built from the KGDAG, so no slots. The tile list is `metal_units.nax_fused_tiles` in `src/metal_units.zig`: `128x128x512` (wm 4, wn 4), `128x64x512` (4, 2), `64x128x512` (2, 4), `64x128x256` (2, 4) and `64x128x64` (2, 4). Each is instantiated for the 8 combinations of `(transpose_b, kAlignM, kAlignN)` (40 entries, `FUSED_KERNEL_NAMES` in `src/mlx_nax_gemm.zig`).

## Dispatch

- Grid: `(tn * tile, ceil(tm / tile), batch)` where `tm = ceil(M/BM)`, `tn = ceil(N/BN)`, swizzle tile `= 1 << swizzle_log` (`swizzle_log` is 0 when `tm <= 1`; otherwise 2 on Max/Pro, 2 on Ultra when `M <= N` else 0, and 0 on base when `tm <= 3` else 1).
- Threadgroup: `(32, wn, wm)` = 128 to 256 threads (`WM*WN*32`), bounded by `max_total_threads_per_threadgroup(WM * WN * 32)`.
- Threadgroup memory: none (all operands load directly into register fragments with `NAXTile::load`/`load_safe`).
- Template arguments: `T`, `BM`, `BN`, `BK`, `WM`, `WN`, `transpose_a`, `transpose_b`, `kAlignM`, `kAlignN`, `AccumType = float`. Entries are instantiated by `QS_INSTANTIATE_KERNEL` in the generated `nax_gemm_fused_all_msl` source; `kAlignM = (M % BM == 0)`, `kAlignN = (N % BN == 0)`, `gemm_k_iterations_aligned = K / BK`.
- Chips: Metal 4.0 NAX (`supportsNax()`).
- Zig dispatch: `dispatchFusedCoreWithTile` and `dispatchBf16GemmMlxNaxFused` in `src/mlx_nax_gemm.zig`; also `matmulFusedBatched`.

## Exactness

- Math mode: `precise` is the primary mode in `qs_mlx_nax_gemm_fused.metal.unit` (`mlx_stock` for the `mlx_abi` caller).
- K-reduction order matches MLX: `BK` outer steps of `SK = 32` inner NAX MMAs into FP32 `NAXTile<float, TM, TN>`, with the remainder `K % BK` handled in `gemm_loop`'s tail using `load_safe` zero padding. `Dtile.store_safe` limits stores to `sgp_sm x sgp_sn`. 0-ULP parity with stock MLX.

## Tests

- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.

## Limits

- BF16 only. Requires NAX.
- `K` must be a multiple of `BK` for the fast main loop to cover all of `K`; the rest is handled by the tail loop only, and the tail is valid only when `K - iters * BK > 0`. The dispatcher computes `gemm_k_iterations_aligned = K / BK`.
- Unaligned tiles (`kAlignM` or `kAlignN` false) take the `load_safe`/`store_safe` branch.
- `batch > 1` uses `tid.z` with the three batch strides; `params.batch_ndim` is informational.
