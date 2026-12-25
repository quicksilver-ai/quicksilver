# qs_mlx_nax_gemm_fused.metal

Entry-point template for the MLX-order NAX BF16 GEMM with compile-time alignment specialization: `qs_mlx_gemm_fused_nax_impl<T, BM, BN, BK, WM, WN, transpose_a, transpose_b, kAlignM, kAlignN, AccumType>`. The template computes `D[M, N] = A @ B` (NN or NT) with a tile of `BM x BN` and `BK` reduction, tiled over the grid and iterated over K by `gemm_loop` from `qs_mlx_nax_gemm.metal`, which `buildCollapsedNaxUnit` in `src/metal_units.zig` always prepends to this file (`src/mlx_nax_gemm.zig` reads the result as `FUSED_SOURCE`). It is the MLX `steel_gemm_fused_nax.h` case (`selectKind == .fused`) for BF16 `MathOrder.mlx` matmul and batched matmul on NAX.

## Graph
A modified copy of MLX v0.33.0 `steel_gemm_fused_nax.h`, not stock MLX. The header comment names the change as "compile-time (kAlignM, kAlignN) specialization without dispatch_bool". Compared with `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h`:
- `kAlignM` and `kAlignN` are template arguments, one entry per value. Stock MLX reads function constants and picks the aligned path per simdgroup with `dispatch_bool`.
- There is no `align_K`; the K tail is the run-time check in `gemm_loop` (see `qs_mlx_nax_gemm.metal`).
- There is no `C` source, no `addmm` or `axpby` epilogue, and no broadcast batch (`batch_shape`, `batch_strides`). Batches use only `batch_stride_a/b/d` times `tid.z`.
- The kernel is renamed `qs_mlx_gemm_fused_nax_impl` and takes `QsMlxGemmParams`.
```mermaid
flowchart LR
  a["A bf16 [M, K]"] --> tile["NAXTile load<br/>kAlignedM / kAlignedN"]
  b["B bf16 [K, N] or [N, K]"] --> tileb["NAXTile load"]
  tile --> mma["gemm_loop<br/>NAX 16x32x16 MMA"]
  tileb --> mma
  mma --> st["Dtile store or store_safe<br/>f32 to bf16"]
  st --> d["D bf16 [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (`buffer(0)`) | T (bfloat) | `[M, K]` (every entry has `transpose_a = false`) | `lda` |
| `B` (`buffer(1)`) | T (bfloat) | `[N, K]` when `transpose_b`; `[K, N]` otherwise | `ldb` |
| `D` (`buffer(2)`) | T (bfloat) | `[M, N]` | `ldd` |
| `params` (`buffer(3)`) | `constant QsMlxGemmParams*` | 72 bytes (Zig comptime `@sizeOf` check) | Zig `extern struct` in `packages/groups/nax/qs_nax_gemm_abi.zig`, inserted as MSL into the shared header; `batch_stride_a/b/d` offset by `tid.z` |
## Parts that can be swapped
Not built from the KGDAG, so no slots. The tile list is `metal_units.nax_fused_tiles` in `src/metal_units.zig`: `128x128x512` (wm 4, wn 4), `128x64x512` (4, 2), `64x128x512` (2, 4), `64x128x256` (2, 4) and `64x128x64` (2, 4). `buildCollapsedNaxUnit` instantiates each with `transpose_a = false` for the 8 combinations of `(transpose_b, kAlignM, kAlignN)` (40 entries, `FUSED_KERNEL_NAMES` in `src/mlx_nax_gemm.zig`). `selectFusedTile` picks the tile from the SKU class.
## Dispatch
- `dispatchFusedCoreWithTile`: grid `{ grid_x, grid_y, batch }` with `tm = ceilDiv(M, bm)`, `tn = ceilDiv(N, bn)`, `tile = 1 << swizzle_log`, `grid_x = tn * tile` (`std.math.mul` overflow returns `InvalidShape`), `grid_y = ceilDiv(tm, tile)`. `swizzle_log = if (tm <= 1) 0 else switch (dev_class) { .max_or_pro => 2, .ultra => if (M > N) 0 else 2, .base => if (tm <= 3) 0 else 1 }`.
- Threadgroup `{ 32, wn, wm }`: 256 threads for the `(4, 2)` and `(2, 4)` tiles, 512 for `(4, 4)`; the kernel attribute is `max_total_threads_per_threadgroup(WM * WN * 32)`. No threadgroup memory: operands load into register fragments with `NAXTile::load`/`load_safe`.
- Runtime arguments: `kAlignM = (M % bm) == 0`, `kAlignN = (N % bn) == 0` (picks the entry in `selectFusedSpec`), `gemm_k_iterations_aligned = K / bk`, `batch_ndim = if (batch > 1) 1 else 0`.
- Chips: Metal 4.0 NAX (`metal_std = metal4_0`; `bf16GemmMlxNaxRoute` and `matmulFusedBatchedRoute` need `supportsNax()`). Zig dispatch: `dispatchBf16GemmMlxNaxFused` and `matmulFusedBatched` in `src/mlx_nax_gemm.zig`, both through `dispatchFusedCoreWithTile`.
## Exactness
- Math mode: `qs_mlx_nax_gemm_fused.metal.unit` lists `modes = precise, mlx_stock`; `bundle` uses `resolvePrimaryMode(caller, PRIMARY_MODE)`, so native callers get `precise` and `mlx_abi` gets `mlx_stock`.
- K-reduction order: `BK` outer steps of `SK = 32` inner NAX MMAs into FP32 `NAXTile<float, TM, TN>`, then the `gemm_loop` tail with `load_safe` zero padding. `Dtile.store_safe` limits stores to `short2(sgp_sn, sgp_sm)`. The header claims 0-ULP parity with MLX; the GPU tests below check a bound, not bit equality with MLX.
## Tests
- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`: runs all 40 fused entries through `dispatchFusedTileForTest` (aligned and unaligned M and N, NN and NT, `K = bk + 13`) and two fused shapes through `bf16GemmMlxNax`. Each case runs twice and the outputs must be bit-identical. Each output must be within `2 * gamma_K * sum|x*w|` plus 2 BF16 ULP (relative) of a host reference (`hostRefBf16Gemm`, f32 FMA sums).
- `gpu: op_contract GEMM/QMM strided inputs return InvalidShape without GPU writes and contiguous controls stay bit-exact` in `src/gpu_tests/matmul.zig`: calls `matmulFusedBatched` with `M = 132, N = 40, K = 64` and a padded `ldd > N`. The output must be within `dotFloor` plus 1 BF16 ULP (relative) of an f64 CPU reference.
## Limits
- BF16 only (the `bf16_gemm_mlx_nax_contract` and `buildCollapsedNaxUnit` take only `bfloat16`). No K alignment is needed: the tail runs when `K - gemm_k_iterations_ * BK > 0`.
- Unaligned tiles take `load_safe`/`store_safe`; threadgroups with `tiles_n <= tid_x || tiles_m <= tid_y` return early. The kernel does not read `batch_ndim`.
- `matmulFusedBatchedDims` refuses at runtime `K == 0`, `lda`, `ldb` or `ldd <= 0`, `M`, `N` or `K > maxInt(i32)`, `s.M > 1 and lda_u < s.K`, `b_rows > 1 and ldb_u < b_cols` and `s.M > 1 and ldd_u < s.N`, then runs `checkStridedAccess` on `a`, `b` and `out`.
