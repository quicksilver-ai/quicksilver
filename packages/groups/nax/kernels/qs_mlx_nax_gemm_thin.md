# qs_mlx_nax_gemm_thin.metal

Exact MLX-order "thin" NAX BF16 GEMM kernels for narrow or small shapes (`N <= 64`, or `M <= 64` with transposed weights). It is a standalone Metal 4.0 file ported from Apple MLX `steel/gemm/kernels/steel_gemm_thin_nax.h` without the shared tile templates, exposing eight entry points: NN and NT for `sn1` and `sn2`, each in a general form and an aligned form (`ank`: `M >= 32`, `N % (32*sn) == 0`, `K % (64*ks) == 0`). It is the `selectKind == .thin` case of `bf16GemmMlxNax` in `src/mlx_nax_gemm.zig`, reached from `bf16GemmMlxNax` and from the `mlx_nax` route of `bf16GemmNt` and `bf16GemmNn` in `src/ops.zig`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  a["A bf16 [M, K] (or [K, M] for NN)"] --> tA["tA slice(BK, TSM)"]
  b["B bf16 [N, K] (or [K, N] for NN)"] --> tB["tB slice(BK, TSN) or slice(TSN, BK)"]
  tA --> mma["matmul2d 32x(32*sn)x64<br/>KS simdgroups along K"]
  tB --> mma
  mma --> part["threadgroup partials<br/>f32 [(KS-1)*SM*SN*TSM*TSN]"]
  part --> sum["simdgroup k_group 0 sums partials"]
  sum --> d["D bf16 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (`buffer(0)`) | T (bfloat) | `[M, K]`; for NN (`transpose_b = false`) stored as `[K, M]` with stride `lda` | `lda` |
| `B` (`buffer(1)`) | T (bfloat) | `[N, K]` when `transpose_b` (NT), `[K, N]` when NN | `ldb` |
| `D` (`buffer(2)`) | T (bfloat) | `[M, N]` | `ldd` |
| `params` (`buffer(3)`) | `constant QsMlxGemmParams*` | 72 bytes (same struct as `qs_mlx_nax_gemm.metal`) | `gemm_k_iterations_aligned`, `tiles_m`, `tiles_n` |

## Parts that can be swapped

Not built from the KGDAG, so no slots. The eight names are `GEMM_THIN_ENTRIES` in `packages/groups/nax/root.zig` and `THIN_KERNEL_NAMES` in `src/mlx_nax_gemm.zig`.

## Dispatch

- Grid: 1D `(tm * tn, 1, 1)` with `tm = ceil(M / 32)`, `tn = ceil(N / (32 * sn))`.
- Threadgroup: `(32 * sn * ks, 1, 1)` threads with `sn = 1` when `M < 2048` else `2`, and `ks = 4 / sn`; capped by `max_total_threads_per_threadgroup(SM * SN * KS * 32)`.
- Threadgroup memory: `float partials[(KS - 1) * SM * SN * TSM * TSN]`: `TSM = 32`, `TSN = 32` or `64`, so 12 KiB for `sn1` and 8 KiB for `sn2` (static assert limits it to 16 KiB).
- Template arguments: `T`, `UM=2`, `UN=2`, `SM=1`, `SN=1|2`, `KS=4|2`, `transpose_b`, `aligned_nk`; `BK = 64` is fixed. Entry names are instantiated with `QS_INSTANTIATE_KERNEL` at lines 257-264.
- Chips: Metal 4.0 NAX (`supportsNax()`).
- Zig dispatch: `dispatchBf16GemmMlxNaxThin` in `src/mlx_nax_gemm.zig` (reachable from `bf16GemmMlxNax` and `bf16GemmNt`/`bf16GemmNn` routes `.mlx_nax`, `.fast_nax_mlx`).

## Exactness

- Math mode: `precise` is the primary mode in `qs_mlx_nax_gemm_thin.metal.unit` (`mlx_stock` for the `mlx_abi` caller).
- Each `k_group` accumulates its `BK = 64` slices with `mpp::tensor_ops::matmul2d` descriptor `(TSM, TSN, 64)` in `multiply_accumulate` mode, FP32. `KS > 1` writes per-k-group partials to threadgroup memory and `k_group == 0` sums them in order `g = 0 .. KS - 2` in FP32, then one BF16 rounding. Matches MLX `steel_gemm_thin_nax.h`.

## Tests

- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.
- `mlx_nax_gemm: single-owner tile tables derive exact kernel names and template args` in `src/mlx_nax_gemm.zig`.

## Limits

- BF16 only. Requires NAX.
- Edge tiles: when `M >= TSM` and a block would run past the end, `m_off` is moved back to `M - TSM` and the block writes again the same values as its neighbor; the same applies to `n_off` when `N >= TSN`. Blocks entirely past the matrix are inactive. For `M < TSM` or `N < TSN` the dynamic `tD` extents limit stores.
- `gemm_k_iterations_aligned = ceilDiv(ceilDiv(K, 64), ks)` must be set by the caller; `K` not a multiple of 64 is masked with dynamic-extent slices.
