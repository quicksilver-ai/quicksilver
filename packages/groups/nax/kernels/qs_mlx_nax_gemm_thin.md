# qs_mlx_nax_gemm_thin.metal

Exact MLX-order "thin" NAX BF16 GEMM kernels for narrow or small shapes. `selectKind` picks it when `(N <= 64 or (M <= 64 and transpose_b)) and ldb_ok`, with `ldb_ok = transpose_b or (K * N <= maxInt(i32))`. It is a standalone Metal 4.0 file that follows Apple MLX `steel/gemm/kernels/steel_gemm_thin_nax.h`, without the shared tile templates, exposing eight entry points: NN and NT for `sn1` and `sn2`, each in a general form and an aligned form (`ank`). It is the `.thin` route of `bf16GemmMlxNax` in `src/mlx_nax_gemm.zig`, also reached from the `.mlx_nax` and `.fast_nax_mlx` routes of `bf16GemmNt` and `bf16GemmNn` in `src/ops.zig`.

## Graph
A modified copy of MLX v0.33.0 `steel_gemm_thin_nax.h`, not stock MLX. The header comment names the change as "standalone BF16 thin NAX GEMM instantiations for Quicksilver MathOrder.mlx". The file defines its own `QS_STEEL_PRAGMA_UNROLL` and `QS_INSTANTIATE_KERNEL` macros and takes `QsMlxGemmParams`, which `GEMM_THIN_MSL` in `packages/groups/nax/root.zig` inserts after `using namespace metal;` (generated from `packages/groups/nax/qs_nax_gemm_abi.zig`).
```mermaid
flowchart LR
  a["A bf16 [M, K]"] --> tA["tA slice(BK, TSM)"]
  b["B bf16 [N, K] (or [K, N] for NN)"] --> tB["tB slice(BK, TSN) or slice(TSN, BK)"]
  tA --> mma["matmul2d 32x32x64<br/>SN simdgroups along N, KS along K"]
  tB --> mma
  mma --> part["threadgroup partials<br/>f32 [(KS-1)*SM*SN*TSM*TSN]"]
  part --> sum["simdgroup k_group 0 sums partials"]
  sum --> d["D bf16 [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (`buffer(0)`) | T (bfloat) | `[M, K]` for NN and NT (the kernel views it as `extents_t(K, rows)` with `strides_t{1, lda}`; dispatch sets `lda = K`) | `lda` |
| `B` (`buffer(1)`) | T (bfloat) | `[N, K]` when `transpose_b` (NT), `[K, N]` when NN | `ldb` |
| `D` (`buffer(2)`) | T (bfloat) | `[M, N]` | `ldd` |
| `params` (`buffer(3)`) | `constant QsMlxGemmParams*` | 72 bytes (the Zig `extern struct` in `packages/groups/nax/qs_nax_gemm_abi.zig`) | `gemm_k_iterations_aligned`, `tiles_m`, `tiles_n` |
## Parts that can be swapped
Not built from the KGDAG, so no slots. The eight names are `GEMM_THIN_ENTRIES` in `packages/groups/nax/root.zig` and `THIN_KERNEL_NAMES` in `src/mlx_nax_gemm.zig`.
## Dispatch
- `dispatchBf16GemmMlxNaxThin` (`src/mlx_nax_gemm.zig`): `sn = if (M < 2048) 1 else 2`, `ks = 4 / sn`, `aligned_nk = (M >= 32) and ((N % (32 * sn)) == 0) and ((K % (64 * ks)) == 0)`; it returns early when `M == 0 or N == 0`.
- Grid `{ grid_x, 1, 1 }` with `grid_x = tm * tn` (`std.math.mul` overflow returns `InvalidShape`), `tm = ceilDiv(M, 32)`, `tn = ceilDiv(N, 32 * sn)`. Threadgroup `{ 32 * sn * ks, 1, 1 }` = 128 threads; kernel attribute `max_total_threads_per_threadgroup(SM * SN * KS * 32)`.
- Threadgroup memory: `float partials[(KS - 1) * SM * SN * kBlockSize]`, `kBlockSize = TSM * TSN = 32 * 32`: 12 KiB for `sn1`, 8 KiB for `sn2`. A compile-time `static_assert((KS - 1) * SM * SN * kBlockSize <= 4096)` caps it at 16 KB.
- Template arguments: `T, UM, UN, SM, SN, KS, transpose_b, aligned_nk`, instantiated as `bfloat, 2, 2, 1, 1, 4` (`sn1`) or `bfloat, 2, 2, 1, 2, 2` (`sn2`); `TSM = 16 * UM`, `TSN = 16 * UN`, `BK = 64` are `constexpr`.
- Chips: Metal 4.0 NAX (`metal_std = metal4_0`; `bf16GemmMlxNaxRoute` needs `supportsNax()`).
## Exactness
- Math mode: `qs_mlx_nax_gemm_thin.metal.unit` lists `modes = precise, mlx_stock`; `bundle` uses `resolvePrimaryMode(caller, PRIMARY_MODE)` (native `precise`, `mlx_abi` `mlx_stock`).
- Each `k_group` accumulates its `BK = 64` slices with `mpp::tensor_ops::matmul2d` descriptor `(TSM, TSN, 64)` in `multiply_accumulate` mode, FP32. `KS > 1` writes per-k-group partials to threadgroup memory and `k_group == 0` sums them in order `g = 0 .. KS - 2` in FP32, then one BF16 rounding. The header claims 0-ULP parity with MLX; the GPU tests below check bounds, not bit equality with MLX.
## Tests
- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`: eight shapes through `bf16GemmMlxNax` reach all eight thin entries (`sn1` and `sn2`, general and `ank`, NN and NT). Each case runs twice and the outputs must be bit-identical. Each output must be within `2 * gamma_K * sum|x*w|` plus 2 BF16 ULP (relative) of a host reference (`hostRefBf16Gemm`, f32 FMA sums).
- `gpu 36: Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA repeat determinism & accuracy` in `src/gpu_tests/device_nax.zig`, GEMM part only: `ops.bf16GemmNt` with `M = 64, N = 128, K = 256` under `.mlx` and `.fast_lossless` takes the thin route (`qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16`). The two `.fast_lossless` runs must be bit-identical. All three outputs must be within `dotFloor` plus 1 BF16 ULP (relative) of an f64 CPU reference.
- `gpu: op_contract GEMM/QMM strided inputs return InvalidShape without GPU writes and contiguous controls stay bit-exact` in `src/gpu_tests/matmul.zig`: `ops.bf16GemmNn` with `M = 132, N = 40, K = 64` under `.mlx` takes the thin route with several M tiles. The output must be within `dotFloor` plus 1 BF16 ULP (relative) of an f64 CPU reference.
## Limits
- BF16 only (`bf16_gemm_mlx_nax_contract`). Edge tiles: in the kernel, `if (!align_M && m_off + TSM > M && M >= TSM) m_off = M - TSM`, and the same for `n_off` with `N >= TSN` when not `aligned_nk`; the block then writes again the same values as its neighbor. Blocks with `m_off >= M` or `n_off >= N` are inactive. Partial blocks store through the dynamic `tD` extents.
- The dispatcher sets `gemm_k_iterations_aligned = ceilDiv(ceilDiv(K, 64), ks)`. In the general entries a `K` step with `k + BK > K` uses dynamic-extent slices; steps with `k >= K` are skipped.
