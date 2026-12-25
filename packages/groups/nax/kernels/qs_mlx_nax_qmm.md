# qs_mlx_nax_qmm.metal

Exact MLX-order affine quantized matmul kernels for Q4-G64 and Q2-G64 weights with BF16 activations, ported from Apple MLX `quantized.h`, `quantized_nax.h` and `steel/gemm/nax.h`. The file holds the QMV kernels (wide, fast, general, quad), the NAX QMM kernels (staged, TGP fallback, split-K), the INT8-activation Q4 NAX path, its row quantizer, the BF16 split-K accumulator and a contiguous BF16 copy. Used by `qs.mlx_nax_qmm` for `MathOrder.mlx` Q4-G64/Q2-G64 dispatch and through the contract routes of `stock_route.zig`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  w["w_q uint32 [N, K/8 or K/4]"] --> ldr["QuantizedBlockLoader / Staged<br/>dequant affine to threadgroup Ws"]
  sc["scales bf16 [N, K/64]"] --> ldr
  bi["biases bf16 [N, K/64]"] --> ldr
  x["x bf16 [M, K]"] --> mma["NAXTile matmul2d<br/>16x32x16 or 16xBNx32"]
  ldr --> mma
  mma --> out["y bf16 [M, N]<br/>or float32 partials"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat | `[M, K]`, K-major | Row-contiguous, 16B aligned for wide paths |
| `w_q` | uint32 | Q4: `[N, K/8]`; Q2: `[N, K/4]` | Packed low-bit nibbles; 4-bit has 8 per word, 2-bit has 16 per word |
| `scales`, `biases` | bfloat | `[N, K/64]` | One per 64-element group |
| `y` | bfloat or float | `[M, N]` | Row-major; split-K writes `[split_k, M, N]` float32 partials first |
| `xq`, `xs` (INT8 path) | int8 `[M, K]`, float32 `[M, 2*(K/64)]` | | Row-contiguous; INT8 activations and per-group scale plus BF16 hi/lo sum |

`QsMlxQmmParams` holds `K, N, M, k_partition_size, split_k_partition_stride (i64), swizzle_log, tiles_n`. `QsMlxQmvParams` holds `M, N, K, vecs_per_tg`. `QsMlxQmmSplitKAccumParams` holds `k_partitions, ldd, M, _pad, partition_stride (i64)`.

## Parts that can be swapped

Not built from the KGDAG yet, so there are no slots. Entries are fixed C++ templates in this file; `src/mlx_nax_qmm.zig` owns the kernel-name lists (`Q4_*_KERNELS`, `Q2_*_KERNELS`).

## Dispatch

- QMV kernels: QMV wide grid `(ceil(M/nv), ceil(N/8), 1)` TG 64; fast/general grid `(M, ceil(N/8), 1)` TG 64; quad grid `(M, ceil(N/64), 1)` TG 32 (quadgroup).
- NAX QMM staged: grid `(N/64, ceil(M/64), 1)` TG 128, threadgroup memory `bfloat Ws[2 * 64 * 72]` (about 18 KiB). Split-K staged: grid `(N/64, ceil(M/64), split_k)` TG 128, plus the split-K accumulator launched as threads `(N, M)` with `getBlockDims2d`.
- NAX QMM TGP: grid `(ceil(N/64), ceil(M/bm), 1)` TG `(32, 2, 2)` = 128 threads, threadgroup memory `bfloat Ws[64 * 72]`.
- INT8 NAX path: first `qs_q4_g64_mlx_quantize_rows_bf16` on threads `(ceil((K/8),32)*32, M)`, then `qs_q4_g64_mlx_qmm_t_int_nax[_bm128|_splitk]` grid `(N/64, ceil(M/128 or 64), split_k)` TG 128 or 256.
- Template arguments: `qs_mlx_qmm_t_nax_staged_kernel<bits, SPLITK, OutT>`, `qs_mlx_qmm_t_nax_tgp_kernel<bits, BM, aligned_N>`, `qs_q4_g64_mlx_qmm_t_int_nax_kernel<SPLITK, OutT, BM, WM>`.
- Chips: NAX entries require Metal 4.0 (`__METAL_VERSION__ >= 400`); non-NAX QMV kernels compile on Metal 3.2.
- Zig dispatch: `q4G64Mlx` / `q2G64Mlx` and `dispatchQmvWide`, `dispatchQmvFast`, `dispatchQmvGeneral`, `dispatchQmvQuad`, `dispatchQ4QmvNax`, `dispatchQmmNaxStaged`, `dispatchQmmNaxSplitK`, `dispatchQmmNaxTgp`, `dispatchQ4IntNax` in `src/mlx_nax_qmm.zig`.

## Exactness

- Math mode: `precise` is the primary mode declared in `qs_mlx_nax_qmm.metal.unit` (`mlx_stock` for the `mlx_abi` caller).
- The arithmetic matches stock MLX at 0 ULP: non-FMA dequant `scale * q + bias`, FP32 accumulation through 16x32x16 NAX fragments, and `simd_shuffle_down(4, 2, 1)` or `simd_sum` reduction in the QMV kernels. Split-K sums partitions in a fixed order in `qs_mlx_qmm_splitk_accum_bf16_f32` before rounding to BF16.
- Row-invariant QMV-wide: one instruction stream per output row.

## Tests

- `gpu: #667 quickgroup-nax qs_mlx_nax_qmm all 33 remaining Q4/Q2 kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`.
- `selectDispatchPlan matches MLX quantized.cpp on 80-core M5 Ultra` and `selectDispatchPlan defaults Q4-G64 M>=32 served shapes to BF16 path (int8 off by default)` in `src/mlx_nax_qmm.zig`.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.

## Limits

- Group size is fixed at 64 and bit width at 2 or 4. BF16 only.
- `qs_mlx_qmm_t_nax_staged_kernel` requires `N % 64 == 0`, `K % 64 == 0` and 16B-aligned `x` (otherwise the dispatcher copies `x` with `qs_mlx_bf16_copy` or picks TGP).
- NAX QMM paths need `dev.info.supportsNax()`.
- `DEFAULT_DISPATCH_MODE` is `.bf16`; the INT8-activation path is opt-in (`int8_auto`, `int8_bm64`, `int8_bm128`) and documented as test-only.
