# qs_mlx_nax_qmm.metal

Exact MLX-order affine quantized matmul kernels for Q4-G64 and Q2-G64 weights with BF16 activations. They follow Apple MLX `quantized.h`, `quantized_nax.h` and `steel/gemm/nax.h`. The file holds the QMV kernels (wide, fast, general, quad), the NAX QMM kernels (staged, TGP fallback, split-K), the INT8-activation Q4 NAX path, its row quantizer, the BF16 split-K accumulator and a contiguous BF16 copy. Used by `q4G64MlxWithCaller` and `q2G64MlxWithCaller` in `src/mlx_nax_qmm.zig` (called from `src/ops.zig`) for `MathOrder.mlx` Q4-G64/Q2-G64 dispatch.

## Graph
A modified copy of MLX v0.33.0 `quantized.h`, `quantized_nax.h` and `steel/gemm/nax.h`, not stock MLX. The header comment names the change as "self-contained Q4-G64 and Q2-G64 quantized matmul kernels with Metal 3.2 guards and Qs* params": only group size 64 with 2 or 4 bits, no external includes, no function constants, NAX kernels behind `__METAL_VERSION__ >= 400`, and `Qs*` parameter structs. The structs are Zig `extern struct`s in `packages/groups/nax/qs_nax_qmm_abi.zig`; `QMM_MSL` in `packages/groups/nax/root.zig` inserts their MSL after `using namespace metal;`.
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
| `x` | bfloat | `[M, K]`, K-major | Row-contiguous; staged NAX QMM needs an 8-byte aligned offset, vectorized QMV-wide a 16-byte one |
| `w_q` | uint32 | Q4: `[N, K/8]`; Q2: `[N, K/4]` | Packed low-bit nibbles; 4-bit has 8 per word, 2-bit has 16 per word |
| `scales`, `biases` | bfloat | `[N, K/64]` | One per 64-element group |
| `y` | bfloat or float | `[M, N]` | Row-major; split-K writes `[split_k, M, N]` float32 partials first |
| `xq`, `xs` (INT8 path) | int8 `[M, K]`, float32 `[M, 2*(K/64)]` | | Row-contiguous; INT8 activations and per-group scale plus BF16 hi/lo sum |
## Parts that can be swapped
Not built from the KGDAG yet, so there are no slots. Entries are fixed C++ templates in this file; `src/mlx_nax_qmm.zig` owns the kernel-name lists (`Q4_*_KERNELS`, `Q2_*_KERNELS`). Params: `QsMlxQmmParams` (32 bytes), `QsMlxQmvParams` (16), `QsMlxQmmSplitKAccumParams` (24), each checked by a Zig comptime `@sizeOf`.
## Dispatch
- `selectDispatchPlanDetailsWithMode` picks the plan. When `M >= 8 and M < vector_limit and M * N >= 16384`, or `M >= vector_limit`, and `useQmmNaxSplitKFor` holds (`supports_nax`, `N % 64 == 0`, `K % 64 == 0`, `tiles * 2 <= 256`, `K % 128 == 0`): split-K if `split_k > 1`, else staged, with `copy_x = (x_offset & 7) != 0`. Otherwise, for `M >= vector_limit` and `K % 64 == 0`, staged when `(N % 64) == 0 and (x_offset & 7) == 0`, else TGP. QMV: `K == 64 or K == 128` quad, `M >= 2` wide, `K % 512 == 0` fast, else general.
- QMV (`dispatchQmvWide`, `dispatchQmvFast`, `dispatchQmvGeneral`, `dispatchQmvQuad`): wide grid `(ceilDiv(M, vecs_per_tg), ceilDiv(N, 8), 1)` TG 64, with `vecs_per_tg = if (aligned16) ceilDiv(M, ceilDiv(M, 8)) else 8`; fast and general `(M, ceilDiv(N, 8), 1)` TG 64; quad `(M, ceilDiv(N, 64), 1)` TG 32.
- `dispatchQmmNaxStaged`: grid `(N / 64, ceilDiv(M, 64), 1)` TG 128, `threadgroup bfloat Ws[2 * BN * BK_padded]` = 18 KiB. `dispatchQmmNaxSplitK`: same with `split_k` in z and `k_partition_size = K / split_k`, then a buffer barrier and `qs_mlx_qmm_splitk_accum_bf16_f32` on threads `(N, M)` with `getBlockDims2d`. `split_k` (`qmmNaxKPartitionsFor`) doubles while `split_k < 4`, `tiles * split_k * 2 <= max_tgs` (`max_tgs = @min(256, (6 * cores * @max(K, 2048)) / 2048)`), `K % (split_k * 2 * 64) == 0` and `K / (split_k * 2) >= 256`.
- `dispatchQmmNaxTgp`: `bm = if (M <= 32) 32 else 64`, grid `(ceilDiv(N, 64), ceilDiv(M, bm), 1)`, TG `(32, 2, 2)`, `threadgroup bfloat Ws[BN * BK_padded]` = 9 KiB; `aln1` entries when `N % 64 == 0`.
- `dispatchQ4IntNax`: `qs_q4_g64_mlx_quantize_rows_bf16` on threads `(ceilDiv(K / 8, 32) * 32, M)`, then the INT8 QMM with grid `(N / 64, ceilDiv(M, 128 or 64), split_k)` and TG 256 for `_bm128`, 128 otherwise.
- `qs_mlx_bf16_copy` (when `copy_x`): threads `(M * K, 1, 1)`, TG `@min(count, 256)`; `M * K` must fit `u32` or `InvalidShape`. Chips: unit `metal_std = metal4_0`; NAX entries sit inside `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)`. The `qs_q4_g64_mlx_qmv_nax*` kernels that `dispatchQ4QmvNax` runs are in the `qs_nax_ops` unit, not this file.
## Exactness
- Math mode: `qs_mlx_nax_qmm.metal.unit` lists `modes = precise, mlx_stock`; `bundle` uses `resolvePrimaryMode(caller, metal_units.primaryMode(.qs_mlx_nax_qmm))` (native `precise`, `mlx_abi` `mlx_stock`). Non-FMA dequant `scale * q + bias`, FP32 accumulation through 16x32x16 NAX fragments, `simd_shuffle_down(4, 2, 1)` or `simd_sum` in the QMV kernels. Split-K partitions are summed in a fixed order before one BF16 rounding. The header claims 0-ULP parity with MLX's quantized.cpp (an MLX host file that is not vendored here); the GPU tests below check bounds, not bit equality with MLX.
## Tests
- `gpu: #667 quickgroup-nax qs_mlx_nax_qmm all 33 remaining Q4/Q2 kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`: 31 shapes through `q4G64Mlx` and `q2G64Mlx` (`.mlx`) cover the quad, general, fast and wide QMV kernels, the TGP and staged NAX QMM, split-K with `qs_mlx_bf16_copy` and `qs_mlx_qmm_splitk_accum_bf16_f32`, and the INT8 split-K path. Each case first asserts the plan from `selectDispatchPlanDetailsWithMode`. Each case runs twice and the outputs must be bit-identical. Each output must be within the analytical floor of `hostRefQ4G64` or `hostRefQ2G64` plus 2 BF16 ULP (relative).
- `gpu 36: Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA repeat determinism & accuracy` in `src/gpu_tests/device_nax.zig`, QMM part only: `ops.q4G64GemmWithScratch` with `M = 128, N = 8192, K = 256` under `.mlx` and `.fast_lossless` takes the `mlx_qmm` route (the test comment names the staged plan). The two `.fast_lossless` runs must be bit-identical. All three outputs must be within the `hostRefQ4G64` floor plus 2 BF16 ULP (relative).
## Limits
- Group size 64, bits 2 or 4, BF16 only. `mlxQmmDimsImpl` (runtime contract) refuses `K == 0 or (K % 64) != 0` and `M`, `N` or `K > maxInt(i32)`. When scratch is needed it must exist, have `buffer_id != 0` and a 16-byte aligned offset; `copy_x` without scratch is `InvalidShape`.
- `DEFAULT_DISPATCH_MODE` is `.bf16`; the INT8 path runs only when `mode.int8Enabled()` (`int8_auto`, `int8_bm64`, `int8_bm128`, test-only) and `useQmmIntNaxFor` holds (`bits == 4`, `K % 64`, `N % 64` and `x_offset % 16` all 0, `M >= 32 and 2 * tiles >= 3 * eff_cores`).
