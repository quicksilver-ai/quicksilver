# qs_nax_ops.metal

Hand-written Metal 4.0 NAX matrix kernels used by the direct BF16 and affine Q4-G64 GEMM/GEMV operations. The BF16 kernels compute `Y[M, N] = X[M, K] @ W[K, N]` (`qs_bf16_gemm_nn_nax`) or `X[M, K] @ W[N, K]^T` (`qs_bf16_gemm_nt_nax`) with `matmul2d`. The Q4-G64 kernels dequantize packed 4-bit weights with per-group BF16 scale and bias to BF16 in threadgroup memory, then run the same `matmul2d`. The GEMM kernels are chosen on NAX devices for `fast_lossless` only, after the MLX NAX route is not taken (see Dispatch). The QMV pair is the `.qmv_nax` route of `q4G64Mlx`; `dispatchQ4QmvNax` in `src/mlx_nax_qmm.zig` picks `_m8` when `M <= 8`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  x["x bf16 [M, K]"] --> core["matmul2d core<br/>64x64 or 16x16 tile"]
  w["w bf16 [N, K]"] --> core
  core --> y["y bf16 [M, N]"]
```

For the Q4-G64 kernels, the weight step is inside the kernel:

```mermaid
flowchart LR
  x["x bf16 [M, K]"] --> mma["matmul2d NAX"]
  wq["w_q uint32 [N, K/8]"] --> dq["inline affine Q4 dequant<br/>to threadgroup smB"]
  sc["scales bf16 [N, K/64]"] --> dq
  bi["biases bf16 [N, K/64]"] --> dq
  dq --> mma
  mma --> y["y bf16 [M, N]"]
```

As a KGDAG:

```mermaid
flowchart LR
  subgraph G["graph (not defined yet)"]
    act["act slot<br/>dense BF16 loader"] --> mcore["MatmulCore<br/>NAX BF16"]
    pre["act_prepass slot<br/>(empty)"] -.-> mcore
    w["weight slot<br/>affine Q4-G64 loader"] --> mcore
    kf["k_fold slot<br/>(empty)"] -.-> mcore
    mcore --> st["store slot<br/>BF16 store"]
  end
  x["x bf16"] --> act
  wq["w_q, scales, biases"] --> w
  st --> yout["y bf16"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 | `[M, K]` | Row-major, contiguous; all kernels take `device bfloat16_t*` |
| `w` (BF16 NN) | bfloat16 | `[K, N]` | Row-major |
| `w` (BF16 NT) | bfloat16 | `[N, K]` | Row-major |
| `w_q` (Q4-G64) | uint32 | `[N, K/8]` | Packed unsigned 4-bit nibbles, 8 per word |
| `scales`, `biases` (Q4-G64) | bfloat16 | `[N, K/64]` | One per 64-element group |
| `y` | bfloat16 | `[M, N]` | Row-major |

The GEMM kernels take `QsGemmParams` (`M`, `N`, `K`, `swizzle_log`, u32, 16 bytes; Zig mirror `QsGemmParams` in `src/ops.zig`). The QMV kernels take `QsMlxQmvParams` (`M`, `N`, `K`, `vecs_per_tg`; Zig mirror in `src/mlx_nax_qmm.zig`).

## Parts that can be swapped

Not built from the KGDAG, so there are no slots. The weight format is fixed per kernel entry point. `src/ops.zig` owns the route lists (`BF16_GEMM_NT_ALL_KERNELS`, `BF16_GEMM_NN_ALL_KERNELS`, `Q4_G64_GEMM_ALL_KERNELS`).

## Dispatch

- Grid and threadgroup:
  - `qs_bf16_gemm_nt_nax`, `qs_bf16_gemm_nn_nax`, `qs_q4_g64_gemm_nax_bf16`: grid `(ceilDiv(M, 64), ceilDiv(N, 64), 1)`, TG `(128, 1, 1)` (4 simdgroups), 64x64 tile (`dispatchBf16GemmNtDirect`, `dispatchBf16GemmNnDirect`, `dispatchQ4G64GemmDirect`).
  - `qs_q4_g64_gemm_nax_smallm_bf16`: grid `(ceilDiv(M, 16), ceilDiv(N, 16), 1)`, TG `(32, 1, 1)` (1 simdgroup), 16x16x64 tile.
  - `qs_q4_g64_mlx_qmv_nax_bf16`, `qs_q4_g64_mlx_qmv_nax_m8_bf16`: grid `(N / 32, 1, 1)`, TG `(32, 8, 1)` (8 simdgroups), `BN = 32`, `BK = 128`, `WK = 8` (`dispatchQ4QmvNax`).
- Route conditions (run time, `src/ops.zig`, `order != .mlx` only):
  - `qs_bf16_gemm_nt_nax`: `bf16GemmNtRoute` first takes the MLX NAX route when `dev.info.supportsNax() and M >= 16 and N > 1 and mlx_nax_gemm.splitKScratchElemsFor(M, N, K, true) == 0`; otherwise this kernel when `dev.info.supportsNax() and M >= 16 and N >= 32 and K >= 32 and areBf16GemmTensorsPrevalid(x, w_nk, y)` and its PSO compiles.
  - `qs_bf16_gemm_nn_nax`: the same order in `bf16GemmNnRoute`, with `N == 1` routed to `qs_bf16_gemv_n1` first and the condition `dev.info.supportsNax() and M >= 16 and K >= 32 and areBf16GemmTensorsPrevalid(x, w_kn, y)`.
  - `qs_q4_g64_gemm_nax_bf16`: `q4G64GemmRoute` takes the MLX QMM route first when `dev.info.supportsNax() and (M >= 16 or (N >= 512 and K >= 1024))` and scratch is given or not needed; otherwise this kernel when `dev.info.supportsNax() and M >= 16 and N >= 32 and K >= 64 and areQuantGemmTensorsPrevalid(x, w_q, scales, biases, y)`.
  - `qs_q4_g64_gemm_nax_smallm_bf16`: `dev.info.supportsNax() and M >= 2 and M <= 15 and N >= 8192 and K >= 64 and areQuantGemmTensorsPrevalid(x, w_q, scales, biases, y)`.
  - The QMV pair: `selectDispatchPlanDetailsWithMode` in `src/mlx_nax_qmm.zig` returns `.qmv_nax` when `supports_nax and bits == 4 and M >= 4 and M <= 16 and N >= 512 and (N % 32) == 0 and K >= 1024 and (K % 128) == 0 and (x_offset % 16) == 0 and (w_offset % 16) == 0 and (s_offset % 2) == 0`.
- Threadgroup memory: `qs_q4_g64_gemm_nax_bf16` uses `smB[2][64 * SMB_STRIDE]` bf16 with `SMB_STRIDE = 72u`; `_smallm_bf16` uses `smB_u4[2][16 * 9]` uint4; `qs_q4_g64_mlx_qmv_nax_bf16` uses `Ps[(WK - 1) * 16 * BN_STRIDE]` floats with `BN_STRIDE = BN + 1` (7 * 16 * 33); the `_m8` variant `Ps[(WK - 1) * 8 * BN_STRIDE]`. The BF16 GEMM kernels have no threadgroup buffers.
- Function constants: none. `swizzle_log` is a run-time field of `QsGemmParams`, read by `qs_bf16_gemm_nt_nax`, `qs_bf16_gemm_nn_nax` and `qs_q4_g64_gemm_nax_bf16` (`if (p.swizzle_log > 0u)`). The Zig field defaults to `swizzle_log: u32 = 0` and the ops dispatchers build params as `.{ .M = M, .N = N, .K = K }`, so it is always 0.
- Chips: Metal 4.0 NAX matrix units only (`matmul2d`). Every route above requires `dev.info.supportsNax()` before it asks for the PSO.
- Zig dispatch: `bf16GemmNt`, `bf16GemmNn` and `q4G64Gemm` in `src/ops.zig`; the two `qs_q4_g64_mlx_qmv_nax_*` kernels are launched by `dispatchQ4QmvNax` in `src/mlx_nax_qmm.zig`. The ops kernels compile through `naxOpBundle` (`src/ops.zig`), the QMV kernels through `naxOpsBundle` (`src/mlx_nax_qmm.zig`), both from the `qs_nax_ops` unit.

## Exactness

- Math mode: the sidecar `qs_nax_ops.metal.unit` declares `modes = mlx_safe, mlx_stock` with `mlx_safe` primary. `naxOpBundle` and `naxOpsBundle` both call `resolvePrimaryMode`: native callers compile `mlx_safe` for both orders, `mlx_abi` callers `mlx_stock`. The QMV kernels are documented as matching stock MLX `affine_qmv_nax` at 0 ULP.
- Accumulation is FP32 through `matmul2d`, then rounded to BF16. `qs_bf16_gemm_nt_nax` uses `matmul2d_descriptor::mode::multiply` over the whole K in one operation; `qs_bf16_gemm_nn_nax` and the Q4-G64 kernels use `multiply_accumulate`. Fixed K-reduction order; zero float atomics.
- The GEMV kernels add the partial simdgroup sums `sgi = 1..7` in order into simdgroup 0; row-invariant across M.

## Tests

- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.
- `nax_bf16: composable NaxBf16MatmulCore NT and NN parity vs qs_bf16_gemm_nax and f64 reference` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `gpu: #667 quickgroup-nax qs_q4_g64_gemm_nax_smallm_bf16 and qs_q4_g64_mlx_qmv_nax_bf16 vs CPU f64` in `src/gpu_tests/matmul.zig` (listed in `src/gpu_tests_skip_allowlist.txt`).

## Limits

- NAX only; when `dev.info.supportsNax()` is false the routes in `src/ops.zig` pick the non-NAX kernels.
- The Q4-G64 GEMM kernels have no `K` check of their own (`ng64 = K >> 6`). `quantGemmDimsImpl` in `src/ops.zig` refuses `(K_u64 % 64) != 0` with `error.InvalidShape` at run time. Inside the kernels, `w_al16 = ((reinterpret_cast<ulong>(w_q) & 15ul) == 0ul)` picks the vector load path; it is not a refusal.
- The QMV kernels have no shape check of their own; the header comment lists `1 <= M <= 16, N >= 32 (N % 32 == 0), K >= 128 (K % 128 == 0), 16B-aligned x & w_q`. The only check is the `.qmv_nax` plan condition above, which is stricter (`M >= 4`, `N >= 512`, `K >= 1024`).
- `qs_bf16_gemm_nt_nax` and `qs_bf16_gemm_nn_nax` need row-contiguous BF16 inputs: the route checks `areBf16GemmTensorsPrevalid` (dtype bf16, and `op_contract.layoutOf` returns `.row_contiguous` for x, w and y).
- Partial tiles: `m_len = min(64, M - m0)`, `n_len = min(64, N - n0)` bound the tensors, and the store writes an element only when `row < m_len && col < n_len`; a full 64x64 tile stores the whole cooperative tensor.
