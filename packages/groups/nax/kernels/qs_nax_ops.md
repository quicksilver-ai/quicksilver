# qs_nax_ops.metal

Hand-written Metal 4.0 NAX matrix kernels used by the direct BF16 and affine Q4-G64 GEMM/GEMV operations. The BF16 kernels compute `Y[M, N] = X[M, K] @ W[K, N]` (`qs_bf16_gemm_nn_nax`) or `X[M, K] @ W[N, K]^T` (`qs_bf16_gemm_nt_nax`) with `matmul2d`. The Q4-G64 kernels dequantize packed 4-bit weights with per-group BF16 scale and bias to BF16 in threadgroup memory, then run the same `matmul2d`. Chosen on NAX devices only when the MLX-order NAX route is not taken and M >= 16 (small-M: 2 <= M <= 15, N >= 8192). The QMV pair is the `.qmv_nax` route of `q4G64Mlx`; `_m8` is used when M <= 8 (`src/mlx_nax_qmm.zig:1219`).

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

`QsGemmParams` holds `M`, `N`, `K`, `swizzle_log` (u32, 16 bytes).

## Parts that can be swapped

Not built from the KGDAG, so there are no slots. The weight format is fixed per kernel entry point. `src/ops.zig` owns the route lists (`BF16_GEMM_NT_ALL_KERNELS`, `BF16_GEMM_NN_ALL_KERNELS`, `Q4_G64_GEMM_ALL_KERNELS`).

## Dispatch

- Grid and threadgroup:
  - `qs_bf16_gemm_nt_nax`, `qs_bf16_gemm_nn_nax`, `qs_q4_g64_gemm_nax_bf16`: grid `(ceil(M/64), ceil(N/64), 1)`, TG 128 threads (4 simdgroups), 64x64 tile.
  - `qs_q4_g64_gemm_nax_smallm_bf16`: grid `(ceil(M/16), ceil(N/16), 1)`, TG 32 threads (1 simdgroup), 16x16x64 tile.
  - `qs_q4_g64_mlx_qmv_nax_bf16`, `qs_q4_g64_mlx_qmv_nax_m8_bf16`: grid `(N/32, 1, 1)`, TG 256 threads (8 simdgroups), BN 32, BK 128.
- Threadgroup memory: `qs_q4_g64_gemm_nax_bf16` uses `smB[2][64*72]` bf16; `_smallm_bf16` uses `smB_u4[2][16*9]` uint4; `qs_q4_g64_mlx_qmv_nax_bf16` uses `Ps[7*16*33]` floats; the `_m8` variant `Ps[7*8*33]`. BF16 GEMM kernels have no threadgroup buffers.
- Function constants: none. Read by `qs_bf16_gemm_nt_nax`, `qs_bf16_gemm_nn_nax` and `qs_q4_g64_gemm_nax_bf16`; the other three ignore it. Zig always passes 0 (`src/ops.zig:52`). `swizzle_log` is a runtime parameter in `QsGemmParams`.
- Chips: Metal 4.0 NAX matrix units only (`matmul2d`). Compiled only when `dev.info.supportsNax()`.
- Zig dispatch: `bf16GemmNt`, `bf16GemmNn` and `q4G64Gemm` in `src/ops.zig`; the two `qs_q4_g64_mlx_qmv_nax_*` kernels are launched by `dispatchQ4QmvNax` in `src/mlx_nax_qmm.zig`. The ops kernels compile through `naxOpBundle`, the QMV kernels through `naxOpsBundle` (`mlx_nax_qmm.zig:545`), both in the `qs_nax_ops` unit.

## Exactness

- Math mode: `mlx_safe` is the primary mode declared in `qs_nax_ops.metal.unit` (also `mlx_stock`). The QMV kernels are documented as matching stock MLX `affine_qmv_nax` at 0 ULP.
- Accumulation is FP32 through `matmul2d`, then rounded to BF16. `qs_bf16_gemm_nt_nax` uses `matmul2d_descriptor::mode::multiply` (metal:69) over the whole K in one operation; `qs_bf16_gemm_nn_nax` and the Q4-G64 kernels use `multiply_accumulate`. Fixed K-reduction order; zero float atomics.
- The GEMV kernels add the partial simdgroup sums `sgi = 1..7` in order into simdgroup 0; row-invariant across M.

## Tests

- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.
- `nax_bf16: composable NaxBf16MatmulCore NT and NN parity vs qs_bf16_gemm_nax and f64 reference` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `gpu: #667 quickgroup-nax qs_q4_g64_gemm_nax_smallm_bf16 and qs_q4_g64_mlx_qmv_nax_bf16 vs CPU f64` in `src/gpu_tests/matmul.zig` (listed in `src/gpu_tests_skip_allowlist.txt`).

## Limits

- NAX only; on other devices `src/ops.zig` routes to non-NAX kernels.
- Q4-G64 NT GEMM kernels require `K % 64 == 0` (integer group count) and `w_q` 16-byte alignment for the fast load path. `qs_q4_g64_mlx_qmv_nax_bf16` documents `1 <= M <= 16`, `N % 32 == 0`, `K % 128 == 0`, 16-byte-aligned `x` and `w_q`.
- `qs_bf16_gemm_nt_nax` and `qs_bf16_gemm_nn_nax` assume contiguous row-major inputs; the route function checks `areBf16GemmTensorsPrevalid`.
- No tails are loaded past `M`/`N`; partial tiles write only valid elements via cooperative-tensor indices.
