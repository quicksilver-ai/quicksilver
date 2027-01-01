# nax_ops_core.qkh.hpp

Single-owner composable Metal 4.0 NAX (Apple Silicon MPP) BF16 and affine Q4-G64 GEMM and QMV KGDAG cores and slot hooks in `quickgroup-nax`. The runtime dispatches the 4 GEMM graphs from `packages/quickgroup-ops-host/src/ops.zig` and the 2 QMV graphs from `packages/quickgroup-ops-host/src/mlx_nax_qmm.zig`.

## Graph

Built from the KGDAG (`packages/quickgroup-nax/src/graphs.zig`, `quickgroup-fusion`). Every graph composes `NaxOpsBf16ActLoader` in `.act`, a swappable weight loader in `.weight`, and `NaxOpsBf16Store` in `.store`.

```mermaid
flowchart LR
  subgraph G["KGDAG: MatmulCore (6 Metal 4.0 NAX graphs)"]
    act["act slot<br/>NaxOpsBf16ActLoader"]
    pre["act_prepass slot<br/>(empty)"]
    w["weight slot<br/>NaxOpsBf16Nt / NaxOpsBf16Nn /<br/>NaxOpsAffineQ4G64"]
    kf["k_fold slot<br/>(empty)"]
    core["NaxOpsGemm64Core /<br/>NaxOpsQ4SmallMCore /<br/>NaxOpsQ4QmvCore"]
    st["store slot<br/>NaxOpsBf16Store"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x_in bf16 [M, K]"] --> act
  wt["w_in or w_q + w_scales + w_biases"] --> w
  st --> y["y_out bf16 [M, N]"]
```

## Inputs and outputs

| Graph (`qs_fus__<id>`) | `x_in` | Weight buffers | `y_out` |
|---|---|---|---|
| `nax_bf16_gemm_nt_nax` | bf16 `[M, K]` | `w_in` bf16 `[N, K]` | bf16 `[M, N]` |
| `nax_bf16_gemm_nn_nax` | bf16 `[M, K]` | `w_in` bf16 `[K, N]` | bf16 `[M, N]` |
| `nax_q4_g64_gemm_nax_bf16`, `_smallm_bf16` | bf16 `[M, K]` | `w_q` u32 `[N, K/8]`, `w_scales`/`w_biases` bf16 `[N, K/64]` | bf16 `[M, N]` |
| `nax_q4_g64_mlx_qmv_nax_bf16`, `_m8_bf16` | bf16 `[M, K]` | `w_q` u32 `[N, K/8]`, `w_scales`/`w_biases` bf16 `[N, K/64]` | bf16 `[M, N]` |

Params: derived from `HostParamsType` (`m_dim`, `n_dim`, `k_dim`, `swizzle_log`, 16 bytes, layout-identical to `QsGemmParams`), bound at buffer 3 for BF16 graphs and buffer 5 for Q4 graphs. The 6 entry names (`qs_fus__nax_*`) are `NAX_OPS_ENTRIES` in `packages/quickgroup-nax/root.zig`.

## Parts that can be swapped

- `.act`: `NaxOpsBf16ActLoader`
- `.weight`: `NaxOpsBf16NtWeightLoader`, `NaxOpsBf16NnWeightLoader`, `NaxOpsAffineQ4G64WeightLoader`
- `.store`: `NaxOpsBf16Store`

## Dispatch

| Graph (`qs_fus__<id>`) | Core | Grid (threadgroups) | Threadgroup | Threadgroup memory |
|---|---|---|---|---|
| `nax_bf16_gemm_nt_nax` | `NaxOpsGemm64Core` | `(ceil(M/64), ceil(N/64), 1)` | `(128, 1, 1)` | 16 B stub (DCE) |
| `nax_bf16_gemm_nn_nax` | `NaxOpsGemm64Core` | `(ceil(M/64), ceil(N/64), 1)` | `(128, 1, 1)` | 16 B stub (DCE) |
| `nax_q4_g64_gemm_nax_bf16` | `NaxOpsGemm64Core` | `(ceil(M/64), ceil(N/64), 1)` | `(128, 1, 1)` | `smB[2][64 * 72]` bf16 (18,432 B) |
| `nax_q4_g64_gemm_nax_smallm_bf16` | `NaxOpsQ4SmallMCore` | `(ceil(M/16), ceil(N/16), 1)` | `(32, 1, 1)` | `smB_u4[2][16 * 9]` uint4 (4,608 B) |
| `nax_q4_g64_mlx_qmv_nax_bf16` | `NaxOpsQ4QmvCore` (`BM=16`) | `(N / 32, 1, 1)` | `(32, 8, 1)` | `Ps[7 * 16 * 33]` float (14,784 B) |
| `nax_q4_g64_mlx_qmv_nax_m8_bf16` | `NaxOpsQ4QmvCore` (`BM=8`) | `(N / 32, 1, 1)` | `(32, 8, 1)` | `Ps[7 * 8 * 33]` float (7,392 B) |

- Backends & AOT: emitted by `qs-fusion-gen --device-msl` into `fusion_metal_units.zig`, Metal 4.0, precompiled in both `.mlx_safe` (primary) and `.mlx_stock` (`rt_jit == 0`).
- Zig dispatch: `naxOpBundle` in `packages/quickgroup-ops-host/src/ops.zig` and `naxOpsBundle` in `packages/quickgroup-ops-host/src/mlx_nax_qmm.zig` via `metal_units.findFusion`.

## Exactness

- Accumulation is FP32 through `matmul2d`, then rounded once to BF16. Fixed K-reduction order; zero float atomics.
- All 6 graphs reproduce the exact `matmul2d_descriptor`, K-loop, double-buffered dequant, and `Ps` cross-simdgroup reduction order of the earlier hand-written NAX ops kernel.

## Tests

- `packages/quickgroup-nax/test/conformance_tests.zig`: single-owner KGDAG entry presence, `NaxOpsGemmParams` ABI pin, and that no standalone NAX ops Metal file is listed.
- `packages/quickgroup-nax-bf16/test/gpu/fusion_nax_bf16.zig`: 0-ULP parity vs `quickgroup-nax-bf16` and f64 reference.
- `packages/quickgroup-ops/test/gpu/matmul.zig`: `qs_q4_g64_gemm_nax_smallm_bf16` and `qs_q4_g64_mlx_qmv_nax_bf16` parity vs CPU f64.
- `packages/quickgroup-catalog/test/gpu/kernels.zig`: precompiled Metal 4.0 metallib verification across all modes.

## Limits

- Metal 4.0 NAX devices only (`dev.info.supportsNax()`). Same shape and alignment guards as before.
