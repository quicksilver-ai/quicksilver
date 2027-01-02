# ops_matmul_core.qkh.hpp

Single-owner composable KGDAG cores and slot hooks for deterministic BF16, affine Q4-G64, and affine Q2-G64 GEMM and GEMV kernels in `quickgroup-ops`. The runtime dispatches the 13 AOT-generated graphs (`qs_fus__ops_*`) from `packages/quickgroup-ops-host/src/ops.zig` on the `fast_lossless` native routes; the NAX variants live in the `nax` group.

## Graph

Built from the KGDAG (`packages/quickgroup-ops/src/graphs.zig`, `quickgroup-fusion`). Every graph composes `OpsBf16ActLoader` in `.act`, a swappable weight loader in `.weight`, and `OpsBf16MatmulStore` in `.store`.

```mermaid
flowchart LR
  subgraph G["KGDAG: GemvCore / MatmulCore (13 graphs)"]
    act["act slot<br/>OpsBf16ActLoader"]
    pre["act_prepass slot<br/>(empty)"]
    w["weight slot<br/>OpsBf16Nt / OpsBf16Nn /<br/>OpsAffineQ4G64 / OpsAffineQ2G64"]
    kf["k_fold slot<br/>(empty)"]
    core["OpsGemvBaseCore / Bm8Split / SmallN /<br/>GemvN1 / QuantGemvBm4 / Bm8 /<br/>OpsBf16TiledNnMatmulCore"]
    st["store slot<br/>OpsBf16MatmulStore"]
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

| Graph family | `x_in` | `w_in` | `w_q`, `w_scales`, `w_biases` | `y_out` |
|---|---|---|---|---|
| `ops_bf16_gemm_nt*` | bf16 `[M, K]` | bf16 `[N, K]` | - | bf16 `[M, N]` |
| `ops_bf16_gemm_nn*`, `_tiled` | bf16 `[M, K]` | bf16 `[K, N]` | - | bf16 `[M, N]` |
| `ops_bf16_gemv_n1` | bf16 `[M, K]` | bf16 `[K, 1]` | - | bf16 `[M, 1]` |
| `ops_q4_g64_gemm*` | bf16 `[M, K]` | - | u32 `[N, K/8]`, bf16 `[N, K/64]` x2 | bf16 `[M, N]` |
| `ops_q2_g64_gemm*` | bf16 `[M, K]` | - | u32 `[N, K/16]`, bf16 `[N, K/64]` x2 | bf16 `[M, N]` |

Params: derived from `HostParamsType` (`m_dim`, `n_dim`, `k_dim`, 12 bytes, `OpsMatmulParams` in `packages/quickgroup-ops/src/graphs.zig` / `packages/quickgroup-ops-host/src/ops.zig`), bound at buffer 3 for BF16 graphs and buffer 5 for quantized graphs. The 13 entry names (`qs_fus__ops_*`) are `MATMUL_ENTRIES` in `packages/quickgroup-ops/root.zig`.

## Parts that can be swapped

- `.act`: `OpsBf16ActLoader`
- `.weight`: `OpsBf16NtWeightLoader`, `OpsBf16NnWeightLoader`, `OpsAffineQ4G64WeightLoader`, `OpsAffineQ2G64WeightLoader`
- `.store`: `OpsBf16MatmulStore`

## Dispatch

| Graph (`qs_fus__<id>`) | Core | Grid (threadgroups) | Threadgroup | Threadgroup memory |
|---|---|---|---|---|
| `ops_bf16_gemm_nt` | `OpsGemvBaseCore` (`GemvCore`) | `(M, ceil(N/8), 1)` | `(64, 1, 1)` | none |
| `ops_bf16_gemm_nt_bm8` | `OpsGemvBm8SplitCore` (`GemvCore`) | `(ceil(M/8), ceil(N/8), 1)` | `(128, 1, 1)` | none |
| `ops_bf16_gemm_nt_small_n_bm8` | `OpsGemvSmallNtCore` (`GemvCore`) | `(ceil(M/8), N, 1)` | `(32, 1, 1)` | none |
| `ops_bf16_gemm_nn` | `OpsGemvBaseCore` (`GemvCore`) | `(M, ceil(N/8), 1)` | `(64, 1, 1)` | none |
| `ops_bf16_gemm_nn_bm8` | `OpsGemvBm8SplitCore` (`GemvCore`) | `(ceil(M/8), ceil(N/8), 1)` | `(128, 1, 1)` | none |
| `ops_bf16_gemm_nn_small_n_bm8` | `OpsGemvSmallNnCore` (`GemvCore`) | `(ceil(M/4), ceil(N/4), 1)` | `(128, 1, 1)` | `sg_red float[4][16]` (256 B) |
| `ops_bf16_gemv_n1` | `OpsBf16GemvN1Core` (`GemvCore`) | `(M, 1, 1)` | `(256, 1, 1)` | `sg_sums float[8]` |
| `ops_q4_g64_gemm_bf16` | `OpsGemvBaseCore` (`GemvCore`) | `(M, ceil(N/8), 1)` | `(64, 1, 1)` | none |
| `ops_q4_g64_gemm_bm4_bf16` | `OpsQuantGemvBm4Core` (`GemvCore`) | `(ceil(M/4), ceil(N/4), 1)` | `(32, 1, 1)` | none |
| `ops_q4_g64_gemm_bm8_bf16` | `OpsQuantGemvBm8Core` (`GemvCore`) | `(ceil(M/8), ceil(N/4), 1)` | `(32, 1, 1)` | none |
| `ops_q2_g64_gemm_bm4_bf16` | `OpsQuantGemvBm4Core` (`GemvCore`) | `(ceil(M/4), ceil(N/32), 1)` | `(128, 1, 1)` | none |
| `ops_q2_g64_gemm_bm8_bf16` | `OpsQuantGemvBm8Core` (`GemvCore`) | `(ceil(M/8), ceil(N/16), 1)` | `(128, 1, 1)` | none |
| `ops_bf16_gemm_nn_tiled` | `OpsBf16TiledNnMatmulCore` (`GemvCore`) | `(ceil(M/32), ceil(N/32), 1)` | `(128, 1, 1)` | `smA`, `smB` `float[32][36]`, 9216 bytes |

- Backends & AOT: emitted by `qs-fusion-gen --device-msl` into `fusion_metal_units.zig`, Metal 3.2 (`.gemv` / `OpsBf16TiledNnMatmulCore`), precompiled in both `.precise` (primary) and `.mlx_stock` (`rt_jit == 0`).
- Zig dispatch: `dispatchBf16GemmNtDirect`, `dispatchBf16GemmNnDirect`, `dispatchQ4G64GemmDirect`, `dispatchQ2G64GemmDirect` in `packages/quickgroup-ops-host/src/ops.zig` via `groupOpsMatmulFastBundle` -> `metal_units.findFusion`.

## Exactness

- Accumulation is fp32 with identical K-splits, `metal::fma` order, butterfly reductions (`simd_shuffle_xor` 4/2/1 for BF16/Q4, 2/1 for Q2, `simd_sum` for small-N/N1), and single `bfloat(acc)` store as the retired standalone kernels (0-ULP bit-exact).
- `ops_bf16_gemm_nn_tiled` uses `simdgroup_float8x8` cooperative matrices in fp32 over 32x32x32 tiles with +4 bank-conflict padding.

## Tests

- `packages/quickgroup-ops/test/gpu/matmul.zig`: full BF16 NT/NN, BM=8, small-N, N=1, tiled NN, Q4-G64, and Q2-G64 parity & 0-ULP row-invariance suites.
- `packages/quickgroup-catalog/test/gpu/kernels.zig`: precompiled metallib verification across all generated fusion units and modes.
- `packages/quickgroup-ops/test/conformance_tests.zig`: single-owner KGDAG entry presence, and that no standalone matmul file is listed.
- `packages/quickgroup-ops-host/src/ops.zig`: `ops: every dispatched kernel literal matches quickgroup-ops or quickgroup-nax entries`.

## Limits

- Same runtime alignment fallbacks and shape checks (`quantGemmDimsImpl` requiring `(K % 64) == 0`) as before; Metal-only backend.
