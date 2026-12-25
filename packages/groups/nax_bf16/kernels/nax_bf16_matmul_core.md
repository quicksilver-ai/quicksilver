# nax_bf16_matmul_core.qkh.hpp

The Standard BF16 matrix core for Apple Metal 4.0 NAX matrix units. It multiplies a BF16 activation tile by a weight tile in fp32 accumulators and writes the result through a store hook. The file also holds the two dense BF16 loaders and the plain BF16 store hook that the dense graphs use. Every graph of `packages/groups/nax_bf16` with `NaxBf16MatmulCore` includes this file.

## Graph

Example graph: `nax_bf16_gemm_nt_bf16` in `packages/groups/nax_bf16/src/graphs.zig` (`Y[M, N] = X[M, K] @ W[N, K]^T`, `k_fold = null`).

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_nt_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>Bf16DenseWeightLoader"]
    kf["k_fold slot<br/>(empty)"]
    core["NaxBf16MatmulCore<br/>NAX BF16, BM 64, BN 64, BK 32"]
    st["store slot<br/>NaxBf16StoreBf16"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x_in bf16 [M, K]"] --> act
  wt["w_in bf16 [N, K]"] --> w
  st --> y["y_out bf16 [M, N]"]
```

Swap the loader or the store hook for a quantized loader or a fused output; `nax_bf16_gemm_q4_g64_residual_bf16` is one such graph. The other graphs are listed in `packages/groups/nax_bf16/src/graphs.zig` and selected by `SUPPORTED_COMPOSITIONS` in `packages/groups/nax_bf16/src/dispatch.zig`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_in` | bfloat16 | `[M, K]` | Row-major; the loader makes a tile view with `make_tensor`. |
| `w_in` (dense NT) | bfloat16 | `[N, K]` | Row-major; `TRANSPOSE_B == true` reads it as `k_len x n_len` with stride `K`. |
| `w_in` (dense NN) | bfloat16 | `[K, N]` | Row-major; `TRANSPOSE_B == false` reads it with stride `N`. |
| `y_out` | bfloat16 | `[M, N]` | Row-major, written by the store hook. |

`NaxBf16GemmParams` holds `m_dim`, `n_dim`, `k_dim` (u32, 12 bytes) at the params buffer. Quantized loaders add their own buffers and scale types; see their pages.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `act` | `make_tensor(b, m0, k0, m_len, k_len, K)` returning a BF16 tile view, plus `apply` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.act`) |
| `weight` | Direct tensor: `is_direct_tensor = true` and `make_tensor<TRANSPOSE_B>`. Quantized: `uses_tgp_staging = true`, `k_quantum`, `tgp_stride(bk)`, `init`, `fetch`, `store_tgp` filling BF16 threadgroup tiles. | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, the `node_*_weight_loader` nodes) |
| `k_fold` | Must be identity: the core refuses any other `k_fold`. | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.k_fold`) |
| `store` | `apply(v, ctx)` and `store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(...)` from f32 accumulators to the output buffer. | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.store`, the `node_nax_bf16_*_store` nodes) |

## Dispatch

- Grid: for `swz == 0`, `(ceil(N/BN), ceil(M/BM), split_k)`; for `swz > 0`, a flat `1D` grid of `ceil(M/BM) * ceil(N/BN) * split_k` threadgroups swizzled inside the core. All 15 `nax_bf16_gemm_*` (`NaxBf16MatmulCore`) graphs use `swz = 0`, `split_k = 1`, `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2`.
- Threadgroup: `NSG * 32 = 128` threads (4 simdgroups).
- Threadgroup memory: 16 bytes on the direct-tensor path; on the TGP-staged path `2 * BN * tgp_stride(FG) * 2` bytes rounded up to 16, refused above 16,384 bytes.
- Template arguments: `Tile` fields from the graph (`BM`, `BN`, `FG`, `NSG`, `WM`, `WN`, `TRANSPOSE_B`, `ALIGN_M/N/K`, `SWZ`, `COMPTIME_N/K`); no function constants.
- Chips: Apple GPU with Metal 4.0 NAX matrix units. The graph is `METAL_ONLY_BACKEND`; the dispatch refuses devices without NAX.
- Zig dispatch: `planDispatch`, `encode`, `compileAndValidatePipeline` and `validatePsoOccupancy` in `packages/groups/nax_bf16/src/dispatch.zig`; `launchGeometry` in `packages/groups/nax_bf16/src/root.zig`. Generated entries are `qs_fus__nax_bf16_gemm_*`.

## Exactness

- Math mode: the `nax_bf16` tag has no override, so `math_mode.pipelineMathMode` maps `MathOrder.fast_lossless` to `fast` (every matrix entry uses `fast_lossless`).
- Accumulation is fp32 in the NAX cooperative tensor; the store hook converts to BF16 with hardware rounding (`qs_f32_to_nbf16`) or `qs_bf16_from_f32_hw`.
- The GPU tests require NT and NN to match the direct `qs_bf16_gemm_nax` kernels bit for bit (0-ULP); quantized graphs are checked against an f64 reference within a tight BF16 tolerance. The zero-overhead check compares generated and hand-written AIR and must be equal; a planted mutant must differ.

## Tests

- `nax_bf16: composable NaxBf16MatmulCore NT and NN parity vs qs_bf16_gemm_nax and f64 reference` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs` in the same file.
- `nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts` and the grid and occupancy tests in `packages/groups/nax_bf16/src/dispatch.zig`.
- `quickgroup-nax-bf16: launchGeometry and embedded kernel hygiene` in `packages/groups/nax_bf16/src/root.zig`.
- Zero-overhead proofs `metal4-air-nax-bf16-nt`, `metal4-air-nax-bf16-q4-g64`, `metal4-air-nax-bf16-q4-g64-residual` in `packages/groups/nax_bf16/air_proofs.zig`.

## Limits

- `k_fold` must be identity (`k_fold == null`); the core has a compile-time assertion against scale folds.
- A weight loader must set exactly one of `is_direct_tensor` or `uses_tgp_staging`; the TGP-staged path requires `TRANSPOSE_B == true`.
- Compile-time checks require `WM * WN == NSG`, `BM % WM == 0`, `BN % WN == 0`, and static threadgroup memory at most 16,384 bytes.
- Short rows are handled by `make_tensor` and the store hook bounds checks; the TGP-staged path returns early if `K % k_quantum != 0`.
- Metal 4.0 only; there is no fallback path on other backends or without NAX.
