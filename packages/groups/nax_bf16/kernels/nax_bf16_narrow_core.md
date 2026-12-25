# nax_bf16_narrow_core.qkh.hpp

A Standard BF16 decode GEMM core for small batch sizes on Apple Metal 4.0 NAX matrix units. With `BM = 16` and `WM = 1` all four simdgroups stay active down to `M = 1`, and with `SPLIT_K = 2` two simdgroups split the K loop and reduce the partial results in threadgroup memory inside one launch. The file holds only the core; it reuses the weight loaders and store hooks defined in `nax_bf16_matmul_core.qkh.hpp`, `nax_bf16_epilogues.qkh.hpp` and the other loader files.

## Graph

Example graph: `nax_bf16_narrow_q4_g64_bf16` in `packages/groups/nax_bf16/src/graphs.zig` (MLX affine Q4_G64 weights, in-threadgroup split-K = 2).

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_narrow_q4_g64_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>MlxAffineQ4G64WeightLoader"]
    kf["k_fold slot<br/>(empty)"]
    core["NaxBf16NarrowDecodeCore<br/>NAX BF16, BM 16, BN 64, BK 32, SPLIT_K 2"]
    st["store slot<br/>NaxBf16StoreBf16"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x_in bf16 [M, K]"] --> act
  wq["w_q u32, w_scales bf16, w_biases bf16"] --> w
  st --> y["y_out bf16 [M, N]"]
```

All seven narrow graphs are listed in `packages/groups/nax_bf16/src/graphs.zig` and in `SUPPORTED_COMPOSITIONS` in `packages/groups/nax_bf16/src/dispatch.zig` (`CoreKind.narrow_bm16`).

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_in` | bfloat16 | `[M, K]` | Row-major; direct loader reads a tile view with `make_tensor`. |
| `w_*` | per loader | `[N, K]` packed or quantized | Direct BF16 NT (`[N, K]`) or TGP-staged quantized loader buffers. |
| `y_out` | bfloat16 | `[M, N]` | Row-major, written by the store hook. |

`NaxBf16GemmParams` holds `m_dim`, `n_dim`, `k_dim` (u32, 12 bytes).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `act` | `make_tensor(b, m0, k0, m_len, k_len, K)` BF16 tile view and `apply` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.act`) |
| `weight` | Direct BF16 NT or TGP-staged quantized loader (`k_quantum`, `tgp_stride`, `init`, `fetch`, `store_tgp`) | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, loader nodes) |
| `k_fold` | Must be identity | Same file |
| `store` | `store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(...)` from f32 accumulators | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.store`, store nodes) |

## Dispatch

- Grid: `(ceil(N / BN), ceil(M / BM), 1)` with `BN = 64, BM = 16, BK = 32, NSG = 4, WM = 1, WN = 2, SPLIT_K = 2`; the K split is inside the threadgroup, so `grid_z = 1`.
- Threadgroup: `NSG * 32 = 128` threads (4 simdgroups: two K-slices of two N-slices).
- Threadgroup memory: `SPLIT_K == 1` direct path uses 16 bytes; `SPLIT_K == 2` reuses the same buffer for reduction, `(SPLIT_K - 1) * BM * BN * 4 = 4,096` bytes; TGP-staged path takes the larger of the double-buffered weight tile and the reduction buffer, rounded to 16 bytes, refused above 16,384 bytes.
- Template arguments: `Tile` fields (`BM`, `BN`, `FG`, `NSG`, `WM`, `WN`, `SPLIT_K`, `TRANSPOSE_B`, `ALIGN_M/N/K`); no function constants.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`; dispatch refuses devices without NAX.
- Zig dispatch: `planDispatch`, `encode`, `compileAndValidatePipeline` in `packages/groups/nax_bf16/src/dispatch.zig`; `narrowLaunchGeometry` in `packages/groups/nax_bf16/src/root.zig`. Generated entries are `qs_fus__nax_bf16_narrow_*`.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- Accumulation is fp32 in the NAX cooperative tensor; with `SPLIT_K == 2` the second K-slice writes its partial to threadgroup memory and the first slice adds it in fixed order (`cT[i] += red[...]`), so the result is deterministic for a given tile.
- The GPU test requires 1.5-BF16-ULP agreement with an f64 reference; the zero-overhead proof `metal4-air-nax-bf16-narrow-q4-g64` compares generated and hand-written AIR for equality.

## Tests

- `nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs` in `src/gpu_tests/fusion_nax_bf16.zig` (the test name says 6 graphs; `SUPPORTED_COMPOSITIONS` lists 7 narrow graphs).
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs` in the same file.
- `nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts`, `nax_bf16 dispatch: planDispatch and planMoeDispatch grid math edge cases and refusals` in `packages/groups/nax_bf16/src/dispatch.zig`.
- `quickgroup-nax-bf16: FP8-Block128, narrow BM=16 decode, and MoE grouped-GEMM graphs validate Metal-only with exact ABI` in `packages/groups/nax_bf16/src/root.zig`.
- Zero-overhead proof `metal4-air-nax-bf16-narrow-q4-g64` in `packages/groups/nax_bf16/air_proofs.zig`.

## Limits

- Compile-time assertions require `WM == 1`, `SPLIT_K` of 1 or 2, `WM * WN * SPLIT_K == NSG`, `BN % WN == 0`, identity `k_fold`, and static threadgroup memory at most 16,384 bytes.
- The TGP-staged path requires `TRANSPOSE_B == true` and `K % k_quantum == 0`.
- Narrow graphs exist only for dense NT, MLX affine Q4_G64, FP8 block 128, MXFP4 and split MXFP4; `selectGraph` refuses dense NN, Q8, Q2, FP8 E4M3 per-row and GGUF for `narrow_bm16`.
- Metal 4.0 only.
