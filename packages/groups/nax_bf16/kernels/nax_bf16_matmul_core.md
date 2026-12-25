# nax_bf16_matmul_core.qkh.hpp

The standard BF16 matrix core for Apple Metal 4.0 NAX matrix units. It multiplies a BF16 activation tile by a weight tile in fp32 accumulators and writes the result through a store hook. The file also holds the two dense BF16 loaders and the plain BF16 store hook that the dense graphs use. Every graph of `packages/groups/nax_bf16` with `NaxBf16MatmulCore` includes this file.

## Graph

Built from the KGDAG. The graphs are in `packages/groups/nax_bf16/src/graphs.zig`; every entry of `PHASE1_AOT_MATRIX` uses math order `fast_lossless`, backend `metal` and tag `nax_bf16`, which gives math mode `fast`.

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
| `act` | `make_tensor(b, m0, k0, m_len, k_len, K)` returning a BF16 tile view (`NaxBf16ActLoader` has only this function) | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.act`) |
| `weight` | Direct tensor: `is_direct_tensor = true` and `make_tensor<TRANSPOSE_B>`. Quantized: `uses_tgp_staging = true`, `k_quantum`, `tgp_stride(bk)`, `init`, `fetch`, `store_tgp` filling BF16 threadgroup tiles. | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, the `node_*_weight_loader` nodes) |
| `k_fold` | Must be identity: the core refuses any other `k_fold`. | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.k_fold`) |
| `store` | `store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(...)` from f32 accumulators to the output buffer (the store hooks have no other function). | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.store`, the `node_nax_bf16_*_store` nodes) |

## Dispatch

- Grid: `planDispatch` returns `.{ ceilDivPos(n, sel.tile.bn), ceilDivPos(m, sel.tile.bm), 1 }`. `launchGeometry` in `packages/groups/nax_bf16/src/root.zig` returns `(tn, tm, tile.split_k)` for `tile.swz == 0`, and a flat `grid_x = tm * tn * tile.split_k` for `tile.swz > 0`, which the core un-swizzles from `QS_BLOCK_IDX_X()`. All 15 `nax_bf16_gemm_*` (`NaxBf16MatmulCore`) graphs use `swz = 0`, `split_k = 1`, `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2`; a `comptime` block in `packages/groups/nax_bf16/src/dispatch.zig` fails the build if a `SUPPORTED_COMPOSITIONS` entry drifts from that geometry.
- Threadgroup: `planDispatch` returns `tg = .{ SIMD_WIDTH, sel.tile.nsg, 1 }`, that is `(32, 4, 1)`, 128 threads. `launchGeometry` gives `tg_x = tile.nsg * 32`.
- Threadgroup memory: `smem_bytes<Binding>()` is `16u` on the direct-tensor path and `(2u * BN * tgp_stride(FG) * 2u + 15u) & ~15u` on the TGP-staged path. Only the TGP-staged path has `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)` (compile time); `validatePsoOccupancy` returns `error.ThreadgroupSramExceeded` at runtime when the PSO's static threadgroup memory is above `MAX_STATIC_TG_SRAM_BYTES` (16,384).
- Template arguments: `Tile` fields from the graph (`BM`, `BN`, `FG`, `NSG`, `WM`, `WN`, `TRANSPOSE_B`, `ALIGN_M/N/K`, `SWZ`, `COMPTIME_N/K`); no function constants.
- Chips: Apple GPU with Metal 4.0 NAX matrix units. The graph is `METAL_ONLY_BACKEND`; `encode` and `compileAndValidatePipeline` return `error.UnsupportedOperation` when `dev.vt.kind != .metal or !dev.info.supportsNax()`.
- Zig dispatch: `planDispatch`, `encode`, `compileAndValidatePipeline` and `validatePsoOccupancy` in `packages/groups/nax_bf16/src/dispatch.zig`; `launchGeometry` in `packages/groups/nax_bf16/src/root.zig`. Generated entries are `qs_fus__nax_bf16_gemm_*`.

## Exactness

- Math mode: the `nax_bf16` tag has no override, so `math_mode.pipelineMathMode` maps `MathOrder.fast_lossless` to `fast` (every matrix entry uses `fast_lossless`).
- Accumulation is fp32 in the NAX cooperative tensor; the store hook rounds once to BF16 with `qs_f32_to_nbf16`.
- The zero-overhead proofs `metal4-air-nax-bf16-nt`, `metal4-air-nax-bf16-q4-g64` and `metal4-air-nax-bf16-q4-g64-residual` in `packages/groups/nax_bf16/air_proofs.zig` compare generated and hand-written AIR, which must be equal; a planted mutant must differ.

## Tests

All in `src/gpu_tests/fusion_nax_bf16.zig`. Every `nax_bf16_gemm_*` graph runs this core.
- `nax_bf16: composable NaxBf16MatmulCore NT and NN parity vs qs_bf16_gemm_nax and f64 reference`: runs `gemm_nt_bf16` and `gemm_nn_bf16`. Each must equal `qs_bf16_gemm_nt_nax` or `qs_bf16_gemm_nn_nax` (in `packages/groups/nax/kernels/qs_nax_ops.metal`) bit for bit, NT must equal NN, and each output must be within `0.012 * |ref| + 1e-3` of an f64 reference.
- `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16`: Q4_G64 must equal `qs_q4_g64_gemm_nax_bf16` bit for bit; all three formats are checked against f64 references (see `nax_bf16_mlx_affine_loaders.md`).
- `nax_bf16: swappable epilogues (residual, bias, silu) across dense NT and MLX Q4_G64 vs f64 reference`, `nax_bf16: swappable format loaders (FP8 E4M3, GGUF Q4_0, GGUF Q8_0, MXFP4 + e8m0=0 FTZ) GPU parity` and `nax_bf16: FP8-Block128 (2D 128x128 scales) GPU parity across M>64 non-aligned and multi-block scales`: run this core with the other loaders and store hooks (see their pages).
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs`: compiles all 15 matmul PSOs and checks static threadgroup memory (0 bytes direct, 10,240 TGP-staged). Through `encode(.matmul_bm64, ...)` it runs dense NT with bias twice (bit-identical, within `0.012 * |ref| + 1.5e-3` of f64), Q4_G64 with residual (bit-identical to a direct dispatch of the same graph), FP8-B128, GGUF Q4_0 and MXFP4.
- `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE`: `gemm_mxfp4_split` must equal `gemm_mxfp4` bit for bit.
- `gpu: #922 PR 4 NaxBf16SiluStore interior tile on unaligned shape matches edge tile and MLX bf16 silu bit-for-bit`: `gemm_q4_g64_silu` with `M = 65`; the interior row must equal the edge row and a host model of MLX's BF16 SiLU bit for bit.

## Limits

- Compile-time assertions in `NaxBf16MatmulCore::run` (`QS_STATIC_ASSERT`): `IS_IDENTITY_KFOLD` (`k_fold == null`), `WeightLoader::is_direct_tensor != WeightLoader::uses_tgp_staging`, `WM * WN == NSG`, `(BM % WM) == 0u && (BN % WN) == 0u`. The TGP-staged path adds `TRANSPOSE_B`, `smem_bytes<Binding>() <= 16384u` and `SMB_STRIDE >= BK`.
- Runtime: the core returns if `M <= 0 || N <= 0 || K <= 0` or `m0 >= M || n0 >= N`, and the TGP-staged path returns if `(K % (int)WeightLoader::k_quantum) != 0`. `planDispatch` returns `error.InvalidShape` when `m == 0 or n == 0 or k == 0` or `(k % sel.tile.k_quantum) != 0` (the table's `k_quantum` is 1 for dense BF16, 64 for MLX affine G64, 32 for the other formats), and `error.UnsupportedComposition` for `.moe_bm32`.
- Partial tiles: `m_len` and `n_len` are clamped to `M - m0` and `N - n0` unless `ALIGN_M`/`ALIGN_N`, and `k_len` to `K - k0` unless `ALIGN_K`; `make_tensor` and the store hook use those lengths.
- Metal 4.0 only; there is no fallback path on other backends or without NAX.
