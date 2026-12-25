# nax_bf16_narrow_core.qkh.hpp

A standard BF16 decode GEMM core for small batch sizes on Apple Metal 4.0 NAX matrix units. With `BM = 16` and `WM = 1` all four simdgroups stay active down to `M = 1`, and with `SPLIT_K = 2` two simdgroups split the K loop and reduce the partial results in threadgroup memory inside one launch. The file holds only the core; it reuses the weight loaders and store hooks defined in `nax_bf16_matmul_core.qkh.hpp`, `nax_bf16_epilogues.qkh.hpp` and the other loader files.

## Graph

Built from the KGDAG (`packages/groups/nax_bf16/src/graphs.zig`). All seven `nax_bf16_narrow_*` graphs have math order `fast_lossless` and tag `nax_bf16` in `PHASE1_AOT_MATRIX`, which gives math mode `fast`.

Example graph: `nax_bf16_narrow_q4_g64_bf16` (MLX affine Q4_G64 weights, in-threadgroup split-K = 2).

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
| `act` | `make_tensor(b, m0, k0, m_len, k_len, K)` returning a BF16 tile view (`NaxBf16ActLoader` in `nax_bf16_matmul_core.qkh.hpp` has only this function) | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.act`) |
| `weight` | Direct BF16 NT or TGP-staged quantized loader (`k_quantum`, `tgp_stride`, `init`, `fetch`, `store_tgp`) | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, loader nodes) |
| `k_fold` | Must be identity | Same file |
| `store` | `store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(...)` from f32 accumulators | Same file (`NAX_BF16_MATMUL_SLOT_CONTRACTS.store`, store nodes) |

## Dispatch

- Grid: `planDispatch` returns `.{ ceilDivPos(n, sel.tile.bn), ceilDivPos(m, sel.tile.bm), 1 }`; `narrowLaunchGeometry` in `packages/groups/nax_bf16/src/root.zig` returns `(ceilDiv(n, tile.bn), ceilDiv(m, tile.bm), 1)`. All narrow graphs use `BN = 64, BM = 16, BK = 32, NSG = 4, WM = 1, WN = 2, SPLIT_K = 2`; a `comptime` block in `packages/groups/nax_bf16/src/dispatch.zig` fails the build if a `narrow_bm16` entry drifts from `bm == 16`, `split_k == 2`.
- Threadgroup: `planDispatch` returns `tg = .{ SIMD_WIDTH, sel.tile.nsg, 1 }`, that is `(32, 4, 1)`, 128 threads (two K-slices of two N-slices, `sg_k = sg / WN`, `sg_n = sg % WN`).
- Threadgroup memory (`NaxBf16NarrowDecodeCore::smem_bytes<Binding>()`): direct path `16u` for `SPLIT_K == 1`, else `((SPLIT_K - 1) * BM * BN * 4 + 15) & ~15` = 4,096 bytes; TGP-staged path the larger of `2 * BN * tgp_stride(FG) * 2` and the reduction buffer, rounded up to 16. `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)` (compile time) covers every path.
- Template arguments: `Tile` fields (`BM`, `BN`, `FG`, `NSG`, `WM`, `WN`, `SPLIT_K`, `TRANSPOSE_B`, `ALIGN_M/N/K`); no function constants.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`; `encode` and `compileAndValidatePipeline` return `error.UnsupportedOperation` when `dev.vt.kind != .metal or !dev.info.supportsNax()`.
- Zig dispatch: `planDispatch`, `encode`, `compileAndValidatePipeline` in `packages/groups/nax_bf16/src/dispatch.zig`; `narrowLaunchGeometry` in `packages/groups/nax_bf16/src/root.zig`. Generated entries are `qs_fus__nax_bf16_narrow_*`.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- Accumulation is fp32 in the NAX cooperative tensor; with `SPLIT_K == 2` the second K-slice writes its partial to threadgroup memory and the first slice adds it in fixed order (`acc += red[...]` for `r = 1 .. SPLIT_K - 1`, then `cT[i] = acc`), so the result is deterministic for a given tile.
- The GPU tests below check outputs against f64 references within `0.015 * |ref| + 0.08`. Back-to-back runs are checked bit-identical only for `nax_bf16_narrow_nt_bf16` and `nax_bf16_narrow_q4_g64_bf16` in the narrow test, and for `nax_bf16_narrow_q4_g64_silu_bf16` in the dispatch test. The zero-overhead proof `metal4-air-nax-bf16-narrow-q4-g64` in `packages/groups/nax_bf16/air_proofs.zig` compares generated and hand-written AIR for equality.

## Tests

All in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs`: runs six of the seven narrow graphs (`narrow_nt`, `narrow_nt_residual`, `narrow_q4_g64`, `narrow_q4_g64_silu`, `narrow_fp8_b128`, `narrow_mxfp4`) at `M = 1, 5, 16, 17`. Every output must be within `0.015 * |ref| + 0.08` of an f64 reference. Only `narrow_nt` and `narrow_q4_g64` are run twice and checked bit-identical. Extra cases run `narrow_fp8_b128` with odd K step counts (`K = 160`, `K = 32`) and `narrow_nt` with a K tail (`K = 40`, `K = 19`), under the same bound.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs`: compiles all seven narrow PSOs and checks their thread width, thread limit and static threadgroup memory (4,096 bytes direct, 10,240 TGP-staged). Through `encode(.narrow_bm16, ...)` it runs `narrow_q4_g64_silu` twice (outputs bit-identical) and `narrow_fp8_b128`, both within `0.015 * |ref| + 0.08` of an f64 reference.
- `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE`: runs `narrow_mxfp4_split` with u8 and u32 nibbles and requires both to equal `narrow_mxfp4` bit for bit, including `e8m0` values 0, 127, 254 and 255. This is the only GPU run of the seventh graph.
- `gpu: #922 PR 4 NaxBf16SiluStore interior tile on unaligned shape matches edge tile and MLX bf16 silu bit-for-bit`: runs `narrow_q4_g64_silu` with `M = 17`; the interior row must equal the edge row and a host model of MLX's BF16 SiLU bit for bit.

## Limits

- Compile-time assertions in `NaxBf16NarrowDecodeCore::run` (`QS_STATIC_ASSERT`): identity `k_fold`, `WM == 1u`, `SPLIT_K == 1u || SPLIT_K == 2u`, `WM * WN * SPLIT_K == NSG`, `(BN % WN) == 0u`, `smem_bytes<Binding>() <= 16384u`; on the TGP-staged path also `TRANSPOSE_B` and `SMB_STRIDE >= BK`.
- Runtime: the core returns if `M <= 0 || N <= 0 || K <= 0` or `m0 >= M || n0 >= N`; the TGP-staged path returns if `(K % (int)WeightLoader::k_quantum) != 0`. `planDispatch` returns `error.InvalidShape` for a zero dimension or `(k % sel.tile.k_quantum) != 0`.
- Narrow graphs exist only for dense NT, MLX affine Q4_G64, FP8 block 128, MXFP4 and split MXFP4; `selectGraph` refuses dense NN, Q8, Q2, FP8 E4M3 per-row and GGUF for `narrow_bm16`.
- Metal 4.0 only.
