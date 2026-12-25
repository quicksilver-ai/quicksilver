# nax_bf16_fp8_block128_loader.qkh.hpp

A swappable weight loader for OCP FP8 E4M3FN weights with 2-D block scales of 128 x 128, for the `weight` slot of `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore` and `NaxBf16MoeCore`. It reads the FP8 bytes and the f32 block scale for the block containing the current weight tile, dequantizes to BF16 into double-buffered padded threadgroup tiles (`stride = BK + 8`), and hands the tile to the NAX core.

## Graph

Built from the KGDAG (`packages/groups/nax_bf16/src/graphs.zig`). The three graphs that use this loader have math order `fast_lossless` and tag `nax_bf16` in `PHASE1_AOT_MATRIX`, which gives math mode `fast`.

Example graph: `nax_bf16_gemm_fp8_b128_bf16`, with `Fp8Block128Bf16Loader` in the `weight` slot. The same loader fills the `weight` slot of `nax_bf16_narrow_fp8_b128_bf16` and `nax_bf16_moe_fp8_b128_bf16`.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_fp8_b128_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>Fp8Block128Bf16Loader"]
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
  wf["w_fp8 u8 [N, K]"] --> w
  ws["w_scales f32 [ceil(N/128), ceil(K/128)]"] --> w
  st --> y["y_out bf16 [M, N]"]
```

Which cores take it: `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore`, `NaxBf16MoeCore`. In MoE graphs the weights and scales are stacked by expert: `w_fp8 [E, N, K]` and `w_scales [E, ceil(N/128), ceil(K/128)]`; `init` derives the expert index as `(expert_n > 0 && N > expert_n) ? (n0 / expert_n) : 0`, where `expert_n` is `p.qs__op_n_dim`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w_fp8` | uint8 | `[N, K]` (or `[E, N, K]` MoE) | Row-major OCP FP8 E4M3FN values. |
| `w_scales` | float32 | `[ceil(N/128), ceil(K/128)]` (or with leading `E`) | Row-major block scales; block `(n/128, k/128)` scales the 128 x 128 block. |

Output is a BF16 tile. The loader sets `uses_tgp_staging = true`, `k_quantum = 32`, `tgp_stride(bk) = bk + 8`, `block_n = block_k = 128`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `is_direct_tensor = false`, `uses_tgp_staging = true`, `k_quantum`, `tgp_stride(bk)`, `init<BM, BN, BK, NT>`, `fetch`, `store_tgp<BM, BN, BK, SMB_STRIDE, NT>` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, `node_fp8_block128_bf16_loader`) |

## Dispatch

- No own launch: the loader runs inside the core of the graph that selects it; grid, threadgroup and memory are the core's.
- Graph tile: `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2` dense, `BM = 16` narrow, `BM = 32` MoE.
- Threadgroup memory: the core's `smem_bytes<Binding>()` with `tgp_stride(32) = 40`; the dense and narrow PSOs report 10,240 bytes in `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs`.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`.
- Zig dispatch: `WeightFormat.fp8_block128` in `selectGraph`; `encode` and `encodeMoe` in `packages/groups/nax_bf16/src/dispatch.zig`; generated symbols `qs_fus__nax_bf16_gemm_fp8_b128_bf16`, `qs_fus__nax_bf16_narrow_fp8_b128_bf16`, `qs_fus__nax_bf16_moe_fp8_b128_bf16`.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- Each element is `qs_f32_to_nbf16(qs_fmt_fp8_e4m3_to_f32(byte) * block_scale)`: one f32 multiply then one BF16 rounding. The FP8 E4M3 decoder lives in `packages/groups/common/include/qs_kernel.h` and is shared with the per-row FP8 loader.
- The GPU test `nax_bf16: FP8-Block128 (2D 128x128 scales) GPU parity across M>64 non-aligned and multi-block scales` checks each output within `0.015 * |acc| + 0.08` of an f64 reference and requires two runs to be bit-identical. The zero-overhead proof `metal4-air-nax-bf16-fp8-b128` compares generated and hand-written AIR and a mutant must differ.

## Tests

All in `src/gpu_tests/fusion_nax_bf16.zig`. The references are f64 sums over the decoded FP8 weights times the block scale.
- `nax_bf16: FP8-Block128 (2D 128x128 scales) GPU parity across M>64 non-aligned and multi-block scales`: runs `gemm_fp8_b128` twice per shape; the two outputs must be bit-identical and within `0.015 * |acc| + 0.08` of the reference.
- `nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs`: runs `narrow_fp8_b128`, including odd K step counts (`K = 160`, `K = 32`), within `0.015 * |acc| + 0.08`.
- `nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts`: runs `moe_fp8_b128` within `0.015 * |acc| + 0.08`.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs`: runs dense FP8-B128 through `encode` (within `0.012 * |ref| + 1.5e-3` of a reference with BF16-rounded weights) and narrow FP8-B128 (within `0.015 * |acc| + 0.08`).

## Limits

- Compile-time assertions (`QS_STATIC_ASSERT`): `BK == 32u` and `NT == BN * 2u` in `init`, `(SMB_STRIDE & 7u) == 0u` in `store_tgp`.
- Runtime: the core's TGP-staged path returns if `(K % (int)WeightLoader::k_quantum) != 0` (32). On the host, `naxBf16Dims` returns `error.InvalidShape` when `(k % 32) != 0` and checks `w_scales` with `validateBlockScales2D(w1f, ceil(n / 128), ceil(k / 128))` (float32, 2-D or flat 1-D).
- The loader uses one `uint4` load per fetch when `(reinterpret_cast<qs_u64>(b.qs__op_w_fp8) & 15ull) == 0ull` (base pointer only), else 16 byte loads.
- One scale covers each 128 x 128 block; `fetch` reads `w_scales[s.scale_row_off + (step >> 2)]` for K steps of 32, so the scale changes every four steps.
- `selectGraph` accepts `fp8_block128` with no epilogue for dense and narrow graphs and, for MoE, only the plain BF16 store; it refuses `residual_add`, `bias_add`, `silu` and the scatter-add store with this loader.
- Metal 4.0 only.
