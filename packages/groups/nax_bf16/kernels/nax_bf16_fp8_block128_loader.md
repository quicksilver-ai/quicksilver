# nax_bf16_fp8_block128_loader.qkh.hpp

A swappable weight loader for OCP FP8 E4M3FN weights with 2-D block scales of 128 x 128, for the `weight` slot of `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore` and `NaxBf16MoeCore`. It reads the FP8 bytes and the f32 block scale for the block containing the current weight tile, dequantizes to BF16 into double-buffered padded threadgroup tiles (`stride = BK + 8`), and hands the tile to the NAX core.

## Graph

Example graph: `nax_bf16_gemm_fp8_b128_bf16` in `packages/groups/nax_bf16/src/graphs.zig`, with `Fp8Block128Bf16Loader` in the `weight` slot. The same loader fills the `weight` slot of `nax_bf16_narrow_fp8_b128_bf16` and `nax_bf16_moe_fp8_b128_bf16`.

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

Which cores take it: `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore`, `NaxBf16MoeCore`. In MoE graphs the weights and scales are stacked by expert: `w_fp8 [E, N, K]` and `w_scales [E, ceil(N/128), ceil(K/128)]`; the loader derives the expert index from `n0 / expert_n` where `expert_n` is `params.n_dim`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w_fp8` | uint8 | `[N, K]` (or `[E, N, K]` MoE) | Row-major OCP FP8 E4M3FN values. |
| `w_scales` | float32 | `[ceil(N/128), ceil(K/128)]` (or with leading `E`) | Row-major block scales; block `(n/128, k/128)` scales the 128 x 128 block. |

Output is a BF16 tile. The loader sets `uses_tgp_staging = true`, `k_quantum = 32`, `tgp_stride(bk) = bk + 8`, `block_n = block_k = 128`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `is_direct_tensor = false`, `uses_tgp_staging = true`, `k_quantum`, `tgp_stride(bk)`, `apply`, `init<BM, BN, BK, NT>`, `fetch`, `store_tgp<BM, BN, BK, SMB_STRIDE, NT>` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, `node_fp8_block128_bf16_loader`) |

## Dispatch

- No own launch: the loader runs inside the core of the graph that selects it; grid, threadgroup and memory are the core's.
- Graph tile: `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2` dense, `BM = 16` narrow, `BM = 32` MoE.
- Threadgroup memory: `2 * BN * tgp_stride(FG) * 2` bytes with `tgp_stride(32) = 40`.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`.
- Zig dispatch: `WeightFormat.fp8_block128` in `selectGraph`; `encode` and `encodeMoe` in `packages/groups/nax_bf16/src/dispatch.zig`; generated symbols `qs_fus__nax_bf16_gemm_fp8_b128_bf16`, `qs_fus__nax_bf16_narrow_fp8_b128_bf16`, `qs_fus__nax_bf16_moe_fp8_b128_bf16`.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- Each element is `qs_f32_to_nbf16(qs_fmt_fp8_e4m3_to_f32(byte) * block_scale)`: one f32 multiply then one BF16 rounding. The FP8 E4M3 decoder lives in `qs_kernel.h` and is shared with the per-row FP8 loader.
- The GPU test `nax_bf16: FP8-Block128 (2D 128x128 scales) GPU parity across M>64 non-aligned and multi-block scales` checks the result within 1.5 BF16 ULP of `f64(x * bf16(f32_dequant(w)))`. The zero-overhead proof `metal4-air-nax-bf16-fp8-b128` compares generated and hand-written AIR and a mutant must differ.

## Tests

- `nax_bf16: FP8-Block128 (2D 128x128 scales) GPU parity across M>64 non-aligned and multi-block scales` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs` in the same file.
- `quickgroup-nax-bf16: FP8-Block128, narrow BM=16 decode, and MoE grouped-GEMM graphs validate Metal-only with exact ABI` in `packages/groups/nax_bf16/src/root.zig`.
- `nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts` and `nax_bf16 dispatch: op_contract validates dense, narrow, FP8-B128, and MoE contracts headlessly` in `packages/groups/nax_bf16/src/dispatch.zig`.
- Zero-overhead proof `metal4-air-nax-bf16-fp8-b128` in `packages/groups/nax_bf16/air_proofs.zig`.

## Limits

- Compile-time assertions require `BK == 32`, `NT == 2 * BN`, and `SMB_STRIDE % 8 == 0`; the core returns early if `K % 32 != 0`.
- `w_fp8` must be at least row-contiguous; the loader takes an `uint4` vector load only when the base is 16-byte aligned, else byte loads.
- One scale covers each 128 x 128 block; the loader reads `w_scales[step >> 2]` for step in K blocks of 32, so block scales change every four steps.
- `selectGraph` accepts `fp8_block128` with no epilogue for dense and narrow graphs and, for MoE, only the plain BF16 store; it refuses `residual_add`, `bias_add`, `silu` and the scatter-add store with this loader.
- Metal 4.0 only.
