# nax_bf16_formats_loaders.qkh.hpp

Five swappable weight loaders that decode quantized weight blocks to BF16 threadgroup tiles for the `weight` slot of `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore` and `NaxBf16MoeCore`: per-row FP8 E4M3, GGUF Q4_0, GGUF Q8_0, OCP MXFP4, and a zero-copy split MXFP4 layout. Each keeps the packed format in memory and dequantizes inside the core's K loop into double-buffered padded threadgroup tiles (`stride = BK + 8`), so every graph that uses them reads the original packed buffer.

## Graph

Built from the KGDAG (`packages/groups/nax_bf16/src/graphs.zig`). Every graph that uses these loaders has math order `fast_lossless` and tag `nax_bf16` in `PHASE1_AOT_MATRIX`, which gives math mode `fast`.

Example graph: `nax_bf16_gemm_mxfp4_bf16`, with `Mxfp4WeightLoader` in the `weight` slot of `NaxBf16MatmulCore`. `Fp8E4m3WeightLoader`, `GgufQ40WeightLoader`, `GgufQ80WeightLoader`, `Mxfp4WeightLoader` and `Mxfp4SplitWeightLoader` fill the same slot in their `graph_*` entries. Only the MXFP4 and split MXFP4 loaders appear in MoE graphs (`graph_nax_bf16_moe_mxfp4_*`, `graph_nax_bf16_moe_mxfp4_split_*`).

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_mxfp4_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>Mxfp4WeightLoader"]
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
  wb["w_blocks u8: 17-byte MXFP4 blocks"] --> w
  st --> y["y_out bf16 [M, N]"]
```

Which cores take them: `NaxBf16MatmulCore` (all five), `NaxBf16NarrowDecodeCore` (FP8 block 128 from another file, MXFP4 and split MXFP4 from this one), `NaxBf16MoeCore` (MXFP4 and split MXFP4). The per-row FP8 E4M3, GGUF Q4_0 and GGUF Q8_0 loaders are used only by dense `MatmulCore` graphs.

## Inputs and outputs

| Loader | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| `Fp8E4m3WeightLoader` | `w_fp8` | uint8 | `[N, K]` | Row-major OCP FP8 E4M3FN. |
| | `w_scales` | float32 | `[N]` | One per weight row. |
| `GgufQ40WeightLoader` | `w_blocks` | uint8 | `[N, K/32]` blocks of 18 bytes | f16 `d` then 16 bytes of split-half nibbles. |
| `GgufQ80WeightLoader` | `w_blocks` | uint8 | `[N, K/32]` blocks of 34 bytes | f16 `d` then 32 signed bytes. |
| `Mxfp4WeightLoader` | `w_blocks` | uint8 | `[N, K/32]` blocks of 17 bytes | 16 bytes interleaved E2M1 pairs then one u8 e8m0 exponent. |
| `Mxfp4SplitWeightLoader` | `w_nibbles` | uint8 or u32 | `[N, K/2]` u8 or `[N, K/8]` u32 | Row-major packed nibbles, 4-bit low first. |
| | `w_scales` | uint8 | `[N, K/32]` | UE8M0 exponent per 32-element group. |

Output of each loader is a BF16 tile. All loaders are TGP-staged (`uses_tgp_staging = true`, `k_quantum = 32u`, `tgp_stride(bk)` returns `bk + 8u`), and each loader's `init` has `QS_STATIC_ASSERT(BK == 32u, ...)` and `QS_STATIC_ASSERT(NT == BN * 2u, ...)`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `is_direct_tensor = false`, `uses_tgp_staging = true`, `k_quantum`, `tgp_stride(bk)`, `init<BM, BN, BK, NT>`, `fetch`, `store_tgp<BM, BN, BK, SMB_STRIDE, NT>` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, `node_fp8_e4m3_weight_loader`, `node_gguf_q4_0_weight_loader`, `node_gguf_q8_0_weight_loader`, `node_mxfp4_weight_loader`, `node_mxfp4_split_weight_loader`) |

## Dispatch

- No own launch: each loader runs inside the core of the graph that selects it; grid, threadgroup and threadgroup memory are the core's.
- Graph tile: `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2` for dense `MatmulCore`, `BM = 16` for narrow, `BM = 32` for MoE.
- Threadgroup memory: the core's `smem_bytes<Binding>()` with `tgp_stride(32) = 40`; for dense `MatmulCore` that is `2 * 64 * 40 * 2 = 10,240` bytes, under 16,384.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`.
- Zig dispatch: `selectGraph` maps `WeightFormat` (`.fp8_e4m3`, `.gguf_q4_0`, `.gguf_q8_0`, `.mxfp4`, `.mxfp4_split`) to the graph; `encode` and `encodeMoe` in `packages/groups/nax_bf16/src/dispatch.zig` bind the weight buffers.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- Decode math is shared: `qs_fmt_fp8_e4m3_to_f32`, `qs_gguf_q4_0_decode_pair`, `qs_gguf_q8_0_decode_val`, `qs_fmt_e2m1_to_f32` and `qs_fmt_e8m0_to_f32` live in `packages/groups/common/include/qs_kernel.h`. Each dequantized value is converted to BF16 once with `qs_f32_to_nbf16` before the NAX multiply.
- `Mxfp4WeightLoader` and `Mxfp4SplitWeightLoader` share `qs_ocp4_store_tgp_bf16`, defined in this file; the GPU test `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE` requires them to agree bit for bit, including `e8m0` values 0, 127, 254 and 255.
- Zero-overhead proofs `metal4-air-nax-bf16-q4-g64`, `metal4-air-nax-bf16-q4-0`, `metal4-air-nax-bf16-fp8-b128`, `metal4-air-nax-bf16-moe-mxfp4`, `metal4-air-nax-bf16-moe-nt-scatter` cover graphs using these loaders or their siblings.

## Tests

All in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: swappable format loaders (FP8 E4M3, GGUF Q4_0, GGUF Q8_0, MXFP4 + e8m0=0 FTZ) GPU parity`: runs `gemm_fp8_e4m3`, `gemm_q4_0`, `gemm_q8_0` and `gemm_mxfp4`. Each output must be within `0.015 * |ref| + 0.006 * sum|x*w| + 1e-3` of an f64 reference with f32-dequantized weights, and within `0.012 * |ref| + 1e-3` of one with BF16-rounded weights. An MXFP4 part runs `e8m0` values 0, 1, 253, 254 and 255 (0 flushes to zero, 255 gives NaN).
- `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE`: `Mxfp4SplitWeightLoader` (u8 and u32 nibbles) must give the same bits as `Mxfp4WeightLoader` in dense, narrow and MoE graphs, including `e8m0` values 0, 127, 254 and 255.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs`: runs dense GGUF Q4_0 and MXFP4 through `encode` and MoE MXFP4 (grouped and scatter) through `encodeMoe`, against f64 references.
- `nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs` runs `narrow_mxfp4`, and `nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts` runs `moe_mxfp4` and `moe_mxfp4_scatter`, each within `0.015 * |ref| + 0.08` of an f64 reference.

## Limits

- Compile time: each loader's `init` asserts `BK == 32u` and `NT == BN * 2u` (`QS_STATIC_ASSERT`).
- The loaders have no `K` check of their own. The core's TGP-staged path returns if `(K % (int)WeightLoader::k_quantum) != 0` (32 here). On the host, `naxBf16Dims` (the `encode` op_contract) returns `error.InvalidShape` when `(k % 32) != 0` for `.fp8_e4m3`, `.gguf_q4_0`, `.gguf_q8_0`, `.mxfp4` and `.mxfp4_split`, and `planDispatch` refuses `(k % sel.tile.k_quantum) != 0`.
- Rows past `N` are staged as zero: `init` sets `s.valid = (global_n < N)`, and invalid rows fetch zero bytes (split MXFP4 also uses `e8m0 = 127u`).
- Block sizes are checked on the host, not in the loaders: `naxBf16Dims` requires `w0` to be `uint8` with `row_bytes = (k / 32) * block_bytes`, where `block_bytes` is 18 for `.gguf_q4_0`, 34 for `.gguf_q8_0` and 17 for `.mxfp4`.
- Split MXFP4: `validateMxfp4SplitNibbles` accepts `.uint8` nibbles (`k / 2` per row) or `.uint32` (`k / 8` per row) and returns `error.InvalidDType` for any other dtype; the scales must be `uint8` `[N, K/32]`. The loader uses 8-byte loads when `(reinterpret_cast<qs_u64>(b.qs__op_w_nibbles) & 7ull) == 0ull`, byte loads otherwise. There is no bias input.
- Metal 4.0 only.
