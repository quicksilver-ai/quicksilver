# nax_bf16_formats_loaders.qkh.hpp

Five swappable weight loaders that decode quantized weight blocks to BF16 threads-group tiles for the `weight` slot of `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore` and `NaxBf16MoeCore`: per-row FP8 E4M3, GGUF Q4_0, GGUF Q8_0, OCP MXFP4, and a zero-copy split MXFP4 layout. Each keeps the packed format in memory and dequantizes inside the core's K loop into double-buffered padded threadgroup tiles (`stride = BK + 8`), so every graph that uses them reads the original packed buffer.

## Graph

Example graph: `nax_bf16_gemm_mxfp4_bf16` in `packages/groups/nax_bf16/src/graphs.zig`, with `Mxfp4WeightLoader` in the `weight` slot of `NaxBf16MatmulCore`. `Fp8E4m3WeightLoader`, `GgufQ40WeightLoader`, `GgufQ80WeightLoader`, `Mxfp4WeightLoader` and `Mxfp4SplitWeightLoader` fill the same slot in their `graph_*` entries; none is used by a MoE graph except MXFP4 and split MXFP4 (`graph_nax_bf16_moe_mxfp4_*`, `graph_nax_bf16_moe_mxfp4_split_*`).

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

Output of each loader is a BF16 tile. All loaders are TGP-staged (`uses_tgp_staging = true`, `k_quantum = 32`, `tgp_stride(bk) = bk + 8`) and require `BK == 32` and `NT == 2 * BN`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `is_direct_tensor = false`, `uses_tgp_staging = true`, `k_quantum`, `tgp_stride(bk)`, `apply`, `init<BM, BN, BK, NT>`, `fetch`, `store_tgp<BM, BN, BK, SMB_STRIDE, NT>` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, `node_fp8_e4m3_weight_loader`, `node_gguf_q4_0_weight_loader`, `node_gguf_q8_0_weight_loader`, `node_mxfp4_weight_loader`, `node_mxfp4_split_weight_loader`) |

## Dispatch

- No own launch: each loader runs inside the core of the graph that selects it; grid, threadgroup and threadgroup memory are the core's.
- Graph tile: `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2` for dense `MatmulCore`, `BM = 16` for narrow, `BM = 32` for MoE.
- Threadgroup memory: the core's `smem_bytes<Binding>()` with `tgp_stride(32) = 40`; for dense `MatmulCore` that is `2 * 64 * 40 * 2 = 10,240` bytes, under 16,384.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`.
- Zig dispatch: `selectGraph` maps `WeightFormat` (`.fp8_e4m3`, `.gguf_q4_0`, `.gguf_q8_0`, `.mxfp4`, `.mxfp4_split`) to the graph; `encode` and `encodeMoe` in `packages/groups/nax_bf16/src/dispatch.zig` bind the weight buffers.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- Decode math is shared: `qs_fmt_fp8_e4m3_to_f32`, `qs_gguf_q4_0_decode_pair`, `qs_gguf_q8_0_decode_val`, `qs_fmt_e2m1_to_f32` and `qs_fmt_e8m0_to_f32` live in `qs_kernel.h`. Each dequantized value is converted to BF16 once with `qs_f32_to_nbf16` before the NAX multiply.
- `Mxfp4WeightLoader` and `Mxfp4SplitWeightLoader` share `qs_ocp4_store_tgp_bf16`; the GPU test `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE` requires them to agree bit for bit, including `e8m0` values 0, 127, 254 and 255.
- Zero-overhead proofs `metal4-air-nax-bf16-q4-g64`, `metal4-air-nax-bf16-q4-0`, `metal4-air-nax-bf16-fp8-b128`, `metal4-air-nax-bf16-moe-mxfp4`, `metal4-air-nax-bf16-moe-nt-scatter` cover graphs using these loaders or their siblings.

## Tests

- `nax_bf16: swappable format loaders (FP8 E4M3, GGUF Q4_0, GGUF Q8_0, MXFP4 + e8m0=0 FTZ) GPU parity` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE` in the same file.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs` in the same file.
- `quickgroup-nax-bf16: swappable format loader graphs validate Metal-only and derive exact ABI layouts` and `quickgroup-nax-bf16: launchGeometry and embedded kernel hygiene` in `packages/groups/nax_bf16/src/root.zig`.
- `nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts` in `packages/groups/nax_bf16/src/dispatch.zig`.

## Limits

- All loaders require `BK == 32` and `NT == 2 * BN` at compile time and return early if `K % 32 != 0` or `K % k_quantum != 0`.
- Rows past `N` are staged as zero; the split MXFP4 loader reads u8 or 8-byte-aligned u32 nibble rows but not other layouts.
- `Mxfp4WeightLoader` reads 17-byte blocks only; `GgufQ40WeightLoader` and `GgufQ80WeightLoader` read 18- and 34-byte blocks only.
- `Mxfp4SplitWeightLoader` expects one UE8M0 exponent byte per 32 elements and no separate bias.
- Metal 4.0 only.
