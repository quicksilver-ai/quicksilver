# nax_bf16_mlx_affine_loaders.qkh.hpp

Three swappable weight loaders for MLX affine quantized weights with group size 64 (`Q4_G64`, `Q8_G64`, `Q2_G64`) for the `weight` slot of `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore` and `NaxBf16MoeCore`. Each reads packed 32-bit words and BF16 per-group scale and bias, dequantizes to BF16 into double-buffered padded threadgroup tiles (`stride = BK + 8`), and hands the tile to the NAX core.

## Graph

Example graph: `nax_bf16_gemm_q4_g64_residual_bf16` in `packages/groups/nax_bf16/src/graphs.zig`, with `MlxAffineQ4G64WeightLoader` in the `weight` slot. `MlxAffineQ8G64WeightLoader` and `MlxAffineQ2G64WeightLoader` fill the same slot in `graph_nax_bf16_gemm_q8_g64_bf16` and `graph_nax_bf16_gemm_q2_g64_bf16`. `MlxAffineQ4G64WeightLoader` also appears in narrow (`narrow_q4_g64_*`) and MoE (`moe_q4_g64_*`) graphs.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_q4_g64_residual_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>MlxAffineQ4G64WeightLoader"]
    kf["k_fold slot<br/>(empty)"]
    core["NaxBf16MatmulCore<br/>NAX BF16, BM 64, BN 64, BK 32"]
    st["store slot<br/>NaxBf16ResidualAddStore"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x_in bf16 [M, K]"] --> act
  wq["w_q u32 [N, K/8]"] --> w
  ws["w_scales bf16 [N, K/64]"] --> w
  wb["w_biases bf16 [N, K/64]"] --> w
  res["residual bf16 [M, N]"] --> st
  st --> y["y_out bf16 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w_q` | uint32 | `[N, K / (32 / bits)]` | Packed LSB-first along K: 8 weights per word at 4 bits, 4 at 8 bits, 16 at 2 bits. |
| `w_scales` | bfloat16 | `[N, K / 64]` | One scale per 64-element group. |
| `w_biases` | bfloat16 | `[N, K / 64]` | One bias per 64-element group. |

Output is a BF16 tile. In MoE graphs the rows are stacked per expert (`[E, N, ...]`), and the core offsets the weight row by `expert * N`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `is_direct_tensor = false`, `uses_tgp_staging = true`, `k_quantum = 64`, `tgp_stride(bk) = bk + 8`, `apply`, `init<BM, BN, BK, NT>`, `fetch`, `store_tgp<BM, BN, BK, SMB_STRIDE, NT>` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, `node_mlx_affine_q4_g64_weight_loader`, `node_mlx_affine_q8_g64_weight_loader`, `node_mlx_affine_q2_g64_weight_loader`) |

## Dispatch

- No own launch: the loader runs inside the core of the graph that selects it; grid, threadgroup and memory are the core's.
- Graph tile: `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2` dense, `BM = 16` narrow, `BM = 32` MoE.
- Threadgroup memory: `2 * BN * tgp_stride(FG) * 2` bytes, `tgp_stride(32) = 40`.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`.
- Zig dispatch: `WeightFormat.mlx_q4_g64`, `.mlx_q8_g64`, `.mlx_q2_g64` in `selectGraph`, `encode` and `encodeMoe` in `packages/groups/nax_bf16/src/dispatch.zig`; kernel symbols `qs_fus__nax_bf16_gemm_q4_g64_bf16`, `_q8_g64_`, `_q2_g64_` and the narrow and MoE variants.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- Dequant is `qs_affine_dequant_f32(q, scale, bias)` (fma of q, float scale, float bias) rounded once to BF16, matching the MLX affine contract `w_bf16 = bfloat(fma(float(q), float(scale), float(bias)))`.
- The GPU test `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16` checks Q4_G64 bit for bit against the production `qs_q4_g64_gemm_nax_bf16` kernel and checks all formats within 1.5 BF16 ULP of an f64 reference. Zero-overhead proofs `metal4-air-nax-bf16-q4-g64`, `metal4-air-nax-bf16-q4-g64-residual`, `metal4-air-nax-bf16-narrow-q4-g64`, `metal4-air-nax-bf16-moe-q4-g64` compare generated and hand-written AIR, with a mutant required to differ.

## Tests

- `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: swappable epilogues (residual, bias, silu) across dense NT and MLX Q4_G64 vs f64 reference` in the same file.
- `nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs` and `nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts` in the same file.
- `quickgroup-nax-bf16: swappable MLX affine Q4/Q8/Q2 weight loaders validate, share ABI, and emit Tile FG=32` in `packages/groups/nax_bf16/src/root.zig`.
- `nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts` in `packages/groups/nax_bf16/src/dispatch.zig`.

## Limits

- Only 2, 4 or 8 bits with group size 64 (`BITS == 2 || BITS == 4 || BITS == 8`); `K` must be a multiple of 64.
- Each thread's weight slice must fit one 64-element group (`ELEMS_PER_THREAD <= group_size`), checked at compile time, as are `(BN * BK) % NT == 0` and divisibility conditions.
- `Q8_G64` and `Q2_G64` exist only for dense `MatmulCore`; `selectGraph` refuses them for narrow and MoE.
- No KV-quantized or per-row-scale MLX layout is handled here.
- Metal 4.0 only.
