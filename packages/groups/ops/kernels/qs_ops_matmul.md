# qs_ops_matmul.qk.hpp

Single-owner deterministic BF16, Q4-G64 and Q2-G64 GEMM and GEMV kernels, moved verbatim from `src/metal/qs_ops.metal`. It has the base NT (`Y = X @ W^T`) and NN (`Y = X @ W`) BF16 GEMMs, their multi-row BM=8 and small-N variants, the N==1 GEMV, the row-invariant affine Q4-G64 and Q2-G64 quantized GEMMs, and the portable tiled NN GEMM for GPUs without NAX. The runtime dispatches them from `src/ops.zig` on the `fast_lossless` / `mlx` native routes; the NAX variants live in the `nax` group.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_matmul<br/>MATMUL_MSL, precise / mlx_stock"] --> nt["qs_bf16_gemm_nt<br/>_bm8, _small_n_bm8"]
  unit --> nn["qs_bf16_gemm_nn<br/>_bm8, _small_n_bm8, _tiled, gemv_n1"]
  unit --> q4["qs_q4_g64_gemm_bf16<br/>_bm4_bf16, _bm8_bf16"]
  unit --> q2["qs_q2_g64_gemm_bm4_bf16<br/>_bm8_bf16"]
  nt --> out["y bf16 [M, N]"]
  nn --> out
  q4 --> out
  q2 --> out
```

`As a KGDAG`: each kernel is a hand-written `GemvCore` or `MatmulCore` shape: activations in the `act` slot, weights in the `weight` slot (a dense loader for BF16, a quantized loader with a `k_fold` scale step for Q4/Q2), and a plain BF16 store hook in `store`. The `nax_bf16` group implements exactly this for its NAX cores; these scalar/simdgroup cores are not composed from the KGDAG and stay standalone entries.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: GemvCore or MatmulCore"]
    act["act slot<br/>dense BF16 activations"]
    pre["act_prepass slot<br/>(empty)"]
    w["weight slot<br/>dense BF16 / affine Q4-G64 / Q2-G64 loader"]
    kf["k_fold slot<br/>(empty; scales read in the loader)"]
    core["GemvCore / MatmulCore<br/>BF16, Q4-G64, Q2-G64"]
    st["store slot<br/>plain BF16 store"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x bf16 [M, K]"] --> act
  wt["w / w_q + scales + biases"] --> w
  st --> y["y bf16 [M, N]"]
```

## Inputs and outputs

| Kernel family | `x` | `w` | `scales`, `biases` | `y` |
|---|---|---|---|---|
| `qs_bf16_gemm_nt*` | bf16 `[M, K]` | bf16 `[N, K]` | - | bf16 `[M, N]` |
| `qs_bf16_gemm_nn*`, `_tiled` | bf16 `[M, K]` | bf16 `[K, N]` | - | bf16 `[M, N]` |
| `qs_bf16_gemv_n1` | bf16 `[M, K]` | bf16 `[K, 1]` | - | bf16 `[M, 1]` |
| `qs_q4_g64_gemm*` | bf16 `[M, K]` | u32 `[N, K/8]` packed Q4 | bf16 `[N, K/64]` each | bf16 `[M, N]` |
| `qs_q2_g64_gemm*` | bf16 `[M, K]` | u32 `[N, K/16]` packed Q2 | bf16 `[N, K/64]` each | bf16 `[M, N]` |

Params: `QsGemmParams {M, N, K, _pad}` at buffer 3 for the BF16 kernels and buffer 5 for the quantized kernels. Zig mirror in `packages/groups/ops/root.zig`; the 13 names are `MATMUL_ENTRIES` there.

## Parts that can be swapped

None inside the file. Fusion weight loaders that mirror the quantized formats live in `packages/groups/nax_bf16/src/graphs.zig` (`node_mlx_affine_q4_g64_weight_loader`, `node_mlx_affine_q2_g64_weight_loader`); the fusion list is in that file.

## Dispatch

| Kernel | Grid (threadgroups) | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_bf16_gemm_nt` | `(M, ceil(N/8), 1)` | `(64, 1, 1)` | none |
| `qs_bf16_gemm_nt_bm8` | `(ceil(M/8), ceil(N/8), 1)` | `(128, 1, 1)` | none |
| `qs_bf16_gemm_nt_small_n_bm8` | `(ceil(M/8), N, 1)` | `(32, 1, 1)` | none |
| `qs_bf16_gemm_nn` | `(M, ceil(N/8), 1)` | `(64, 1, 1)` | none |
| `qs_bf16_gemm_nn_bm8` | `(ceil(M/8), ceil(N/8), 1)` | `(128, 1, 1)` | none |
| `qs_bf16_gemm_nn_small_n_bm8` | `(ceil(M/4), ceil(N/4), 1)` | `(128, 1, 1)` | `sg_red float[4][16]` |
| `qs_bf16_gemv_n1` | `(M, 1, 1)` | `(256, 1, 1)` | `sg_sums float[8]` |
| `qs_q4_g64_gemm_bf16` | `(M, ceil(N/8), 1)` | `(64, 1, 1)` | none |
| `qs_q4_g64_gemm_bm4_bf16` | `(ceil(M/4), ceil(N/4), 1)` | `(32, 1, 1)` | none |
| `qs_q4_g64_gemm_bm8_bf16` | `(ceil(M/8), ceil(N/4), 1)` | `(32, 1, 1)` | none |
| `qs_q2_g64_gemm_bm4_bf16` | `(ceil(M/4), ceil(N/32), 1)` | `(128, 1, 1)` | none |
| `qs_q2_g64_gemm_bm8_bf16` | `(ceil(M/8), ceil(N/16), 1)` | `(128, 1, 1)` | none |
| `qs_bf16_gemm_nn_tiled` | `(ceil(M/32), ceil(N/32), 1)` | `(128, 1, 1)` | `smA`, `smB` float[32][36], 9216 bytes |

- Backends: unit `kg_ops_matmul` declares `backends = metal`, `modes = precise, mlx_stock`, `metal_std = metal3_2`.
- Zig dispatch: `dispatchBf16GemmNtDirect`, `dispatchBf16GemmNnDirect`, `dispatchQ4G64GemmDirect`, `dispatchQ2G64GemmDirect` in `src/ops.zig` (PSO helper `getGroupOpsMatmulFastPso`, bundle from `groupOpsMatmulFastBundle`). Route selection (`bf16GemmNtRoute`, `bf16GemmNnRoute`, `q4G64GemmWithScratch`, `q2G64GemmWithScratch`) picks the NAX route first when the device has NAX.

## Exactness

- Math mode: `groupOpsMatmulFastBundle` uses `resolvePrimaryMode` (`src/backend/math_mode.zig`): native callers compile the unit's primary mode `precise` for both `fast_lossless` and `mlx` orders; `mlx_abi` callers compile `mlx_stock`. The `.unit` sidecar records the Stock MLX kernel whose rounding the BF16 GEMV reproduces (`bf16_allow = * stock_converts gemv_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4_nc0_axpby0`).
- Accumulation is fp32. The BF16 kernels split K across 8 lanes per column, unroll K with `uint4` loads (8 bf16 per lane) when aligned and `(K % 8) == 0`, accumulate with `metal::fma` and reduce with `simd_shuffle_xor(acc, 4/2/1)`, then convert once with `bfloat16_t(acc)`.
- The `bm8` and `bm4` kernels are designed to be row-invariant to the base kernel at 0-ULP across `M = 1..15`: each output row uses the same K split, butterfly order and single BF16 conversion as the base.
- `qs_q4_g64_gemm_*`: per 64-element group `acc = fma(d, ws, fma(s_sum, wb, acc))` with `d = (dp.x + dp.y) + (dp.z + dp.w)` and `s_sum = (xs.x + xs.y) + (xs.z + xs.w)`, after unpacking with `qs_affine_u32_q4_to_f32x4x2`. `qs_q2_g64_gemm_*` unpacks with `qs_affine_u32_q2_to_half4x4` and reduces with `simd_shuffle_xor(acc, 2/1)` (4 lanes per column).
- `qs_bf16_gemm_nn_tiled`: `simdgroup_float8x8` cooperative matrices in fp32, 32x32x32 tiles.

## Tests

- `gpu: bf16GemmNt (DFlash2 conv shape M=12, K=2048, N=512) & determinism`, `gpu: q4G64Gemm (DFlash2 affine Q4-G64) exact parity & strict M=1 vs M=12 0-ULP row invariance`, `gpu: bf16GemmNt & bf16GemmNn BM=8 exact parity & strict M=1 vs M=5 vs M=8 0-ULP row invariance` in `src/gpu_tests/matmul.zig`.
- `gpu: Wave 5 q4G64Gemm DFlash2 shapes (M=4,8 x N=256,512,2048 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism`, `gpu: Wave 5 bf16GemmNt MoE router shapes (M=4,8, N=256, K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism`, `gpu: Wave 6 bf16GemmNn small-N MoE router shapes (M=4,8 x N=256,512 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism`, `gpu: #667 qs_ops_matmul bf16GemmNt bm8, bf16Gemv n1, and non-NAX bf16GemmNn tiled bit-exact + guard tail`, `gpu: op_contract GEMM/QMM strided inputs return InvalidShape without GPU writes and contiguous controls stay bit-exact` in the same file.
- `gpu: L1.4 ext.llm quantLinear parity vs llm_ref (bf16_nt, bf16_nn, q4_g64)` in `src/gpu_tests/llm_ext.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`; `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.
- `ops: every dispatched kernel literal matches quickgroup-ops or quickgroup-nax entries` in `src/ops.zig`.

## Limits

- Each kernel needs its own alignment guard at run time: the vector paths require 16-byte aligned rows (`x_al16`, `w_al16`), otherwise scalar loads are used.
- `qs_q2_g64_gemm_*` and `qs_q4_g64_gemm_*` assume `group_size = 64` and `bits` 2 or 4 are packed as the header states; the NAX paths cover larger tiles and take precedence on NAX devices.
- `qs_bf16_gemv_n1` handles only `N == 1`; used for the MoE shared gate.
- `qs_bf16_gemm_nn_tiled` is the portable fallback when NAX is unavailable; its 8x8 simdgroup matrix path needs Apple7 or later.
- `K` in `qs_bf16_gemm_nn` has no `(K % 8) == 0` requirement (scalar loop); `qs_bf16_gemm_nt` checks `(K & 7) == 0` for the vector path.
- No runtime dispatch of these kernels happens on CUDA/RDNA; the unit declares `metal` only.
