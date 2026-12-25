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

Params: `QsGemmParams {M, N, K, _pad}` at buffer 3 for the BF16 kernels and buffer 5 for the quantized kernels. The Zig mirror is `QsGemmParams` in `src/ops.zig` (its fourth field is `swizzle_log: u32 = 0`, unused by these kernels); the 13 names are `MATMUL_ENTRIES` in `packages/groups/ops/root.zig`.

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

- Backends: the sidecar `qs_ops_matmul.qk.hpp.unit` declares `id = kg_ops_matmul`, `backends = metal`, `modes = precise, mlx_stock`, `metal_std = metal3_2`.
- Zig dispatch: `dispatchBf16GemmNtDirect`, `dispatchBf16GemmNnDirect`, `dispatchQ4G64GemmDirect`, `dispatchQ2G64GemmDirect` in `src/ops.zig` (PSO helper `getGroupOpsMatmulFastPso`, bundle from `groupOpsMatmulFastBundle`). The grids and threadgroups in the table are the `grid` and `tg` switches in those functions; each returns without encoding when `M == 0 or N == 0`.
- Route selection (run time) is `bf16GemmNtRoute`, `bf16GemmNnRoute`, `q4G64GemmRoute` and `q2G64GemmRoute` in `src/ops.zig`. With `order == .mlx` they pick the stock MLX routes. Otherwise the NAX routes come first when `dev.info.supportsNax()`, then:
  - NT: `M >= 2 and M <= 15 and N <= 1024 and (K % 8) == 0` picks `_small_n_bm8`; `M >= 2 and (K % 8) == 0` picks `_bm8`; else the base kernel.
  - NN: `N == 1` picks `qs_bf16_gemv_n1`; `M >= 16 and N >= 16 and K >= 32` picks `_tiled`; `M >= 2 and M <= 15 and N <= 1024 and (N & 3) == 0 and K >= 128` picks `_small_n_bm8`; `M >= 2 and (K % 8) == 0` picks `_bm8`; else the base kernel.
  - Q4: `M >= 5` picks `_bm8`, `M >= 2` picks `_bm4`, else the base kernel.
  - Q2: `M <= 4` picks `_bm4`, else `_bm8`.

## Exactness

- Math mode: `groupOpsMatmulFastBundle` uses `resolvePrimaryMode` (`src/backend/math_mode.zig`): native callers compile the unit's primary mode `precise` for both `fast_lossless` and `mlx` orders; `mlx_abi` callers compile `mlx_stock`. The `.unit` sidecar records the Stock MLX kernel whose rounding the BF16 GEMV reproduces (`bf16_allow = * stock_converts gemv_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4_nc0_axpby0`).
- Accumulation is fp32. The base NT and NN kernels split K across 8 lanes per column (`lk = lane & 7u`), reduce with `simd_shuffle_xor(acc, 4/2/1)`, then convert once with `bfloat16_t(acc)`. The NT kernels read 8 bf16 per lane with `uint4` loads when `(p.K & 7u) == 0u` and the row is 16-byte aligned; the NN base and `_bm8` kernels use scalar `metal::fma` loads only.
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

- Alignment is a run-time choice inside each kernel, never a refusal; a failed check falls back to scalar loads:
  - `qs_bf16_gemm_nt`: vector path only when `(p.K & 7u) == 0u`, then per row `(reinterpret_cast<ulong>(x_row) & 15ul) == 0ul` and the same test on `w_row`.
  - `_nt_bm8`, `_nt_small_n_bm8`, `qs_q4_g64_gemm_bm4_bf16`, `_bm8_bf16`, `qs_q2_g64_gemm_*`: `x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u)`.
  - `qs_bf16_gemm_nn_small_n_bm8`: `w_al8 = n_full && ((p.N & 3u) == 0u) && ((reinterpret_cast<ulong>(w) & 7ul) == 0ul)`.
  - `qs_bf16_gemv_n1`: `vec8 = ((p.K & 7u) == 0u) && ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) && ((reinterpret_cast<ulong>(w) & 15ul) == 0ul)`.
  - `qs_bf16_gemm_nn` and `_nn_bm8` have no vector path, so `K` needs no multiple of 8.
- Quantized shapes are checked at run time by `quantGemmDimsImpl` (pack factor 8 for Q4, 16 for Q2) in `src/ops.zig`: `K = w_q.shape[1] * pack_factor`, refused with `error.InvalidShape` when `K_u64 == 0 or K_u64 > op_contract.index_limit or (K_u64 % 64) != 0` or when the last dim of `x` is not `K`. The contract asks scales and biases (`.extent = .at_least`) for at least `N * (K / 64)` elements.
- `qs_bf16_gemv_n1` reads only `w[k]`; `bf16GemmNnRoute` sends it only `N == 1`.
- Every route function starts with `if (dev.vt.kind != .metal) return Error.UnsupportedOperation;`, and the unit declares `backends = metal` only.
