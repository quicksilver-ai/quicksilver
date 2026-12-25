# qs_mxfp.metal

Hand-written Metal 3.2 / Metal 4.0 kernels for microscaling floating-point formats (MXFP8, MXFP4, NVFP4), a row-invariant affine 8-bit GEMV, an indexed gather quantized matmul, and widening NT GEMMs. All are original MSL written against `<metal_stdlib>`, `<metal_tensor>` and `<MetalPerformancePrimitives>`; no MLX steel code. The entries are QMV (`qs_mxfp8_qmv`, `qs_mxfp4_qmv`, `qs_nvfp4_qmv`, their `_multi_RM` register-blocked forms, `qs_affine_qmv_row_inv`), gather QMM (`qs_gather_qmm_mxfp4`, `_mxfp8`, `_nvfp4`), a non-NAX fallback widening GEMM (`qs_gemm_nt_widen_fallback`), NAX tiled GEMM (`qs_mxfp8_qmm_nax`, `_128x64_bk64_8sg`, `_64x128`, `qs_mxfp4_qmm_nax`, `qs_nvfp4_qmm_nax`), and NAX widening GEMMs (`qs_gemm_nt_widen`, `_f16`, `_f32`, `_mixed`). Used by `qs.mlx_mxfp`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  x["x dtype [B, M, K]"] --> qmv["QMV 64 threads<br/>2 simdgroups x 4 output columns"]
  w["w u8 packed [B, N, K*4/8]"] --> qmv
  sc["scales e8m0 or e4m3 [B, N, K/gs]"] --> qmv
  gs["gscale f32 (nvfp4)"] --> qmv
  qmv --> y["y same dtype [B, M, N]"]
```

NAX QMM form:

```mermaid
flowchart LR
  x["x bf16 [B, M, K]"] --> mma["matmul2d NAX 64x64x32<br/>4 or 8 simdgroups"]
  w["w packed + scales"] --> sm["threadgroup smB<br/>unpack to bf16"]
  sm --> mma
  mma --> y["y bf16 [B, M, N]"]
```

As a KGDAG:

```mermaid
flowchart LR
  subgraph G["graph (not defined yet)"]
    act["act slot<br/>dtype loader"] --> core["MatmulCore<br/>NAX BF16"]
    pre["act_prepass slot<br/>(empty)"] -.-> core
    w["weight slot<br/>MXFP8/MXFP4/NVFP4 loader"] --> core
    kf["k_fold slot<br/>(empty)"] -.-> core
    core --> st["store slot<br/>bf16 store or f32 widen store"]
  end
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bf16, f16 or f32 (`io_dtype` 1, 2, 0) | `[B, M, K]` or `[M, K]` | `x_batch_stride`, `x_row_stride` override contiguous `M*K`/`K` |
| `w` | u8 (uint32 for affine) | MXFP8: `[..., N, K]` bytes; MXFP4/NVFP4: `[..., N, K/2]` bytes | Row-major; aligned loads when pointer is 4/8/16-byte aligned |
| `scales` | u8 e8m0 (MXFP8/4) or e4m3 (NVFP4) | `[..., N, K/32]` or `K/16` | One byte per group |
| `gscale` | f32 | 1 element (per expert for gather) | NVFP4 global scale, divided by `448 * 6` |
| `y` | same as x (f32 for widen) | `[B, M, N]` | Row-major |
| `lhs_idx`, `rhs_idx` (gather) | int32 or uint32 | `[M_batch]` | Select input batch and expert. `qs_read_gather_idx` clamps uint32 with `min(idx[pos], bound - 1u)`; an int32 gets `if (v < 0) v += int(bound)`, then `clamp(v, 0, int(bound) - 1)` |
| `a`, `b` (widen) | bf16, f16, f32 | `a [M, K]`, `b [N, K]` | Row-major; output `y f32 [M, N]` |

Four parameter structs (`QsMxfpQmvParams` 48 bytes, `QsMxfpQmmNaxParams` 32, `QsMxfpGatherQmmParams` 48, `QsGemmNtWidenParams` 32) are checked at compile time in `src/mlx_mxfp.zig` (`if (@sizeOf(QsMxfpQmvParams) != 48) @compileError("QsMxfpQmvParams ABI size mismatch");` and the same for the other three).

## Parts that can be swapped

Not built from the KGDAG, so no slots. The entry list is `MXFP_ENTRIES` in `packages/groups/nax/root.zig`; `src/mlx_mxfp.zig` owns the choices between them.

## Dispatch

- QMV (`qmvWithCaller`): grid `(grid_m, ceilDiv(N, 8), B)`, TG `(64, 1, 1)`. `grid_m = 1` for the `_multi_RM` kernels, which MXFP8 picks for `M` 2..10 and MXFP4 for `M` 2..8; otherwise `grid_m = M`. NVFP4 always uses `qs_nvfp4_qmv`.
- Gather QMM (`gatherQmmWithCaller`): grid `(total_m, ceilDiv(params.N, 8), 1)` with `total_m = M_batch * R`, TG `(64, 1, 1)`.
- NAX QMM (`qmmNaxWithCaller`): 64x64, TG 128, double-buffered `smB[2][64 * SMB_STRIDE]` bf16 with `SMB_STRIDE = 40u` (10 KiB) for `qs_mxfp8_qmm_nax`, `qs_mxfp4_qmm_nax`, `qs_nvfp4_qmm_nax`; 128x64, TG 256, single `smB[64 * SMB_STRIDE]` with `SMB_STRIDE = 72u` (9 KiB) for `qs_mxfp8_qmm_nax_128x64_bk64_8sg`; 64x128, TG 256, `smB0`, `smB1[128 * SMB_STRIDE]` with `SMB_STRIDE = 40u` (20 KiB) for `qs_mxfp8_qmm_nax_64x128`. Grid `(tiles_m, tiles_n, B)`, or `(tiles_n * tile, ceilDiv(tiles_m, tile), B)` with `tile = 1 << swz` when `resolveSwizzleLog(tiles_m, tiles_n) > 0`.
- MXFP8 NAX tile choice (run time, `qmmNaxWithCaller`): `qs_mxfp8_qmm_nax_128x64_bk64_8sg` when `M >= 128 and N >= 64 and (K % 64) == 0` and `B * ceilDiv(M, 128) * ceilDiv(N, 64) >= 240`; else `qs_mxfp8_qmm_nax_64x128` when `M >= 64 and N >= 128` and `B * ceilDiv(M, 64) * ceilDiv(N, 128) >= 160`; else `qs_mxfp8_qmm_nax`.
- NAX widening (`gemmNtWidenWithCaller`): `qs_gemm_nt_widen`, `_f16`, `_f32` when `a.dtype == b.dtype`, else `qs_gemm_nt_widen_mixed`, which widens into threadgroup `smA`, `smB[64 * SM_STRIDE]` float with `SM_STRIDE = 36u` (18 KiB). Grid `(tiles_m, tiles_n, 1)` over 64x64 tiles (swizzled as above), TG `(128, 1, 1)`. Fallback `qs_gemm_nt_widen_fallback`: grid `(M, ceilDiv(N, 8), 1)`, TG `(64, 1, 1)`.
- Template arguments: `qs_mx8_qmv_multi_impl<RM>`, `qs_mx4_qmv_multi_impl<RM>`, `qs_gemm_nt_widen_same_impl<T>`. NAX code is compiled only under `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)`.
- Chips: Metal 4.0 NAX for `_nax` and `_widen*` entries; Metal 3.2 for QMV, gather and fallback.
- Zig dispatch: `qmv`, `qmm`, `qmmNax`, `gatherQmm`, `affineQmvRowInv`, `gemmNtWiden`, `gemmNtWidenFallbackForTest` in `src/mlx_mxfp.zig`.

## Exactness

- Math mode: the sidecar `qs_mxfp.metal.unit` declares `modes = mlx_safe, fast, mlx_stock` with `mlx_safe` primary. `bundle` calls `resolveOrderMode(caller, order, metal_units.primaryMode(.qs_mxfp))`: native `fast_lossless` compiles `fast`, native `mlx` compiles `mlx_safe`, and `mlx_abi` callers compile `mlx_stock`.
- Fixed K traversal: 8 lanes (`kl = lane & 7`) take groups `g = kl; g < ng; g += 8`, sum in FP32 per 32-element group, multiply by the group scale, then reduce with `simd_shuffle_down(4, 2, 1)` (MXFP/NVFP4 QMV and gather QMM) or `simd_shuffle_xor(4, 2, 1)` (affine row-inv). Zero float atomics.
- E2M1 decode is `qs_fmt_e2m1x2_x2m14(w32, k) * 16384.0f`; NVFP4 multiplies by `gscale / (448.0f * 6.0f)` at the end of the row (per expert `gscale[e]` in gather).
- `_multi_RM` keeps the per-row instruction sequence and reduction of the `M = 1` kernel, documented as 0-ULP identical across M for MXFP8 and MXFP4.
- NAX kernels accumulate in FP32 over BK=32 (or 64) steps in fixed order, then round to BF16. `qs_gemm_nt_widen*` uses fixed `SK = 32` multiply_accumulate with FP32 output, documented as matching MLX 16x32x16 NAX order at 0 ULP.

## Tests

- `gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity` in `src/gpu_tests/mxfp.zig`.
- `gpu: mxfp4 gather_qmm, qsRowQmv, qsGemmNtWiden, and uninit alloc parity` in `src/gpu_tests/mxfp.zig`.
- `gpu: #667 quickgroup-nax qs_mxfp all 31 remaining QMV/QMM/gather/affine/widen kernels vs CPU f64` in `src/gpu_tests/mxfp.zig`.
- `gpu: #922 qs_mxfp8_qmm_nax all 256 FP8 codes at e8m0=0 and scale-fold boundaries match Stock MLX` in `src/gpu_tests/mxfp.zig`.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.

## Limits

- Run-time refusals in `src/mlx_mxfp.zig`, all `Error.InvalidShape`:
  - `qmvWithCaller`, `qmmNaxWithCaller`, `gatherQmmWithCaller`: `K == 0 or (K % mode.groupSize()) != 0`, with `groupSize()` 32 for MXFP8/MXFP4 and 16 for NVFP4. `gatherQmmWithCaller` also refuses `params.E == 0 or params.lhs_batches == 0`.
  - `affineQmvRowInvWithCaller`: `group_size < 8 or (group_size % 8) != 0 or (K % group_size) != 0`.
  - `computeWeightK`: `k == 0 or k > std.math.maxInt(i32) or (k % mode.groupSize()) != 0`, with `k = last_dim * 4` (MXFP8) or `* 8` (MXFP4/NVFP4) for `uint32` weights.
- `qmvWithCaller` returns `Error.InvalidDType` when `x.dtype != y.dtype`; `dtypeCode` accepts only f32, bf16 and f16. `gemmNtWidenWithCaller` returns `Error.InvalidDType` unless `y.dtype == .float32`.
- `qs_mxfp8_qmm_nax_128x64_bk64_8sg` loops over `nk64 = ng32 >> 1` with `ng32 = K >> 5` and has no `K` check of its own; `qmmNaxWithCaller` picks it only when `(K % 64) == 0`. Its aligned fast path runs only when `m_len == 128 && n_len == 64`.
- `qs_gemm_nt_widen_mixed` widens through threadgroup memory; same-dtype kernels use `tensor<device T>` directly.
- NAX fallbacks (run time): `qmmWithCaller` calls the NAX path only when `M > 10 and dev.info.supportsNax() and x.dtype == .bfloat16 and y.dtype == .bfloat16`, else QMV; `qmmNaxWithCaller` itself falls back to QMV when `!dev.info.supportsNax() or x.dtype != .bfloat16 or y.dtype != .bfloat16`; `gemmNtWidenWithCaller` takes `.nax` when `dev.info.supportsNax()`, else `qs_gemm_nt_widen_fallback`.
