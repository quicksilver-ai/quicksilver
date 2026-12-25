# qs_ops_matmul_mlx.qk.hpp

Single-owner MathOrder.mlx BF16 GEMV and dot kernels, moved verbatim from `src/metal/qs_ops.metal`. It holds exact ports of Stock MLX 0.33.0 `GEMVKernel`, `GEMVTKernel`, batched `gemv_wide` and `dot_product` (BF16 and F32), plus the m1 and NN fallback GEMVs. Every kernel follows the MLX K traversal and `simd_shuffle_down` reduction order with no explicit `metal::fma`, so results match the stock MLX kernels bit for bit. The runtime dispatches them through the `mlx_*` ABI fallbacks and the `mlx` math-order routes in `src/ops.zig`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_matmul_mlx<br/>MATMUL_MLX_MSL, mlx_safe / mlx_stock"] --> nt["qs_bf16_mlx_gemv_nt_m1_bf16<br/>qs_bf16_mlx_gemv_nn_bf16"]
  unit --> dot["qs_bf16_mlx_dot_product_bf16"]
  unit --> wide["qs_mlx_gemv_wide_impl#lt;T, VECS_PER_TG, K_LANES#gt;<br/>7 bf16 + 5 f32 instantiations"]
  unit --> gemv["qs_bf16_mlx_gemv_impl#lt;BM, BN, SM, SN, TM, TN#gt;<br/>6 instantiations"]
  unit --> gemvt["qs_bf16_mlx_gemv_t_impl#lt;BM, BN, SM, SN, TM, TN#gt;<br/>7 instantiations"]
  nt --> out["out bf16 [M, N]"]
  dot --> out
  wide --> out
  gemv --> out
  gemvt --> out
```

`As a KGDAG`: a GEMV is a `GemvCore` shape (activation in `act`, weight in `weight`, plain BF16 store in `store`). The `nax_bf16` group composes its NAX GEMV from the KGDAG; these stock-MLX-order kernels keep their exact per-thread K split and butterfly in one core body and are not graph nodes.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: GemvCore"]
    act["act slot<br/>vector loader (x / in_vec)"]
    pre["act_prepass slot<br/>(empty)"]
    w["weight slot<br/>BF16 dense loader (mat)"]
    kf["k_fold slot<br/>(empty)"]
    core["GemvCore<br/>MLX K split + simd_shuffle_down"]
    st["store slot<br/>plain BF16 store"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x / in_vec bf16 or f32"] --> act
  wt["mat bf16 or f32"] --> w
  st --> y["out_vec bf16 or f32"]
```

## Inputs and outputs

| Kernel | Buffers | Shape |
|---|---|---|
| `qs_bf16_mlx_gemv_nt_m1_bf16`, `qs_bf16_mlx_gemv_nn_bf16` | `x` (0) bf16, `w` (1) bf16, `y` (2) bf16, `QsGemmParams` (3) | `x [M, K]`, `w [N, K]` (NT) or `[K, N]` (NN), `y [M, N]` |
| `qs_bf16_mlx_dot_product_bf16` | `a` (0), `b` (1) bf16, `out` (2) bf16, `QsMlxDotParams {K, _pad}` (3) | `a`, `b` `[K]`, `out [1]` |
| `qs_f32_mlx_gemv_wide_*_f32`, `qs_bf16_mlx_gemv_wide_*_bf16` | `mat` (0), `in_vec` (1), `out_vec` (2) dtype T, `QsMlxGemvWideParams` (3) | `mat [.., N, K]`, `in_vec [.., M, K]`, `out_vec [.., M, N]` with `mat_ld`, `vec_ld` and batch strides |
| `qs_bf16_mlx_gemv_*`, `qs_bf16_mlx_gemv_t_*` | `mat` (0), `in_vec` (1), `out_vec` (2) bf16, `QsMlxGemvParams` (3) | `mat` `[N, K]` (non-transposed) or `[K, N]` (transposed `_t_`), `in_vec [.., K]`, `out_vec [.., N]` |

`QsMlxDotParams {K, _pad}` (8 B); `QsMlxGemvWideParams {M, N, K, mat_ld, vec_ld, _pad, vec_batch_stride, mat_batch_stride, out_batch_stride}` (48 B); `QsMlxGemvParams {in_vec_size, out_vec_size, mat_ld, _pad, vec_batch_stride, mat_batch_stride, out_batch_stride}` (40 B). The 28 entry names are `MATMUL_MLX_ENTRIES` in `packages/groups/ops/root.zig`.

## Parts that can be swapped

None. The kernels are fixed entry points; template parameters (`VECS_PER_TG`, `K_LANES`, `BM`, `BN`, `SM`, `SN`, `TM`, `TN`) are chosen by the instantiations at the end of each template.

## Dispatch

| Kernel | Grid | Threadgroup | `max_total_threads_per_threadgroup` |
|---|---|---|---|
| `qs_bf16_mlx_gemv_nt_m1_bf16` | `(M, ceil(N/4), 1)` threadgroups | `(128, 1, 1)` | none |
| `qs_bf16_mlx_gemv_nn_bf16` | `(ceil(M/4), ceil(N/16), 1)` | `(128, 1, 1)` | none |
| `qs_bf16_mlx_dot_product_bf16` | `(1, 1, 1)` | `(512, 1, 1)` | none |
| `qs_mlx_gemv_wide_impl<T, VECS_PER_TG, K_LANES>` | `(grid_x, ceil(N/4), batch)`; `grid_x = 1` if `N >= 65536` else `ceil(M / gemvWideTileCap(dtype))` | `(32, K_LANES / 8, 1)` | `(K_LANES / 8) * 32` |
| `qs_bf16_mlx_gemv_impl<BM, BN, SM, SN, TM, TN>` | `(ceil(out_vec_size / (BM*SM*TM)), 1, batch)` | `(32, BN, BM)` | `BM * BN * 32` |
| `qs_bf16_mlx_gemv_t_impl<BM, BN, SM, SN, TM, TN>` | `(ceil(out_vec_size / (BN*SN*TN)), 1, batch)` | `(32, BN, BM)` | `BM * BN * 32` |

- Threadgroup memory: `qs_bf16_mlx_dot_product_bf16` has `threadgroup float smem[16]` (64 B); `qs_bf16_mlx_gemv_impl` has `tgp_memory[BN > 1 ? BN * (blockM + TM) : 1]`; `qs_bf16_mlx_gemv_t_impl` has `tgp_memory[tgp_mem_size]`; the others none.
- Variant selection for `gemv_wide` (`dispatchGemvWideBatchedMlxMetal` in `src/ops.zig`): `VECS_PER_TG` 2..5 and `K_LANES` 32 when `passes == 1` or `N <= 64`, else 16; `grid_x = passes` unless `N >= 65536`.
- Variant selection for `gemv` / `gemv_t` (`dispatchBf16GemvMlxMetal`): non-transposed picks `bm1_bn1_sm8_sn4` for `K <= 64`, `bm1_bn8_sm1_sn32` for `K >= 16 * N`, `bm8_bn1_sm1_sn32` for `N >= 4096`, else `bm4_bn1_sm1_sn32`; transposed picks by `N` (`< 1024`, `>= 2048`, `>= 512`, else `bn2`) and `few_simdgroups`/`large_mat`.
- Backends: unit `kg_ops_matmul_mlx` declares `backends = metal`, `modes = mlx_safe, mlx_stock`, `metal_std = metal3_2`.
- Zig dispatch: `dispatchBf16DotProductMlxMetal`, `dispatchGemvWideBatchedMlxMetal`, `dispatchBf16GemvMlxMetal`, `dispatchBf16GemmNtDirect` (`.mlx_fallback`) and `dispatchBf16GemmNnDirect` (`.mlx_fallback`) in `src/ops.zig`; PSO helper `getGroupOpsMatmulMlxPso`.

## Exactness

- Math mode: `groupOpsMatmulMlxBundle` resolves native callers to the unit's primary mode `mlx_safe` for both `fast_lossless` and `mlx` orders, and `mlx_abi` callers to `mlx_stock` (`resolveMode` in `src/backend/math_mode.zig`). The kernel comments say "compiled with MathMode.precise, zero explicit `metal::fma`"; the current unit modes are the ones above.
- No `metal::fma` in any loop: products are added with `acc += float(...) * float(...)` in the stock MLX order (`bn = lane * 4`, step `128` for `gemv_nt_m1`; `n_iter = K / blockN` with `blockN = threadsN * TN` for the `gemv_impl`/`gemv_t_impl` templates; `metal::dot(float4(w), float4(x))` over `UNROLL = 8` for `gemv_wide`).
- Reductions use `simd_shuffle_down(acc, 16/8/4/2/1)` in `qs_bf16_mlx_gemv_nt_m1_bf16`, `16/8/4` in `qs_bf16_mlx_gemv_nn_bf16` and `_gemv_t_impl`, `simd_shuffle_down(result, SN * sm)` for `sm = SM / 2 .. 1` in `_gemv_impl`, and `K_LANES / 2` halving in `_gemv_wide_impl`, exactly as `gemv.h`; the `.unit` sidecar records `bf16_allow = * stock_converts gemv_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4_nc0_axpby0`.
- The result is rounded once with `bfloat16_t(acc)` (or `static_cast<T>(result[v])` for the f32 wide variant).
- `qs_bf16_mlx_dot_product_bf16` runs `ITEMS_PER_THREAD = 32`, `TG_SIZE = 512`, `VEC = 8` and sums with `simd_sum` then a 16-lane `simd_sum`.
- GPU tests require bit-exact equality with Stock MLX 0.33.0.

## Tests

- `gpu: #667 qs_ops_matmul_mlx15 dot_product (K=1031) bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 wide_nv2_kl32 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 wide_nv3_kl16 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 wide_nv5_kl16 bit-exact vs Stock MLX 0.33.0` in `src/gpu_tests/ops_matmul_mlx_parity.zig`.
- The `gemv` / `gemv_t` variant tests in the same file (every one ends `bit-exact vs Stock MLX 0.33.0`): `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm1`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm4`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm1`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm4`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm8_bn1_tm4`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn2_tn1`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn4_tn4`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm4_bn2_tn4`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn8_tn4`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm8`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm4`, and `gpu: #667 quickgroup-ops gemvt_bm1_bn2_tn4 and f32 gemv_wide (nv2..4 kl16/32) vs Stock MLX & CPU f64`.
- `gpu: #773 qs_bf16_mlx_gemv_nt_m1_bf16 split-K fallback bit-exact vs row-by-row bf16GemvMlx` in `src/gpu_tests/matmul.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`; `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.

## Limits

- `qs_bf16_mlx_gemv_wide_impl` requires `K % 4 == 0` (`n_v4 = K / 4`); its header comment on `gemvWideBatchedMlx` states `2 <= M <= 15` for bf16 and 12 for f32, `N > 1`. No check inside the kernel.
- `qs_bf16_mlx_gemv_impl` and `_t_impl` handle the `leftover` K columns after the `blockN` loop per element; `out_row` is clamped to `out_vec_size - TM`.
- The `gemv_wide` kernel clamps row indices with `min(out_row, N - 1)` and reads `mat` with `mat_ld`; strided `mat_ld != K` is allowed.
- `qs_bf16_mlx_dot_product_bf16` writes only `out[0]` with grid `(1,1,1)`; it is one dot product per launch, not batched.
- `ops.zig` launches these kernels only on Metal; no CUDA/RDNA path is listed in the `.unit` sidecar.
- The BF16-only kernels declare `out_vec[out_idx] = static_cast<T>(result[v])`; the `T = float` instantiations come only from the five `f32` wide names.
