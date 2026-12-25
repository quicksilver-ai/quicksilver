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

- Threadgroup memory: `qs_bf16_mlx_dot_product_bf16` has `threadgroup float smem[SIMD_GROUPS]` (16 floats, 64 B); `qs_bf16_mlx_gemv_impl` has `tgp_memory[tgp_mem_size]` with `tgp_mem_size = BN > 1 ? short(BN * (blockM + TM)) : short(1)`; `qs_bf16_mlx_gemv_t_impl` has `tgp_mem_size = BM > 1 ? short(BM * (blockN + TN)) : short(1)`; the others none.
- Variant selection for `gemv_wide` (`dispatchGemvWideBatchedMlxMetal` in `src/ops.zig`): `passes = ceilDiv(M, gemvWideTileCap(a.dtype))` (tile cap 5 for bf16, 4 for f32), `vecs_per_tg = ceilDiv(M, passes)`, `k_lanes = 32` when `(passes == 1) or (N <= 64)`, else 16, and `grid_x = 1` when `N >= 65536`, else `passes`.
- Variant selection for `gemv` / `gemv_t` (`dispatchBf16GemvMlxMetal`):
  - Non-transposed, `tm = 1` if `out_vec_size < 4` else 4: `bm1_bn1_sm8_sn4` when `in_vec_size <= 64`; `bm1_bn8_sm1_sn32` when `in_vec_size >= 16 * out_vec_size`; `bm8_bn1_sm1_sn32` when `out_vec_size >= 4096`; else `bm4_bn1_sm1_sn32`.
  - Transposed, `tn = 1` if `out_vec_size < 4` else 4, `large_mat = (in_vec_size >= 8192) and (out_vec_size >= 2048)`, `few_simdgroups = (tn == 4) and (in_vec_size >= 256) and (n_simdgroups < 128)`: `bm4_bn2` when `few_simdgroups and out_vec_size < 1024`; `bm1_bn8` when `few_simdgroups and large_mat`; `bm1_bn16` (`sn8` when `large_mat and !few_simdgroups`, else `sm8_sn4`) when `out_vec_size >= 2048`; `bm1_bn4` when `out_vec_size >= 512`; else `bm1_bn2`.
- Backends: the sidecar `qs_ops_matmul_mlx.qk.hpp.unit` declares `id = kg_ops_matmul_mlx`, `backends = metal`, `modes = mlx_safe, mlx_stock`, `metal_std = metal3_2`.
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
- The `gemv` / `gemv_t` variant tests in the same file: `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm1 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm4 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm1 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm4 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemv_bm8_bn1_tm4 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn2_tn1 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn4_tn4 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm4_bn2_tn4 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn8_tn4 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm8 bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm4 bit-exact vs Stock MLX 0.33.0`, and `gpu: #667 quickgroup-ops gemvt_bm1_bn2_tn4 and f32 gemv_wide (nv2..4 kl16/32) vs Stock MLX & CPU f64`.
- `gpu: #773 qs_bf16_mlx_gemv_nt_m1_bf16 split-K fallback bit-exact vs row-by-row bf16GemvMlx` in `src/gpu_tests/matmul.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`; `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.

## Limits

- `qs_mlx_gemv_wide_impl` has no shape check in the kernel (`n_v4 = p.K / 4`). The run-time check is `canUseGemvWideMlx`, called by `gemvWideBatchedMlxDims` in `src/ops.zig`, which returns `error.InvalidShape` when `M < 2 or M > 3 * gemvWideTileCap(dtype) or N <= 1 or K == 0 or (K % 4) != 0` (so `M <= 15` for bf16 and `M <= 12` for f32), when either byte offset is not a multiple of `4 * dtype.byteSize()`, when `(a_ld & 3) != 0 or (b_ld & 3) != 0`, or when a batch stride is not a multiple of 4. `gemvWideBatchedMlxDims` also refuses `s.a_ld < s.K or s.b_ld < s.K`.
- `qs_bf16_mlx_gemv_impl` and `_t_impl` handle the `leftover` K columns after the `blockN` loop per element. `qs_bf16_mlx_gemv_impl` clamps `out_row = (out_row + TM <= p.out_vec_size) ? out_row : (p.out_vec_size - TM)`.
- `bf16GemvMlxDims` returns `error.InvalidShape` when `s.in_vec_size == 0 or s.mat_ld == 0`, when a size is above `maxInt(i32)`, or when `mat_rows > 1 and s.mat_ld < mat_cols`.
- The `gemv_wide` kernel clamps rows with `min(out_row, p.N - 1)` and vectors with `min(vec0 + v, p.M - 1)`, and reads `mat` with `mat_ld`, so a strided `mat_ld > K` is allowed.
- `qs_bf16_mlx_dot_product_bf16` writes only `out[0]` with grid `(1, 1, 1)`; it is one dot product per launch, not batched.
- The route functions (`bf16DotProductMlxRoute`, `gemvWideBatchedMlxRoute`, `bf16GemvMlxRoute`, `bf16GemmNtRoute`, `bf16GemmNnRoute`) return `Error.UnsupportedOperation` on any device kind other than `.metal`.
- The BF16-only kernels declare `out_vec[out_idx] = static_cast<T>(result[v])`; the `T = float` instantiations come only from the five `f32` wide names.
