# qs_mlx_steel_gemm_bf16_nax.metal

Instantiation wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_fused_nax.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which defines `gemm` and `gemm_epilogue`. It instantiates 20 kernels: 5 tile shapes x 4 transposes, for bfloat16 NAX GEMM. `stock_route.encodeMatmul` dispatches it on a Metal 4.0 NAX device that does not take the thin or split-K route.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: one threadgroup decodes its swizzled tile, runs the NAX `gemm_loop` into `NAXTile`, optionally adds `C` in `gemm_epilogue`, and stores `D`.
```mermaid
flowchart LR
  a["A bfloat16 [M, K]"] --> la["NAX loader A"]
  b["B bfloat16 [K, N]"] --> lb["NAX loader B from device"]
  la --> mma["NAXTile gemm_loop over K"]
  lb --> mma
  mma --> epi["optional gemm_epilogue C add"]
  epi --> st["Dtile.store / store_safe"]
  st --> d["D bfloat16 [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `D` (3) | bfloat16 | `[M,K]`/`[K,M]`, `[K,N]`/`[N,K]`, `[M,N]` | `lda`, `ldb`, `ldd`. |
| `C` (2), `addmm_params` (5) | bfloat16, `GEMMAddMMParams` | `[M,N]` | Only when `use_out_source` (100) is true. |
| `params` (4), batch meta (6, 7) | `GEMMParams`, int32/int64 | one struct, batch rank | Owner `stock_route.zig`; batch meta only when `has_batch` (10). |
## Parts that can be swapped
| Slot | What it must provide | Owner of the list |
|---|---|---|
| Tile and transpose | `T = bfloat`, `BM`, `BN`, `BK`, `WM`, `WN`, `transpose_a`, `transpose_b`, `AccumType = float` | `MatmulContracts(bfloat16).fused_nax_names` in `stock_route.zig` |
| Function constants | `has_batch` 10, `use_out_source` 100, `do_axpby` 110, `align_M` 200, `align_N` 201, `align_K` 202 | `SteelFusedPlan.fnConstants` in `stock_route.zig` |
## Dispatch
- Names `steel_gemm_fused_nax_{nn,nt,tn,tt}_bfloat16_bfloat16_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `128x128x512 wm4 wn4`, `64x128x256 wm2 wn4`, `64x128x64 wm2 wn4`, `128x64x512 wm4 wn2`, `64x128x512 wm2 wn4`.
- Tile choice (`routeMatmul`): base `128x128x512 wm4 wn4`; `'s'`/`'c'`: `bm=64, wm=2`, `bk = if (call.k >= 8192 and k > m + n) 64 else 256`; `'d'`: `bn=64, wn=2` when `call.n > call.m`, else `bm=64, wm=2`.
- Grid `{tn << swizzle_log, ceil(tm / (1 << swizzle_log)), batch_size_out}` (`swizzle_log` 2 on `'s'`/`'c'`; on `'d'`, 0 when `m > n` else 2; else 0 when `tm <= 3` else 1); threadgroup `{32, wn, wm}`. Metal 4.0, unit `kg_ops_steel_gemm_bf16_nax`.
## Exactness
Math mode `mlx_safe`, prewarmed in `mlx_safe` (`qs_mlx_steel_gemm_bf16_nax.metal.unit`); the prewarm schedule in `src/mlx_compat/prewarm.zig` compiles `steel_gemm_fused_nax_nt_bfloat16_bfloat16_bm64_bn128_bk256_wm2_wn4`. Float32 accumulation. Must match stock MLX 0.33.0 bit for bit.
## Tests
- The host-only route test for float16 and bfloat16 in `src/tests.zig`: on a NAX device of class `'s'`, a bfloat16 matmul with B not transposed and `N = 300`, and one with a batch of 2, must take the fused NAX route. It checks the route kind only, not the kernel name, and runs no kernel.
- ABI parity rows `matmul_bf16.mn_*` in `scripts/abi/cases/matmul.tsv`: `scripts/abi/parity.py` compares the output bit for bit with stock MLX on the same device. On a NAX device, the rows that do not take the thin or split-K route reach this unit.
## Limits
Metal 4.0 NAX only: `use_nax = !call.is_complex64 and !call.force_regular_non_nax and call.supports_nax and (call.enable_tf32 or call.dtype != .float32)`; otherwise `qs_mlx_steel_gemm_bf16.metal`. `routeMatmul` returns `.invalid` when `call.m < min_m or call.n < min_n or call.k <= 0` (`min_m`, `min_n` are 1 only for `allow_unit_mn`/`allow_m1` callers, else 2). With `batch_size_out == 1`, the thin route (case 2) and the NAX split-K route (case 3) are tried first.
