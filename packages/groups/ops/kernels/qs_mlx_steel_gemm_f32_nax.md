# qs_mlx_steel_gemm_f32_nax.metal

Instantiation wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_fused_nax.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which defines `gemm` and `gemm_epilogue`. It instantiates 20 kernels: 5 tile shapes x 4 transposes, for float32 NAX GEMM. `stock_route.encodeMatmul` dispatches it on a Metal 4.0 NAX device with TF32 enabled (`enable_tf32` true).
## Graph
Stock MLX, kept as it is on purpose.
Real steps: one threadgroup decodes its swizzled tile, runs the NAX `gemm_loop` into `NAXTile`, optionally adds `C` in `gemm_epilogue`, and stores `D`.
```mermaid
flowchart LR
  a["A float32 [M, K]"] --> la["NAX loader A"]
  b["B float32 [K, N]"] --> lb["NAX loader B from device"]
  la --> mma["NAXTile gemm_loop over K"]
  lb --> mma
  mma --> epi["optional gemm_epilogue C add"]
  epi --> st["Dtile.store / store_safe"]
  st --> d["D float32 [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `D` (3) | float32 | `[M,K]`/`[K,M]`, `[K,N]`/`[N,K]`, `[M,N]` | `lda`, `ldb`, `ldd`. |
| `C` (2), `addmm_params` (5) | float32, `GEMMAddMMParams` | `[M,N]` | Only when `use_out_source` (100) is true. |
| `params` (4), batch meta (6, 7) | `GEMMParams`, int32/int64 | one struct, batch rank | Owner `stock_route.zig`; batch meta only when `has_batch` (10). |
## Parts that can be swapped
| Slot | What it must provide | Owner of the list |
|---|---|---|
| Tile and transpose | `T = float`, `BM`, `BN`, `BK`, `WM`, `WN`, `transpose_a`, `transpose_b`, `AccumType = float` | `MatmulContracts(float32).fused_nax_names` in `stock_route.zig` |
| Function constants | `has_batch` 10, `use_out_source` 100, `do_axpby` 110, `align_M` 200, `align_N` 201, `align_K` 202 | `SteelFusedPlan.fnConstants` in `stock_route.zig` |
## Dispatch
- Names `steel_gemm_fused_nax_{nn,nt,tn,tt}_float32_float32_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `128x128x512 wm4 wn4`, `64x128x256 wm2 wn4`, `64x128x64 wm2 wn4`, `128x64x512 wm4 wn2`, `64x128x512 wm2 wn4`.
- Selection (`routeMatmul`, runtime): `use_nax = !call.is_complex64 and !call.force_regular_non_nax and call.supports_nax and (call.enable_tf32 or call.dtype != .float32)`; float32 takes this route only with `enable_tf32` true. Tile choice by device class as for 16-bit.
- Grid `{tn << swizzle_log, ceil(tm / (1 << swizzle_log)), batch_size_out}` (`swizzle_log` 2 on `'s'`/`'c'`; on `'d'`, 0 when `m > n` else 2; else 0 when `tm <= 3` else 1); threadgroup `{32, wn, wm}`. Metal 4.0, unit `kg_ops_steel_gemm_f32_nax`.
## Exactness
Math mode `mlx_safe` (`qs_mlx_steel_gemm_f32_nax.metal.unit`); TF32 tensor math. Must match stock MLX 0.33.0 bit for bit.
## Tests
- The host-only route test for the NAX and non-NAX rules in `src/tests.zig`, float32 cases: on NAX devices of class `'s'`, `'d'` and `'g'` it checks the `steel_gemm_fused_nax_*_float32_float32_*` kernel names, `bm`, `bn`, `bk`, `swizzle_log` and alignment flags, the `bk = 64` case for large K on `'s'`, and that a batch of 3 takes the fused NAX route. It runs no kernel.
- The GPU test in `src/gpu_tests/mlx_compat.zig` that turns `MLX_ENABLE_TF32` off and on: on a NAX device with TF32 on, a 64x64x64 float32 matmul of values `1 + 2^-15` takes this unit and must give `64.0` within `1e-5` (TF32 rounds `1 + 2^-15` to 1), unlike the TF32-off result. It is a value check, not a comparison with stock MLX.
- ABI parity rows `matmul_f32.mn_*` in `scripts/abi/cases/matmul.tsv`: `scripts/abi/parity.py` compares the output bit for bit with stock MLX on the same device. On a NAX device, the rows that do not take the split-K route reach this unit.
## Limits
Metal 4.0 NAX with TF32 only; when `use_nax` is false (no NAX, `enable_tf32` false, complex64, or `force_regular_non_nax`), float32 uses `qs_mlx_steel_gemm_f32.metal`. `routeMatmul` returns `.invalid` when `call.m < min_m or call.n < min_n or call.k <= 0` (`min_m`, `min_n` are 1 only for `allow_unit_mn`/`allow_m1` callers, else 2). The thin route excludes float32 (`call.dtype != .float32`); with `batch_size_out == 1` the NAX split-K route (case 3) is tried first.
