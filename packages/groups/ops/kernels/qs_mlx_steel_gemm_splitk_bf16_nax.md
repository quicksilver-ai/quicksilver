# qs_mlx_steel_gemm_splitk_bf16_nax.metal

Instantiation wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_splitk_nax.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which defines `gemm_splitk_nax`. It instantiates 16 kernels: 4 tiles x 4 transposes, for bfloat16 NAX split-K. `stock_route.encodeMatmul` dispatches it when `K` is large relative to the output. Pass 2 is `steel_gemm_splitk_accum` in `kg_ops_steel_gemm_bf16`.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: pass 1 writes float32 partials per K partition; `memoryBarrierBuffers`; pass 2 sums the partitions in order into `D`.
```mermaid
flowchart LR
  a["A bfloat16 [M, K]"] --> p1["pass 1<br/>gemm_splitk_nax<br/>partition tid_z"]
  b["B bfloat16 [K, N]"] --> p1
  p1 --> part["partials float32<br/>[split_k_partitions, M, N]"]
  part --> bar["memoryBarrierBuffers"]
  bar --> p2["pass 2<br/>steel_gemm_splitk_accum"]
  p2 --> d["D bfloat16 [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1) | bfloat16 | `[M, K]`/`[K, M]`, `[K, N]`/`[N, K]` | `lda`, `ldb`; A moved to `k_start`. |
| `C` (2) | float32 | `[split_k_partitions, M, N]` | Partials; `tid_z` writes at `split_k_partition_stride * tid_z`. |
| `params` (3) | `GEMMSpiltKParams` | one struct | `M`, `N`, `K`, `lda`, `ldb`, `ldc`, tiles, `split_k_*`, `swizzle_log`, `gemm_k_iterations_aligned`; owner `GemmSplitKParams` in `stock_route.zig`. |
## Parts that can be swapped
| Slot | What it must provide | Owner of the list |
|---|---|---|
| Pass 1 | `T = bfloat`, `BM`, `BN`, `BK`, `WM`, `WN`, `transpose_a`, `transpose_b`, `AccumType = float` | `MatmulContracts(bfloat16).splitk_nax_names` in `stock_route.zig` |
| Pass 2 | Float32 partials to bfloat16, optional axpby with `C` | `accum_name`, `accum_axpby_name` in `stock_route.zig`; kernels in unit `kg_ops_steel_gemm_bf16` |
| Function constants | `align_M` 200, `align_N` 201 | `SteelSplitKPlan.fnConstants` (`use_fn_constants = true`) |
## Dispatch
- Names `steel_gemm_splitk_nax_{nn,nt,tn,tt}_bfloat16_float32_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `64x64x256 wm2 wn2`, `128x128x512 wm4 wn4`, `128x64x512 wm4 wn2`, `64x128x512 wm2 wn4`.
- Selection (`routeMatmul`, case 3, runtime): `use_nax and call.batch_size_out == 1` and `k64 >= 3 * max_mn or (max_mn <= 1024 and k64 > 2 * max_mn)`. Tiles: `128x128x512 wm4 wn4`; on `'d'` with `m <= 2048 and n <= 2048`, `64x64x256 wm2 wn2` and `part_size = 2048`; then `64x64x256 wm2 wn2` whenever `(m + n) / 2 < 512 or call.k <= 4096`. `part_size` starts at 4096, then `k / 2` when `k <= 1024`, 1024 when `k <= 2048`, 2048 when `k <= 4096`; `split_k_partitions = ceil(k / part_size)`.
- Grid `{(tn << swizzle_log) * ceil(tm / (1 << swizzle_log)) * split_k_partitions, 1, 1}` (`swizzle_log` on `'d'`: 0 when `m > n` else 1; else 0 when `tm <= 3` else 1); threadgroup `{32, wn, wm}`. Metal 4.0, unit `kg_ops_steel_gemm_splitk_bf16_nax`.
## Exactness
Math mode `mlx_safe`, prewarmed in `mlx_safe` (`qs_mlx_steel_gemm_splitk_bf16_nax.metal.unit`); the prewarm schedule in `src/mlx_compat/prewarm.zig` compiles `steel_gemm_splitk_nax_nt_bfloat16_float32_bm64_bn64_bk256_wm2_wn2`. Float32 partials, partitions summed in order by pass 2. Must match stock MLX 0.33.0 bit for bit.
## Tests
- The host-only route test for float16 and bfloat16 in `src/tests.zig`: on a NAX device of class `'s'`, a bfloat16 73x275x33 matmul with A transposed, and the same matmul with an `ldb` too large for the thin route, must take the NAX split-K route. It checks the route kind only, not the kernel name, and runs no kernel.
- ABI parity rows `matmul_bf16.mn_splitk_*` in `scripts/abi/cases/matmul.tsv`: `scripts/abi/parity.py` compares the output bit for bit with stock MLX on the same device. They reach this unit only on a NAX device.
## Limits
NAX only; non-NAX split-K uses `qs_mlx_steel_gemm_bf16.metal`. `routeMatmul` returns `.invalid` when `part_size <= 0` or when `std.math.mul(i32, split_k_partitions, m * n)` overflows.
