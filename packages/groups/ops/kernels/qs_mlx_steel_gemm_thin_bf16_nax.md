# qs_mlx_steel_gemm_thin_bf16_nax.metal

Instantiation wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_thin_nax.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which defines `gemm_thin_nax`. It instantiates 4 kernels: nn and nt with (`um2 un2 sm1 sn1 ks4`) and (`um2 un2 sm1 sn2 ks2`). `stock_route.encodeMatmul` dispatches it for bfloat16 NAX GEMM with few output rows or columns: `N <= 64`, or `M <= 64` with B transposed (`routeMatmul`, case 2).
## Graph
Stock MLX, kept as it is on purpose.
Real steps: each simdgroup computes a `32 x 32` block with MPP `matmul2d`; `KS` groups split K, groups 1..`KS-1` store threadgroup partials, group 0 adds them in order; optional C add; masked or fast store to `D`.
```mermaid
flowchart LR
  a["A bfloat16 [M, K]"] --> reg["A chunk in registers"]
  b["B bfloat16 [K, N]"] --> mpp["mpp matmul2d<br/>B read from device"]
  reg --> mpp
  mpp --> acc["float32 accumulator"]
  acc --> red["KS group partials in threadgroup memory"]
  red --> epi["optional use_out_source C add"]
  epi --> st["Dout store / masked store"]
  st --> d["D bfloat16 [M, N]"]
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `D` (3) | bfloat16 | `[M, K]` (no transpose), `[K, N]`/`[N, K]`, `[M, N]` | `lda`, `ldb`, `ldd`. |
| `C` (2), `addmm_params` (5) | bfloat16, `GEMMAddMMParams` | any shape with `ldc`, `fdc` | Only when `use_out_source` (100) is true. |
| `params` (4) | `GEMMParams` | one struct | Owner `stock_route.zig`; batch fields are zero for the thin route. |
## Parts that can be swapped
| Slot | What it must provide | Owner of the list |
|---|---|---|
| Tile and transpose | `T = bfloat`, `UM = 2`, `UN = 2`, `SM = 1`, `SN` 1 or 2, `KS` 4 or 2, `transpose_b`; `TSM = TSN = 32`, `BK = 64` in the header | `MatmulContracts(bfloat16).thin_names` in `stock_route.zig` |
| Function constants | `use_out_source` 100, `do_axpby` 110, `align_M` 200, `align_N` 201, `align_K` 202 | `SteelFusedPlan.fnConstants` (`has_batch = null`) |
## Dispatch
- Names `steel_gemm_thin_nax_{nn,nt}_bfloat16_um2_un2_sm1_sn{SN}_ks{KS}`: `(SN, KS)` `(1, 4)` and `(2, 2)`.
- Selection: `use_nax`, `batch_size_out == 1`, `!transpose_a`, 16-bit only, `N <= 64` or (`M <= 64` and `transpose_b`), and `K * ldb` fits in `i32` when B is not transposed. `SN = 1` when `M < 2048`, else 2; `KS = 4 / SN`.
- Grid `{ceil(M / 32) * ceil(N / (32 * SN)), 1, 1}`; threadgroup `{32 * SN * KS, 1, 1}` = `{128, 1, 1}`. Threadgroup memory `(KS - 1) * SM * SN * 1024` floats (12,288 or 8,192 bytes). Metal 4.0, unit `kg_ops_steel_gemm_thin_bf16_nax`, mode `mlx_safe`.
## Exactness
Math mode `mlx_safe`; K loop steps by `KS * BK`; group 0 adds partials of groups 1..`KS-1` in order. Must match stock MLX 0.33.0 bit for bit (parity rows `matmul` thin, `scripts/abi/cases/matmul.tsv`).
## Tests
- `stock_route.routeMatmul follows MLX 0.33.0's rules for float16 and bfloat16 (#1369)` in `src/tests.zig` (names, grid, group, `k_iterations`, `sn2_ks2` at M = 2048, refusals); parity rows `matmul_f16.mn_thin_*` and bfloat16 thin rows.
## Limits
16-bit only (float32 has no thin kernel). `transpose_a` false and `batch_size_out == 1` only. Only the four instantiated names.
