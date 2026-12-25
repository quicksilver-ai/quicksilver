# qs_mlx_all_steel_gemm_thin_nax.metal

Holds the whole of MLX 0.33.0 `steel/gemm/kernels/steel_gemm_thin_nax.metal`: the NAX thin Steel GEMM kernels `steel_gemm_thin_nax_{nn,nt}_{float16,bfloat16}_um2_un2_sm1_sn{1,2}_ks{4,2}` for few output rows or columns. Wrapper only: it includes the vendored file.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_steel_gemm_thin_nax<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../steel_gemm_thin_nax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` | float16 / bfloat16 | `[M, K]` | Buffer 0, stride `lda`. |
| `B` | same | `[K, N]` or `[N, K]` (transposed) | Buffer 1, stride `ldb`. |
| `C` (optional) | same | `[M, N]` | Buffer 2 when `use_out_source` (100) is true. |
| `D` | same | `[M, N]` | Buffer 3, stride `ldd`. |

## Parts that can be swapped
None. Template arguments `itype`, `um`, `un`, `sm`, `sn`, `ks`, `trans_b`; four instantiations per type (`um2 un2 sm1 sn1 ks4`, `um2 un2 sm1 sn2 ks2`, in `nn` and `nt`).

## Dispatch
- The live thin route uses the per-dtype units `kg_ops_steel_gemm_thin_{f16,bf16}_nax` (`stock_route.zig:546`). No Zig caller of `kg_ops_mlx_all_steel_gemm_thin_nax` found; only its `.unit` sidecar names it.
- Unit `kg_ops_mlx_all_steel_gemm_thin_nax`: `mlx_stock`, Metal 4.0 (`qs_mlx_all_steel_gemm_thin_nax.metal.unit`).

## Exactness
`mlx_stock`. `steel_gemm_thin_nax.metal` is MLX v0.33.0 verbatim.

## Tests
- `stock_route.routeMatmul follows MLX 0.33.0's rules for float16 and bfloat16 (#1369)` (`src/tests.zig:15103`) checks the thin kernel names (`src/tests.zig:15119,15126`).

## Limits
- NAX only (Metal 4.0); `float16` and `bfloat16` only (vendored file). Used for `n <= 64` or `m <= 64` with `transpose_b` (`stock_route.zig:535-537`).
