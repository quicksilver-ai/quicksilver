# qs_mlx_gather_mm_offsets.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gather_mm_offsets.metal` (MLX v0.33.0, unmodified). Its one kernel, `gather_mm_offsets`, binary-searches a sorted uint32 `indices` of length `M` and writes `offsets[g]` = first index with value at least `g`, for `g` in `0..e`. It runs as the first pass before a right-hand-side gather matmul.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_gather_mm / gather_qmm (RHS gather)"] --> enc["encodeGatherMmOffsets (stock_matmul_ext.zig:1450)"] --> unit["kg_ops_mlx_gather_mm_offsets<br/>Metal 3.2, mlx_stock"] --> v["vendored gather_mm_offsets.metal"] --> off["offsets i32 [e]"] --> enc2["steel_gather_mm_rhs (after barrier)"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `indices` | uint32 | `[M]` | Buffer 0, sorted ascending. |
| `offsets` | int32 | `[e]` | Buffer 1, one start offset per group. `M` int32, buffer 2. |

## Parts that can be swapped
Not built from the KGDAG; no slots. Contract `offsets_contract` and name: `src/mlx_compat/stock_matmul_ext.zig:1254` to `:1268`; also dispatched from `src/mlx_compat/stock_qqmm.zig:1214`.

## Dispatch
Grid `{e, 1, 1}`, threadgroup `{min(e, max_tg), 1, 1}`. Function constants: none. A buffer memory barrier follows the launch (`stock_matmul_ext.zig:1460`). Unit `kg_ops_mlx_gather_mm_offsets`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_matmul_ext.encodeGatherMmOffsets` (`:1450`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim. Integer lower-bound search; `indices` must be sorted ascending and fit int32.

## Tests
`gpu: #1468 gather_mm takes 1-D operands and drops the dimension it adds` (`src/gpu_tests/mlx_compat.zig:1520`); `gpu: mlx gather_mm and gather_qmm broadcast lhs and rhs indices as stock does` (`:960`); `stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing` (`src/tests.zig:16003`).

## Limits
Called only by the right-hand-side gather paths; no left-hand-side caller found. Does not check that `indices` is sorted. No KGDAG core or slots.
