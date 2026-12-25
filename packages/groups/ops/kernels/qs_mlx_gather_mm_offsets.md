# qs_mlx_gather_mm_offsets.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gather_mm_offsets.metal` (MLX v0.33.0, unmodified). Its one kernel, `gather_mm_offsets`, binary-searches a sorted uint32 `indices` of length `M` and writes `offsets[g]` = first index with value at least `g`, for `g` in `0..e`. It runs as the first pass before a right-hand-side gather matmul.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_gather_mm / gather_qmm / gather_qqmm (sorted RHS gather)"] --> enc["encodeGatherMmOffsets (stock_matmul_ext.zig) or encodeGatherQqmm (stock_qqmm.zig)"] --> unit["kg_ops_mlx_gather_mm_offsets<br/>Metal 3.2, mlx_stock"] --> v["vendored gather_mm_offsets.metal"] --> off["offsets i32 [e]"] --> enc2["steel_gather_mm_rhs (after barrier)"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `indices` | uint32 | `[M]` | Buffer 0, sorted ascending. |
| `offsets` | int32 | `[e]` | Buffer 1, one start offset per group. `M` int32, buffer 2. |

## Parts that can be swapped
Not built from the KGDAG; no slots. Contract `offsets_contract` and name: `src/mlx_compat/stock_matmul_ext.zig`. `encodeGatherMmOffsets` there is called by `encodeGatherMmRhs` (`mlx_gather_mm`) and by `src/mlx_compat/stock_gather_qmm.zig` (`mlx_gather_qmm`). A second `offsets_contract` in `src/mlx_compat/stock_qqmm.zig` dispatches it from `encodeGatherQqmm` (`mlx_gather_qqmm`).

## Dispatch
Each caller runs it only on its sorted right-hand-side path: `sorted_indices` set, no `lhs_indices`, and `M == 1`. `mlx_gather_mm` needs only that. `mlx_gather_qmm` and `mlx_gather_qqmm` also need `b >= 16` and `b / e >= 4`; `mlx_gather_qqmm` also needs bfloat16, a pre-quantized 3-D `w` with a global scale, and `K` a multiple of 64 (NAX) or 32. Both encoders launch grid `{e, 1, 1}`, threadgroup `{@min(e, pso.max_tg_threads), 1, 1}`, then `enc.memoryBarrierBuffers()`. Function constants: none. Unit `kg_ops_mlx_gather_mm_offsets`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_matmul_ext.encodeGatherMmOffsets`, `stock_qqmm.encodeGatherQqmm`.

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), the only mode in the unit. The wrapper includes vendored `gather_mm_offsets.metal` and adds nothing; its header comment lists no changes. Integer lower-bound search, no floating point; `indices` must be sorted ascending.

## Tests
- `gpu: ... mlx_qqmm and mlx_gather_qqmm on MLX 0.33.0 FP quantized kernels` (`src/gpu_tests/matmul.zig`). Its sorted-RHS case runs `mlx_gather_qqmm` with `B = 16`, `E = 2`, `M = 1`, bfloat16 and a global scale, so this kernel runs first. Each output must equal a hand-computed exact bfloat16 value (384 or 768). Wrong offsets would pick the wrong expert.
- `gpu: ... mlx_gather_qqmm per-expert global_scale_w (rhs + qmm matrix paths)` (`src/gpu_tests/matmul.zig`). Its first path runs the sorted-RHS `mlx_gather_qqmm` with `B = 24`, `E = 3`. Each expert's rows are compared, within a relative tolerance, with a 2-D `mlx_qqmm` using that expert's scale.
- Neither test compares with stock MLX. No GPU test runs the sorted path of `mlx_gather_mm` or `mlx_gather_qmm`.

## Limits
Run-time contract checks: `indices` uint32 and `offsets` int32, both row-contiguous; `offsetsDims` in `stock_matmul_ext.zig` returns `InvalidShape` on `m == 0 or e == 0`. `encodeGatherQqmm` refuses `b` or `e` that does not fit i32 (`std.math.cast(i32, ...)`). Called only by the right-hand-side gather paths; no left-hand-side caller found. Does not check that `indices` is sorted. No KGDAG core or slots.
