# qs_mlx_gather_offsets.metal

Copied verbatim from vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/gather_mm_offsets.metal`: the `gather_mm_offsets` kernel. For each group `g` it binary-searches the sorted `indices` for the first entry `>= g` and stores that position in `offsets[g]`. It runs before sorted `gather_mm` / `gather_qmm_rhs` dispatches; the runtime launches an identical copy in `packages/groups/ops/kernels/qs_mlx_gather_mm_offsets.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  idx["indices u32 [M] sorted + M"] --> bs["binary search per thread g"]
  bs --> off["offsets i32 [E]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `indices` (`buffer(0)`) | uint32 | `[M]` (`b` in `stock_gather_qmm`) | Sorted ascending |
| `offsets` (`buffer(1)`) | int32 | `[E]` | One group bound per expert |
| `M` (`buffer(2)`) | int | scalar | Search upper bound |

## Parts that can be swapped
Not built from the KGDAG, so no slots. This file is the complete kernel.

## Dispatch
- Grid: threads `{ e, 1, 1 }`; threadgroup `{ @min(e, pso.max_tg_threads), 1, 1 }` (`stock_matmul_ext.encodeGatherMmOffsets`). No threadgroup memory, no function constants.
- Zig: `encodeGatherMmOffsets` in `src/mlx_compat/stock_matmul_ext.zig` compiles the ops-group copy (`kg_ops_mlx_gather_mm_offsets`); no Zig caller of this file's unit id `kg_gather_offsets` was found.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_gather_offsets.metal.unit`, Metal 3.2). Integer search only.

## Tests
- No test found that names this kernel directly.

## Limits
- The kernel assumes `indices` sorted ascending and has no bounds check.
- Run time, `encodeGatherMmOffsets` through `offsets_contract`: `offsetsDims` refuses `d.m == 0 or d.e == 0` (`InvalidShape`); `indices` must be contiguous uint32 and `offsets` contiguous int32.
