# qs_mlx_all_rope.metal

Wrapper only: includes the vendored MLX 0.33.0 `packages/mlx_stock_metal/mlx/backend/metal/kernels/rope.metal`, holding `rope`, `rope_freqs`, `rope_large`, `rope_freqs_large`, `rope_single`, `rope_single_freqs` for `float16`, `bfloat16` and `float32`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_rope<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../rope.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float16 / bfloat16 / float32 | `[B, N, T, D]` | Buffer slot 0; head stride `stride`. |
| `offset` (optional) | int32 | scalar or `[B]` | Buffer slot 2. |
| `freqs` (optional) | float32 | `[D/2]` | Buffer slot 3 for the `_freqs_` kernels. |
| `out` | same as `x` | `[B, N, T, D]` | Buffer slot 1. |

## Parts that can be swapped
None. Names `rope[_single][_freqs][_large]_<type>` (vendored file).

## Dispatch
- No Zig caller of `kg_ops_mlx_all_rope` found. The live `mlx_fast_rope` path compiles the sibling unit `kg_ops_rope_mlx` (`qs_mlx_rope.metal`) via `stockRopeKernelName` and `Runner.runAlloc` (`src/mlx_compat/mlx.zig:29530`, `:29942`), with function constants `forward` (1), `traditional` (2), `hs_transpose` (3).
- Unit `kg_ops_mlx_all_rope`: `mlx_stock`, Metal 3.2, no prewarm (`qs_mlx_all_rope.metal.unit`).

## Exactness
`mlx_stock` (`qs_mlx_all_rope.metal.unit`). `rope.metal` is MLX v0.33.0 verbatim.

## Tests
- No test found that dispatches `kg_ops_mlx_all_rope`. The live unit is tested by `gpu: #1356 f16 mlx_fast_rope zero-cast single-dispatch (stock MLX rope.metal)` (`src/gpu_tests/norm_reduce.zig:3901`) and `gpu: mlx_fast_rope partial rotary 0.75 and 0.5 runs out-of-place and copies only tail [dims..D)` (`src/gpu_tests/mlx_compat.zig:10296`).

## Limits
- Whole-file wrapper not selected by the rope route today. Metal only; `float16`, `bfloat16`, `float32`.
