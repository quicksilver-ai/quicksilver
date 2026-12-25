# qs_mlx_compiled_act.metal

Prebuilt fused elementwise activation kernels for `mlx_compile`. The file defines ten C++ functor structs that compose stock MLX 0.33.0 `unary_ops.h` and `binary_ops.h` functors, and instantiates them through the stock `unary.h` and `binary.h` kernel templates for bfloat16, float16 and float32. `mlx_compile` runs these kernels when a recorded elementwise chain matches one of the prebuilt chains in `src/mlx_compat/compile_fuse.zig`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  tape["compile_fuse chain match<br/>ChainKind"] --> dfc["dispatchFusedChain<br/>src/mlx_compat/mlx.zig"]
  dfc --> ru["runStockUnary<br/>stock_unary.planUnaryPair"]
  dfc --> rb["runStockBinaryDirect<br/>stock_binary.planBinary"]
  ru --> enc["encodeUnary / encodeBinary<br/>encodeBinaryWithContract"]
  rb --> enc
  enc --> unit["unit kg_ops_mlx_compiled_act<br/>Metal 3.2, mlx_safe"]
  unit --> k["fused kernel<br/>e.g. vv_FusedSwiglufloat16"]
  k --> out["out T"]
```

One binary chain is `vv_FusedSwiglufloat16`: `in0` is the gate and `in1` is `x`. The functors are `FusedSilu`, `FusedGelu`, `FusedGeluApprox`, `FusedGeluApproxPlain`, `FusedGeluFastApprox` (one input), and `FusedSwiglu`, `FusedGeglu`, `FusedGegluPlain`, `FusedGegluExact`, `FusedGegluFast` (two inputs). `FusedSwiglu` is `silu(gate) * x`; `FusedGeglu` is `gelu_approx(gate) * x`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (unary) | `T` | same as `out`, any rank | Row-contiguous or strided. |
| `a` (binary, gate) | `T` | broadcasts to the output shape | Scalar, vector or strided, per binding prefix. |
| `b` (binary, x) | `T` | broadcasts to the output shape | Scalar, vector or strided, per binding prefix. |
| `out` | `T` | shape of the input (or broadcast of `a`, `b`) | Row-contiguous. |

`T` is `bfloat16`, `float16` or `float32`. `T == U` in every instantiation. There are no scalar parameters for these chains; `FusedSwigluOai` with captured scalars is in `qs_mlx_compiled_extra.metal`.

## Parts that can be swapped

Not built from the KGDAG, so there are no slots. The list of chains and the functor name of each is owned by `ChainKind` and its `stockUnaryOpName` and `stockBinaryOp` methods in `src/mlx_compat/compile_fuse.zig`. The templates come from vendored stock MLX (`packages/mlx_stock_metal/mlx/backend/metal/kernels/unary.h`, `binary.h`, `unary_ops.h`, `binary_ops.h`).

## Dispatch

- Unary, contiguous (`stock_unary.planUnaryPair`): `wpt = 1` when `data_size < 65536`, else `max(1, 8 / sizeof(T))`; name prefix `v2` when `data_size > UINT32_MAX`, else `vn` when `wpt > 1`, else `v`; grid `{ceil(size / wpt), 1, 1}` or a 2-D grid for `v2`; threadgroup `{min(grid.x, max_tg), 1, 1}`.
- Unary, strided: dimensions collapsed; prefix `gn4large` (`wpt = 4`) when `data_size > INT32_MAX` or `size > INT32_MAX`, else `gn1` (`wpt = 1`); grid `{ceil(dim0 / wpt), dim1, size / (dim0 * dim1)}`; threadgroup from `get_block_dims_common`.
- Binary (`stock_binary.planBinary`): binding prefix from `get_binary_op_type`: `ss`, `sv`, `vs`, `vv`, or `g1`/`g2`/`g3` (up to 3 collapsed dimensions) and `gn2`/`gn4large`. In `encodeBinaryWithContract`, scalar-scalar launches `total32` threads with threadgroup `@min(total32, 1024)`; vectors launch `nthreads = ceil(total / wpt)` threads with threadgroup `@min(nthreads, 1024)`; general launches a `{dim0, dim1, rest}` thread grid with threadgroup `get_block_dims_common(dim0, dim1, rest, 10)`.
- Template arguments: `unary_v` and `unary_v2` take `(T, U, Op, N)`; `unary_g` adds `IdxT`; `binary_ss` takes `(T, U, Op)`; the other binary templates add `N`.
- Function constants: none (`&.none`). Unit `kg_ops_mlx_compiled_act`: Metal 3.2, mode `mlx_safe`, flattened source; prewarm probe `vv_FusedSwiglufloat16` (`src/mlx_compat/prewarm.zig`).
- Chips: Metal only, no NAX requirement.
- Zig dispatch: `dispatchFusedChain` (`src/mlx_compat/mlx.zig`) calls `runStockUnary` or `runStockBinaryDirect`, which call `stock_unary.encodeUnary` or `stock_binary.encodeBinary`.

## Exactness

- Math mode: `mlx_safe` (`MTLMathModeSafe`, fast FP32 functions, contraction on). The `.unit` sidecar sets `modes = mlx_safe`, and `stock_unary.dispatch` and `stock_binary.pipelineKey` compile the fused ops in `.mlx_safe`.
- Every functor is templated on `T` and calls stock functors that return `T`, so each intermediate value is rounded to `T` after each operation. The header states this matches stock's `Compiled::eval_gpu` per-op intermediate dtype rounding.
- `FusedGeluApprox` clips to `[-10, 10]` and adds `0.5 * t * (u - v)` with `v = u`; `FusedGeluApproxPlain` is the unclipped tanh form; `FusedGeluFastApprox` is `x * sigmoid(1.702 * x)`.
- Tests require bit-exact equality with separate eager stock calls.

## Tests

- `gpu: #1351 mlx_compile fuses swiglu/silu/gelu/geglu with bit-exact parity, nested compile, and unfused counter` — `src/gpu_tests/mlx_compat.zig`.
- `gpu: #922 PR R A04/A01/A02/A11 red-first: sigmoid f16/strided-f32, SwiGLU, and GeGLU vs stock MLX 0.33.0` — `src/gpu_tests/codec_edge_red.zig` (compares `qs.ext.llm.fusedGeglu` bit for bit with the `FusedGeglu` formula of this file over all 65,536 bf16 patterns).
- `gpu: #1477 prewarm schedule compiles every eligible unit and hot PSO cleanly with zero runtime JIT` — `src/gpu_tests/kernels.zig`.

## Limits

- Only the ten chains defined in this file; the chain list is fixed in `compile_fuse.zig`.
- A fused binary chain whose scalar, vector or mixed-vector output has more than `UINT32_MAX` elements is refused at run time: for a non-general layout `planBinary` sets `plan.large = total > std.math.maxInt(u32)` and returns null when `plan.large and bopt != .ScalarScalar` and `op.isFusedCompiled()`. The comptime kernel list adds the `sv2_`/`vs2_`/`vv2_` names only for ops that are not `isFusedCompiled`.
- Fused unary ops support bfloat16, float16 and float32 only: `UnaryOp.supports` returns `float` for them, and `planUnaryPair` returns `InvalidDType` at run time otherwise.
- No KGDAG core or slots; each chain is one stock template instantiation.
