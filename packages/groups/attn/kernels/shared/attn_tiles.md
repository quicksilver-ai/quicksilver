# attn_tiles.qkh.hpp

Apple Metal 4.0 NAX 16x16 cooperative tile primitives for the attention cores. In `namespace qs_attn` it defines `BaseNAXFrag`, `NAXTile`, the operators `MaxOp`, `SumOp`, `MulOp`, `Exp2SubOp`, and small helpers. In `namespace qs_hooks` it defines two source-loader prologues, `AttnNaxTilePrologue` (BF16) and `AttnNaxTileI8Prologue` (INT8). They pull the tile types into a graph's translation unit and expose them to the core. The file has no kernels of its own. The `NAXTile` code is adapted from Apple MLX `steel/{attn,gemm}/nax.h` and oMLX; see `packages/groups/attn/NOTICE`.

The sibling file `attn_tiles.h` holds the same `qs_attn` tile primitives without the KGDAG prologues. `packages/groups/attn/msl.zig` embeds it (`ATTN_TILES_SOURCE`, assembled after the common `qs_kernel.h` header) at the front of the standalone units `DENSE_NAX_UNIT_MSL` and `LANE_UNIT_MSL`, which compile `attn_dense_nax_bf16.metal` and `attn_lane_bf16.metal`.

## Graph

Hook header for KGDAG graphs in `packages/groups/attn/src/graphs.zig`. It has no graph of its own. `graphs.zig` declares two prologue nodes from it:

| Hook node | Struct | Used by | Group tag, math mode |
|---|---|---|---|
| `attn_nax_tile_prologue` | `AttnNaxTilePrologue` | `attn_dense_nax_bf16_*` (3 graphs) | `attn_precise`, `precise` |
| | | `attn_lane_tail_d256_bf16`, `attn_qkv_packed_*` (4 graphs) | `attn`, `mlx_safe` |
| `attn_nax_tile_i8_prologue` | `AttnNaxTileI8Prologue` | `attn_dense_nax_256q8_*` (2 graphs), `attn_flash_int8_d128_*` (2 graphs) | `attn`, `mlx_safe` |

All these graphs use math order `fast_lossless` in the build matrix (`DEVICE_SMOKE_GRAPHS`). `pipelineMathMode` in `src/backend/math_mode.zig` gives the math mode per group tag.

```mermaid
flowchart LR
  tiles["attn_tiles.qkh.hpp<br/>BaseNAXFrag, NAXTile, ops"] --> pro["AttnNaxTilePrologue /<br/>AttnNaxTileI8Prologue"]
  pro --> cores["NAX attention cores<br/>(dense, lane tail, qkv packed, 256-Q8, flash INT8)"]
  h["attn_tiles.h"] --> sa["attn_dense_nax_bf16.metal,<br/>attn_lane_bf16.metal"]
```

## Inputs and outputs

No buffers of its own. It defines types and helpers over caller pointers:

| Definition | Purpose |
|---|---|
| `BaseNAXFrag` | 16x16 fragment, 8 elements per lane (`kElemRows = 2`, `kElemCols = 4`). `load`, `load_rows`, `store`, `store_rows`, `row_reduce<Op>`, `row_bin_op<Op>`, and `mma` over a `16, 32, 16` `matmul2d_descriptor`. |
| `NAXTile<T, rows, cols>` | Array of fragments with `clear`, `load`, `load_rows`, `store`, `store_rows`, `row_reduce`, `row_bin_op`, `frag_at` and `elems`. |
| `MaxOp`, `SumOp`, `MulOp`, `Exp2SubOp` | Reduction and binary operators. `Exp2SubOp` returns 0 when `y <= -1e30f`, else `qs_fast_exp2_f32(x - y)`. |
| `QS_ATTN_FOR_HELD`, `QS_ATTN_FOR_HELD_V` | Macros that visit the valid cooperative-tensor elements of the current thread. |
| `unpack_i64`, `finite_min`, `pointer_element`, `integral_constant`, `const_for_loop` | Small helpers. |
| `AttnNaxTilePrologue`, `AttnNaxTileI8Prologue` | Expose `Tile<T, M, N>`, `Exp2SubOp`, `SumOp`, `MulOp`, `unpack_i64` and `neg_inf` (`finite_min<float>()`). Their `apply` returns zero (`qs_bf16` or `qs_i8`). |

## Parts that can be swapped

The two prologues sit first in each NAX loader chain, for example `QsChain<AttnNaxTilePrologue, Loader, CausalWindowScoreHook>`. A core reads the tile type and operators from the prologue, so a different tile library could replace it with the same member names. The tile primitives themselves have no slots.

## Dispatch

- No launch of its own. The code is inlined into each core that uses it.
- No threadgroup memory. The cores declare their own.
- The `qs_attn` types and the prologue members exist only when `__METAL_VERSION__ >= 400`. Chips: Apple GPU with Metal 4.0 NAX (`<metal_tensor>` and `MetalPerformancePrimitives`).

## Exactness

- Load, store and `matmul2d` wrappers. `mma` accumulates in fp32 in `multiply_accumulate` mode.
- `row_reduce` combines the lane's values, then two `simd_shuffle_xor` steps with offsets 1 and 8. The order is fixed.
- `Exp2SubOp` uses `qs_fast_exp2_f32`.

## Tests

No test of the header alone. Only three kinds of kernel use the tile types (`NAXTile`, `load_rows`, `store_rows`, `row_reduce`, `Exp2SubOp`): the dense KGDAG core, the hand-written `attn_dense_nax_bf16.metal` (through `attn_tiles.h`), and the 256-Q8 core. The lane tail and QKV packed cores take only `unpack_i64` from the prologue. The QKV packed core also uses the `QS_ATTN_FOR_HELD` macros, and defines its own copy when they are not yet defined. The Flash-INT8 core has the INT8 prologue in its chain but uses none of its members. `attn_lane_bf16.metal` uses nothing from `attn_tiles.h`.

- The dense test in `src/gpu_tests/attn.zig` (`gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL`) runs all three graph variants and both hand-written entries. Several cases have `qL` or `kL` that are not multiples of the tile, so `load_rows` and `store_rows` run on partial tiles. Output must be within `1.5 * bound + 1e-3` of `refDenseSdpaF64`. Needs NAX.
- Part A of the NAX INT8 test runs both 256-Q8 graphs with `qL = 80` and `50`, `kL = 192` and `140`. Output must be within `1.5e-2 * |ref| + 4e-3` of `refDense256Q8F64`. Needs NAX.
- The lane and QKV packed tests reach only `unpack_i64` (and, for QKV packed, the `QS_ATTN_FOR_HELD` macros).
- `packages/groups/attn/test/conformance_tests.zig` (host only): the manifest test checks that every graph's headers start with `attn/`, and that every `.qkh.hpp` unit in `KERNEL_UNITS` (this file included) starts with the SPDX line and has no `#define QS_FP_CONTRACT_ON`.

## Limits

- Metal 4.0 NAX only. The Metal 3.2 graphs (merge, sparse block batch, INT8 quant and V-prep, Qwen4 copy graphs) do not use these prologues.
- `Exp2SubOp::apply` has `static_assert(metal::is_same_v<T, float>, "Exp2SubOp requires float tile (qs_fast_exp2_f32)")`.
- `load_rows` and `store_rows` check each row with `r < lx`, where `lx = lim_x - sc.y`. `load_rows` writes `T(0)` for rows that fail; `store_rows` skips them. There is no per-column check.
