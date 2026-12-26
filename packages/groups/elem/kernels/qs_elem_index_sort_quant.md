# qs_elem_index_sort_quant.qk.hpp

This file holds two Metal kernels for grouped matrix multiply, the step of a mixture-of-experts model in which each row uses the weights of its own expert:

- `qs_gather_mm_bf16` reads BF16 weights.
- `qs_gather_qmm_affine_bf16` reads MLX-affine quantized weights.

Both add up in a fixed order. The file name is older than its content: it no longer holds sort or quantize kernels.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  caller["Step.groupedLinear<br/>or ext.llm.dispatchGrouped"] --> route{"weight format"}
  route -->|"bf16_nt, bf16_nn"| mm["qs_gather_mm_bf16"]
  route -->|"q4_g64_affine"| qmm["qs_gather_qmm_affine_bf16"]
  mm --> out["out bf16 [M, N]"]
  qmm --> out
```

## Inputs and outputs

`M` is the number of output rows (tokens times routes), `N` the output width, `K` the input width, and `E` the number of experts.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 | `[lhs_rows, K]` | Row-major. `has_lhs_idx` picks the row: `0` is `m % lhs_rows`, `1` reads `lhs_idx`, `2` repeats each token for its routes. |
| `w` | bfloat16 | `[E, N, K]` when `transpose_w` is not 0, else `[E, K, N]` | Row-major. Only in `qs_gather_mm_bf16`. |
| `w_q` | uint32 | `[E, N, K * bits / 32]` | Packed codes. Only in `qs_gather_qmm_affine_bf16`. |
| `scales`, `biases` | bfloat16 | `[E, N, K / group_size]` | Only in `qs_gather_qmm_affine_bf16`. |
| `lhs_idx`, `rhs_idx` | 32-bit integer | `[M]` | Row and expert for each output row. The runtime binds its one `ids` buffer (int32) to both. |
| `out` | bfloat16 | `[M, N]` | Row-major. |

The parameters are `QsGatherMmParams` (48 bytes). `packages/groups/elem/qs_elem_abi.zig` defines them, and `packages/groups/elem/kernels/qs_elem_abi.h` is generated from it. `qs_gather_mm_bf16` does not read `group_size` and `bits`. `qs_gather_qmm_affine_bf16` does not read `transpose_w`.

## Signatures

<!-- generated: begin -->
| Kernel | Slot | Name | Type | Access |
|---|---|---|---|---|
| `qs_gather_mm_bf16` | 0 | `x` | `bfloat16_t` | read |
|  | 1 | `w` | `bfloat16_t` | read |
|  | 2 | `lhs_idx` | `uint` | read |
|  | 3 | `rhs_idx` | `uint` | read |
|  | 4 | `out` | `bfloat16_t` | read and write |
|  | 5 | `p` | `QsGatherMmParams` | parameters |
| `qs_gather_qmm_affine_bf16` | 0 | `x` | `bfloat16_t` | read |
|  | 1 | `w_q` | `uint` | read |
|  | 2 | `scales` | `bfloat16_t` | read |
|  | 3 | `biases` | `bfloat16_t` | read |
|  | 4 | `lhs_idx` | `uint` | read |
|  | 5 | `rhs_idx` | `uint` | read |
|  | 6 | `out` | `bfloat16_t` | read and write |
|  | 7 | `p` | `QsGatherMmParams` | parameters |

| Parameters | Field | Type |
|---|---|---|
| `QsGatherMmParams` | `M` | `u32` |
|  | `N` | `u32` |
|  | `K` | `u32` |
|  | `E` | `u32` |
|  | `lhs_rows` | `u32` |
|  | `has_lhs_idx` | `u32` |
|  | `has_rhs_idx` | `u32` |
|  | `transpose_w` | `u32` |
|  | `group_size` | `u32` |
|  | `bits` | `u32` |
|  | `lhs_is_u32` | `u32` |
|  | `rhs_is_u32` | `u32` |

Unit `kg_elem_index_sort_quant`. Backends: metal. Math modes: `mlx_safe`, `mlx_stock`. Metal 3.2.
<!-- generated: end -->

## Parts that can be swapped

None. `INDEX_SORT_QUANT_ENTRIES` in `packages/groups/elem/root.zig` lists the two kernels.

## Dispatch

- Zig: `dispatchGroupedMetal` in `src/ext/llm.zig`. `groupedRoute` picks the kernel from the weight format. `quickllm.llm.Step.groupedLinear` and `ext.llm.dispatchGrouped` lead there.
- Values the runtime always sets: `has_rhs_idx = 1`, `group_size = 64`, `bits = 4`, `lhs_is_u32 = 0`, `rhs_is_u32 = 0`. `has_lhs_idx` is 2 for a 2-D `x` and 0 for a 3-D `x`.
- Grid: `.{ p.M, (p.N + 7) / 8, 1 }` threadgroups of `.{ 64, 1, 1 }` threads. With `M == 0` or `N == 0` nothing is launched.
- Threads: one threadgroup computes 8 output columns of one row. 8 threads share a column: each adds up every eighth `k`, and three `simd_shuffle_xor` steps (4, 2, 1) join the 8 partial sums.
- Threadgroup memory: none. Function constants: none.
- Chips: any Apple GPU with Metal 3.2.

## Exactness

- Math mode: `mlx_safe`, the first mode in `qs_elem_index_sort_quant.qk.hpp.unit`. The unit is also compiled for `mlx_stock`.
- The sum is fp32. It is rounded to BF16 once, at the store.
- A quantized weight is decoded in fp32 with `qs_affine_dequant_f32`.

## Limits

- The kernels do not check shapes. `groupedDims` in `src/ext/llm.zig` does, before the launch, and returns `InvalidShape` or `InvalidDType`.
- For `q4_g64_affine`, `K` must be a multiple of 64 and not 0.
- The formats `int8_b256f` and `hint4l_g16_h256` return `UnsupportedOperation`, and so does every backend other than Metal.
- An index out of range is not an error. `qs_read_idx` adds the axis length once to a negative index. If the index is still out of range, it reads entry 0.
