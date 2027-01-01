# qs_llm_argmax_partials.qk.hpp

`qs_llm_argmax_partials_f32` picks the best of `N` candidates in each row. A candidate is a value and its id. It is meant for the second step of a search for the most likely token, when the first step has already reduced a large vocabulary to a few candidates.

No code of the runtime starts this kernel. Only a GPU test does.

## Graph

Not built from the KGDAG.

```mermaid
flowchart LR
  pv["pval f32 [B, N]"] --> own["each of 256 threads takes the best<br/>of its candidates i, i+256, ..."]
  pid["pid u32 [B, N]"] --> own
  own --> red["8 steps, each halves<br/>the number of candidates"]
  red --> out["out_id u32 [B]<br/>out_val f32 [B]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Content |
|---|---|---|---|
| `pval` (0) | float32 | `[B, N]` | Values, row-major. |
| `pid` (1) | uint32 | `[B, N]` | The id of each value. Every `u32` is a valid id, also `0xffffffff`. |
| `out_id` (2) | uint32 | `[B]` | The id of the winner. |
| `out_val` (3) | float32 | `[B]` | The value of the winner, copied by its bits. |

The parameters (slot 4) are `QsArgmaxPartialsParams`. `packages/quickgroup-llm/qs_llm_abi.zig` defines them.

## Signatures

<!-- generated: begin -->
| Kernel | Slot | Name | Type | Access |
|---|---|---|---|---|
| `qs_llm_argmax_partials_f32` | 0 | `pval` | `float` | read |
|  | 1 | `pid` | `qs_u32` | read |
|  | 2 | `out_id` | `qs_u32` | read and write |
|  | 3 | `out_val` | `float` | read and write |
|  | 4 | `p` | `QsArgmaxPartialsParams` | parameters |

| Parameters | Field | Type |
|---|---|---|
| `QsArgmaxPartialsParams` | `B` | `u32` |
|  | `N` | `u32` |

Unit `kg_llm_argmax_partials`. Backends: metal, cuda, hip, rdna4_hsa. Math modes: `precise`. Metal 3.2.
<!-- generated: end -->

## Parts that can be swapped

None. `ARGMAX_PARTIALS_ENTRIES` in `packages/quickgroup-llm/root.zig` lists the kernel.

## Dispatch

- Grid: `B` threadgroups of 256 threads, one per row.
- Threadgroup memory: three arrays of 256 `u32`, 3,072 bytes.
- `groupLlmArgmaxPartialsBundle` in `packages/quickgroup-llm-host/src/llm.zig` names the source and the math mode for the compiler.

## Exactness

Math mode: `precise`. Values are compared as integers made from their bits, in this order:

1. A number beats every NaN. This differs from `qs_fus__llm_greedy_argmax_f32`, where a NaN wins.
2. The higher value wins. Subnormal numbers count. `-0.0` and `+0.0` are equal.
3. For equal values, and between two NaNs, the lowest id wins.
4. For equal ids too, the lowest bit pattern wins, so `+0.0` beats `-0.0`.

## Limits

- The threadgroup must have exactly 256 threads. No code checks this.
- With `N == 0`, the kernel writes nothing.
- With fewer than 256 candidates, the other threads have no work.
