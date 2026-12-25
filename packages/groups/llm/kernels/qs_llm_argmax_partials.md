# qs_llm_argmax_partials.qk.hpp

`qs_llm_argmax_partials_f32` reduces `N` (f32 value, u32 id) partials per row into one `(out_id, out_val)` pair, with a total, associative, commutative order that matches `qs.llm_ref.greedyArgmaxPartials`. One threadgroup of 256 threads handles one row with an 8-step halving reduction in shared memory. It is the reduction step for a two-pass greedy argmax over a wide vocabulary; `0xffffffff` is a valid id, never a sentinel.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  pv["pval f32 [B, N]"] --> unit["qs_llm_argmax_partials_f32<br/>1 TG of 256 threads per row"]
  pid["pid u32 [B, N]"] --> unit
  unit --> ord["per thread: serial best over i, i+256, ...<br/>qs_argmax_partials_ord / qs_argmax_partials_beats"]
  ord --> red["smem tg_ord/tg_id/tg_bits[256]<br/>8-step halving, tid < stride"]
  red --> out["out_id u32 [B], out_val f32 [B]"]
```

`As a KGDAG`: the partials reduction is a `MapCore` kind with an `in` loader that reads `(pval, pid)` and a store hook that writes one pair. The core's `eval_store` returns one value, while this kernel outputs two different values (`out_id` and `out_val`) from shared state, and the order comparison is an integer key. So it stays a standalone entry.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: MapCore"]
    in["in slot<br/>(pval, pid) loader"]
    core["MapCore<br/>qs_argmax_partials_beats order"]
    st["store slot<br/>out_id + out_val"]
    in --> core
    core --> st
  end
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `pval` | float32 | `[B, N]` | Row-major contiguous, `N` partial values per row. |
| `pid` | uint32 | `[B, N]` | Row-major contiguous, matching id for each value. |
| `out_id` | uint32 | `[B]` | One winning id per row. |
| `out_val` | float32 | `[B]` | Bit-exact winning value (`qs_bits_to_f32` of the stored bits). |

`QsArgmaxPartialsParams`: `B`, `N` (u32, 8 bytes). `ArgmaxPartialsParams` in `packages/groups/llm/qs_llm_abi.zig` defines it and generates `kernels/qs_llm_abi.h`.

## Parts that can be swapped

None. The single entry is listed in `ARGMAX_PARTIALS_ENTRIES` in `packages/groups/llm/root.zig`.

## Dispatch

- Launch contract (a comment above the kernel, not checked by code): `tg_x = QS_LLM_TG_WIDTH` (256), `grid_x = B` threadgroups, `N >= 1`.
- Thread mapping: threadgroup id is the row; `tid` steps over `N` as `tid`, `tid + 256`, and so on. The final reduction runs `for (qs_u32 stride = 128u; stride > 0u; stride >>= 1u)` and combines only when `tid < stride && (tid + stride) < n64`.
- Threadgroup memory: `QS_SHARED(qs_u32, tg_ord, QS_LLM_TG_WIDTH)`, and the same for `tg_id` and `tg_bits`: 3,072 bytes in total.
- Chips and backends: the unit `kg_llm_argmax_partials` declares `backends = metal,cuda,hip,rdna4_hsa`, `modes = precise`, `metal_std = metal3_2`; the header states a wave-size-independent reduction, so Wave32 and Wave64 give the same result.
- Zig: `groupLlmArgmaxPartialsBundle` in `src/ext/llm.zig` builds the bundle (`precise` mode). No runtime op under `src/ext/llm.zig` or `src/ops.zig` dispatches this kernel today; the GPU test in `src/gpu_tests/kernels.zig` compiles and launches it directly, and `qs.llm_ref.greedyArgmaxPartials` (`src/llm_ref.zig`) is the CPU reference.

## Exactness

- Math mode: `precise`, from the `modes` line of the kernel's sidecar `qs_llm_argmax_partials.qk.hpp.unit`. The build (`scripts/metal_flatten.zig`) generates a table from the sidecars, and `packages/groups/llm/root.zig` reads the mode into `ARGMAX_PARTIALS_MATH_MODE`.
- Order on `(f32 bits, u32 id)` (`qs_argmax_partials_ord` and `qs_argmax_partials_beats` in `packages/groups/common/include/qs_kernel.h`, mirrored by `src/llm_ref.zig`): non-NaN beats every NaN; higher IEEE-754 value wins with subnormals preserved through integer ordering of the bits; value ties (including `-0.0` vs `+0.0`, and all-NaN rows) break to the lowest `id`; same-`id` ties break to the lowest raw `u32` bit pattern (`+0.0` beats `-0.0`).
- The last tie-break reads bits stored from `row_val[tid]` with `qs_f32_to_bits`, and the final value is written back with `qs_bits_to_f32`, so the value is bit-identical to the input element.
- The GPU test requires bit-exact equality of `out_id` and `out_val` against `llm_ref.greedyArgmaxPartials`.

## Tests

- `gpu: quickgroup-llm qs_llm_argmax_partials_f32 bit-exact parity vs llm_ref (ties, -0/+0, NaN, +/-inf, subnormals, 0xffffffff)` in `src/gpu_tests/kernels.zig` (fixed edge cases and sizes `N = 1, 2, 3, 31, 32, 33, 255, 256, 257, 515, 3157`).
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` (checks the precompiled entry).
- `quickgroup-llm: greedyArgmaxPartials total order (ties, -0/+0, NaN, +/-inf, subnormals, 0xffffffff id)` in `packages/groups/llm/test/conformance_tests.zig` (host simulation of the 256-thread reduction, with planted wrong variants).
- `quickgroup-llm: static MSL units match assemblePortableMsl, export all portable entries, and match quickpack.yaml endpoints` in the same file.

## Limits

- Only `N >= 1` rows are valid. The run-time check `if (tgid >= p.B || p.N == 0u) return;` at the top of the kernel makes `N == 0` (and any threadgroup past `B`) return without writing output.
- The reduction indexes 256-entry shared arrays and starts at `stride = 128u`, so the threadgroup must have exactly 256 threads; no code checks `tg_x`.
- Ties on NaN rows: rule 3 gives lowest `id`, so all-NaN rows return the lowest id and the lowest bit pattern, not the first NaN seen.
- The kernel uses one threadgroup of 256 threads per row regardless of `N`; for small `N` most threads are idle.
- No runtime op in `src/ops.zig` or `src/ext/llm.zig` calls it; callers found are GPU test code only.
- No fallback on Wave64 is needed because the reduction is shared-memory only (no `simd_*` intrinsic in the kernel).
