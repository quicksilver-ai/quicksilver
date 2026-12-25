# qs_fusion_head_pick

`qs_fusion_head_pick.qk.hpp` holds two standalone picker kernels for speculative-draft head selection. `qs_fusion_head_pick_toph_f32` takes per-token chunk scores `partials_val[b, c]` and chunk row ids `partials_idx[b, c]` and picks the exact top `H` chunks without replacement in one threadgroup per token, writing `hot_chunks` (the chunk position) and `hot_rows` (the row id). `qs_fusion_head_pick_top4x64_f32` is a draft-head approximation: 64 lanes each keep their local top 4 chunks and write four candidate row ids per lane.

The file compiles through `qs_kernel.h` for Metal 3.2+, CUDA/NVPTX and AMDGPU COv6 (`gfx1151`, `gfx1201`, `gfx942`) with no backend-specific namespaces, no libcalls and no atomics. The ABI structs are mirrored in `packages/groups/fusion/src/rdna_routing_ref.zig`.

## Graph

Not built from the KGDAG yet.

Each kernel is one launch with no slots: a threadgroup loads the token's chunks into shared memory, ranks them by a total order on `(value bits, chunk index)`, and writes the winners.

```mermaid
flowchart LR
  subgraph T1["qs_fusion_head_pick_toph_f32"]
    pv["partials_val<br/>f32 [B, n_chunks]"]
    pi["partials_idx<br/>u32 [B, n_chunks]"]
    ld["load chunk bits to smem<br/>s_ord, s_bits, s_used"]
    loop["H rounds: 64-thread scan + tree reduce<br/>pick best, mark used"]
    hc["hot_chunks u32 [B, H]"]
    hr["hot_rows u32 [B, H]"]
    pv --> ld
    pi --> ld
    ld --> loop
    loop --> hc
    loop --> hr
  end
```

As a KGDAG, modelled on `graph_x15_bounded_topk` (a row-reducing map core with 2048 bytes of shared memory, `graphs.zig`): a partials loader in the `in` slot reads `partials_val[col_idx]` and `partials_idx[col_idx]` into the core's run-segment type, a row picker core with `smem_bytes` holds the chunk order and used flags and runs the H selection passes, and a `tee_store` in the `store` slot writes `hot_chunks` and `hot_rows`. Map graphs get their shared memory through the `MapCore` fields `smem_bytes` / `smem_decls` (`packages/groups/fusion/src/tree.zig`); `graph_x15_bounded_topk` passes `smem_bytes = 2048` to `tree.MapCore.initMinimalMetal`. The kernel stays standalone because no such graph exists today.

```mermaid
flowchart LR
  subgraph K["As a KGDAG: part-picker map graph (proposed)"]
    pv["partials_val, partials_idx<br/>per-token rows"]
    in["in slot<br/>partials loader"]
    core["row picker MapCore<br/>smem_bytes = chunk order + used flags, 64 threads"]
    st["store slot<br/>tee_store: hot_chunks, hot_rows"]
    hc["hot_chunks u32 [B, H]"]
    hr["hot_rows u32 [B, H]"]
    pv --> in
    in --> core
    core --> st
    st --> hc
    st --> hr
  end
```

## Inputs and outputs

| Kernel | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| `toph` | `partials_val` | f32 | `[B, n_chunks]` | row-major |
| `toph` | `partials_idx` | u32 | `[B, n_chunks]` | row-major |
| `toph` | `hot_chunks` | u32 | `[B, H]` | row-major |
| `toph` | `hot_rows` | u32 | `[B, H]` | row-major |
| `top4x64` | `partials_val` | f32 | `[B, n_chunks]` | row-major |
| `top4x64` | `partials_idx` | u32 | `[B, n_chunks]` | row-major |
| `top4x64` | `hot_rows` | u32 | `[B, 256]` | `hot_rows[b * 256 + slot * 64 + tid]`, `slot = 0..3` |

Params: `QsHeadPickTopHParams` `{ B, n_chunks, H, _pad }` (16 bytes), `QsHeadPickTop4x64Params` `{ B, n_chunks }` (8 bytes).

## Parts that can be swapped

None. The kernels are self-contained `.qk.hpp` units with no slots, nodes or graphs. The order helpers `qs_head_pick_ord` and `qs_head_pick_beats` are static inline in the same file.

## Dispatch

- `qs_fusion_head_pick_toph_f32`: grid `(B, 1, 1)`, threadgroup `(64, 1, 1)`. Shared memory: `s_ord[2048]` u32, `s_bits[2048]` u32, `s_used[2048]` u8, plus `red_valid[64]` u8 and `red_ord/red_idx/red_bits[64]` u32 for the tree reduce. Uses `QS_METAL_TG1_TID_ATTRS`.
- `qs_fusion_head_pick_top4x64_f32`: grid `(B, 1, 1)`, threadgroup `(64, 1, 1)`, zero shared memory, zero barriers. Uses `QS_METAL_TG1_TID_ATTRS`.
- Both are `QS_KERNEL` entries in one unit, `.unit` sidecar `qs_fusion_head_pick.qk.hpp.unit` (`backends = metal,cuda,hip,rdna4_hsa`, `modes = precise`, `metal_std = metal3_2`).
- No Zig dispatch function. The GPU test `src/gpu_tests/kernels.zig` compiles `ref.standalone_msl.HEAD_PICK_MSL` and dispatches with `enc.dispatchThreadgroups`.

## Exactness

- Order `qs_head_pick_ord(bits)`: NaN (magnitude above `0x7f800000`) maps to 0 and loses to everything; `-0.0` and `+0.0` both map to `0x80000000`; `-inf` maps to `0x007fffff`; all other values use integer bit order, so subnormals are kept. `qs_head_pick_beats` breaks an order tie to the lower chunk index, and a same-index tie to the lower raw bits.
- `toph` rounds: each round every thread scans the unused chunks with stride 64, keeps its local best; the tree reduces with strides 32 down to 1; thread 0 marks the winner used and writes `hot_chunks[h] = win_chunk`, `hot_rows[h] = partials_idx[win_chunk]`. Exact, no sentinel values are compared against data.
- `top4x64` keeps 4 local winners per lane; unfilled slots write row id `0`, which can equal a real row 0 (draft-only padding).
- Math mode `precise`. The GPU test compares both kernels bit-exact against the CPU reference functions in `rdna_routing_ref.zig`, including ties, `-0.0/+0.0`, NaN, `+-inf`, subnormals and `n_chunks` 10, 1940 (toph) and 70, 512 (top4x64).

## Tests

- `gpu: quickgroup-fusion standalone RDNA routing kernels bit-exact parity vs rdna_routing_ref` in `src/gpu_tests/kernels.zig` (item 3 `qs_fusion_head_pick_toph_f32`, item 4 `qs_fusion_head_pick_top4x64_f32`).
- CPU reference tests `quickgroup-fusion: headPickTopH total order (ties, -0/+0, NaN, +/-inf, subnormals), TG64 parity, mutants, errors` and `quickgroup-fusion: headPickTop4x64 total order (ties, -0/+0, NaN, +/-inf), draft-only approximation proof, mutant, errors` in `packages/groups/fusion/src/rdna_routing_ref.zig`.
- `quickgroup-fusion standalone units: static MSL, backends.tsv, entries, and zero metal::` in the same file. The backends manifest it reads is not in git: the build generates it (`scripts/metal_flatten.zig`) from each kernel's `.unit` sidecar, here `qs_fusion_head_pick.qk.hpp.unit`.
- Precompiled unit checks: `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`, and `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` in `src/tests.zig`.

## Limits

- `toph` has a runtime check at the top of `qs_fusion_head_pick_toph_f32`: `if (tgid >= p.B || p.n_chunks == 0u || p.n_chunks > 2048u || p.H == 0u || p.H > p.n_chunks || p.H > 256u) return;`. The threadgroup then writes nothing. The threadgroup width of 64 (`tg_x = 64`) is a comment contract only; the kernel does not check it.
- `top4x64` has a runtime check at the top of `qs_fusion_head_pick_top4x64_f32`: `if (tgid >= p.B || p.n_chunks == 0u) return;`. It has no upper bound on `n_chunks`. A lane that finds fewer than 4 candidates writes row id 0 in the empty slots (`vld[s] ? top_row[s] : 0u`), so this happens for some lanes whenever `n_chunks < 256`.
- The kernels are standalone `.qk.hpp` units, not KGDAG parts and not in any fusion graph yet; only tests run them. Row-reducing map cores exist (`x14_row_argmax`, `x15_bounded_topk` in `graphs.zig`), so the proposed graph above fits the existing core family.
- Not found in the code: any RDNA HSA parity script entry or Zig dispatch wrapper for either kernel.
