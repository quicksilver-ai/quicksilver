# qs_fusion_moe_group_dedup

`qs_fusion_moe_group_dedup.qk.hpp` holds two standalone deterministic integer kernels for MoE routing. `qs_fusion_pf_gemm_moe_group_u32` groups `(token, expert)` assignments `topk_ids[C, K]` into per-expert contiguous slots in ascending token order, copies each raw f32 weight bit for bit into `slot_w`, and builds BM=16 and BM=32 M-tile descriptor worklists `{ e, row0, R, 0 }`. `qs_fusion_moe_dedup_u32` deduplicates `topk_ids[B, K]` into an ascending list of unique experts with a per-expert token bitmask and a packed 4-bit nibble slot map.

Both compile through `qs_kernel.h` for Metal 3.2+, CUDA/NVPTX and AMDGPU COv6 (`gfx1151`, `gfx1201`, `gfx942`) with zero atomics, zero external libcalls and no backend-specific namespaces. The ABI structs and CPU references are in `packages/groups/fusion/src/rdna_routing_ref.zig`; the MSL source is embedded by `packages/groups/fusion/msl.zig`.

## Graph

Not built from the KGDAG yet.

`qs_fusion_pf_gemm_moe_group_u32` is one threadgroup of 256 threads: expert `tid` (when `tid < E`) scans the copied ids for its bitmask, a Hillis-Steele prefix sum over 256 threads gives each expert its offset, then the same pass writes the slots and runs a second prefix sum for each tile size.

```mermaid
flowchart LR
  subgraph T1["qs_fusion_pf_gemm_moe_group_u32"]
    ids["topk_ids u32 [C, K]"]
    w["topk_w f32 [C, K]"]
    sm["load to s_ids smem<br/>bitmask per expert"]
    scan["Hillis-Steele scan<br/>offsets, tile counts"]
    out["einfo, slot_tok, slot_w, tok_slot u32/f32<br/>tile_counts, tiles_16, tiles_32 u32"]
    ids --> sm
    sm --> scan
    w --> out
    scan --> out
  end
```

`qs_fusion_moe_dedup_u32` runs on one threadgroup of 32 threads; thread 0 deduplicates and insertion-sorts the unique expert list, then all threads copy out.

```mermaid
flowchart LR
  subgraph T2["qs_fusion_moe_dedup_u32"]
    in["topk_ids u32 [B, K]"]
    s0["thread 0: dedup, bitmask, nibble slots<br/>insertion sort ascending"]
    cp["32 threads copy out"]
    u["uniq_ids, uniq_mask, uniq_slots u32<br/>out_count u32"]
    in --> s0
    s0 --> cp
    cp --> u
  end
```

As a KGDAG, modelled on `graph_x15_bounded_topk` (a row-reducing map core with shared memory, `graphs.zig`): a loader in the `in` slot reads a row of `topk_ids` and `topk_w` (one threadgroup per token row, or one threadgroup over all rows as a C-owned counting sort like `MoeRouterScatterCore` op 0 in `wave2_moe_router_scatter_core.qkh.hpp`), a custom row core with `smem_bytes` holds the expert bitmask and scan arrays, and a `tee_store` in the `store` slot writes `slot_tok`, `slot_w`, `tok_slot` and the tile lists. Map graphs get shared memory through the `MapCore` fields `smem_bytes` / `smem_decls` (`packages/groups/fusion/src/tree.zig`). They stay standalone because no such graph exists today.

```mermaid
flowchart LR
  subgraph K1["As a KGDAG: MoE group graph (proposed)"]
    ids["topk_ids, topk_w<br/>[C, K] rows"]
    in["in slot<br/>row loader"]
    core["custom MapCore with smem<br/>expert bitmask, Hillis-Steele scan, tile lists"]
    st["store slot<br/>tee_store: einfo, slot_tok, slot_w, tok_slot, tiles"]
    o["einfo, slot_tok, slot_w, tok_slot,<br/>tile_counts, tiles_16, tiles_32"]
    ids --> in
    in --> core
    core --> st
    st --> o
  end
```

```mermaid
flowchart LR
  subgraph K2["As a KGDAG: MoE dedup graph (proposed)"]
    t["topk_ids [B, K]"]
    in2["in slot<br/>topk loader"]
    core2["custom MapCore with smem<br/>dedup, bitmask, nibble slots, insertion sort"]
    st2["store slot<br/>tee_store: uniq_ids, uniq_mask, uniq_slots, out_count"]
    u["uniq_ids, uniq_mask, uniq_slots,<br/>out_count"]
    t --> in2
    in2 --> core2
    core2 --> st2
    st2 --> u
  end
```

## Inputs and outputs

| Kernel | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| `moe_group` | `topk_ids` | u32 | `[C, K]` | row-major, id at `tok * K + ki` |
| `moe_group` | `topk_w` | f32 | `[C, K]` | row-major, same index |
| `moe_group` | `einfo` | u32 | `[E, 2]` | `einfo[2e] = offset`, `einfo[2e+1] = count` |
| `moe_group` | `slot_tok` | u32 | `[C * K]` | token index per slot |
| `moe_group` | `slot_w` | f32 | `[C * K]` | raw bits of `topk_w` per slot |
| `moe_group` | `tok_slot` | u32 | `[C, K]` | slot for `(tok, ki)` |
| `moe_group` | `tile_counts` | u32 | `[2]` | total tiles for BM=16 (`[0]`) and BM=32 (`[1]`) |
| `moe_group` | `tiles_16` | u32 | `[4 * tile_counts[0]]` | each tile `{ e, row0, R, 0 }` |
| `moe_group` | `tiles_32` | u32 | `[4 * tile_counts[1]]` | same record |
| `dedup` | `topk_ids` | u32 | `[B, K]` | row-major |
| `dedup` | `uniq_ids` | u32 | `[out_cap]` | ascending; unused entries `0xffffffff` |
| `dedup` | `uniq_mask` | u32 | `[out_cap]` | bit `t` = token `t` chose this expert |
| `dedup` | `uniq_slots` | u32 | `[out_cap]` | nibble `t` = slot `0..K-1` for token `t` |
| `dedup` | `out_count` | u32 | `[1]` | number of unique experts |

Params: `QsMoeGroupParams` `{ C, K, E, _pad }` (16 bytes), `QsMoeDedupParams` `{ B, K, out_cap, _pad }` (16 bytes).

## Parts that can be swapped

None. Both are self-contained `.qk.hpp` units with no slots, nodes or graphs. `qs_fusion_popc32` is one shared inline helper in the same file.

## Dispatch

- `qs_fusion_pf_gemm_moe_group_u32`: grid `(1, 1, 1)`, threadgroup `(256, 1, 1)`; shared `s_ids[4096]` u32 (16 KiB max), `s_scan_a[256]` u32, `s_scan_b[256]` u32. Uses `QS_METAL_TG1_TID_ATTRS`.
- `qs_fusion_moe_dedup_u32`: grid `(1, 1, 1)`, threadgroup `(32, 1, 1)`; shared `s_topk[64]`, `s_uids[64]`, `s_umask[64]`, `s_uslots[64]` u32 and `s_ucnt[1]` u32. Uses `QS_METAL_TG1_TID_ATTRS`.
- Both are entries of the unit `qs_fusion_moe_group_dedup.qk.hpp`; sidecar `qs_fusion_moe_group_dedup.qk.hpp.unit` says `backends = metal,cuda,hip,rdna4_hsa`, `modes = precise`, `metal_std = metal3_2`.
- No Zig dispatch function. The GPU test in `src/gpu_tests/kernels.zig` compiles `ref.standalone_msl.MOE_GROUP_DEDUP_MSL` and uses `enc.dispatchThreadgroups(.{1, 1, 1}, .{256, 1, 1})` and `.{32, 1, 1}`.

## Exactness

- Integer arithmetic only; no float operations except bit transmission. `slot_w[slot] = qs_bits_to_f32(qs_f32_to_bits(topk_w[idx]))` keeps the input f32 bits unchanged, including NaN payloads and signed zero.
- `moe_group`: expert `e`'s slots are ordered by ascending token index (`rank` from a 512-bit token bitmap popcount). `tiles_16[t]` / `tiles_32[t]` cover each expert `e` in ascending `(e, tile)` order; `rows = min(cnt - ti * bm_sz, bm_sz)`.
- `dedup`: unique experts are insertion-sorted ascending; ties in `uniq_ids` do not occur because the first pass rejects duplicates. `uniq_mask[j] |= 1 << tok`, `uniq_slots[j] |= slot << (tok * 4)`.
- Math mode `precise`. GPU tests compare every integer output and `slot_w` f32 bit patterns against `rdna_routing_ref.zig` with `expectEqual`.

## Tests

- `gpu: quickgroup-fusion standalone RDNA routing kernels bit-exact parity vs rdna_routing_ref` in `src/gpu_tests/kernels.zig` (item 1 `qs_fusion_pf_gemm_moe_group_u32` with C=1, 33, 512, K=8, E=256 and special weights; item 2 `qs_fusion_moe_dedup_u32` with B=4/K=4 including `0xffffffff` and B=8/K=8 full 64 pairs).
- CPU reference tests `quickgroup-fusion: pfGemmMoeGroup bitmap order, raw weight bits, M-tiles, planted mutant, and errors` and `quickgroup-fusion: moeDedup ascending batch invariance, 0xffffffff id, nibble slots, planted mutant, and errors` in `packages/groups/fusion/src/rdna_routing_ref.zig`.
- `quickgroup-fusion standalone units: static MSL, backends.tsv, entries, and zero metal::` in the same file. The backends manifest it reads is not in git: the build generates it (`scripts/metal_flatten.zig`) from each kernel's `.unit` sidecar, here `qs_fusion_moe_group_dedup.qk.hpp.unit`.
- Precompiled unit check: `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` (`qs_fusion_pf_gemm_moe_group_u32`), and `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` in `src/tests.zig`.

## Limits

- `moe_group` has two runtime checks at the top of `qs_fusion_pf_gemm_moe_group_u32`: `if (tgid != 0u) return;` and `if (p.C == 0u || p.C > 512u || p.K == 0u || p.K > 8u || p.E == 0u || p.E > 256u) return;`. A refused launch writes nothing. These bounds keep `C * K` at most 4096, the size of `s_ids`. The kernel does not check that each token's `K` ids are distinct and `< E`; the CPU reference `pfGemmMoeGroup` returns `error.DuplicateExpertInToken` / `error.ExpertOutOfRange` / `error.OutputTooSmall` instead.
- In `moe_group`, threads with `tid < p.E` write `einfo` and the tiles; only thread `tid == p.E - 1u` writes `tile_counts[pass]`. Buffer sizes must follow `E`, `C * K` and the returned tile counts; the kernel does not know the output sizes.
- `dedup` has two runtime checks at the top of `qs_fusion_moe_dedup_u32`: `if (tgid != 0u) return;` and `if (p.B == 0u || p.B > 8u || p.K == 0u || p.K > 8u || p.out_cap == 0u || p.out_cap > 64u) return;`. These bounds keep `B * K` at most 64. The kernel does not check that each token's `K` ids are distinct; a duplicate id within a token ORs both slots into one nibble (`s_uslots[j] |= (slot << (tok * 4u))`). The CPU reference `moeDedup` returns `error.DuplicateExpertInToken` instead.
- The kernels are standalone `.qk.hpp` units, not KGDAG parts and not in any fusion graph yet. A core-owned counting sort exists (`MoeRouterScatterCore` op 0 in `wave2_moe_router_scatter_core.qkh.hpp`), and row-reducing map cores exist (`x14_row_argmax`, `x15_bounded_topk`), so the proposed graphs above fit the existing core family.
- Not found in the code: any Zig dispatch wrapper or RDNA HSA parity script entry for either kernel.
