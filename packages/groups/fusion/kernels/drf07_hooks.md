# drf07_hooks

This file holds `RingCopyCore` and the read-only and write stages used by the DFlash2 KV ring-pool operations: four loaders (`RingKvLoader`, `RingPoolImportLoader`, `RingPoolExportLoader`, `RingWriteInplaceLoader`), `RingKvStore`, and `DepSyncEpilogue`. The core maps a source row to a destination row according to a mode selected at compile time (or from a parameter in mode 4).

## Graph

One real graph, `graph_drf07_ring_copy_sync` (`packages/groups/fusion/src/graphs.zig`): `RingCopyCore` with `.in = RingKvLoader` and `.store = RingKvStore -> DepSyncEpilogue`.

```mermaid
flowchart LR
  meta["ring_meta buffer<br/>i32"] --> core["RingCopyCore<br/>mode 0/3"]
  src["src_kv buffer<br/>bf16"] --> in["in slot<br/>RingKvLoader<br/>(mode 0 pass-through)"]
  in --> core
  p["d_dim, hkv,<br/>m_limit, ring_cap, mode"] --> core
  core --> store["store slot<br/>RingKvStore"]
  store --> dst["dst_kv buffer<br/>bf16"]
  store --> sync["DepSyncEpilogue"]
  dep["dep buffer<br/>i32"] --> sync
  sync --> sout["sync_out buffer<br/>i32[1]"]
```

The same core and slots serve the four graphs of the file's hooks: `graph_drf07_pool_import` (`RingPoolImportLoader`, mode 1), `graph_drf07_ring_export` (`RingPoolExportLoader`, `RingKvStore` without the sync epilogue, mode 2), `graph_drf07_ring_copy_sync` (`RingKvLoader`, mode 0), and `graph_drf06_ring_write_inplace` (`RingWriteInplaceLoader`, mode 3). All four are in both matrices with tag `qwen4`.

## Inputs and outputs

| Buffer / scalar | Type | Shape | Layout |
|---|---|---|---|
| `src_kv` | bf16 | source rows: `(2 * hkv) * m_limit * d_dim` for write modes; pool rows for export; `(2 * hkv) * ring_cap * d_dim` for import | row-major `[row][d]`, row stride `d_dim` |
| `dst_kv` | bf16 | pool rows `[row][ring_cap][d_dim]` for write modes; `(2 * hkv) * ring_cap * d_dim` for export | row-major |
| `ring_meta` | i32 | mode 0: `2 * m_limit` (row, pos per item); mode 1: 5 entries (dst_row, src_head, src_len, src_cap, ring_cap); mode 2: 4 entries (src_row, src_head, src_len, ring_cap); mode 3: 3 entries (write_start, p_rows, cap) | flat, indexed by `flat_param` |
| `dep` | i32 | one entry | `flat_param` |
| `sync_out` | i32 | one entry | written once by thread `(m=0, kh=0, d=0)` |
| `d_dim`, `hkv`, `m_limit`, `ring_cap`, `mode` | u32 scalar | | `d_dim = 128`, `hkv = 2`, `mode` 0..3 fixed per loader, 4 reads the parameter |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | a `source_loader` bf16 -> bf16 reading `src_kv[k_idx * row_len + col_idx]` and returning zero when `group_idx == 0`; each loader sets `kRingMode`, `kStaticD = 128`, `kStaticHkv = 2` | `packages/groups/fusion/src/graphs.zig`: `node_ring_kv_loader`, `node_ring_import_loader`, `node_ring_export_loader`, `node_ring_inplace_loader`, `RING_COPY_IN_SLOT` |
| `store` | a `hook_epilogue` bf16 -> bf16 writing `dst_kv[batch_idx * row_len + col_idx]` when `lane_idx != 0`, optionally chained with a bf16 -> i32 sync epilogue | `packages/groups/fusion/src/graphs.zig`: `node_ring_kv_store`, `node_ring_kv_store_with_sync`, `node_dep_sync_epilogue`, `RING_COPY_STORE_SLOT`, `RING_COPY_STORE_SYNC_SLOT` |

The kernel core reads `kRingMode`, `kStaticD` and `kStaticHkv` from the loader through `Binding::in_t::node_t`, so the unused ring modes are eliminated at compile time.

## Dispatch

- Grid `(d_dim, 2 * hkv, m_limit)`, threadgroup `(d_dim, 1, 1)` (`d_dim = 128`). Thread `x` handles element `d` of head-pair row `kh` and item `m`. One element per thread; no loop over `d`.
- Writes are skipped when `lane_idx == 0`, which is `valid_dst == 0` (out-of-range or tombstone row).
- No threadgroup memory, no function constants; the mode is the compile-time `kRingMode` of the chosen loader (mode 4 reads `p.qs__op_mode`). Attributes `QS_METAL_ATTRS`.
- Dispatched from `packages/groups/qwen4/src/candidates_pr1b.zig`: `launchDrf07RingCopySync` (modes 0, 1), `launchDrf07PoolExportRow` (mode 2), `launchDrf06RingWriteInplace` (mode 3), each checking `hkv == 2`, `head_dim == 128`, `ring_cap > 0`, `m_limit > 0`.
- Registered with `ALL_BACKENDS`; the graphs are tagged `qwen4` with backend Metal only in the matrices.

## Exactness

Copy only, no arithmetic: the raw `qs_bf16` value passes from `src_kv` to `dst_kv` without conversion. Seed value for an invalid source (`group_idx == 0`) is BF16 bits `0`. Compile mode is `mlx_safe` (`qwen4` tag). The sync state: `sync_out[0]` receives `dep[0] + 1` from thread `(row_idx | head_idx | col_idx) == 0` on write graphs; on export the store has no sync epilogue.

## Tests

- `src/gpu_tests/fusion.zig`: `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)` (section 7: `ring_write_batch` with dep sync, `pool_export_row`, `pool_import_row`, distinct `cap`, `hkv`, `m_acc`, `src_cap`, `ring_cap`, `d_dim`; checks `sync_out = 42`, `dep_out = 43`, export bytes, import bytes).
- `packages/groups/qwen4/src/tests_parity.zig`: `qwen4_fus: DRF-07 q4dflash2RingWriteBatch`, `qwen4_fus: DRF-06 q4dflash2KvNormRopeRing`.
- `packages/groups/fusion/src/root.zig` checks graph validity through the matrix tests (`fusion: PHASE1_AOT_MATRIX has no .mlx entries and covers all four backends`).

## Limits

- `d_dim` is fixed at 128 (`kStaticD`) and `hkv` at 2 (`kStaticHkv`) in the loaders; `launchDrf07RingCopySync` and `validateRingShape` refuse other values.
- Mode 1 (import) requires `ring_cap >= src_len`; a destination row is always `m` in `[0, ring_cap)`, so the caller passes `m_limit = src_len`.
- Mode 0 skips any entry with a negative `dst_row` or `dst_pos`, or `dst_pos >= ring_cap` (both source and destination marks are 0, so nothing is written). Mode 2 exports `ring_cap` rows: slots `m < src_len` copy the wrapped pool row, slots `m >= src_len` write BF16 zero bits (the loader returns zero when `valid_src == 0`). Mode 3 writes nothing when `qs_ring_dst_pos` reports `valid == false`.
- Only one write to `sync_out[0]` per launch: thread `(0, 0, 0)`.
- `RingKvStore` uses `lane_idx` as the destination-valid flag, not the hardware lane; the core sets `lane_idx = valid_dst` and `group_idx = valid_src` before calling the slots.
