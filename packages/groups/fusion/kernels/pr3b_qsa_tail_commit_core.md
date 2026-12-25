# `pr3b_qsa_tail_commit_core`

`TailCommitBatchCore` is the `ATT-17` (`qsaTailCommitBatch`) kernel. It packs up to 24 QSA lane tails and the accepted raw-key rows (`raw_k_all`) into contiguous full key blocks (`full_k_out`) and writes the remaining rows into the next tails (`new_tails_out`), in one launch for `D = 128` and ratio 4.

## Graph

The core is a `MapCore` kind (`Graph` `qwen4_att17_qsa_tail_commit_batch_d128_r4`) with `metal_attrs = .minimal`. Its `in` slot holds a source loader and its `store` slot holds a store hook. The core reads `meta`, `raw_k_all`, `tail0..tail23`, `full_k_out` and `new_tails_out` from its bindings directly and switches on the `tailN` buffer by batch lane index `bi`.

```mermaid
flowchart LR
  subgraph G["graph qwen4_att17_qsa_tail_commit_batch_d128_r4"]
    in["in slot<br/>TailCommitBatchLoader<br/>(source loader)"]
    core["MapCore<br/>TailCommitBatchCore"]
    st["store slot<br/>TailCommitBatchStore<br/>(store hook)"]
    meta["meta (ro)"] --> in
    raw["raw_k_all (ro)"] --> in
    tails["tail0 .. tail23 (ro)"] --> in
    in --> core
    core --> st
    st --> full["full_k_out (wo)"]
    st --> ntails["new_tails_out (wo)"]
  end
```

The graph is built in `packages/groups/fusion/src/graphs.zig` (`ATT17_IN_OPS`, `ATT17_OUT_OPS`, `node_att17_loader`, `node_att17_store`, `makePr3bMapGraph`). The loader declares `kD = 128` and `kRatio = 4`; the core reads those two constants from `Binding::in_t`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `raw_k_all` | `bfloat16` | `[rows, 128]` | contiguous, read at rows `qb + (r - old_tail_len)` |
| `meta` | `int32` | flat | `meta[0] = total_blk_rows`, `meta[1] = k_cnt`; per lane `bi`, block at `4 + bi*6`: `qb`, `l_c`, `old_tail_len`, `n_new_rows`, `blk_row_off`, `new_tail_len` |
| `tail0` .. `tail23` | `bfloat16` | each `[3, 128]` (`TAIL_CAP = RATIO - 1`) | contiguous per tail slot; the core selects one by `bi` |
| `full_k_out` | `bfloat16` | `[total_blk_rows, 128]` | contiguous, written per row |
| `new_tails_out` | `bfloat16` | `[k_cnt, 3, 128]` | contiguous, written per lane |

## Parts that can be swapped

| Slot | What it must provide | File that owns the list |
|---|---|---|
| `in` | A source loader with `QS_STATIC_CONSTEXPR int kD` and `kRatio`, and a scalar `apply(ctx)` returning `raw_k_all[col_idx]`. Here `TailCommitBatchLoader` (`kD = 128`, `kRatio = 4`). | `node_att17_loader` in `packages/groups/fusion/src/graphs.zig` |
| `store` | A store hook with `apply(v, ctx)` that writes `v` to `full_k_out[col_idx]`. Here `TailCommitBatchStore`. | `node_att17_store` in `packages/groups/fusion/src/graphs.zig` |

The 24 operand names `tail0` to `tail23` are fixed in `ATT17_IN_OPS`. `launchDagAtt17` computes `active_tails = @min(@as(usize, k_cnt), ctl.QSA_TAIL_COMMIT_MAX_SLOTS)` (`QSA_TAIL_COMMIT_MAX_SLOTS = 24` in `controls.zig`), passes only the first `active_tails` tails to `validateDagKernel`, and binds all 24 `tailN` slots. Both nodes list only the Metal backend.

## Dispatch

- Grid: `launchDagAtt17` launches `.{ 1, max_cat_len, k_cnt }` threadgroups, passing `max_cat_len` unchanged. The core's doc comment gives the y size as `max(max_cat_len, RATIO - 1)`: tail rows `r >= max_cat_len` are never zeroed otherwise. `runAtt17` in `rows.zig` meets this by starting `max_cat_len` at `tail_cap`.
- Threadgroup: `.{ 128, 1, 1 }`. The linear thread id `d = int(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID())` is the element of a row.
- Runtime guards in `TailCommitBatchCore::run`: return when `d >= D`, when `bi >= k_cnt` (`k_cnt = meta[1]`), and, after the tail zero fill, when `r >= cat_len`.
- Threadgroup memory: `0` bytes (`smem_bytes = 0`).
- Template arguments: none. `D = 128`, `RATIO = 4`, `TAIL_CAP = 3` come from the loader's constants.
- Metal attributes: minimal set (`.metal_attrs = .minimal`).
- Chips: Metal only.
- Zig dispatch: `launchDagAtt17` in `packages/groups/qwen4/src/candidates_pr3b.zig`.

## Exactness

- The kernel only copies `bfloat16` bits by selection: no arithmetic and no conversion. The result matches the unfused tail-pack bit for bit.
- Zero fill: when `total_blk_rows == 0 && bi == 0 && r == 0`, the 128 threads write `full_k_out[d] = bfloat(0)`. For each lane `bi`, rows with `r < TAIL_CAP && r >= new_tail_len` in `new_tails_out` are zeroed.
- Row source: rows below `old_tail_len` come from `tail<bi>`, rows from `old_tail_len` to `cat_len - 1` come from `raw_k_all[qb + (r - old_tail_len)]`. Rows below `n_new_rows` go to `full_k_out` at `blk_row_off + r`; rows from `n_new_rows` to `n_new_rows + new_tail_len - 1` go to `new_tails_out` at row `r - n_new_rows`.
- Math mode: the graph tag is `qwen4`, so it compiles in `mlx_safe` mode. The copy does not depend on it. A `comptime` block in `packages/groups/qwen4/src/candidates_pr3b.zig` raises `@compileError` if `qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_math_mode` is not `.mlx_safe`, or if the graph emits a `Params` binding.
- The `ATT-17` row (`runAtt17` in `packages/groups/qwen4/src/rows.zig`) compares outputs bit for bit (`h.BitCmp`) with the `launchQsaTailCommitBatch` control.

## Tests

- `qwen4_fus: ATT-17 qsaTailCommitBatch` in `packages/groups/qwen4/src/tests_parity.zig`. Both shapes (`K8`, `K24`) are `.bespoke` in `FUS2_PR3B_OWNERSHIP`, so this row runs the control on both sides.
- `qwen4_fus: #667 bespoke-owned and remaining candidate KGDAG dispatch coverage` in `packages/groups/qwen4/src/tests_parity.zig` runs the candidate against the control.
- `qwen4_fus_unit: FUS2_PR3B_OWNERSHIP partitions all 10 served shapes cleanly` in `packages/groups/qwen4/src/candidates_pr3b.zig` (ownership table only).
- The graph is in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` in `packages/groups/fusion/src/graphs.zig`.

## Limits

- `D = 128` and `RATIO = 4` are fixed by the loader (`kD = 128`, `kRatio = 4`). The `switch (bi)` has cases 0 to 22 and a `default` that reads `tail23`, so any `bi >= 23` reads `tail23`. `launchDagAtt17` does not refuse `k_cnt > 24`; it only clamps the validated tail count with `@min`.
- `meta` must hold the header (`total_blk_rows`, `k_cnt`) and 6 ints per lane starting at `mb = 4 + bi * 6`; nothing bounds-checks the buffer length inside the core.
- `tail0` to `tail23` are numbered buffers; there is no dynamic array indexing over them.
- Outside `__METAL_VERSION__` the body is empty; there is no CPU path in the core.
- The scalar hook `apply()` functions are not called by this core.
