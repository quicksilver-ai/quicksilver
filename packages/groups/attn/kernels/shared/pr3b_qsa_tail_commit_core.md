# pr3b_qsa_tail_commit_core.qkh.hpp

Batched tail commit and raw-key block pack for head size 128 and block ratio 4. For each of up to 24 lanes, it joins the lane's old tail with its new raw keys. Full blocks of 4 rows go to `full_k_out`. The rest becomes the lane's new tail in `new_tails_out`. It copies bf16 values and does no arithmetic. The Qwen4 kernel group dispatches it with `launchDagAtt17` in `packages/groups/qwen4/src/candidates_pr3b.zig`.

## Graph

Built from the KGDAG. The graph is `qwen4_att17_qsa_tail_commit_batch_d128_r4` in `packages/groups/attn/src/graphs.zig`: a `MapCore` with `TailCommitBatchLoader` in the `in` slot and `TailCommitBatchStore` in the `store` slot. The build matrix (`DEVICE_SMOKE_GRAPHS`, also `PHASE1_AOT_MATRIX`) lists it with math order `fast_lossless`, backend `metal` and group tag `qwen4`. `pipelineMathMode` in `src/backend/math_mode.zig` maps `qwen4` to math mode `mlx_safe`. The graph uses `metal_std = metal3_2`, the `.minimal` Metal attribute profile, 0 bytes of threadgroup memory and no scalar params.

```mermaid
flowchart LR
  raw["raw_k_all bf16"] --> core["TailCommitBatchCore<br/>per lane: old tail + new rows"]
  tails["tail0 .. tail23 bf16"] --> core
  meta["meta i32"] --> core
  core --> fk["full_k_out bf16<br/>whole blocks"]
  core --> nt["new_tails_out bf16<br/>[k_cnt, 3, 128]"]
```

## Inputs and outputs

| Operand | Role | Type | Contents |
|---|---|---|---|
| `raw_k_all` | read-only | bf16 | New raw keys of all lanes, rows of 128 |
| `meta` | read-only | i32 | `meta[0]` = total block rows, `meta[1]` = `k_cnt`; lane `bi` reads 6 values at `4 + bi * 6`: `qb`, `l_c`, `old_tail_len`, `n_new_rows`, `blk_row_off`, `new_tail_len` |
| `tail0` .. `tail23` | read-only | bf16 | Old tail of each lane, rows of 128 |
| `full_k_out` | write | bf16 | Packed block rows, rows of 128 |
| `new_tails_out` | write | bf16 | `[k_cnt, 3, 128]` (tail capacity `RATIO - 1 = 3`) |

That is 28 buffers. The params struct `Qwen4Att17QsaTailCommitBatchParams` has no fields that the core reads; `launchDagAtt17` binds it only if the generated unit has a params slot.

For lane `bi` and row `r < old_tail_len + l_c`: the core reads row `r` of the old tail when `r < old_tail_len`, else row `qb + r - old_tail_len` of `raw_k_all`. Rows `r < n_new_rows` go to row `blk_row_off + r` of `full_k_out`. Later rows go to tail row `r - n_new_rows` when that is below `new_tail_len`. Tail rows from `new_tail_len` to 2 are set to zero. When `meta[0] == 0`, the first row of `full_k_out` is set to zero.

## Parts that can be swapped

- `.in`: `TailCommitBatchLoader`. The core reads `kD` (128) and `kRatio` (4) from it.
- `.store`: `TailCommitBatchStore`.
- The core reads all buffers through the bindings directly. The `apply` methods of the hooks are not on the copy path.

## Dispatch

- Grid `(1, max_cat_len, k_cnt)` threadgroups, threadgroup `(128, 1, 1)`. Each thread owns one of the 128 columns.
- `launchDagAtt17` validates `raw_k_all`, `meta` and the first `min(k_cnt, 24)` tails with `validateDagKernel` from `packages/groups/qwen4/src/controls.zig`, then binds all 24 tail slots.
- Chips: any Metal GPU with Metal 3.2 or later.

## Exactness

- Bit copy and zero fill. The output bits equal the input bits. Math mode does not change the result.

## Tests

- `qwen4_fus: #667 bespoke-owned and remaining candidate KGDAG dispatch coverage` in `packages/groups/qwen4/src/tests_parity.zig`, part 4. It builds 8 lanes with old tails of 0 to 3 rows and 1 to 5 new rows, then runs the control `launchQsaTailCommitBatch` (`packages/groups/qwen4/src/controls.zig`) and `launchDagAtt17` in one command buffer. `full_k_out` must match bit for bit, and so must the written rows `[0, new_tail_len)` of each lane's new tail.
- The row test `qwen4_fus: ATT-17 qsaTailCommitBatch` (`runAtt17` in `packages/groups/qwen4/src/rows.zig`) does not run this kernel. `FUS2_PR3B_OWNERSHIP` in `packages/groups/qwen4/src/candidates_pr3b.zig` marks both ATT-17 shapes `.bespoke`, so both arms of that test call the control.
- `packages/groups/attn/test/conformance_tests.zig` (host only) validates the graph and counts it as one of the two `qwen4` graphs.

## Limits

- Fixed `D = 128`, `RATIO = 4`, at most 24 lanes (`QSA_TAIL_COMMIT_MAX_SLOTS` in `packages/groups/qwen4/src/controls.zig`). Lanes 23 and above all read `tail23`.
- The grid's y size must be at least `max(max cat_len, 3)` so that every tail row gets zeroed. `launchDagAtt17` does not enforce this; the dispatch coverage test starts `max_cat_len` at the tail capacity.
- The core trusts `meta`. It does no bounds check on any offset.
