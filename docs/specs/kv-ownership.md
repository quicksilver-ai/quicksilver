# KV-Cache Validity and Single-Owner Ledger Specification

Status: design (`#225`, parent `#111`). The `Ledger` (section 4) and its tests in `packages/quickcache/src/tests.zig` and `packages/quicksilver-core/tests.zig` have landed. Section 5 says what each lane landed. Checked against fd33ab65 on 2026-12-21. "We" is the Quicksilver maintainers. We checked the Lane A `KvPool` sentences against 84df38f4 on 2026-12-22. We checked sections 3 and 4 against 2c5ec40e on 2026-12-22. We checked the `KvPool` and `*ForTest` sentences in sections 2, 5 and 8 against 8b0c2aa6 on 2026-12-22. We checked the section 5 landed list and Lane C against f721f4ed on 2026-12-22, and the `B11` row against 74cfb143 on 2026-12-22. We checked section 2's borrower list, the Lane A items in section 5 and the `P08`, `S03`, `C01` and `B10` rows against e0e1752c on 2026-12-22. We checked the `P04` and `P09`/`P10` rows against c1b1dab3 on 2026-12-22. We checked the Lane A items in section 5 and the section 7 rows that name `KV-1` or `KV-2` against 7e2be216 on 2026-12-23. We checked the section 5 summary line, the Lane C items and the section 7 lead-in against 8c18e5b8 on 2026-12-23. We checked the `#409` step 1 item in section 5 against bfe67641 on 2026-12-23.  
Implementation root: `packages/quickcache/src/ledger.zig` (`quickcache.Ledger`)

## 1. Core Invariant

A GPU dispatch binds KV-cache memory **only** through a lease constructed by the KV pool inside a `Step` at encode time:

1. **Read validity**: a lease reads only `[0, len)` of its own live sequences (`len` = committed length plus earlier pending writes queued on the pool's single queue).
2. **Write exclusivity**: a lease writes only contiguous new positions `[start_pos, start_pos + append)` in physical pages that its sequence holds exclusively (`refs == 1`). Writing into a shared page (`refs > 1`) first performs a copy-on-write copy of `[page_start, write_pos)` to a freshly allocated private page inside the same command buffer.
3. **In-flight residency**: every physical page referenced by a lease (read pages, write pages, and copy-on-write source pages) stays pinned (`pins > 0`) from bind until the owning `Step` completes the lease (except after `abandonFaulted()`; see [section 4](#4-frozen-ledger-api)).

## 2. Single Owner: `quickcache.Ledger` (`packages/quickcache`)

`packages/quickcache/src/ledger.zig` is pure host code with zero GPU dependencies. A model or runtime creates **one** `Ledger` instance declaring `state_kinds` (`.attention_only` or `.hybrid`, with no default). `Scheduler` and `SlotPool` (in `packages/quickbatch`), `KvPool`, and the `quickbatch` C-ABI handles (`qb_ledger_*`, `qb_*_create_with_ledger`) all borrow that same `*Ledger`. `quickcache.RadixPrefixCache` holds page IDs and makes no ledger calls. [Section 5](#5-integration-architecture-lanes-a-b-c) says what has landed.

| Fact | Owner Rule |
|---|---|
| `SeqHandle` (`packed struct(u64) { slot: u32, generation: u32 }`) | One 64-bit identity across ledger, engine, scheduler, and C ABIs (`#225` Lane C wires shared `QbLedger*` into `quickbatch` C-ABI `SlotPool`/`Scheduler`; [section 5](#5-integration-architecture-lanes-a-b-c)). `generation == 0` is invalid; once a slot ends at `generation == maxInt(u32)`, it transitions to `.retired` and is never wrapped or reused. |
| Per-sequence `len`, `pending_len`, `open_leases`, `pages`, `tokens` | Committed `len` advances only over a contiguous prefix of `.ok` lease completions in strict bind order. `tokens.len == len` always holds. `rewind` is shrink-only. |
| Per-page `state`, `refs`, `radix_refs`, `pins`, `committed_tokens` | One ref-counted allocator for the entire pool. Sequence page lists and radix cache entries each hold refs; execution leases hold pins. |
| Copy-on-write (`CowCopy`) | Any append starting mid-page on a page with `refs > 1` allocates a private destination page, pins both `src_page` and `dst_page`, emits `CowCopy{ src_page, dst_page, copy_tokens }`, and swaps the sequence's page slot atomically. |
| Execution leases (`LeaseToken { id: LeaseId }`) | Monotonic, never reused, idempotent `complete(token, outcome)`. `block_tables`, `slot_mapping`, `seq_lens`, and `cow_copies` live in lease-owned memory (never in a shared scratch arena). |

## 3. State Machines

### Sequence (`SeqState`)

| Transition | Trigger & Rule |
|---|---|
| `free -> live` | `open()` at admission (`len = 0`, `pending_len = 0`, `generation >= 1`). |
| `live -> live` | `bind()` appends a pending lease in bind order (Area 6 Rule 1: a writing bind with `append > 0` is refused with `Error.ActiveLease` while any non-terminal lease is open on that sequence; read-only `append == 0` binds remain allowed); in-order `.ok` `complete()` advances `len += append` and commits tokens; trailing unsubmitted `.cancelled` rolls back tail pages, restores any `cow_undo` (`src_page` `draining -> held` if `refs` was 0), and resets `pending_len = start_pos`; read-only (`append == 0`) `.failed` or `.cancelled` leaves `.live` unchanged; `rewind(h, to)` shrinks (`to <= len`, requires 0 open leases); `attachPrefix(h, pages, tokens)` attaches token-verified committed pages (`len == 0`, requires 0 open leases). |
| `live -> failed` | Any writing lease (`append > 0`) completes with `.failed`, or completes `.cancelled` non-tail (while a later lease is already bound behind it), or `abandonFaulted()` runs while the sequence has an active lease. Subsequent leases on this sequence add nothing to `len`, and new `bind` calls and `end(h, keep_len > 0)` are refused with `InvalidState`. |
| `live, failed -> ending` | `end(h, keep_len, out_donated_pages)`. Immediately blocks new binds and drops sequence page refs (pinned pages enter `.draining`). `keep_len > 0` requires `.live`, 0 open leases (returns `ActiveLease` if leases are open, `InvalidState` if `.failed`), and donates full pages under `min(keep_len, len)`. Double `end` while `.ending` returns `InvalidState`. |
| `ending -> free` (or `retired`) | When the sequence's last open lease completes or `abandonFaulted()` clears active leases. Increments `generation += 1` and returns the slot to `free_slots`, or transitions to `.retired` if `generation == maxInt(u32)`. |

### Physical Page (`PageState`)

| Transition | Trigger & Rule |
|---|---|
| `free -> held` | Page allocated in `bind()` (`refs = 1`, `pins >= 1`). |
| `held -> draining` | `refs` reaches `0` while `pins > 0` (e.g., sequence `end`, radix eviction, or COW dropping the last non-pinned ref while a lease is in flight). Page cannot be allocated while draining. |
| `draining -> held` | Trailing unsubmitted `.cancelled` completion executes `cow_undo` while `src_page` is still pinned (`pins > 0`), restoring `src_page.refs` from `0` back to `1` before dropping pins. |
| `held, draining -> free` | `refs == 0` and `pins == 0`. Clears `committed_tokens` and pushes page back onto `free_pages`. |

Only `bind()` increments `pins` and only `complete(token, outcome)` decrements `pins` (`abandonFaulted()` intentionally leaves pinned pages quarantined out of `free_pages`). There is no public `unpin(page_id)`.

## 4. Frozen Ledger API

- Lifecycle & Affinity:
  - `Ledger.init(allocator, LedgerConfig) !Ledger`, `deinit()`, `close() !void` (refuses while `activeLeaseCount() > 0`; closed ledger refuses `open`, `bind`, `rewind`, `attachPrefix`, `retainCommittedPages`, `retainRadixPage`).
  - `abandonFaulted() !void`, `isFaulted() bool`: owner-thread checked, idempotent fault quarantine. Marks the ledger faulted so subsequent `open`, `bindQueue`, `checkBindPool`, `bindPool`, `planBind`, `bind`, `rewind`, `attachPrefix`, `retainCommittedPages`, `retainRadixPage`, and `end` with `keep_len > 0` fail with `InvalidState`. Transitions active-leased live sequences to `.failed` (and finalizes `.ending` sequences) and clears `active_leases` without decrementing `page.pins` or returning pinned pages to `free_pages`, so `close()` and `deinit()` exit cleanly.
  - `bindQueue(queue_id: u64) !void` (single GPU queue per ledger; `queue_id == 0` is refused by both `bindQueue` and `bind` with `InvalidArgument`; the first successful `bind(queue_id, ...)` binds the ledger to `queue_id` automatically and refuses any different queue afterwards with `WrongQueue`).
  - `checkBindPool(queue_id: u64, pool_bytes_per_page: u64) !void`, `bindPool(queue_id: u64, pool_id: u64) !void`: permanent one-`KvPool`-per-`Ledger` ownership guard (`#409` K11). Once a `KvPool` binds to a `Ledger`, any second `KvPool.init` on that `Ledger` (live or after `pool1.deinit()`) is refused with `InvalidState`. A pool whose pages have another size than `LedgerConfig.bytes_per_page` is refused with `InvalidConfig`; `KvPool.bytesPerPage` gives the right value.
  - `releaseOwnerForHandoff() !void` (callable only by the current owner while 0 leases are active) + `claimOwnerThread() !void` (callable only while unowned after an externally ordered happens-before handoff; rejects theft with `error.WrongThread`).
- Sequence & Prefix Operations:
  - `open() !SeqHandle`
  - `recordRecurrentCheckpoint(handle, token_pos, state_handle) !void` (`.hybrid` only; refused with `InvalidConfig` on `.attention_only`)
  - `rewind(handle, target_len) !RewindResult` (delegates final restored position to `restore_point.restorePoint`, returning `{ new_len, rewound_tokens, freed_pages, recurrent_handle }`)
  - `attachPrefixWithCheckpoint(handle, page_ids, request_tokens, checkpoint: ?RecurrentCheckpoint) !RestorePoint` and `attachPrefix(handle, page_ids, request_tokens) !u32` (verifies every token in each candidate page against ledger `committed_tokens` and delegates final restored position to `restore_point.restorePoint`; a `null` checkpoint on `.hybrid` attaches nothing and returns `0`). `attachWholePrefix` has the parameters of `attachPrefixWithCheckpoint` and attaches all of `request_tokens`, or changes nothing and returns `TokenMismatch`.
  - `retainCommittedPages(handle, max_tokens, out_pages) !u32`, `retainRadixPage(page_id) !void`, `releaseRadixPage(page_id) !void`
  - `end(handle, keep_len, out_donated_pages) !EndResult` (`keep_len > 0` returns `ActiveLease` while leases are open and `InvalidState` if `.failed` or faulted).
- Lease Execution:
  - `planBind(items: []const BindItem, opts: BindOptions, out_needs_cow: ?[]bool) !BindPlan` (pure read-only Phase-1 validator returning `{ new_pages, cow_count, total_appends, max_pages, table_max_pages, max_pinned_bound, fits_free_pages }` and optional per-item COW decisions, shared by `bind` and external planners).
  - `bind(queue_id, items: []const BindItem, opts: BindOptions) !LeaseToken` (all-or-nothing Phase 1 returning linear `LeaseToken { id: LeaseId }`; supports `pad_max_pages` and `max_pages_limit` for replay).
  - `leaseView(lease_id: LeaseId) ?LeaseView` (read-only view keyed by `token.id`).
  - `complete(token: LeaseToken, outcome: LeaseOutcome) !void` (`LeaseOutcome = .ok | .failed | .cancelled`; idempotent per issued token, including on a faulted ledger; infallible on active leases because token capacity is reserved during `bind`).
- Inspection & Concurrency:
  - `seqState`, `seqLen`, `seqPendingLen`, `seqOpenLeaseCount`, `seqTokens`, `seqPages`, `pageState`, `pageRefs`, `pageRadixRefs`, `pagePins`, `pageCommittedTokens`, `activeLeaseCount`, `stats()`.
  - `seqTokens` and `seqPages` return borrowed slices invalidated by any subsequent mutating call (`bind`, `complete`, `rewind`, `attachPrefix`, `end`).
  - `statsAtomic() LedgerStats` (lock-free atomic snapshot safe from any thread).

## 5. Integration Architecture (Lanes A, B, C)

This section owns what has landed and what is not built. These items have landed:

- `packages/quickcache` (`#409` steps 2A–2B): `Ledger`, `RecurrentStateSlot`, `RadixPrefixCache`, `restorePoint`, and standalone tests.- `TurnSnapshot` (`packages/quickcache/src/turn_snapshot.zig`), for an engine that keeps the KV cache of the last conversation in its own slot and has recurrent state. It owns which slot is kept, the tokens, and whether the one copy of the recurrent state is valid. The engine owns the device buffer. No engine in this repository uses it yet.
- `#409` step 1 deleted the legacy `src/ext/kv_pool.zig`, `llm.KV` and `Step.appendKV`. It fenced raw `ext.llm.ropePagedKvAppend`/`ext.llm.pagedGqaAttention` behind `builtin.is_test`-only `*ForTest` helpers. A later step deleted those helpers too (see below).
- `#409` step 3: `SlotPool` and `Scheduler` in `packages/quickbatch` borrow a shared `*quickcache.Ledger` through `initWithLedger`. A standalone `init` allocates and owns its own `Ledger`. `SlotPool` keeps no copy of the KV length, the page list, a page allocator or the recurrent checkpoints. The scheduler retains radix pages with `Ledger.retainCommittedPages` and releases them with `Ledger.releaseRadixPage`. Every `SlotPool` mutator other than `deinit` checks the owner thread. `SlotPool.release` ends the ledger sequence before it removes the slot state.
- `#225` phase 2 part 3: monotonic `Context.queueId()`, and `Step`-owned `{ledger, token}` lease binding via `Step.bindKv`. Completion runs on the owner thread in `Step.wait`, `Step.finish` and `Step.abortRecording`.
- `#225` Lane A (complete):
  - `KvPool` (`packages/quickllm/src/kv_pool.zig`) borrows a `*quickcache.Ledger` and permanently binds it to one `Context` queue and `pool_id` at `init` (`#409` K11). It owns the per-layer K and V device buffers (`k_layers`, `v_layers`) and tracks live `Step` bindings (both live KV leases and capture bindings). It exposes no raw K/V GPU buffers, tensors or flat views. The one exception is `KvPool.readLayerKv`, a read-only host copy that runs only when the pool is idle, on the owner thread. `KvPool.close` and `KvPool.deinitChecked` refuse with `ActiveLease` while any lease or `Step` binding is active (`#409` K12), and `KvPool.deinit` panics in safety builds (and refuses to free buffers in ReleaseFast) if called with active bindings or leases.
  - `Step.bindKv(pool, items)` runs Phase 1 first: `ledger.bind` and the upload of the lease tables into lease-owned buffers, with no encoding and full rollback on error. Phase 2 encodes the copy-on-write page copies. An encode error aborts the `Step`, cancels the lease and frees the table buffers.
  - `Step.pagedAppend`, `Step.ropePagedAppend` and `Step.pagedAttention` take `(lease, layer, ...)`. They dispatch through `packages/quickgroup-llm-host/src/kv.zig` (`quickgroup_llm_host.kv`).
  - Contiguous KV (`LedgerConfig.contiguous_mode = true`, one page per sequence) uses the same `KvPool` and `Step` path.
  - `DoubleBufferedScheduler(Job).submitAsync` takes `*Job` (`packages/quicksilver-core/ext/scheduler.zig`; the LLM code uses `llm.Step`), and `waitSlot` calls `step.wait`. A call from another thread returns `Error.Busy` and keeps `inflight[slot]` and its KV leases.
  - Zig has no private fields, so `zigcheck` rows `KV-1` and `KV-2` keep `Step.step_cmd` and the internal encode, table and buffer members of `KvPool` out of other code.
  - The public `ext.llm.ropePagedKvAppendForTest` and `ext.llm.pagedGqaAttentionForTest` helpers and their contracts are deleted. Metal preflight advertises `.paged_kv` on `.attention` and `.append_kv` through the ledger-backed path.

Lanes A, B and C have landed. The one part not built is the C lease API (`qb_lease_bind`/`qb_lease_complete`); Lane C below says why.

- **Lane A (ledger-backed `KvPool`, `Step`, `DoubleBufferedScheduler`, contiguous mode)**: Landed (see the landed list above). `kTensor`, `vTensor`, flat views, `PagedKVCache`, `PagedSequence`, `allocPage`/`freePage`, public `unpin`, page generations, and `ext.llm.*ForTest` paged helpers are deleted; `recordCustom` and plugins receive no KV access.
- **Lane B (Replay)**: Landed (`#225` Lane B).
  - `Step.beginCapture` + `Step.bindKvForCapture` tag the three KV table tensors with reserved patch IDs (`[reserved_patch_base, reserved_patch_base + 3)`) and record `ReplayGraph.KvCaptureMeta` (`pool_id`, `batch_size`, `slot_mapping_len`, `max_pages`, reserved patch IDs) without mutating `Ledger`.
  - `ReplayGraph.isKvGraph()` identifies any KV graph (`kv_capture != null` or any kernel in `op_contract.LEDGER_GOVERNED_KERNELS`, which `packages/quickgroup-llm-host/src/kv.zig` checks against its contracts at compile time), and `ReplayGraph.replay` / `replayWithMode` refuse them (`Error.UnsupportedOperation`, zero dispatches).
  - `KvPool.replay` / `replayWithMode` validate `pool_id` and captured shape, bind a fresh ledger lease with `pad_max_pages = max_pages` and `max_pages_limit = max_pages`, pad trailing batch rows (`block_tables = -1`, `seq_lens = 0`) and trailing `slot_mapping` entries (`-1`), encode live CoW copies before replaying, fill the 3 reserved patch slots, and invoke `replayWithModeForKvPool` (confined to `packages/quicksilver-core/replay.zig` and `packages/quickllm/src/llm.zig` by `zigcheck` `KV-3`).
  - `ReplayGraph.compactGraphArena` skips patch tensors in both `bindings` and `out_specs` (`os.patchId() == null`).
- **Lane C (`quickbatch` C ABI, `quickengine` model vtable)**:
  - Landed (`#409` step 3): `SlotPool` and `Scheduler` share one `*quickcache.Ledger`, as the landed list above says.
  - Landed: `QB_ABI_VERSION` (`packages/quickbatch/include/quickbatch.h`) and `QS_MODEL_ABI_VERSION` (`packages/quickengine/include/quickengine.h`) own the current versions. Slot, radix node and radix pin handles are generation-tagged `u64` values (`qslifecycle.Handle`, the same `{ slot, generation }` layout as `SeqHandle`). A stale handle returns `QB_ERR_STALE_HANDLE`.
  - Landed (`#225` Lane C): `qb_ledger_create`/`qb_ledger_destroy`, `qb_slot_pool_create_with_ledger` and `qb_scheduler_create_with_ledger` let C callers share one `QbLedger*` across slot pools and schedulers. The ledger counts its borrowers, and `qb_ledger_destroy` returns `QB_ERR_INVALID_STATE` while any remain.
  - Landed (`#225` Lane C): `qb_radix_trim` no longer takes `out_freed_pages`. It returns only `QbTrimResult` (`freed_bytes`, `freed_pages`, `evicted_nodes`) and exposes no page IDs (`B11`).
  - `qb_lease_bind` / `qb_lease_complete`: not built, no caller. Because no C lease API exists, a C-only caller cannot advance a borrowed-ledger `QbSlotPool` via `qb_slot_advance_prefill` (`QB_ERR_INVALID_STATE`); page commits happen through the Zig `Ledger` / `KvPool` path.
  - Landed: the `quickengine` model vtable (`packages/quickengine/src/model_vtable.zig`) has `u64` handles, `free_slot(seq, keep_len, key)`, and `trim` dispatched through the worker inbox. `memory_stats` is the plugin hook, and only the worker thread calls it. The runtime publishes its result as an atomic snapshot, and `memory()` reads that snapshot from any thread (`packages/quickengine/include/quickengine.h`).

## 6. Concurrency Contract

The ledger is single-threaded and owned by the model worker thread (or the host GPU thread for `host_gpu_thread` engines). Every mutating call verifies the calling thread against `owner_thread` (`Error.WrongThread`). Cross-thread `trim` requests route through the worker inbox; monitoring calls read `statsAtomic()`.

## 7. Defect-Class Coverage Map

Every row below rests on landed code: the `Ledger` and the lanes in [section 5](#5-integration-architecture-lanes-a-b-c). `T01` also rests on the quickengine `trim` inbox.

| Failure IDs | Enforced By |
|---|---|
| `P03`, `P07`, `X01`–`X03` | Private raw kernels (`packages/quickgroup-llm-host/src/kv.zig`, `ext.llm.*ForTest` deleted, `zigcheck` `KV-2`); pins created only by `bind` and released only by Step `complete(token, outcome)` (or kept quarantined after `abandonFaulted()`). |
| `P04` | No anonymous pages (pages a pool allocates outside the ledger) in `Ledger` or `KvPool`. `KvPool` assigns no pages itself: it sizes its K/V buffers from the ledger's `num_pages` and `page_size` (`KvPool.init`), and the ledger assigns every page. |
| `P08` | `Ledger.close()` / `KvPool.close()` refuse while any active lease exists. |
| `P09`, `P10` | Whole-pool KV views deleted; tables and buffers always come from one pool + lease (`zigcheck` `KV-2`). |
| `P11`, `B08` | `SeqHandle` (`slot + generation`); retired at `maxInt(u32)` without wraparound. |
| `S03` | `len` advances only in `complete(.ok)` in bind order; single queue per pool/ledger (`Step.bindKv` refuses a pool on another queue with `WrongQueue`). |
| `S04`, `C02` | Attention `seq_lens` derived strictly from ledger committed `len` + earlier queued appends. |
| `S05` | Shrink-only `rewind(h, to)` refusing open leases; no caller-editable length copies. |
| `S09` | `block_tables`, `slot_mapping`, `seq_lens` stored in lease-owned memory. |
| `X04`, `X05` | No KV buffers reachable from `recordCustom` or plugin invoke paths (`zigcheck` `KV-2`). |
| `C01` | Contiguous KV unified under `contiguous_mode = true`. |
| `R01`, `R02`, `R04` | `Step.beginCapture` / `bindKvForCapture` tag KV tables with reserved patch IDs and record `(pool_id, B, S, max_pages)`; `ReplayGraph.replay` / `replayWithMode` refuse KV graphs; `KvPool.replay` binds a fresh lease with column + batch-row padding and live CoW (`zigcheck` `KV-3`); `compactGraphArena` skips patch tensors (`#225` Lane B). |
| `E02`, `B05` | Automatic copy-on-write on any write into a page with `refs > 1`. |
| `E07` | `attachPrefix` token-by-token verification against ledger tokens; `end(h, keep_len)` clamps to `min(keep_len, len)`. |
| `B02` | Pages allocated in Phase 1 `bind` before GPU execution. |
| `B03` | Donation / radix insert uses ledger committed `len` and full-page tokens only. |
| `B07` | `end(h, 0, null)` transitions live sequence to `ending` and pages to `draining` until pins reach 0. |
| `B10` | One shared `*Ledger` across `KvPool`, `Scheduler`, and `SlotPool`. Landed: `Scheduler`/`SlotPool` (`#409` step 3), `KvPool` (`#225` Lane A), and C-ABI `qb_ledger_create` / `qb_slot_pool_create_with_ledger` / `qb_scheduler_create_with_ledger` (`#225` Lane C). |
| `B11` | Ledger page records count radix holders in `radix_refs`; radix entries hold page IDs. `RadixPrefixCache` makes no ledger calls: `Scheduler` retains pages through `retainCommittedPages` and releases them on eviction through `releaseRadixPage` (`#409` step 3). C-ABI `qb_radix_trim` returns only `QbTrimResult` without page IDs (`#225` Lane C, `QB_ABI_VERSION = 4`). |
| `D01` | `Step.step_cmd` private (`zigcheck` `KV-1`); `DoubleBufferedScheduler(llm.Step)` takes `*Step` and completes via `step.wait` (with fail-closed `finish()`/`deinit()` on `Error.Busy`). |
| `D02` | Bind-ordered `len` advance; writing lease failure transitions sequence to `.failed` so later leases add nothing. |
| `T01` | Owner-thread check on ledger mutations; worker-inbox `trim`; lock-free `statsAtomic()`. |

## 8. Known Limits

- An external C-ABI executor's own GPU command buffers are opaque to the host ledger; `qb_lease_bind` / `qb_lease_complete` are not built (no caller).
- Caller-allocated K/V tensors passed to any public attention or KV-append op in `packages/quickgroup-ops-host/src/ops.zig` or `packages/quickgroup-llm-host/src/llm.zig`, such as `ops.sdpa` or `ops.kvAppendBf16`, are outside ledger governance.
- Kernel out-of-bounds bugs within a shared buffer remain guarded by kernel bounds checks (`S10`).
