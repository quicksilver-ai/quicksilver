# `pr2_kv_append_core`

`KvPairAppendCore` appends new K and V rows of a contiguous `[B*H, cap, 256]` KV cache in one launch. It copies `k_new` into `k_cache` and `v_new` into `v_cache` at a sequence offset, eight `bfloat16` values per thread with 128-bit loads and stores. It is the `KIT-02` (`cacheOpsAppend`) kernel of the Qwen4 fused set.

## Graph

The core is a `MapCore` kind (`Graph` `qwen4_kit02_kv_pair_append_d256`). Its `in` slot holds a source loader (`k_new`, `v_new` read-only operands) and its `store` slot holds a store hook (`k_cache`, `v_cache` read-write operands), so the graph validates like any map graph. The core body itself reads the four buffers directly from its bindings and does not call `apply()` on either hook.

```mermaid
flowchart LR
  subgraph G["graph qwen4_kit02_kv_pair_append_d256"]
    in["in slot<br/>KvPairAppendLoaderD256<br/>(source loader)"]
    core["MapCore<br/>KvPairAppendCore"]
    st["store slot<br/>KvPairAppendStoreD256<br/>(store hook)"]
    k_new["k_new (ro)"] --> in
    v_new["v_new (ro)"] --> in
    in --> core
    core --> st
    st --> k_cache["k_cache (rw)"]
    st --> v_cache["v_cache (rw)"]
  end
```

The graph is built in `packages/groups/fusion/src/graphs.zig` (`makePr2MapGraph`, `node_kit02_loader`, `node_kit02_store`). The core declares four `u32` scalar operands (`bh_cnt`, `new_len`, `cap`, `seq_off`) that reach the kernel in its `Params` struct.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `k_new` | `bfloat16` | `[B*H, new_len, 256]` | contiguous, row stride 256, read as `uint4` |
| `v_new` | `bfloat16` | `[B*H, new_len, 256]` | contiguous, row stride 256, read as `uint4` |
| `k_cache` | `bfloat16` | `[B*H, cap, 256]` | contiguous, rows written at `seq_off + s` |
| `v_cache` | `bfloat16` | `[B*H, cap, 256]` | contiguous, rows written at `seq_off + s` |

| Scalar | Type | Meaning |
|---|---|---|
| `bh_cnt` | `u32` | number of batch-head rows (`B*H`) |
| `new_len` | `u32` | rows appended per head |
| `cap` | `u32` | cache capacity in rows per head |
| `seq_off` | `u32` | first destination row |

## Parts that can be swapped

| Slot | What it must provide | File that owns the list |
|---|---|---|
| `in` | A source loader with `QS_STATIC_CONSTEXPR qs_u32 kStaticD` and a scalar `apply(ctx)` returning the `bfloat16` at `col_idx`. Here `KvPairAppendLoaderD256` with `kStaticD = 256`. | `node_kit02_loader` in `packages/groups/fusion/src/graphs.zig` |
| `store` | A store hook with `apply(v, ctx)` writing `v` at `col_idx`. Here `KvPairAppendStoreD256`, which writes to `k_cache`. | `node_kit02_store` in `packages/groups/fusion/src/graphs.zig` |

The loader's `kStaticD` is the only value the core reads from its slots. Both nodes list only the Metal backend (`METAL_ONLY_BACKEND`).

## Dispatch

- Grid: `launchDagKit02` computes `total_v4: u32 = bh_cnt * new_len * 32` and `ntgs: u32 = (total_v4 + 255) / 256`, and launches `.{ ntgs, 1, 1 }` threadgroups. The 32 is `kStaticD / 8`, the number of `uint4` vectors per row. In `KvPairAppendCore::run`, a thread returns at runtime when `tid >= total_v4`.
- Threadgroup: `.{ 256, 1, 1 }`, set by `launchDagKit02`.
- Threadgroup memory: `0` bytes (`smem_bytes = 0`).
- Template arguments: none. `V4_PER_ROW = D_STATIC / 8 = 32` is used as a power of two (`tid & (V4_PER_ROW - 1)`, `tid >> 5`).
- Metal attributes: full set (`.metal_attrs = .full`).
- Chips: Metal only. No NAX or specific GPU family required.
- Zig dispatch: `launchDagKit02` in `packages/groups/qwen4/src/candidates_pr2.zig`.

## Exactness

- No arithmetic: each thread moves one `uint4` of K and one `uint4` of V by raw bits, so the copy is bit-identical to its input.
- Row index: `s = 0` when `new_len == 1`; otherwise `s = row % new_len` and `bh = row / new_len`. The destination vector is `(bh * cap + seq_off + s) * 32 + v4_col`.
- The graph carries the `qwen4` group tag, so it compiles in `mlx_safe` mode; the copy does not depend on it. A `comptime` block in `packages/groups/qwen4/src/candidates_pr2.zig` raises `@compileError` if `qwen4_kit02_kv_pair_append_d256_metal_math_mode` is not `.mlx_safe`.
- The `KIT-02` row (`runKit02` in `packages/groups/qwen4/src/rows.zig`) compares the first `prefix_len + t_new` rows of each head of K and V byte for byte against the `launchKvAppend4D` control.

## Tests

- `qwen4_fus: KIT-02 cacheOpsAppend` in `packages/groups/qwen4/src/tests_parity.zig`.
- The graph is in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` in `packages/groups/fusion/src/graphs.zig`, so the build matrices compile it.

## Limits

- `D` is fixed at 256 (`kStaticD = 256u` in `KvPairAppendLoaderD256`). The core hard-codes `row = tid >> 5u` with no assert that `V4_PER_ROW == 32`, so another width would need its own core.
- No bounds check against `cap`, `new_len` or `seq_off` in the core or in `launchDagKit02`; the caller must supply a destination that fits. The only runtime guard is `tid >= total_v4`.
- Only contiguous K and V caches are handled. Paged or strided layouts are out of scope.
- Outside `__METAL_VERSION__` the body is empty; there is no CPU path in the core.
- The hook `apply()` functions are not called by this core, so swapping them changes only what the graph checker sees.
