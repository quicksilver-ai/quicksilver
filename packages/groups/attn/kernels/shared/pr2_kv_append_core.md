# pr2_kv_append_core.qkh.hpp

Fused K and V cache append for head size 256. One launch copies `k_new` and `v_new` into `k_cache` and `v_cache` at a sequence offset. It copies raw bits, 16 bytes (`uint4`, 8 bf16 values) per thread per tensor, so it does no arithmetic. The Qwen4 kernel group dispatches it with `launchDagKit02` in `packages/groups/qwen4/src/candidates_pr2.zig`.

## Graph

Built from the KGDAG. The graph is `qwen4_kit02_kv_pair_append_d256` in `packages/groups/attn/src/graphs.zig`: a `MapCore` with `KvPairAppendLoaderD256` in the `in` slot and `KvPairAppendStoreD256` in the `store` slot. The build matrix (`DEVICE_SMOKE_GRAPHS`, also `PHASE1_AOT_MATRIX`) lists it with math order `fast_lossless`, backend `metal` and group tag `qwen4`. `pipelineMathMode` in `src/backend/math_mode.zig` maps `qwen4` to math mode `mlx_safe`. The graph uses `metal_std = metal3_2`, the `.full` Metal attribute profile and 0 bytes of threadgroup memory.

```mermaid
flowchart LR
  kn["k_new, v_new bf16<br/>[B*H, new_len, 256]"] --> in["in slot<br/>KvPairAppendLoaderD256"]
  in --> core["KvPairAppendCore<br/>uint4 copy at seq_off"]
  core --> st["store slot<br/>KvPairAppendStoreD256"]
  st --> kc["k_cache, v_cache bf16<br/>[B*H, cap, 256]"]
```

## Inputs and outputs

| Operand | Role | Type | Shape |
|---|---|---|---|
| `k_new`, `v_new` | read-only | bf16 | `[B*H, new_len, 256]`, row-contiguous |
| `k_cache`, `v_cache` | read-write | bf16 | `[B*H, cap, 256]`, row-contiguous |
| `bh_cnt`, `new_len`, `cap`, `seq_off` | scalars | u32 | Params struct `Qwen4Kit02KvPairAppendD256Params` |

Thread `tid` copies vector `tid` of the source. Its destination vector is `(bh * cap + seq_off + s) * 32 + v4_col`, where `row = tid / 32`, `s = row % new_len` and `bh = row / new_len`. When `new_len == 1`, the core skips the division.

## Parts that can be swapped

- `.in`: `KvPairAppendLoaderD256`. The core reads `Loader::kStaticD` (256) to size a row.
- `.store`: `KvPairAppendStoreD256`.
- The core reads the four buffers through the bindings directly. The `apply` methods of the hooks are not on the copy path.

## Dispatch

- Grid `(ceil(bh_cnt * new_len * 32 / 256), 1, 1)` threadgroups, threadgroup `(256, 1, 1)`.
- `launchDagKit02` validates the tensors with `validateDagKernel` from `packages/groups/qwen4/src/controls.zig`, compiles the pipeline with the generated math mode and binds params only if the generated unit has them.
- Chips: any Metal GPU with Metal 3.2 or later.

## Exactness

- Raw bit copy. The output bits equal the input bits. Math mode does not change the result.

## Tests

- `qwen4_fus: KIT-02 cacheOpsAppend` in `packages/groups/qwen4/src/tests_parity.zig`. It runs `runKit02` in `packages/groups/qwen4/src/rows.zig`. `FUS2_PR2_OWNERSHIP` in `packages/groups/qwen4/src/candidates_pr2.zig` marks all three KIT-02 shapes `.fused_dag`, so the candidate arm calls `launchDagKit02`. The control arm calls `launchKvAppend4D` twice (K, then V). Shapes: `HKV = 2`, `cap = 320`, a 64-row prefix, and 1, 8 or 16 new rows. Rows `[0, 64 + new_len)` of each head of `k_cache` and `v_cache` must match the control bit for bit.
- `packages/groups/attn/test/conformance_tests.zig` (host only) validates the graph and counts it as one of the two `qwen4` graphs.

## Limits

- Head size is fixed at 256. The core uses `tid >> 5` and assumes 32 vectors per row.
- The core does not check `seq_off + new_len <= cap`. The caller must keep the append inside the cache.
- The core computes `bh_cnt * new_len * 32` in u32. `launchDagKit02` does the same with no overflow check.
