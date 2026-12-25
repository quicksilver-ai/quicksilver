# attn_score_hooks.h

Two header-only policy structs shared by the `quickgroup-attn` attention kernels: a score-masking policy (`CausalWindowScoreHook`) and a verify-tree physical key-slot resolver (`TreePathResolver`). Both live in `namespace qs_attn` with only inline `METAL_FUNC static` methods, so they add no kernels of their own and compile only where included.

## Graph

Not built from the KGDAG yet. The header is prepended to the `attn_dense_nax_bf16.metal` and `attn_lane_bf16.metal` units by `packages/groups/attn/msl.zig`, and their callers pick these policies directly.

```mermaid
flowchart LR
  dense["attn_dense_nax_bf16.metal<br/>dense_nax_bf16_impl"] --> mask["CausalWindowScoreHook::apply<br/>causal + sliding window mask"]
  lane["attn_lane_bf16.metal<br/>qs_attn_lane_tail_d256_bf16"] --> tree["TreePathResolver::resolve<br/>logical key -> physical slot"]
```

As a KGDAG: these would be act/store parts of an attention core; no attention core kind exists yet.

Which files include it: `DENSE_NAX_UNIT_MSL` and `LANE_UNIT_MSL` in `packages/groups/attn/msl.zig`. The QKV packed unit (`QKV_PACKED_UNIT_MSL`) includes only `attn_tiles.h` and does not use either policy.

## Inputs and outputs

| Policy | Inputs | Output | Notes |
|---|---|---|---|
| `CausalWindowScoreHook::apply(score, q_pos, k_pos, window)` | float score, int positions, int window | float | Returns `lowest()` (finite minimum) if `k_pos > q_pos` or, when `window > 0`, `k_pos <= q_pos - window`; else the score. |
| `TreePathResolver::resolve(logical_k, committed_prefix, nmax, node, max_depth, paths)` | int positions, `uint node`, `const device int* paths` | int physical slot | Committed keys map to themselves; otherwise returns `committed_prefix + paths[node * max_depth + rel]`; returns `-1` when out of range. |

## Parts that can be swapped

| Use | What a replacement must provide | Owner of the list |
|---|---|---|
| Dense score mask | `static inline float apply(float score, int q_pos, int k_pos, int window)` | `attn_dense_nax_bf16.metal` (`dense_nax_bf16_impl` template parameter `ScoreHook`; graph instantiates `CausalWindowScoreHook`) |
| Tree path lookup | `static inline int resolve(int logical_k, int committed_prefix, int nmax, uint node, int max_depth, const device int* paths)` | `qs_attn_lane_tail_d256_bf16` calls `qs_attn::TreePathResolver::resolve` by name |

## Dispatch

- No kernels and no launch configuration of its own: these are inline helpers inlined into the calling kernel.
- No threadgroup memory, template arguments or function constants.
- Chips: inherited from the caller; `attn_dense_nax_bf16` needs Metal 4.0 NAX, `attn_lane_bf16` needs Metal 4.0 NAX, and the header itself compiles on any Metal target.
- Zig dispatch: none for the header itself; see `attn_dense_nax_bf16.md` and `attn_lane_bf16.md`.

## Exactness

- No arithmetic of its own: the mask returns either the score or the finite minimum (`metal::numeric_limits<float>::lowest()`), and the resolver only indexes `paths`.
- `TreePathResolver::resolve` treats `logical_k < committed_prefix` as a committed key, `committed_prefix <= logical_k < nmax` as a tree position `rel < max_depth`, and anything else as absent (`-1`).
- The dense and lane GPU tests in `src/gpu_tests/attn.zig` exercise the mask (causal, window, sinks) and the tree resolver (verify tree paths).

## Tests

- `gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL` in `src/gpu_tests/attn.zig`.
- `gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance` in `src/gpu_tests/attn.zig`.
- No direct unit test of the header alone: No test found.

## Limits

- `CausalWindowScoreHook` assumes `window` is 0 for no window; it never unsets causality. `validateDenseNaxMeta` refuses a sliding window without causal at run time: `if (window > 0 and !causal) return qs.Error.InvalidShape`.
- `TreePathResolver::resolve` does no bounds check on `paths`. The lane tail passes `p.maxd = max_depth + 1` as its `max_depth` argument, and `validateLaneMeta` refuses at run time any `paths` with `paths.shape[0] != W or paths.shape[1] != max_depth + 1` (or that is not 2-D and row-contiguous).
- The header includes `<metal_stdlib>` only; it is not portable to CUDA or HIP.
