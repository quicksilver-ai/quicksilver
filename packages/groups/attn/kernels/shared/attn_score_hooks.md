# attn_score_hooks.qkh.hpp

Score-masking and verify-tree key-slot hooks for the `quickgroup-attn` attention cores. The file defines three structs in `namespace qs_hooks`: `CausalWindowScoreHook` (BF16), `CausalWindowScoreI8Hook` (INT8) and `TreePathResolverHook`. Their `apply` methods pass the value through unchanged; the cores call the static helpers `mask_score` and `resolve` instead. The file has no kernels of its own.

The sibling file `attn_score_hooks.h` holds the same mask and resolver as `qs_attn::CausalWindowScoreHook::apply` and `qs_attn::TreePathResolver::resolve`. `packages/groups/attn/msl.zig` embeds it in the two standalone units `DENSE_NAX_UNIT_MSL` and `LANE_UNIT_MSL`. Only `attn_dense_nax_bf16.metal` calls it (the mask). `attn_lane_bf16.metal` does not call the resolver.

## Graph

Hook header for KGDAG graphs in `packages/groups/attn/src/graphs.zig`. It has no graph of its own. `graphs.zig` declares three hook nodes from it:

| Hook node | Struct | Used by (loader epilogue) | Group tag, math mode |
|---|---|---|---|
| `attn_causal_window_score_hook` | `CausalWindowScoreHook` | `attn_dense_nax_bf16_dk128_dv128_wn1`, `_wn2`, `dk192_dv128_wn1` | `attn_precise`, `precise` |
| `attn_causal_window_score_i8_hook` | `CausalWindowScoreI8Hook` | `attn_dense_nax_256q8_wm4_bf16`, `_wm2_bf16` | `attn`, `mlx_safe` |
| `attn_tree_path_resolver_hook` | `TreePathResolverHook` | `attn_lane_tail_d256_bf16` | `attn`, `mlx_safe` |

All these graphs use math order `fast_lossless` in the build matrix (`DEVICE_SMOKE_GRAPHS`). `pipelineMathMode` in `src/backend/math_mode.zig` gives the math mode per group tag.

```mermaid
flowchart LR
  dense["AttnDenseNaxBf16Core"] --> m1["CausalWindowScoreHook::mask_score"]
  q8["AttnDenseNax256Q8Core"] --> m2["CausalWindowScoreI8Hook::mask_score"]
  lane["AttnLaneTailBf16Core"] --> r["TreePathResolverHook::resolve"]
  std["attn_dense_nax_bf16.metal"] --> h["attn_score_hooks.h<br/>qs_attn::CausalWindowScoreHook::apply"]
```

## Inputs and outputs

| Helper | Inputs | Output | Rule |
|---|---|---|---|
| `mask_score(score, q_pos, k_pos, window)` | float, int, int, int | float | Returns `metal::numeric_limits<float>::lowest()` if `q_pos < k_pos`, or if `window > 0` and `k_pos <= q_pos - window`. Else returns `score`. |
| `resolve(logical_k, committed_prefix, nmax, node, max_depth, paths)` | int, int, int, `uint`, int, `const device int*` | int | Returns `logical_k` when `logical_k < committed_prefix`. Returns `committed_prefix + paths[node * max_depth + rel]` when `logical_k < nmax` and `rel = logical_k - committed_prefix < max_depth`. Else returns `-1`. |

The cores reach these helpers through the loader chain (`Binding::in_t`), for example `QsChain<AttnNaxTilePrologue, Loader, CausalWindowScoreHook>`.

## Parts that can be swapped

The score hook is the epilogue of the loader chain. A replacement must give a pass-through `apply` with the right element type (`qs_bf16` or `qs_i8`) and a static `mask_score(float, int, int, int)`. A replacement resolver must give a pass-through `apply` and a static `resolve` with the signature above.

## Dispatch

- No launch of its own. The helpers are inlined into the core that calls them.
- No threadgroup memory, template arguments or function constants.
- The helpers are inside `#if defined(__METAL_VERSION__)`, so they exist only in Metal builds. The cores that use them need Metal 4.0 NAX.

## Exactness

- No arithmetic of its own. The mask returns the score or the finite minimum. The resolver only indexes `paths`.

## Tests

No test of the header alone. These GPU tests in `src/gpu_tests/attn.zig` reach the helpers through a core and check only the core's output:

- `CausalWindowScoreHook::mask_score`: the dense test (`gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL`). Its `dk128_dv128_wn1_win_sinks` case (causal, window 128), `dk128_dv128_wn2_sinks` and `dk192_dv128_wn1` (causal) cases run the KGDAG graphs that call it. The `dk128_dv128_noncausal_kl_lt_ql` case runs the same graph with causal off, where the core does not call the mask. Output must be within `1.5 * bound + 1e-3` of `refDenseSdpaF64`. The dense `dk192_dv128_wn2` and `dk256_dv256_wn2` cases use the copy in `attn_score_hooks.h` instead.
- `CausalWindowScoreI8Hook::mask_score`: part A of the NAX INT8 test runs both 256-Q8 graphs causal, the `WM = 2` case with window 64. Output must be within `1.5e-2 * |ref| + 4e-3` of `refDense256Q8F64`.
- `TreePathResolverHook::resolve`: the lane test (`gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance`) runs the lane tail with a branching tree of 16 nodes. Output must be within `1.5 * bound + 1e-3` of `refLaneRowF64` over each node's tree path. Its planted control changes V at node 0's resolved tree slot and requires node 0's output to change.

All three tests need NAX.

## Limits

- `window = 0` means no window. The mask always keeps causality. `validateDenseNaxMeta` in `packages/groups/attn/src/bf16.zig` refuses a window without causal: `if (window > 0 and !causal) return qs.Error.InvalidShape`.
- `resolve` does no bounds check on `paths`. `laneAttnSdpaD256` passes `maxd = max_depth + 1`, and `validateLaneMeta` refuses `paths` unless it is 2-D, row-contiguous, int32 and of shape `[W, max_depth + 1]`.
