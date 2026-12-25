# `pr3a_moe_stage1_core`

`MoeStage1B256Core` is the `MOE-06` (`moeGemvStage1B256`) HINT8 gather-GEMV. For each routed pair `(token row, expert id)` it multiplies the rotated activation row by that expert's INT8 gate/up weight row with per-256-block float scales, and writes the BF16 stage-1 result `y1`. The file also holds the loader `MoeStage1N1024K2048Tk8Loader` and the store hook `MoeStage1B256Store`.

## Graph

`MapCore` kind (`Graph` `qwen4_moe06_stage1_b256_n1024_k2048_tk8`), built with `makePr3aMapGraph` in `packages/groups/fusion/src/graphs.zig` with `metal_attrs = .minimal`. The `in` slot holds the loader and the `store` slot the store hook. The core reads the four input buffers and writes `y1` directly from its bindings; the loader supplies `kK = 2048`, `kNOut = 1024`, `kTopK = 8`.

```mermaid
flowchart LR
  subgraph G["graph qwen4_moe06_stage1_b256_n1024_k2048_tk8"]
    in["in slot<br/>MoeStage1N1024K2048Tk8Loader<br/>(source loader)"]
    core["MapCore<br/>MoeStage1B256Core"]
    st["store slot<br/>MoeStage1B256Store<br/>(store hook)"]
    x["x_rot (ro)"] --> in
    w["w_gu (ro)"] --> in
    ws["ws_gu (ro)"] --> in
    inds["inds (ro)"] --> in
    in --> core
    core --> st
    st --> y1["y1 (wo)"]
  end
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_rot` | `bfloat16` | `[M, 2048]` | rotated activation rows, contiguous |
| `w_gu` | `int8` | `[E, 1024, 2048]` | expert-major, row = 2048 `int8`, read as `uint4` (16 bytes per lane step) |
| `ws_gu` | `float32` | `[E, 1024, 8]` | one scale per 256-block of K (`NB = K / 256 = 8`) |
| `inds` | `uint32` | `[M * TOPK]` | expert id per routed pair |
| `y1` | `bfloat16` | `[M * TOPK, 1024]` | output row per routed pair |

No scalar operands: the served shape is held in comptime constants (`K = 2048`, `N_OUT = 1024`, `TOPK = 8`).

## Parts that can be swapped

| Slot | What it must provide | File that owns the list |
|---|---|---|
| `in` | A source loader with `QS_STATIC_CONSTEXPR int kK`, `kNOut`, `kTopK`, and a scalar `apply(ctx)` returning `x_rot[col_idx]`. Here `MoeStage1N1024K2048Tk8Loader`. | `node_moe06_loader` in `packages/groups/fusion/src/graphs.zig` |
| `store` | A store hook with `apply(v, ctx)` writing `y1[col_idx]`. Here `MoeStage1B256Store`. | `node_moe06_store` in `packages/groups/fusion/src/graphs.zig` |

The nodes are Metal only (`METAL_ONLY_BACKEND`).

## Dispatch

- Grid: `launchDagMoe06` launches the literal `.{ 128, total_pairs, 1 }` threadgroups. The 128 is `N_OUT / NSG = 1024 / 8`; each threadgroup holds 8 SIMD groups (`NSG = 8`), one output column `n = int(QS_BLOCK_IDX_X()) * NSG + int(sgid)` per SIMD group. The core returns at runtime when `n >= N_OUT`.
- Threadgroup: `.{ 256, 1, 1 }` (8 SIMD groups of 32 lanes).
- Threadgroup memory: `0` bytes.
- Template arguments: none; shape constants come from the loader type.
- Metal attributes: minimal set (`.metal_attrs = .minimal`).
- Chips: Metal only.
- Zig dispatch: `launchDagMoe06` in `packages/groups/qwen4/src/candidates_pr3a.zig` (`total_pairs` is `M * TOPK`).

## Exactness

- The loop runs `N_PAIRS256 = K / 512 = 4` steps. In each step the two half-SIMD groups of 16 lanes (`half_sg = lane >> 4`) each take one whole 256-block, `g = step * 2 + half_sg`; a lane covers 16 K values at `k0 = step * 512 + half_sg * 256 + sub * 16`. Each 16 values are decoded with `metal::dot` on four `float4` pairs in `K` order, then `acc = metal::fma(dot_val, ws_row[g], acc)`.
- The 32-lane `simd_sum(acc)` reduces across both half-groups; the result is rounded to `bfloat16` once at the store.
- No `top_k` normalization or activation happens here; `y1` is the raw linear output.
- The graph carries the `qwen4` tag, so it compiles in `mlx_safe` mode. A `comptime` block in `packages/groups/qwen4/src/candidates_pr3a.zig` raises `@compileError` if `qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_math_mode` is not `.mlx_safe`.
- Hook `apply()` is required by the graph check (element granularity); the core body does not call it.
- The `MOE-06` row (`runMoe06` in `packages/groups/qwen4/src/rows.zig`) compares `y1` bit for bit (`h.compareTensorsBitExact`) with the bespoke control. `FUS2_PR3A_OWNERSHIP` gives shape `M16` to `.bespoke`.

## Tests

- `qwen4_fus: MOE-06 moeGemvStage1B256` in `packages/groups/qwen4/src/tests_parity.zig`.
- The graph is in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` in `packages/groups/fusion/src/graphs.zig`.

## Limits

- Fixed served shape: `kNOut = 1024`, `kK = 2048`, `kTopK = 8` in the loader, `NSG = 8` in the core. There is no assert that `K` is a multiple of 512: `N_PAIRS256 = K / 512` drops any remainder.
- The weight is assumed to be a plain `int8` tensor with an `[E, N, K]` layout; other HINT formats or transposed layouts are not handled here.
- The store hook and the loader `apply()` are not called; only their constants matter.
- `p` (the Params struct) is unused; the graph emits no parameters. A `comptime` block in `candidates_pr3a.zig` raises `@compileError("PR 3a served-shape candidate must elide Params (zero scalars)")` if `_metal_has_params` is true.
- Outside `__METAL_VERSION__` the body is empty.
