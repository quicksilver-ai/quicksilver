# `pr3a_hint4l_moe_core`

Two `MOE-15` (`moeGroupedGemvHint4lB256`) HINT4L grouped MoE GEMV cores: `Hint4lMoeS1Core` (stage 1, `N = 1024, K = 2048`) and `Hint4lMoeS2Reuse2Core` (stage 2, `N = 2048, K = 512`, decodes each weight row once and reuses it across the routed pairs of its expert, multiplying by the router score). Both decode a 4-bit packed weight row through the constant lookup table `QS_PR3A_HINT4_LUT_G16_F32[256]` with the scale selection packed in `ms` (`uint64`), and write BF16 rows `y`. The file also holds the loaders and the store hook.

## Graph

Both are `MapCore` kinds built with `makePr3aMapGraph` in `packages/groups/fusion/src/graphs.zig` (`metal_attrs = .minimal`).

Graph `qwen4_moe15_h4l_s1_n1024_k2048` (`Hint4lMoeS1Core`):

```mermaid
flowchart LR
  subgraph G1["graph qwen4_moe15_h4l_s1_n1024_k2048"]
    in1["in slot<br/>Hint4lMoeS1N1024K2048Loader<br/>(source loader)"]
    core1["MapCore<br/>Hint4lMoeS1Core"]
    st1["store slot<br/>Hint4lMoeStore<br/>(store hook)"]
    xr["x_rot (ro)"] --> in1
    w["w (ro)"] --> in1
    ms["ms (ro)"] --> in1
    ws["ws (ro)"] --> in1
    in1 --> core1
    core1 --> st1
    st1 --> y["y (wo)"]
  end
```

Graph `qwen4_moe15_h4l_s2_n2048_k512_r2` (`Hint4lMoeS2Reuse2Core`) is the same shape of graph with loader `Hint4lMoeS2N2048K512I2Loader`; it additionally reads `scores (ro)`.

```mermaid
flowchart LR
  subgraph G2["graph qwen4_moe15_h4l_s2_n2048_k512_r2"]
    in2["in slot<br/>Hint4lMoeS2N2048K512I2Loader<br/>(source loader)"]
    core2["MapCore<br/>Hint4lMoeS2Reuse2Core"]
    st2["store slot<br/>Hint4lMoeStore<br/>(store hook)"]
    xr2["x_rot (ro)"] --> in2
    w2["w (ro)"] --> in2
    ms2["ms (ro)"] --> in2
    ws2["ws (ro)"] --> in2
    sc["scores (ro)"] --> in2
    in2 --> core2
    core2 --> st2
    st2 --> y2["y (wo)"]
  end
```

The core reads `active_exp`, `exp_off`, `num_active` and `sorted_pair` from its bindings as well; the graph declares them on the loader operands.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_rot` | `bfloat16` | stage 1: `[M, 2048]`; stage 2: `[M * TOPK, 512]` | rotated activations; stage 1 rows indexed by `id / 8`, stage 2 rows by `id` |
| `w` | `uint8` | stage 1: `[E, 1024, 1024]`; stage 2: `[E, 2048, 256]` | packed 4-bit low nibble first per byte; one row is `K/2` bytes |
| `ms` | `uint64` | stage 1: `[E, 1024, 8]`; stage 2: `[E, 2048, 2]` | one 64-bit word per block group holding 16 four-bit table-row selectors |
| `ws` | `float32` | stage 1: `[E, 1024, 8]`; stage 2: `[E, 2048, 2]` | one scale per 256-block (stage 1) or 256-block (stage 2, `K = 512`, 2 groups) |
| `active_exp` | `uint32` | `[num_active]` | active expert ids |
| `exp_off` | `uint32` | `[num_active + 1]` | CSR offsets into `sorted_pair` per active expert |
| `num_active` | `uint32` | flat | `num_active[0]` is the active expert count; grid z is `max_u` |
| `sorted_pair` | `uint32` | `[M * TOPK]` | routed pair id; stage 1 token row is `id / TOPK` (`TOPK = 8`) |
| `scores` | `float32` | stage 2: `[M * TOPK]` | router score per routed pair |
| `y` | `bfloat16` | stage 1: `[M * TOPK, 1024]`; stage 2: `[M * TOPK, 2048]` | output rows indexed by pair id |

## Parts that can be swapped

| Slot | What it must provide | File that owns the list |
|---|---|---|
| `in` | A source loader with `QS_STATIC_CONSTEXPR int kN`, `kK`, `kTop` (and `kS2Iters` for stage 2), and scalar `apply(ctx)` returning `x_rot[col_idx]`. Here `Hint4lMoeS1N1024K2048Loader` (`N=1024, K=2048, kTop=8`) and `Hint4lMoeS2N2048K512I2Loader` (`N=2048, K=512, kTop=8, kS2Iters=2`). | `node_moe15_s1_loader`, `node_moe15_s2_loader` in `packages/groups/fusion/src/graphs.zig` |
| `store` | A store hook with `apply(v, ctx)` writing `y[col_idx]`. Here `Hint4lMoeStore`. | `node_moe15_store` in `packages/groups/fusion/src/graphs.zig` |

Both nodes are Metal only (`METAL_ONLY_BACKEND`). The decode table `QS_PR3A_HINT4_LUT_G16_F32` lives in this file.

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `Hint4lMoeS1Core` | `(1, 64, max_u)` = `(1, N / 16, max_u)` | `(32, 8, 1)` (8 SIMD groups) | 0 bytes |
| `Hint4lMoeS2Reuse2Core` | `(1, 64, max_u)` = `(1, N / 32, max_u)` | `(32, 8, 1)` (8 SIMD groups) | 0 bytes |

- Template arguments: none. `N`, `K`, `K_TOP` and `S2_ITERS` come from the loader.
- Metal attributes: minimal set (`.metal_attrs = .minimal`).
- Chips: Metal only. Both use `simd_sum` and `simd_shuffle_xor` (stage 2 reduces across half-SIMD lanes 16..31).
- Zig dispatch: `launchDagMoe15` in `packages/groups/qwen4/src/candidates_pr3a.zig` (`is_s1` picks the graph; grid z is `max_u`).

## Exactness

- Decode: each byte holds two 4-bit weight indices. `qs_h4_decode16_f32(pw, m4, ...)` takes a 16-bit half of `pw` (16 codes) and a 4-bit `m4` selector, and looks up `QS_PR3A_HINT4_LUT_G16_F32[m4 * 16 + code]` in constant memory. The selector comes from a nibble of the `ms` word.
- Stage 1: `K = 2048` has `NB = 8` 256-blocks; a loop step covers 4 blocks per lane (`blk4 = lane >> 3`, `chunk32 = lane & 7`). The single-pair and 4-pair paths call `qs_h4_dot16_const_regs` on the constant table; each lane loads two 16-value activation chunks (32 K values) per step, so its `d0 + d1` covers 32 values. The 8-pair path first decodes with `qs_h4_decode16_f32` into registers and calls `qs_h4_dot16_wregs_f32`. Each step accumulates `fma(d0 + d1, ws[block], a)`; the 32 lanes reduce with `simd_sum`. Pairs are processed in batches of 8 (`p0 + 8 <= p_hi`), then 4, then 1; each routed pair is written to its own `y` row, so the batch size does not change the arithmetic.
- Stage 2: each half-SIMD group (`half_sg = lane >> 4`, 16 lanes) owns one output column (`n0 + half_sg`) and covers all `K = 512` of it: each of the 16 lanes reads 16 bytes (32 nibbles) at `w_off = sub16 * 16`, and the full 256-byte packed row is covered once. The row is decoded once per iteration (`it < S2_ITERS = 2`, two adjacent output columns per iteration) and reused for every routed pair in `[p_lo, p_hi)` of that expert (inner loop over `SORTED_PAIR`). The 16-lane sum uses `simd_shuffle_xor` with offsets 8, 4, 2, 1; `sub16 == 0` multiplies by `SCORES[id]` and stores.
- Output is rounded to `bfloat16` once at the store.
- The graphs carry the `qwen4` tag, so they compile in `mlx_safe` mode.
- Hook `apply()` is required by the graph check (element granularity); the core body does not call it.
- Parity row `MOE-15` requires `bits=same` against the pinned control.

## Tests

- `qwen4_fus: MOE-15 moeGroupedGemvHint4lB256` in `packages/groups/qwen4/src/tests_parity.zig`.
- `qwen4_fus: #667 bespoke-owned and remaining candidate KGDAG dispatch coverage` in `packages/groups/qwen4/src/tests_parity.zig`.
- Both graphs are in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` in `packages/groups/fusion/src/graphs.zig`.

## Limits

- Served shapes are fixed: stage 1 `N = 1024, K = 2048`, stage 2 `N = 2048, K = 512, S2_ITERS = 2`. Stage 1 requires `K` to be a multiple of 1024 (`g0 += 4` over `NB = K / 256`); stage 2 requires `K = 512`.
- `num_active[0]` must be at most the grid's `max_u`; the core returns early for `u >= num_active[0]`.
- Stage 1's `TOPK` is fixed at 8 (`id / K_TOP`); stage 2 indexes `x_rot` and `y` by the pair id directly.
- The decode table is a 256-entry constant array in this file; a different HINT4 variant needs its own table.
- The store hook is not called; only the loader constants matter.
- Outside `__METAL_VERSION__` the bodies are empty.
