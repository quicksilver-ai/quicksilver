# pr2_block_quant_core

This file holds the load-time block quantizer `BlockQuantConvCore` (HEAD-04) and its hooks. It reads HINT8 quantized weights (`w_q`: INT8, `w_s`: FP32 per-block scales) and writes Q2-G64 group-64 scales and biases, or Q4-G64 group-64 scales, with the packed 2-bit or 4-bit weights. One thread processes one 64-element group of one output row.

## Graph

One real graph, `graph_qwen4_head04_hint8_to_q2_g64_k2048` (`packages/groups/fusion/src/graphs.zig`): `BlockQuantConvCore` with `.in = Hint8Block64Q2K2048Loader` and `.store = StoreQ2ScalesF16 -> StoreQ2PackedU8`.

```mermaid
flowchart LR
  wq["w_q buffer<br/>i8 [n, K]"] --> in["in slot<br/>Hint8Block64Q2K2048Loader<br/>(scale lookup)"]
  ws["w_s buffer<br/>f32"] --> in
  in --> core["BlockQuantConvCore<br/>kIsQ2=true, kStaticK=2048"]
  p["n_dim, k_dim<br/>u32"] --> core
  core --> s2["ws_q2 buffer<br/>f16, one scale per group"]
  core --> b2["wb_q2 buffer<br/>f16, one bias per group"]
  core --> st["store slot<br/>StoreQ2ScalesF16"]
  st --> pq["StoreQ2PackedU8"]
  pq --> q2["wq_q2 buffer<br/>u8 packed 2-bit"]
```

`graph_qwen4_head04_hint8_to_q4_g64_k2048` is the same core with `.in = Hint8Block64Q4K2048Loader` and `.store = StoreQ4ScalesF16 -> StoreQ4PackedU8`, writing `ws_q4` (f16 per group) and `wq_q4` (u8 packed 4-bit). Both graphs are in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` with tag `qwen4`.

## Inputs and outputs

| Graph | Buffer / scalar | Type | Shape | Layout |
|---|---|---|---|---|
| both | `w_q` | i8 | `[N][K]`, `K = 2048` in the served shapes | row-major; the core reads 64 bytes per group as 4 x `uint4` |
| both | `w_s` | f32 | one scale per (group of 256, row): indexed `[g64 >> 2][n]` | `w_s[(g64 >> 2) * N + n]` |
| Q2 | `ws_q2`, `wb_q2` | f16 | `N * (K / 64)` = `total_g` | `[idx]` with `idx = n * n_g64 + g64` |
| Q2 | `wq_q2` | u8 | `[N][K / 4]` | one packed 16-byte group at `n * (K / 4) + g64 * 16` |
| Q4 | `ws_q4` | f16 | `N * (K / 64)` | `[idx]` |
| Q4 | `wq_q4` | u8 | `[N][K / 2]` | two `uint4` stores per group at `n * (K / 2) + g64 * 32` |
| both | `n_dim`, `k_dim` | u32 scalar | | |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | a `source_loader` whose C++ hook defines `kIsQ2` and `kStaticK` compile-time constants; the core dispatches on `Loader::kIsQ2` and specializes on `kStaticK` (non-zero replaces `k_dim`; 2048 also removes the division and modulo) | `packages/groups/fusion/src/graphs.zig`: `node_head04_q2_loader`, `node_head04_q4_loader` |
| `store` | a chain: first a f16 output node (scales writer), chained to a f16 -> u8 node (packed writer). The cores write the packed output and scales directly; the store hooks own the buffer bindings and output types | `packages/groups/fusion/src/graphs.zig`: `node_head04_q2_scales`, `node_head04_q2_packed`, `node_head04_q4_scales`, `node_head04_q4_packed` |

## Dispatch

- Grid `(ntgs, 1, 1)` with `total_g = n * (k / 64)` and `ntgs = (total_g + 255) / 256`, threadgroup `(256, 1, 1)`, attributes `QS_METAL_ATTRS`, no threadgroup memory. One thread per 64-element group. The core takes `K = (StaticK != 0u) ? StaticK : p.qs__op_k_dim`, returns at runtime on `if (idx >= total_g) return;` with `total_g = N * n_g64`, and computes `n = idx >> 5u` and `g64 = idx & 31u` when `StaticK == 2048u`, otherwise a division and modulo by `n_g64`.
- The body is Metal-only (`#if defined(__METAL_VERSION__)`); other backends compile an empty body.
- Dispatched by `launchDagHead04Q2` and `launchDagHead04Q4` in `packages/groups/qwen4/src/candidates_pr2.zig`, which pass `.n_dim = n`, `.k_dim = k`. Neither launcher checks `n` or `k`.

## Exactness

- Compile mode `mlx_safe` (`qwen4` tag); a `comptime` block in `candidates_pr2.zig` raises `@compileError` if a generated PR 2 math mode is not `.mlx_safe`.
- Q2-G64: per group, `cmin` and `cmax` are the min and max INT8 values; `w_min`/`w_max` scale them by `s_blk = w_s[(g64 >> 2) * N + n]`; `qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f)` with `span = w_max - w_min`; `qb_h = half(w_min)`. `inv_s = (qs_f > 0.0f) ? (1.0f / qs_f) : 0.0f`. Each element is quantized by the shared helper `qs_quant_rne_u2((float(c) * s_blk - qb_f) * inv_s)` (Metal: `clamp(int(rint(v)), 0, 3)`) and packed four per byte, little-endian low-to-high.
- Q4-G64: `max_abs` is the max absolute INT8 value; `s_q4 = (max_abs > 0) ? (float(max_abs) / 7.0f) * s_blk : 0.0f`, stored as `half(s_q4)`; `inv_s = (max_abs > 0) ? (7.0f / float(max_abs)) : 0.0f`. Each element is `qs_quant_rne_s4_bias8(float(c) * inv_s)` (Metal: `clamp(int(rint(v)), -7, 7) + 8`) and packed two per byte.
- The half-round-before-`inv_s` steps are part of the parity contract; the graph's `qwen4` parity rows compare the generated kernel bit for bit against the bespoke controls (`HEAD-04 h8ToQ2Q4G64`).

## Tests

- `packages/groups/qwen4/src/tests_parity.zig`: `qwen4_fus: HEAD-04 h8ToQ2Q4G64` (bit-exact against the bespoke control).
- `packages/groups/qwen4/src/tests_bench.zig`: `qwen4_fus: HEAD-04 h8ToQ2Q4G64`.
- `packages/groups/fusion/src/root.zig`: `fusion: PHASE1_AOT_MATRIX has no .mlx entries and covers all four backends` (checks every `PHASE1_AOT_MATRIX` entry has `math_order != .mlx`).

No dedicated GPU test in `src/gpu_tests/` was found for the HEAD-04 graphs.

## Limits

- Only Metal runs the body; non-Metal backends compile an empty kernel.
- `kStaticK = 2048u` is fixed in both loaders, so the core always uses `K = 2048` and ignores `p.qs__op_k_dim`. The launchers still size the grid from `k / 64` and do not check `k`; a caller must pass `k = 2048`.
- `w_s` has one scale per 256-element block; `g64 >> 2u` groups four 64-element groups per scale.
