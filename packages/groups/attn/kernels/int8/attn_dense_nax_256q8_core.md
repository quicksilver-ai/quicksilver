# attn_dense_nax_256q8_core.qkh.hpp

Metal 4.0 NAX scaled dot-product attention with INT8 Q and K and BF16 V, head dimension 256 (`DK = DV = 256`). Q has one float32 scale per `BQ`-row query tile. K has one float32 scale per 32-key block. The core computes `Q @ K^T` on the NAX INT8 path, runs an online softmax in float32, and computes `P @ V` with BF16 V. It supports causal masking, a sliding window, attention sinks, and a split over key blocks across several passes. The file holds the core `AttnDenseNax256Q8Core`, two loaders and the store `AttnDenseNax256Q8Bf16Store`.

## Graph

Built from the KGDAG. The graph file is `packages/groups/attn/src/graphs.zig`. Both graphs are map graphs. The `.in` slot is a chain: the prologue `AttnNaxTileI8Prologue` (from `packages/groups/attn/kernels/shared/attn_tiles.qkh.hpp`), a loader, and the score hook `CausalWindowScoreI8Hook` (from `packages/groups/attn/kernels/shared/attn_score_hooks.qkh.hpp`). Build matrix entry for both graphs: math order `fast_lossless`, backend `metal`, group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the tag `attn` to math mode `mlx_safe`. Metal standard: Metal 4.0.

```mermaid
flowchart LR
  subgraph IN["in slot (chain)"]
    pro["AttnNaxTileI8Prologue"] --> ld["AttnDenseNax256Q8Wm4Loader /<br/>AttnDenseNax256Q8Wm2Loader"] --> hk["CausalWindowScoreI8Hook"]
  end
  IN --> core["AttnDenseNax256Q8Core"]
  core --> st["store slot<br/>AttnDenseNax256Q8Bf16Store"]
  st --> out["out bf16 [B, H, qL, 256]"]
  st --> so["state_out f32 (non-final pass)"]
```

## Inputs and outputs

| Graph (`qs_fus__<id>`) | Loader | `WM` | `BQ` | Threadgroup | Threadgroup memory |
|---|---|---|---|---|---|
| `attn_dense_nax_256q8_wm4_bf16` | `AttnDenseNax256Q8Wm4Loader` | 4 | 64 | `(256, 1, 1)` | 16,384 B |
| `attn_dense_nax_256q8_wm2_bf16` | `AttnDenseNax256Q8Wm2Loader` | 2 | 32 | `(128, 1, 1)` | 8,192 B |

| Buffer | Type | Shape |
|---|---|---|
| `qi` | INT8 | `[B, H, qL, 256]`, row-contiguous |
| `ki` | INT8 | `[B, HKV, kL, 256]`, row-contiguous |
| `qs` | float32 | at least `B * H * NQ` (one scale per query tile) |
| `ks` | float32 | at least `B * HKV * NK` (one scale per 32-key block) |
| `v` | BF16 | `[B, HKV, kL, 256]`, last stride 1 |
| `sinks` | BF16 | `[H]`, optional |
| `state_in` | float32 | `B * H * NQ * BQ * 258`, read when not the first pass |
| `out` | BF16 | `[B, H, qL, 256]`, last stride 1 |
| `state_out` | float32 | `B * H * NQ * BQ * 258`, written when not the last pass |

- `NQ = ceil(qL / BQ)`, `NK = ceil(kL / 32)`.
- Each state row holds 256 partial output values, the running max and the running sum (258 floats).
- Params (`AttnDenseNax256Q8Params`): shape scalars (`B`, `H`, `qL`, `kL`, `gqa_factor`, `scale`, `NQ`, `NK`, `NQ_aligned`, `NK_aligned`, `qL_rem`, `kL_rem`, `qL_off = kL - qL`, `kb_begin`, `kb_end`, `window`), `flags`, and the V and output strides split into `_lo`/`_hi` u32 pairs. The params buffer is slot 9.
- `flags` bits: 1 causal, 2 sinks present, 4 first pass, 8 last pass, 16 `qL` is a multiple of `BQ`, 32 `kL` is a multiple of 32.

## Parts that can be swapped

- `.in` loader: `AttnDenseNax256Q8Wm4Loader`, `AttnDenseNax256Q8Wm2Loader`. They differ only in `kWM`. Both set `kDK = kDV = 256` and `kWN = 2`.
- `.in` prologue: `AttnNaxTileI8Prologue`. `.in` epilogue: `CausalWindowScoreI8Hook`.
- `.store`: `AttnDenseNax256Q8Bf16Store`.

## Dispatch

- Zig owner: `denseNax256Q8SdpaPass` in `packages/groups/attn/src/int8.zig`. It refuses non-NAX devices, checks shapes in `validateDenseNax256Q8Meta`, runs `op_contract.validate`, and picks the graph from `opts.wm`.
- Grid: `(NQ, H, B)` threadgroups. Threadgroup: `(WM * 2 * 32, 1, 1)`.
- The simdgroups form `WM` query-row groups of 16 rows by `WN = 2` halves of the head dimension. Each half computes a partial `Q @ K^T` over 128 channels. The two halves add their partial scores through threadgroup memory, then each half computes `P @ V` for its 128 output channels.
- One pass covers key blocks `[max(kb_begin, window start), min(causal limit, kb_end))`. The caller can split the key blocks over several passes and hand state through `state_out` and `state_in`.
- When `sinks`, `state_in` or `state_out` is not used, the dispatcher binds `v` or `out` in its slot as a placeholder. The kernel does not read it.

## Exactness

- `Q @ K^T` accumulates in int32 on the NAX unit. The core then multiplies by `qs[tile] * ks[block]` and by `scale * log2(e)`.
- The online softmax runs in float32 with base-2 exponentials. The rescale factor uses `qs_fast_exp2_f32`. A row whose new max is at most `-1e30` keeps factor 1.
- The final pass multiplies by `1 / sum`, or by 0 when the sum is 0.
- The cross-simdgroup score exchange has a fixed order. No float atomics.
- The GPU test allows `1.5e-2 * |ref| + 4e-3` against an f64 reference. For `WM = 4` only, it requires a 2-pass run to match a 1-pass run bit for bit.

## Tests

- `src/gpu_tests/attn.zig`: part A of the NAX INT8 test calls `denseNax256Q8SdpaPass`, causal, `H = 8`, `HKV = 2`. Q and K are quantized on the host with `refInt8Quant`. It needs a NAX device.
  - `WM = 4` (`qL = 80`, `kL = 192`, sinks) runs the `wm4` graph. Then it runs two passes (key blocks `[0, nk/2)` and `[nk/2, nk)`) through `state_out`/`state_in`; the output must equal the single-pass output bit for bit.
  - `WM = 2` (`qL = 50`, `kL = 140`, window 64, sinks) runs the `wm2` graph.
  - Each output element must be within `1.5e-2 * |ref| + 4e-3` of `refDense256Q8F64` in `packages/groups/attn/src/shared.zig`.
  - Part A has no planted control. The planted control in the same test belongs to the Flash-INT8 part.
- `packages/groups/attn/test/conformance_tests.zig` (host only): `validateDenseNax256Q8Meta` returns 256 and 128 threads and the right `NQ`, and refuses `wm = 1` and a window without causal. It also pins 16,384 B and 8,192 B threadgroup memory and math mode `mlx_safe` for both graphs.
- `src/zigcheck/kernel_gpu_coverage.tsv`: one `gpu-test` row per graph, marked `nax`.

## Limits

- Metal 4.0 NAX devices only (`dev.info.supportsNax()`).
- Head dimension 256 only (`static_assert` in the core). `wm` must be 2 or 4.
- `H` must be a multiple of `HKV`. Causal mode needs `kL >= qL`. A window needs causal mode.
- `B`, `H`, `qL` and `kL` must fit in i32.
