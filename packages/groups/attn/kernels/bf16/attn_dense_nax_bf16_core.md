# attn_dense_nax_bf16_core.qkh.hpp

Dense BF16 scaled dot-product attention for Apple Metal 4.0 NAX matrix units, as a KGDAG core. It computes `O = softmax(scale * Q K^T + mask) V` for `(DK, DV)` = `(128, 128)` and `(192, 128)`, with optional causal or sliding-window masking, learned sinks, and a multi-pass state handoff over key-block ranges. The Zig dispatch `denseNaxSdpaPass` in `packages/groups/attn/src/bf16.zig` records it. The shapes `dk192_dv128_wn2` and `dk256_dv256_wn2` stay hand-written in `attn_dense_nax_bf16.metal`.

## Graph

Built from the KGDAG. The 3 graphs are in `packages/groups/attn/src/graphs.zig`: `graph_attn_dense_nax_bf16_dk128_dv128_wn1`, `graph_attn_dense_nax_bf16_dk128_dv128_wn2` and `graph_attn_dense_nax_bf16_dk192_dv128_wn1`. Each one is a `core_map` graph with core `AttnDenseNaxBf16Core`, Metal 4.0 (`metal4_0`), attribute profile `minimal`. The build matrix (`DEVICE_SMOKE_GRAPHS`, also `PHASE1_AOT_MATRIX`) lists them with math order `fast_lossless`, backend `metal` and group tag `attn_precise`. `pipelineMathMode` in `src/backend/math_mode.zig` maps `attn_precise` to `precise`.

```mermaid
flowchart LR
  subgraph G["KGDAG: AttnDenseNaxBf16Core"]
    pro["in prologue<br/>AttnNaxTilePrologue"] --> ld["in slot<br/>AttnDenseNaxBf16Dk*Loader"]
    ld --> epi["in epilogue<br/>CausalWindowScoreHook"]
    epi --> core["AttnDenseNaxBf16Core<br/>Q@K^T, mask, online softmax, P@V"]
    core --> st["store slot<br/>AttnDenseNaxBf16Store"]
  end
  qkv["q, k, v bf16; sinks bf16; state_in f32"] --> ld
  st --> o["out bf16 or state_out f32"]
```

## Inputs and outputs

| Operand | Type | Shape | Layout |
|---|---|---|---|
| `q` | bfloat16 | `[B, H, qL, DK]` | Strides `q_str0..2`; last stride must be 1. |
| `k` | bfloat16 | `[B, HKV, kL, DK]` | Strides `k_str0..2`; last stride must be 1. |
| `v` | bfloat16 | `[B, HKV, kL, DV]` | Strides `v_str0..2`; last stride must be 1. |
| `sinks` | bfloat16 | `[H]` | Optional; the dispatcher binds `q` when absent. |
| `state_in` | float32 | `[B, H, NQ, BQ, DV + 2]` row-contiguous | Optional; `DV` accumulators, then max and sum per row. The dispatcher binds `out` when absent. |
| `out` | bfloat16 | `[B, H, qL, DV]` | Strides `o_str0..2`. |
| `state_out` | float32 | same as `state_in` | Optional; the dispatcher binds `out` when absent. |

Params: `AttnDenseNaxBf16Params`, derived by `HostParamsType` from the graph: `B`, `H`, `DK`, `DV`, `qL`, `kL`, `gqa_factor`, `scale`, `NQ`, `NK`, `NQ_aligned`, `NK_aligned`, `qL_rem`, `kL_rem`, `qL_off`, `kb_begin`, `kb_end`, `window`, `flags`, and the 64-bit strides of `q`, `k`, `v`, `out` as `_lo`/`_hi` u32 pairs. The dispatcher binds buffers by name through `bufSlot`; a comptime assert in `bf16.zig` pins the params slot at buffer 7. `flags` bits: `CAUSAL` 1, `HAS_SINKS` 2, `FIRST_PASS` 4, `LAST_PASS` 8, `ALIGN_Q` 16, `ALIGN_K` 32.

## Parts that can be swapped

- `.in` prologue: `AttnNaxTilePrologue` (tile type, `Exp2SubOp`, `SumOp`, `MulOp`, `unpack_i64`, `neg_inf`) from `packages/groups/attn/kernels/shared/attn_tiles.qkh.hpp`.
- `.in`: `AttnDenseNaxBf16Dk128Dv128Wn1Loader` (`WM = 4, WN = 1`), `AttnDenseNaxBf16Dk128Dv128Wn2Loader` (`WM = 2, WN = 2`), `AttnDenseNaxBf16Dk192Dv128Wn1Loader` (`WM = 4, WN = 1`).
- `.in` epilogue: `CausalWindowScoreHook::mask_score` from `packages/groups/attn/kernels/shared/attn_score_hooks.qkh.hpp`.
- `.store`: `AttnDenseNaxBf16Store` (`out` and `state_out` pointers).

## Dispatch

- Grid: `denseNaxSdpaPass` launches `.{ nq, h, b }` threadgroups of `.{ shared.DENSE_THREADS, 1, 1 }` (128) threads. `validateDenseNaxMeta` sets `wm = 4 / wn`, `bq = 16 * wm` and `nq = ceilDiv(qL, bq)`. `wn` defaults to 2 when `DK == 256`, else 1.
- Threadgroup memory: 0 B at `WN == 1` and 8,192 B at `WN == 2` (the `xchg` buffer that sums the two half-head score fragments). These are the `smem_bytes` of the graphs. The core has two `run` overloads, one without and one with the shared pointer.
- Constants: `kU = 16`, `BK = 32`, `TQ = 1`.
- Before launch, `checkPsoOccupancy` refuses a pipeline whose thread execution width is not 32, whose thread limit is below 128, or whose static threadgroup memory is above `shared.TGP_SRAM_LIMIT_BYTES`.
- Chips: Apple GPU with Metal 4.0 NAX. `denseNaxSdpaPass` returns `UnsupportedOperation` when `!dev.info.supportsNax()`.
- Variant choice: `selectDenseNaxVariant` maps `(DK, DV, wn)` to a variant; `denseNaxSdpaPass` sends the three graph variants to `dispatchDenseNaxGraph` and the two hand-written ones to `dispatchDenseNaxStandalone`.

## Exactness

- Math mode: `precise` (group tag `attn_precise`). The conformance test checks the generated math mode for all three graphs.
- Scores use `scale * log2(e)` and `qs_fast_exp2_f32`. The online softmax rescale factor is 1 when the new max is at or below `-1e30`, else `qs_fast_exp2_f32(old - new)`. Sinks start the running max at `sinks[h] * log2(e)` with sum 1.
- The store rounds fp32 to BF16 with `qs_f32_to_bf16_rne`.
- The core body follows `dense_nax_bf16_impl` in `attn_dense_nax_bf16.metal` step for step. No test compares the two paths with each other.
- The GPU test compares the graph variants with the f64 reference `refDenseSdpaF64` inside a per-element bound. It does not run the two-pass handoff on a graph variant.

## Tests

- The dense test in `src/gpu_tests/attn.zig` (`gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL`) calls `denseNaxSdpaPass` with `wn_override` set. Four of its six cases reach a graph variant:
  - `dk128_dv128_wn1_win_sinks` (causal, window 128, sinks), `dk128_dv128_wn2_sinks` (causal, sinks), `dk192_dv128_wn1` (causal), and `dk128_dv128_noncausal_kl_lt_ql` (non-causal, `kL = 40 < qL = 64`).
  - Each output element must be within `1.5 * bound + 1e-3` of `refDenseSdpaF64` in `packages/groups/attn/src/shared.zig`. The reference gives the per-element bound.
  - The two-pass bit-for-bit check and the planted control run only in the `dk256_dv256_wn2_twopass` case, which goes to the hand-written kernel (see [attn_dense_nax_bf16](attn_dense_nax_bf16.md)).
  - The test needs NAX.
- In `packages/groups/attn/test/conformance_tests.zig` (host only, no GPU): the generated-unit test pins `smem_bytes` (0, 8,192, 0) and the `precise` math mode of the three graphs; the manifest test validates every graph and counts 3 `attn_precise` entries; `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)` calls `validateDenseNaxMeta` (non-causal `kL < qL` gives `qL_off = -32`; it refuses causal with `kL < qL`, a window without causal, and a short `state_out`).

## Limits

- Graph variants: only `(DK, DV, wn)` = `(128, 128, 1)`, `(128, 128, 2)` and `(192, 128, 1)`. `(192, 128, 2)` and `(256, 256, 2)` use the hand-written kernels. Any other shape returns `UnsupportedOperation`.
- Compile-time `static_assert`s: `WN == 1 || WN == 2`, `TD * kU * WN == DK`, `TDV * kU * WN == DV`, `TDV % 2 == 0`.
- Run-time checks in `validateDenseNaxMeta` that return `InvalidShape`: any of `q`, `k`, `v`, `out` not 4-D or with `strides[3] != 1`; zero `B`, `H`, `HKV`, `qL` or `kL`; `H % HKV != 0`; mismatched batch, head, length or head-dim shapes; `causal and kL < qL`; `window > 0 and !causal`; `wn` not 1 or 2; `kb_begin > kb_end or kb_end > nk`. A non-BF16 `q`, `k`, `v`, `out` or `sinks` returns `InvalidDType`.
- `state_in` is required when `!first_pass` and `state_out` when `!last_pass`: float32 (else `InvalidDType`), row-contiguous and at least `B * H * nq * bq * (DV + 2)` elements (else `InvalidShape`).
- Partial tiles: `ALIGN_Q` is set only when `qL % bq == 0`, `ALIGN_K` only when `kL % 32 == 0`. Without them the core uses `load_rows`/`store_rows` with `qL_rem` and `kL_rem`.
