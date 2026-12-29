---
name: kgdag-op-contract-dispatch
description: >-
  Fail-closed Quicksilver `op_contract` runtime dispatch, comptime ABI slot
  binding, single-CommandBuffer concurrent encoder barriers, `BufferPlan`
  scratch safety, and AOT single-`.metallib` capture (`rt_jit == 0`). Load
  when wiring any KGDAG kernel into Zig dispatch or a model forward pass.
---

# KGDAG Runtime Dispatch: `op_contract`, Single-CB Safety & AOT `.metallib`

Writing a fast `.qkh.hpp` kernel is only half the job — most real bugs in Quicksilver/Qwen4 ports come from **wiring, stride/shape mismatches, open-CB scratch overwrites, or missing AOT captures**. Follow every rule here fail-closed.

## 1. Fail-Closed `op_contract` Dispatch Pattern

Every KGDAG kernel dispatch wrapper (`groups/<family>/src/<op>.zig`) MUST validate inputs through `qs.op_contract` **before** touching the GPU encoder:

1. **Declare explicit `Arg` enum, `Dims` struct, and `OpContract`:**
   - Every operand specifies `.role` (`.buffer_ro` / `.buffer_wo` / `.buffer_rw`), `.rank` (`Rank.exact(N)`), `.dtypes` (`DTypeSet.only(...)`), `.layout` (`.row_contiguous` or `.strided`), `.extent` (`.exact` or `.at_least`), and `.in_place_with` (`null` enforces non-aliasing!).
   - Validate all dimensions with `op_contract.checkedPosDimU32` and `op_contract.checkedMulU64` (zero silent integer overflow).
2. **Never hardcode Metal buffer indices:**
   Derive every slot at comptime from the graph root so ABI drift is a compile error:
   ```zig
   const root = graphs.graph_<id>.single;
   try enc.bindPipeline(v.ticket(), pso);
   try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
   try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
   try enc.setValue(graphs.<Params>, &p, comptime common.paramsSlot(root));
   try enc.launchThreadgroups(v.ticket(), grid, tg);
   ```
3. **Check occupancy & SMEM floors at dispatch:**
   ```zig
   if (pso.simd_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
   if (pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
   ```
4. **Add comptime ABI + negative contract tests in the same file:**
   - Assert exact buffer count, `bufSlot` indices, `hasParamsBinding()`, and `addr_space` (`.constant` vs `.device_global`).
   - Test fail-closed refusal on wrong dtype, wrong rank, unaligned/bad shape, and aliasing `in == out`.

## 2. Single-CommandBuffer Concurrent Encoder Discipline

Quicksilver executes an entire forward step in **ONE CommandBuffer** (`cmd_bufs == 1`, `host_sync_drains == 0`) with a **concurrent compute encoder** (`beginComputeConcurrent`):

1. **Explicit barriers between every producer -> consumer edge:**
   Always call `enc.memoryBarrierBuffers()` after a producer dispatch before any consumer reads its output. Independent parallel branches (e.g., `k_proj`, `v_proj`, `idx_qk` reading the same input) run concurrently with **no** barrier between them, followed by ONE barrier before their consumers.
2. **CRITICAL: NEVER rewind scratch past CPU-written staging buffers inside an open CommandBuffer!**
   - **Real bug caught in production:** A chunk loop inside ONE open CB allocated `emb_raw` / `ones_lr` / `two_s` / `offs` from `ScratchCursor`, `@memcpy`/`@memset`-ed them from the CPU, encoded GPU dispatches reading them, then called `scratch.rewind(mark)` and started chunk 2. Because the CB had NOT been committed yet, chunk 2's CPU writes immediately overwrote chunk 1's inputs in unified memory before the GPU ever executed chunk 1 — producing **non-repeatable garbage text**!
   - **Invariant:** `ScratchCursor.rewind()` after `enc.memoryBarrierBuffers()` is **ONLY** legal for **pure GPU-written / GPU-read** temporaries! Any buffer populated by CPU writes (`hostSlice` `@memcpy`/`@memset`, RoPE angles, token embeddings, `gids`/`vflags`, `offs`) MUST either:
     - be allocated **before** the saved rewind mark (lifetime = whole CB), or
     - live in a dedicated **non-rewound host-staging region** for that CB, or
     - be populated by a GPU kernel (e.g., GPU embedding gather / `fillU32`) instead of host writes.
3. **Clean slot state on reset and never mutate live state during read-only verify:**
   - Speculative `draftStep` and `verifyStep` MUST be 100% read-only on live KV, QSA pool/tail, GDN state/conv, and PLE state; write candidates into dedicated capture/overlay buffers and advance all subsystems atomically in ONE commit CB.
   - `resetSlotState` must reset every cursor and zero every recurrent/ping-pong buffer that could be read before being overwritten.

## 3. Single-Owner `BufferPlan`, `DecoderProfile`, `QuickWeights` & Zero-JIT AOT `.metallib`

1. **Canonical `DecoderProfile`-driven block dispatch + orthogonal self-registered precision flags (no per-route `if/else` ladders):**
   Express each quant variation (`HINT8`, `HINT4L`, `oQ4e`, ...) via a declarative `DecoderProfile` naming its `WeightDecoder`, `ActEpilogue`, and `GateFormula`, combined with orthogonal self-registered `ENGINE_OPTIONS` switches (`prefill_precision: auto|bf16|int8`, `kv_cache: auto|bf16|q8_5`, `decode_precision: auto|bf16|int8`) so any valid combination of INT8 prefill, Q8.5 KV, and INT8/BF16 decoder can be selected via recipe or `qsrv` flags without combinatorial recipe explosion (fail-closed on unsupported combos). Run **one canonical block encoder per stage** (`HC`, `PLE`, `GDN`, `Full-Attn/QSA`, `MoE`, `LM-Head`). Never duplicate forward-pass wiring behind scattered `if (active_route == .hint8)` branches.
2. **`BufferPlan` + `dryRunVerifyScratch` at load:**
   Every scratch tensor used in a forward pass MUST be accounted for in `BufferPlan` (with phase-overlaid lifetimes so peak RAM stays minimal) and verified via `dryRunVerifyScratch` at model load so `ArenaOutOfMemory` can never happen mid-request.
3. **`QuickWeights` typed layouts:**
   Express weight tensor shapes, transposes, scale layouts, and quant formats via typed structs (e.g. `GdnStateDvDk`, `Hint4lExperts`) rather than raw untyped `qs.Tensor` bags so shape/transpose wiring bugs fail at load or compile time.
4. **Zero runtime JIT (`rt_jit == 0`) via single-source `served_capture.zig` + `qsrv` recipe verification:**
   - Never maintain a hand-typed list of kernel names for AOT compilation.
   - Drive the **exact real forward + verify + drafter + commit codepaths** inside `served_capture.zig` using the demand-paged mock HAL across **every** regime transition:
     - Decode (`M=1`), verify (`M=2..8`), narrow (`M=16, 32`), and **every prefill threshold** (e.g., `M=64, 65, 512, 2048` — remember `M > 16` triggers prefill HC split kernels even inside `encodeObserveTrunk`!).
     - Dense SDPA (`kv <= budget`) AND sparse QSA (`kv > budget`, including remainder tails `kv+1..3` and depth-11 policy thresholds).
     - Every served quant variation (`hint4l`, `hint8`, `oq4e`), quant format, and joined/unjoined fallback.
   - Fail CI / benchmark runs if `rt_jit > 0` during live serving, and confirm `qsrv` + every updated recipe (`recipes/<backend>/*.yaml`) opens and runs every quant variation (plain and drafted).
