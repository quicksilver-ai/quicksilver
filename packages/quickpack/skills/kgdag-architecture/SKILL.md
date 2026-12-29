---
name: kgdag-architecture
description: >-
  Decomposing GPU kernels into composable Quicksilver KGDAG cores, loaders,
  hooks, and stores (`quickgroup_fusion`, TurboNAX v2). Load before designing
  any new fuseable kernel, refactoring a monolithic shader into a kernel group,
  or adding a quant/epilogue variant to an existing core.
---

# KGDAG Architecture: Composable Fuseable Kernels

Use this skill to decompose monolithic GPU shaders into zero-overhead, compile-time-verified **Kernel Group DAGs (KGDAGs)** via Quicksilver's `quickgroup_fusion` compiler (`packages/groups/fusion`).

## 1. Core Architectural Invariants (Non-Negotiable)

1. **One canonical block KGDAG structure across quant families; swap ONLY the quant decoder & epilogue hooks.**
   Across a model's quant family (e.g., `HINT8`, `HINT4L`/`HINT4*`, `Affine Q2/Q4/Q6/Q8`, `EXL3`, `NVFP4`), every architectural block (`HC`, `PLE`, `GDN`, `Full-Attn/QSA`, `MoE`, `LM-Head`) MUST share **ONE canonical KGDAG structure, tiling schedule, and fusion boundary**, differing only in its comptime-swapped quant hooks:
   - **Per-quant hook groups** (`quant_hint8`, `quant_hint4`, `quant_affine`, ...) own **only** format metadata, `WeightDecoder` / `WeightTileLoader` hooks, and format-specific `ActPrep` / `OutEpilogue` hooks (`Bf16Identity`, `Fwht256Rot`, `Fwht256QuantI8`, `Bf16RoundedF32`).
   - **Shared op core groups** (`hc`, `gdn`, `qsa`, `moe`, `lm_head`) own the schedule, barriers, multi-row weight reuse, verify-width expert dedup, and epilogue fusion **once**, parameterized by `(WeightDecoder, ActPrep, OutEpilogue)`.
   - Only genuinely distinct hardware MMA pipes (e.g., Apple Silicon **INT8 NAX** shared by `HINT8`/`HINT4L`/`W8A8` vs **BF16 NAX** for `Affine`/FP) keep separate prefill GEMM cores, while still sharing the same loader and epilogue hook contracts.
   - **Never copy-paste a block core per quant format** — duplicating cores per quant causes fusion drift (one quant gets inline shared expert or verify dedup while another stays unfused).
   - **Extract the fastest existing kernel verbatim — NEVER rewrite a winning schedule from scratch.** When unifying 2+ quant packs (`HINT8`, `HINT4L`, `oQ4e`, ...) or porting an existing kernel, FIRST compare all existing pack/reference implementations on `main` (grid TG count, TG size, SMEM, barriers, software prefetch, row reuse, branchless NaN-safe helpers) and lift **the fastest winning kernel verbatim** as the shared core body, parameterizing ONLY the weight-decoder and epilogue hooks. If `main` already has a fast composable KGDAG core for a served call (e.g. `encodeAttnGateMulQuantPrefill`), keep it as the single owner — NEVER write a second KGDAG kernel from scratch beside it. Never drop tuned software prefetch (`pw_nxt`/`m64_nxt`/`ws_nxt`), SMEM preloads, or high-TG grids during unification.
   - **Single owner for serving dispatch, load-time prewarm, and scratch sizing:** One serving-policy module must drive runtime dispatch, load-time FC prewarm (`rt_jit == 0`, `prewarm_late_fc == 0`), and scratch allocation so the launched kernel set and prewarmed set can never drift apart, and missing preconditions fail closed with a named error instead of silently falling back to a retired or wrong-regime kernel.
   - **Never fuse a wide block reduction/transform (like 256-col FWHT) into a weight-matrix GEMV if it collapses the threadgroup grid below GPU core count.** On an 80-core GPU, forcing `N_TILE=256` on `INTER=512` (18 TGs vs 2,304 TGs in MoE S1) or `H=2048` (8 TGs vs 128 TGs in HC L2) leaves 75–90% of cores idle to avoid a ~1 us SLC-resident epilogue. Keep the GEMV at full chip saturation and run FWHT-256 as a tiny SLC-resident epilogue (or only fuse it into vector/elementwise kernels with no weight matrix).
   - **Replace, never accumulate a 3rd kernel set:** unifying a block replaces its legacy per-pack cores in the same PR or the immediate follow-up PR.
   - **Strict verify row invariance & reachable widths:** multi-row verify/dedup kernels (`M = 2..max_verify`) may share weight reads across rows, NEVER change per-row reduction order (`M = 2..N` == `M = 1` at 0-ULP); never generate dead row-width variants beyond what a served request actually reaches.
2. **All KGDAG variants are static, build-time AOT-compiled, and `qsrv` + recipes must run every variation.**
   Recipes (`recipes/*.yaml`) are purely declarative route/option selectors (never overwriting or dynamically assembling KGDAGs at runtime). Every served quant variation (`HINT4L`, `HINT8`, `oQ4e`, plain + drafted) compiles at build time into the ONE `.metallib` (`rt_jit == 0`) and MUST be verified runnable through `qsrv` with its updated recipes.
3. **Zero-default comptime contracts & single-site `quickfusion` imports.**
   Every `KernelNode`, `NodeContract`, `SlotContract`, `MatmulTileConfig`, and `SmemArrayDecl` has **zero default field values**. Omitting any field is a Zig compile error; unknown enum integers fail closed (`fromInt`). Group `quickgroup_fusion` / `quickfusion` (`contract`, `tree`, `params`, `codegen`) imports in ONE place per file so module moves are a 1-line edit.
4. **Single-owner vocabulary (no copied enums).**
   Reuse `quicksilver`'s `DType`, `MathOrder`, `MathMode`, `BackendKind`, `op_contract.OperandRole`, and `quickformats`'s `QuantFormat` / `TransformKind`. Never define local duplicate enums.
5. **Narrowed visibility (`Node__Ctx`).**
   Each hook declares ONLY the coordinates (`needs_context: ContextMask`) and buffers/scalars (`operands`) it reads or writes. The generator emits `struct qs_hooks::<Node>__Ctx` with strictly those fields so hooks cannot silently reach across unrelated kernel state.

## 2. Choose the Right Core Family & Named Slots

Use named core slots (never positional swapping) so the 6-rule edge validator catches mismatches at comptime:

| Core Family | When to Use | Canonical Named Slots |
|---|---|---|
| `GemvCore` | Small-M / decode GEMVs (`M = 1..8`, register-blocked rows) | `.act_prepass`, `.act`, `.weight`, `.k_fold`, `.store` |
| `MatmulCore` | 2D tiled NAX / tensor-core GEMMs (`BM x BN x BK` with `MatmulTileConfig`) | `.act_prepass`, `.act`, `.weight`, `.k_fold`, `.store` |
| `MapCore` | Elementwise, reductions, fused norms/rotations, GDN, QSA, MoE coop tiles (`smem_bytes` or typed `smem_decls`, `MetalAttrProfile`) | `.in` (chainable via `QsChain`), `.store` |
| `RopeCore` | Rotary embeddings with fused KV-cache append or norm epilogues | `.epilogue` |

### `NodeRole` & `Granularity`

Match every node's `role` (`core_gemv`, `core_matmul`, `core_map`, `source_loader`, `hook_prologue`, `hook_epilogue`, `prepass_reduce`, `k_fold`, `tee_store`, `indexed_gather`, `indexed_scatter`, `fixed_point_scatter`, `stencil_conv`, `dual_loader`, `row_select_epilogue`, `bounded_topk`, `int8_attn_quant`, etc.) and `granularity`:

- `element` — per-scalar/vector element (activation, scale, cast).
- `block_1d` — 1D quant/norm/FWHT block (e.g., 256-wide Hadamard / B256 group).
- `tile_2d` — 2D MMA / cooperative weight or activation tile (`BM x BK`, `BN x BK`).
- `row_segment` — full or segmented token row (RMSNorm, softmax, router top-k, GDN step).

## 3. Decomposition Decision Rules

Before writing any code, answer these 4 questions:

1. **Does an existing core already own this schedule?**
   Check `groups/<family>/src/graphs.zig` and `groups/<family>/kernels/*.qkh.hpp`. If yes, add a new hook node + graph entry wiring it into the existing core (example: `Stage1Hint4lWeightHook` on `MoeCoopStage1DirectB256Core`).
2. **What is the fusion boundary (what stays inside registers/SRAM vs DRAM)?**
   Never split out a standalone dequant, requant, cast, or transpose pass that writes an intermediate tensor to DRAM and immediately reads it back. Fold dequant into the `.weight` hook, and fold activation/quantization/rotation into `.act_prepass` or `.store` epilogue.
3. **Does the fusion preserve hardware tile floors across ALL prompt/batch regimes?**
   Check both short (`M=1..16`, `M=1024`) and long (`M=4096..18432`) shapes! Inline weight unpack inside a `BM=64` tile wins at `M=1024` (`1.93x`), but without **row-folding** (reusing one unpacked tile across `F=4..8` row blocks) it re-unpacks the same weight tile ~8.7× at `M=17724`. Always check tile reuse factor `M_per_expert / BM` before committing to a schedule.
4. **Is the backend intersection non-empty and portable?**
   Declare `BackendMask` honestly (`metal`, `cuda`, `hip`, `rdna4_hsa`). Use `qs_kernel.h` portable macros so elementwise/loader/epilogue hooks compile cleanly across backends without `#ifdef` spaghetti.

## 4. Workflow to Add or Decompose a Kernel

1. **Map the reference math & exact reduction order** (record which ops are `.precise`/`.mlx_safe` vs `.fast` and exact rounding points).
2. **Define the nodes & graph in `groups/<family>/src/graphs.zig`** with zero-default contracts, `cpu_ref` trace hooks, `ValueType` pairs, and `smem_bytes` / `smem_decls`.
3. **Implement the `.qkh.hpp` core/hooks** (see `kgdag-hook-design`).
4. **Run the fusion codegen (`turbonax-fusion-gen` / `qs-fusion-gen`)** to emit self-contained `.metal` / `.cu` shaders + Zig `KernelBundle` manifest.
5. **Verify AIR zero-overhead & lint** (see `kgdag-air-zero-overhead`) — **0 warnings, 0 unintended outlines, exact `alloca` budget, byte-identical AIR on untouched sibling hooks**.
6. **Add fail-closed `op_contract` dispatch & AOT capture** (see `kgdag-op-contract-dispatch`).
7. **Prove 0-ULP parity & sweep real-hardware A/B across shapes** (see `kgdag-verification-parity`).

## 5. Anti-Patterns to Reject in Code Review

- Rewriting a unified core from scratch instead of lifting the fastest existing pack kernel verbatim (silently dropping software prefetch, SMEM preloads, or 2-row reuse).
- Fusing a 256-wide FWHT rotation into a weight-matrix GEMV when `N / 256` starves GPU cores (e.g., 18 TGs or 8 TGs on an 80-core chip) instead of running a ~1 us SLC-resident FWHT epilogue.
- Duplicating a 400-line `.qkh.hpp` core just to swap weight storage or output dtype.
- Passing the entire `Bindings`/`Params` struct into a simple unary hook instead of declaring narrowed `Node__Ctx` operands.
- Leaving runtime `if (mode == ...)` branches inside an inner K-loop instead of compile-time `if constexpr` on hook tags.
- Creating a kernel that only passes synthetic tiny shapes without checking `turbonax-air-check` and real model dimensions.
