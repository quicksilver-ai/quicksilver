---
name: kgdag-architecture
description: >-
  Decomposing GPU kernels into composable Quicksilver KGDAG cores, loaders,
  hooks, and stores (`quickgroup_fusion`). Load before designing any new
  fuseable kernel, refactoring a monolithic shader into a kernel group, or
  adding a quant/epilogue variant to an existing core.
---

# KGDAG Architecture: Composable Fuseable Kernels

Use this skill to split monolithic GPU shaders into compile-time-checked **Kernel Group DAGs (KGDAGs)** with Quicksilver's `quickgroup_fusion` package (`packages/quickgroup-fusion`).

For a kernel package outside the Quicksilver repository, start with `qpk init --template kernel-kgdag <name>` in an empty folder. It makes one small Metal kernel with its graph, a check of the compiled shader and a GPU test.

## 1. Core Architectural Invariants

1. **One KGDAG structure per block across quant formats. Swap only the decoder and epilogue hooks.**
   Across the quant formats that a model serves (for example `mlx_q4_g64`, `hint8_h256` and `nvfp4` in `quickformats.QuantFormat`), each block of the model uses one KGDAG structure, one tiling schedule and one fusion boundary. Only its comptime hooks change.
   - **Per-format hooks** own only format metadata, the weight decoder or tile loader, and format-specific activation-prep and output-epilogue hooks.
   - **Shared op cores** own the schedule, barriers, multi-row weight reuse, verify-width dedup and epilogue fusion once, parameterized by those hooks.
   - Only a different hardware MMA pipe keeps a separate core. Example: `packages/quickgroup-nax-int8` and `packages/quickgroup-nax-bf16` are separate cores that use the same slot and hook contracts.
   - **Never copy a block core per quant format.** Copies drift: one format gets a fusion and another stays unfused.
   - **Lift the fastest existing kernel verbatim. Never rewrite a winning schedule from scratch.** Before you unify two or more formats or port a kernel, compare all existing implementations on `main`: threadgroup count, threadgroup size, SMEM, barriers, software prefetch, row reuse and branchless helpers. Lift the fastest one as the shared core body and parameterize only the decoder and epilogue hooks. If `main` already has a KGDAG core for a served call, keep it as the only owner. Never drop tuned prefetch, SMEM preloads or grid shape during unification.
   - **One owner for serving dispatch, load-time prewarm and scratch sizing** (`AGENTS.md`, section 3, item 1). The launched kernel set and the prewarmed set must not drift: `rt_jit == 0` and no function-constant pipeline compiled after load. A missing precondition fails closed with a named error. See `kgdag-op-contract-dispatch`, section 4.
   - **Do not fuse a wide block transform into a weight GEMV if it cuts the grid below the GPU core count.** Example: forcing the output tile to the 256-column width of a Hadamard transform leaves only `N / 256` threadgroups. Keep the GEMV grid full and run the transform as a small separate epilogue kernel, or fuse it only into kernels with no weight matrix. Decide with a timed A/B (`kernel-port-speed`, section 4).
   - **Replace, never add a third kernel set.** A PR that unifies a block removes the old per-format cores in the same PR or the next one.
   - **Verify rows keep the single-row reduction order.** Multi-row verify kernels (`M = 2..max_verify`) may share weight reads across rows. They must not change the per-row reduction order: each row of `M = 2..N` equals `M = 1` at 0 ULP. Do not generate row widths that no served request reaches.
2. **All KGDAG variants are static and compiled ahead of time. `qsrv` with its recipes must run every variant.**
   Recipes (`recipes/<backend>/<device>.yaml`) only select routes and options (`serve.weight`, `serve.engine_options`). They never build or change KGDAGs at run time. Every served variant is in the prebuilt metallibs, and function-constant specializations compile at model load. Check that `qsrv` with each changed recipe runs each variant, plain and drafted.
3. **Zero-default comptime contracts.**
   `KernelNode`, `NodeContract`, `SlotContract`, `MatmulTileConfig` and `SmemArrayDecl` have no default field values. Omitting a field is a compile error, and an unknown enum integer fails closed through `fromInt` (`packages/quickgroup-fusion/src/contract.zig:11-12`). Import `quickgroup_fusion` once per file and reach `contract`, `tree`, `params` and `codegen` through it, so a module move is a one-line edit.
4. **One owner per vocabulary. No copied enums.**
   Reuse `quicksilver`'s `DType`, `MathOrder`, `MathMode`, `BackendKind` and `op_contract.OperandRole`, and `quickformats`'s `QuantFormat` and `TransformKind`. `contract.zig` re-exports them (`contract.zig:23-35`).
5. **Narrowed visibility (`<Node>__Ctx`).**
   Each node declares only the coordinates (`needs_context: ContextMask`) and the buffers and scalars (`operands`) that it reads or writes. The generator emits `struct qs_hooks::<Node>__Ctx` with only those fields, so a hook cannot reach unrelated kernel state.

## 2. Choose the Core Family and Named Slots

Use named core slots, never positional ones. `validateGraph` (`packages/quickgroup-fusion/src/tree.zig`, Rules 1-6) then catches mismatches at comptime.

| Core family | When to use | Named slots |
|---|---|---|
| `GemvCore` | Small-M and decode GEMVs | `.act_prepass`, `.act`, `.weight`, `.k_fold`, `.store` |
| `MatmulCore` | 2D tiled MMA GEMMs (`MatmulTileConfig`) | `.act_prepass`, `.act`, `.weight`, `.k_fold`, `.store` |
| `MapCore` | Elementwise ops, reductions, fused norms and rotations, cooperative tiles (`smem_bytes` or typed `smem_decls`, `MetalAttrProfile`) | `.in`, `.store` |
| `RopeCore` | Rotary embeddings with a fused epilogue | `.epilogue` |

### `NodeRole` and `Granularity`

Give every node a `role` from `NodeRole` (`contract.zig:262`), for example `core_gemv`, `core_matmul`, `core_map`, `source_loader`, `hook_prologue`, `hook_epilogue`, `prepass_reduce`, `k_fold`, `tee_store`, `indexed_gather`, `indexed_scatter`, `fixed_point_scatter`, `stencil_conv`, `dual_loader`, `row_select_epilogue`, `bounded_topk` or `int8_attn_quant`. Give it a `granularity`:

- `element`: one scalar or vector element (activation, scale, cast).
- `block_1d`: a 1D quant, norm or transform block (for example a 256-wide Hadamard block).
- `tile_2d`: a 2D MMA or cooperative weight or activation tile.
- `row_segment`: a full or segmented token row (RMSNorm, softmax, router top-k).

## 3. Decomposition Decision Rules

Answer these four questions before you write code:

1. **Does an existing core already own this schedule?**
   Look in `packages/quickgroup-<family>/src/graphs.zig` and `packages/quickgroup-<family>/kernels/*.qkh.hpp`. If one does, add a hook node and a graph entry that wires it into that core. Example: `Hint4lG16TgpWeightLoader` (`packages/quickgroup-nax-int8/kernels/nax_int8_hint_loaders.qkh.hpp`) is a weight loader on the shared NAX INT8 matmul core.
2. **What is the fusion boundary?**
   Never add a separate dequant, requant, cast or transpose pass that writes a tensor to DRAM and reads it back at once. Fold dequant into the `.weight` hook. Fold activation quantization or rotation into `.act_prepass` or the `.store` epilogue.
3. **Does the fusion keep tile reuse at every served prompt length?**
   Inline weight unpack can win at short prompts and lose at long ones, where several row blocks unpack the same weight tile again. Compute the reuse factor (`rows_per_expert / BM`) at short and long lengths before you choose a schedule. See `kgdag-row-fold-and-tile-reuse`.
4. **Is the backend set non-empty and honest?**
   Declare `BackendMask` (`metal`, `cuda`, `hip`, `rdna4_hsa`) honestly. Use the `qs_kernel.h` macros (`packages/quickgroup-common/include/qs_kernel.h`) so hooks compile on each backend without `#ifdef` branches.

## 4. Workflow to Add or Split a Kernel

1. **Map the reference math and its exact reduction order.** Record the `MathMode` that the reference uses: `.fast`, `.precise`, `.mlx_safe` or `.mlx_stock` (`packages/quicksilver-core/backend/math_mode.zig:24-33`). Record its exact rounding points (see `kernel-port-numerics`).
2. **Define the nodes and the graph in `packages/quickgroup-<family>/src/graphs.zig`** with zero-default contracts, `cpu_ref` functions, `ValueType` pairs, and `smem_bytes` or `smem_decls`.
3. **Write the `.qkh.hpp` core and hooks** (see `kgdag-hook-design`).
4. **Generate the sources with `qs-fusion-gen`.** The build runs it (`zig build qs-fusion-gen` builds the tool alone). It emits self-contained device sources plus `fusion_metal_units.zig`, `fusion_kernels.zig` and `manifest.tsv`.
5. **Check AIR and warnings** with `zig build quickgroup-fusion-test` (see `kgdag-air-zero-overhead`): no unexpected outlined helpers, no unexpected allocas, and unchanged AIR on untouched sibling hooks.
6. **Add fail-closed `op_contract` dispatch and load-time prewarm** (see `kgdag-op-contract-dispatch`).
7. **Prove 0-ULP parity across shapes** (see `kgdag-verification-parity`). **Time it** with our paired speed test (see `kernel-port-speed`, section 4).

## 5. Anti-Patterns to Reject in Code Review

- Rewriting a unified core from scratch instead of lifting the fastest existing kernel verbatim, and so dropping software prefetch, SMEM preloads or row reuse.
- Fusing a wide block transform into a weight GEMV when it starves the GPU cores.
- Copying a whole `.qkh.hpp` core only to change weight storage or output dtype.
- Passing a whole `Bindings` or `Params` struct into a simple hook instead of declaring narrowed `<Node>__Ctx` operands.
- A run-time `if (mode == ...)` branch in an inner K-loop instead of `if constexpr` on a hook trait.
- A kernel that passes only small synthetic shapes and was never checked at the model's real dimensions or with `zig build quickgroup-fusion-test`.
