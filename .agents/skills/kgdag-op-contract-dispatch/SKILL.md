---
name: kgdag-op-contract-dispatch
description: >-
  Fail-closed Quicksilver `op_contract` dispatch, comptime ABI slot binding,
  function-constant pipeline binding (`bindSpecialized`), concurrent-encoder
  barriers, arena and `BufferPlan` scratch safety, and zero runtime JIT
  (`rt_jit == 0`, no late function-constant compiles). Load when wiring any
  KGDAG kernel into Zig dispatch or a model forward pass.
---

# KGDAG Runtime Dispatch: `op_contract`, Encoder Safety and AOT

A fast `.qkh.hpp` kernel is only half the job. Many real bugs come from wiring: stride or shape mismatches, scratch reuse under an open command buffer, and pipelines that are not prepared at load. Follow every rule here fail-closed.

## 1. Fail-Closed `op_contract` Dispatch Pattern

Every KGDAG dispatch wrapper (`packages/quickgroup-<family>-host/src/`, for example `packages/quickgroup-nax-int8-host/src/dispatch.zig`) validates its inputs through `qs.op_contract` before it touches the encoder.

1. **Declare an `Arg` enum, a `Dims` struct and an `OpContract(Arg, Route, Scalars, Dims)`** (`packages/op_contract/root.zig:572`).
   - Every `ArgContract` gives `.role` (`.buffer_ro`, `.buffer_wo`, `.buffer_rw`), `.rank` (`Rank.exact(N)`), `.dtypes` (`DTypeSet.only(...)`), a per-route `.layout` (`.row_contiguous`, `.inner_unit`, `.strided`), `.extent` (`.exact` or `.at_least`) and `.in_place_with`.
   - `.in_place_with = null` means the written argument must not alias any other argument. Only a `.buffer_rw` may name a `.buffer_ro` input it may overwrite in place.
   - Check dimensions with `op_contract.checkedPosDimU32` and `op_contract.checkedMulU64` so integer overflow fails closed.
2. **Never hardcode buffer indices.** Derive every slot at comptime from the graph root, so ABI drift is a compile error.
   - The Params slot is `fusion.params.paramsSlot(root)`.
   - Buffer slots come from `fusion.params.deriveRootAbiLayout(root, .metal).buffers`. The dispatch files wrap this in a local `bufSlot(root, "name")` helper (`packages/quickgroup-nax-int8-host/src/dispatch.zig:924`).
3. **Bind through `fusion.params.bindSpecialized`, not `enc.bindPipeline`.** `Encoder.bindPipeline` refuses every pipeline compiled with Metal function constants with `Error.UnvalidatedDispatch` (`packages/quicksilver-core/encoder.zig:1091-1099`). `bindSpecialized` checks each function constant against the host `Params`, binds the pipeline, and writes `Params` to `paramsSlot(root)` (`packages/quickgroup-fusion/src/params.zig:413`). It also accepts unspecialized pipelines.
   ```zig
   const ticket = v.ticket(); // v = op_contract.validate(...) result
   try fusion.params.bindSpecialized(root, enc, ticket, pso, &p);
   try enc.setTensorReadOnly(x, comptime bufSlot(root, "x"));
   try enc.setTensor(y, comptime bufSlot(root, "y"));
   try enc.launchThreadgroups(ticket, grid, tg);
   ```
   On a request path, use `fusion.params.requireAndBindSpecialized(root, dev, cache, enc, ticket, bundle, &fc, &p)` (`params.zig:435`). It looks the pipeline up with `PipelineCache.requireBundleFc`, which never compiles and returns `Error.PipelineNotPrepared` on a miss.
4. **Check pipeline limits without refusing unknown values.**
   - Check `pso.max_tg_threads` and `pso.simd_width` against what the kernel needs.
   - Check threadgroup memory at build time: `smem_bytes` / `smem_decls` in `graphs.zig`, which `validateSmemDecls` caps at `MAX_SMEM_BYTES` (`packages/quickgroup-fusion/src/contract.zig:120`, `:206`).
   - At run time, `Pipeline.static_tg_memory_bytes` is `?u32` (`packages/quicksilver-core/device.zig:411`). Plugin pipelines report `null` (`packages/quicksilver-core/backend/registry.zig:1000`). A dispatch gate that refuses `null` refuses every plugin launch. Add such a gate only on purpose, and name the fix in its error, as the NAX BF16 dispatch does with `StaticTgMemoryUnknown` (`packages/quickgroup-nax-bf16/README.md`).
5. **Add comptime ABI tests and negative contract tests in the same file.**
   - Assert the buffer count, each slot index, `hasParamsBinding()`, and each buffer's `addr_space` (`.constant` or `.device_global`).
   - Test refusal on a wrong dtype, a wrong rank, a bad shape, and an aliased `in == out`.

## 2. Concurrent Encoder Discipline

`CommandBuffer.beginComputeConcurrent` (`packages/quicksilver-core/encoder.zig:724-729`) lets independent dispatches overlap. RAW, WAW and WAR ordering then comes only from explicit barriers.

1. **Put a barrier on every producer-to-consumer edge.** Call `enc.memoryBarrierBuffers()` after a producer and before any consumer reads its output. Independent branches that read the same input need no barrier between them. Put one barrier before their consumers.
2. **Do not reuse scratch that an open command buffer still uses.**
   - `Arena.restore(mark)` and `Arena.reset()` refuse with `Error.Busy` while an uncommitted command buffer holds the arena, and wait until committed GPU work is done (`packages/quicksilver-core/arena.zig:101-117`).
   - A host write (`Tensor.hostSlice` plus `@memcpy` or `@memset`) goes to unified memory at once. The GPU reads it only when the command buffer runs. So a buffer that the host fills for one chunk must not be filled again for the next chunk inside the same open command buffer.
   - Give each host-written buffer a lifetime of the whole command buffer, or fill it with a GPU kernel instead of host writes.

## 3. One Owner for Dispatch, Prewarm and Scratch Sizing

1. **One serving-policy function drives runtime dispatch, load-time prewarm and scratch sizing** (`AGENTS.md`, section 3, item 1). Pin every regime boundary with unit tests. A missing precondition returns a named error. It never falls back to a retired or wrong-regime kernel.
2. **Select variants with declared engine options, not route ladders.** Declare precision and format switches once in the engine's `ENGINE_OPTIONS` table of `quickengine.OptionSpec` (`docs/QUICKPACK-AUTHORING.md`, around line 118). Recipes set them through `serve.engine_options`. Refuse unsupported combinations.
3. **Size scratch with `quickweights.BufferPlan`** (`packages/quickweights/src/root.zig:531-617`). One list of `BufferSpec` entries drives `exactBytes`, the load-time `dryRunVerify` and the per-step `allocAll`, so sizing and allocation cannot drift. `dryRunVerify` returns `ArenaOutOfMemory` at load instead of during a request.
4. **Use typed weight layouts.** Use `quickweights.TypedTensor(comptime layout)` (`root.zig:118`) so that two tensors with the same rank and element count but a different axis order (for example `[B, HV, DK, DV]` and `[B, HV, DV, DK]`) are different types.

## 4. Zero Runtime JIT and No Late Function-Constant Compiles

1. **Build every KGDAG unit ahead of time.** `qs-fusion-gen` emits every graph's device source, and the `precompile-metallibs` build step compiles them into the prebuilt metallibs. Do not keep a hand-typed list of kernel names.
2. **Compile function-constant specializations at model load only.** Load code calls `PipelineCache.getOrCompileBundleFc` from the prebuilt library (`packages/quicksilver-core/device.zig:954-969`). Request code calls `requireBundleFc` or `requireAndBindSpecialized`, which fail with `PipelineNotPrepared` on a miss.
3. **Prove both counts are zero on the served path.**
   - `rt_jit == 0`: take `dev.markRuntimeCompiles()` after load and require `dev.runtimeCompileCountForNames(mark, names) == 0` after the run (`packages/quicksilver-core/device.zig:275-333`).
   - No late function-constant compile: every specialization that a request needs is compiled at load, so no request returns `PipelineNotPrepared`.
4. **Exercise every regime that the policy function can pick**, for example decode, each verify width, prompt tails and each prefill threshold, for every served format, plain and drafted. Confirm that `qsrv` with every changed recipe (`recipes/<backend>/<device>.yaml`) opens and runs each variant.
