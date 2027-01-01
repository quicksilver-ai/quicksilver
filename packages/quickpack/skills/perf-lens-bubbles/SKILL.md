---
name: perf-lens-bubbles
description: >-
  Inter-dispatch and inter-phase GPU idle-bubble diagnostic lens. Load when
  profiling reveals empty gaps on the GPU timeline, micro-kernel dispatch storms,
  host-encoding overhead, per-step allocation/page-fault pauses, cold pipeline
  compiles, or serial tail phases.
---

# Performance Lens: Idle Bubbles

Use this lens to remove **idle time on the GPU timeline**: time lost *between* kernels to launch overhead, host encoding, dispatch storms, allocator or page-fault pauses, and small serial tails, not inside one kernel's math.

## 1. Bubble classes to audit

| Bubble class | Signature | Typical root cause |
|---|---|---|
| **Dispatch or tiny-threadgroup storm** | Thousands of tiny dispatches per chunk or step, or very many one-wave threadgroups that exit at once | Launches per head, per group, per slot or per micro-op, or an oversized 1D grid that launches empty threadgroups. |
| **Host encoding or CPU-prep bubble** | The CPU takes longer to build, prepare or encode the next phase than the GPU takes to run the previous one | Heavy synchronous host work between GPU chunks: CPU embedding lookups or hashing, tokenization that holds a lock, or unbuffered IPC writes. |
| **Allocator or page-fault bubble** | Intermittent spikes, or a cold TTFT cliff on the first use of a shape, buffer or mapped table | Large scratch buffers allocated per chunk or per layer instead of a persistent arena, or mapped weights and tables read without a read-ahead hint or a pre-warm. |
| **Serial tail and constant glue** | Short, low-parallelism kernels, or constant buffers filled only to satisfy a general kernel signature | Standalone `astype`, `reshape`/`copy`, `concat`, `slice`, `scale` or norm kernels, or tiny one-threadgroup reductions, serialized before the next GEMM. |
| **Cold pipeline compile** | TTFT spikes on the first prompt or on a new shape | A pipeline compiled on the request path. Specialized pipelines must be compiled at model load from the prebuilt `.metallib` (`rt_jit == 0`). Request paths use `requireBundleFc` or `quickgroup_fusion.params.requireAndBindSpecialized`, which cannot compile and fail with `Error.PipelineNotPrepared` (`packages/quicksilver-core/device.zig`, `PipelineCache.getOrCompileBundleFc`). |

## 2. How to measure

1. **Phase gaps and real dispatch counts:**
   - Do not confuse phase calls, framework ops (views, slices and checks inflate them) and real kernel dispatches. Count real dispatches separately.
   - Audit host encoding whenever a phase has a large CPU gap, or whenever small host uploads (`mlx_array_new_data`) appear inside per-layer loops.
2. **Launch-cost bound:** multiply the real dispatch count by a per-dispatch cost measured on the box. That bounds what removing launches can save.
3. **Timeline:** use the command-buffer GPU start and end times to sum the idle gaps between consecutive work.

## 3. Fixes, in order

1. **End dispatch storms by batching launches:**
   - Turn loops over heads, groups, slots or spans into one dispatch with a 2D or 3D grid. Pack tiny one-wave elementwise kernels into wider threadgroups with exact bounds, so no threadgroup is empty.
   - Fuse short chains (sort + scan + scatter, norm + quantize, gate-up + activation + quantize) into one kernel.
2. **Remove host-encoding and CPU-prep bubbles:**
   - Prepare pipelines, descriptors and static shapes at load time. Do not allocate strings, maps or kernel configs inside hot loops.
   - Move CPU-heavy prep (embedding lookups, n-gram hashing, gathers) to a GPU kernel, or double-buffer it on a background thread while the GPU runs the current chunk. Measure tokenizer and IPC latency separately (client TTFT minus engine prefill time).
   - Advise read-ahead and pre-warm mapped tables, so first-chunk page faults do not stall steady-state TTFT.
3. **Reuse persistent scratch:** size the layer scratch (activations, Q/K/V, MoE intermediates) once in an arena, and stop per-layer allocation. `Arena.reset` and `Arena.restore` wait for the GPU work that holds the arena (`packages/quicksilver-core/arena.zig`), so do not call them between submits on the hot path.
4. **Remove standalone glue passes:** fold `astype`, `concat`, dequant and requant into the producer's epilogue or the consumer's prologue.

## 4. Verification checklist

- Report the total dispatches, the CPU gap and the unprofiled prefill and decode tok/s before and after.
- Confirm that peak memory did not grow when you added persistent scratch.

## 5. Known illusions

- **Sync-profiler gaps:** a profiler that calls `mlx_synchronize()` per phase creates host gaps that do not exist in async production. Check a CPU gap against unprofiled wall time before you build a fix.
- **Framework op counts:** views, slices and host checks inflate op counts. Count real kernel dispatches before you estimate the launch savings.
- **Off-critical-path dispatches:** cutting launches on a branch that runs in parallel inside a concurrent encoder does not shorten the timeline. Confirm that the chain is on the critical path.
