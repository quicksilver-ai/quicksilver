---
name: perf-lens-bubbles
description: >-
  Inter-dispatch and inter-phase GPU idle-bubble diagnostic lens. Load when
  profiling reveals empty gaps on the GPU timeline, micro-kernel dispatch storms,
  host-encoding overhead, per-step allocation/page-fault pauses, or serial tail
  phases.
---

# Performance Lens: Idle Bubbles

Use this lens to eliminate **dead air on the GPU timeline** — milliseconds lost *between* kernels (launch overhead, host encoding latency, dispatch storms, allocator/page-fault hiccups, and tiny serial tails) rather than inside any single kernel's math.

## 1. Bubble Classes to Audit

| Bubble Class | Signature | Typical Root Cause |
|---|---|---|
| **Dispatch / tiny-WG storm** | Thousands of tiny dispatches per chunk/step (e.g., `22,111` `attn_core`, `QSA_B_MAX=8` firing `3,264/4,458` `barrier=1` PM4 dispatches/chunk) OR millions of 1-wave WGs with high early-exit rates (`k_swiglu_q8` `872M` WGs @ 16K, `39%` immediate `s_endpgm`) | Per-head, per-group, per-slot, or per-micro-op launches (`< 10 µs` each), or oversubscribed 1D grids launching empty 1-wave WGs that saturate the shader-engine WG launcher |
| **Host encoding / CPU-prep / GIL bubble** | CPU thread takes longer to build graphs, hash n-grams, dequantize embeddings over PCIe WC/GTT, tokenize under the Python GIL, or encode commands than the GPU takes to execute the prior phase | Heavy synchronous host work between GPU chunks (e.g., 22 ms CPU host-lookup gap, scalar CPU `embed_tokens` writing PCIe BAR while GPU idles, pure-Python char-by-char tokenization with zero BPE word cache holding the GIL and starving concurrent SSE threads, or unbuffered multi-`SYS_write` IPC) |
| **Allocator / page-fault bubble** | Intermittent 5–50 ms spikes or cold-start TTFT cliffs on first use of a new shape, large buffer, or host-`mmap` table | Re-allocating large scratch buffers per chunk/layer instead of a persistent arena, or reading `MAP_PRIVATE` host-`mmap` weight or sparse embedding tables without `MADV_WILLNEED` or steady-state pre-warming |
| **Serial tail & constant-materialization glue** | Short, low-parallelism cleanup kernels or `sc.ones(L)` constant buffers allocated/filled just to satisfy a general kernel signature | Standalone `astype`, `reshape`/`copy`, `concat`, `slice`, `scale`, `rms_norm`, `sc.ones(L)`, or tiny 1-TG reduction kernels serialized before the next GEMM |
| **Cold PSO / JIT compilation bubble** | First-prompt TTFT spikes or unexpected pauses on new template shapes | Runtime Metal shader compilation on the critical path instead of precompiled `.metallib` or load-time PSO warmup |

## 2. How to Measure

1. **Phase-level gap & real dispatch density**:
   - **Never confuse phase `calls`, framework `ops` (inflated by views/slices/config checks), and `real_kernel_dispatches`!** Separate `real_kernel_dispatches` from `host_ops_per_dispatch`.
   - Flag dispatch storms when `real_kernel_dispatches > 500` AND `avg_us_per_dispatch < 25 µs`.
   - **Trigger host-encoding bubble audit independently** whenever `cpu_gap_ms > 2 ms` OR `> 10%` of phase time OR tiny host uploads (`mlx_array_new_data` / `sc.ints`) appear inside span/layer loops (even if `avg_us_per_dispatch >> 25 µs`, as in `attn_core`).
2. **Launch-overhead floor**:
   - Multiply total `dispatches × 2–3 µs` to bound raw dispatch-storm tax (e.g., `47,870` dispatches × `2 µs` ≈ `95 ms` of pure dispatch/encode budget!).
3. **Timeline trace (`xctrace` / `MTL4CounterHeap`)**: Visually or programmatically sum inter-dispatch idle gaps (`next.start_ns - prev.end_ns > 0`).

## 3. High-ROI Fixes (Ordered)

1. **Kill dispatch storms by batching/coalescing launches**:
   - Turn per-head, per-group, per-slot, or per-span loops into a single 2D/3D grid dispatch (`grid.y`/`grid.z = n_groups`, `QSA_B_MAX: 8 → 64`), and pack tiny 1-wave elementwise kernels to 4–8 waves/WG with exact bounds (zero empty WGs).
   - Fuse multi-step micro-chains (`sort + scan + scatter`, `norm + quantize`, `join + quantize`, `combine + hc_expand + norm`, `ffn_gu + swiglu + quant`) into one kernel (shape-matched fused kernels).
2. **Eliminate host-encoding & CPU-prep bubbles**:
   - Precompile/cache PSOs, command descriptors, and static shapes at load time (never allocate strings, maps, or Metal kernel configs dynamically inside tight loops if avoidable).
   - Move CPU-heavy prep (token embedding, n-gram hashing/gather) to a GPU kernel or double-buffer `host_buf[2]` on a background CPU thread overlapped with GPU chunk `c`. Always measure tokenizer/IPC latency separately before blaming or ignoring it (`client_ttft_s - engine_prefill_s`).
   - Add `MADV_WILLNEED` (and pre-warm) on host-`mmap` tables so first-chunk page faults never stall steady-state TTFT.
3. **Reuse persistent scratch arenas / preallocated regions**:
   - Keep layer scratch buffers (`x1`, `q/k/v`, MoE intermediates) in a fixed arena sized at chunk start; eliminate per-layer alloc/free churn and OS page faults.
4. **Zero standalone glue passes**:
   - Never leave standalone `astype`, `concat`, `dequant`, or `requant` dispatches between major kernels — fold them into the producer's epilogue or consumer's prologue.

## 4. Verification Checklist

- Report total `dispatches`, `cpu_gap_ms`, and unprofiled live `prefill_tok_s` / `decode_tok_s` before vs. after.
- Confirm peak memory (`peak_footprint_gb`) did not grow when adding persistent scratch/arena buffers.

## 5. Known Illusions (False-Positive Traps)

- **Sync-Profiler Overlap Illusion**: Phase profilers that insert per-phase `mlx_synchronize()` create artificial host bubbles that vanish in async production (a `22 ms` reported host-lookup CPU gap → `0 ms` live). *Rule*: Validate CPU-bubble ROI against unprofiled wall-time gaps before engineering fixes.
- **Framework `ops` / `calls` vs. `real_kernel_dispatches` Illusion**: High framework op counts (views, slices, host guards — e.g., `22,111` `attn_core` ops) inflate apparent launch overhead. *Rule*: Measure `real_kernel_dispatches` separately from framework ops before estimating dispatch-tax savings.
- **Off-Critical-Path Dispatch Illusion**: Cutting launches on a parallel branch hidden inside a concurrent encoder (`pf_route`) does not shorten the GPU timeline. *Rule*: Confirm the dispatch chain sits on the critical path.
