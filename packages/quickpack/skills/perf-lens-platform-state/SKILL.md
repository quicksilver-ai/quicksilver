---
name: perf-lens-platform-state
description: >-
  Hardware, OS, GPU clock/DPM/PCIe runtime-PM, thermal, power-cap, and cold-load
  pre-flight diagnostic lens. Load BEFORE trusting any roofline % or A/B timing
  on Linux/macOS GPUs to catch D3/PCIe throttling, stuck DPM clocks, thermal or
  power caps, and single-threaded cold-start/repack bottlenecks.
---

# Performance Lens: Platform State & Cold-Start Pre-Flight

Use this lens **before** drawing conclusions from any roofline `%` or micro-optimization A/B. All other lenses assume the GPU is running at nominal clocks, link width, and memory bandwidth — if the box is silently throttled by PCIe runtime PM, stuck DPM P-states, power caps, or cold-load stalls, every kernel looks "compute- or memory-bound" for the wrong reason.

## 1. Platform Failure Modes to Audit

| Failure Mode | Signature | Concrete Example / Physics |
|---|---|---|
| **PCIe Runtime PM / D3 / DPM throttling (multi-GPU Linux)** | One GPU runs `1.5–2×` slower on VRAM upload & decode than an identical sibling card; `pp_dpm_sclk`/`pp_dpm_mclk` returns `EBUSY` | A headless secondary discrete GPU on a multi-GPU Linux host enters PCIe `D3`/`BOCO` suspend and fails to boost `mclk`/`sclk` cleanly on raw device open while the primary card runs at full boost clocks |
| **PCIe link width / gen downgrade** | Host↔device transfers or GTT/BAR reads at `1/4×–1/2×` expected speed | Slot negotiated `x4` or `Gen3` instead of `x16 Gen4/5` (`current_link_width` / `current_link_speed < max_*`) |
| **Thermal / power-cap / CPU speed-limit throttling** | Steady-state throughput drifts down across runs or trails peak despite identical dispatch profile | GPU hits junction/mem thermal ceiling, `power1_cap < power1_cap_max`, or macOS CPU thermal speed-limit (`pmset -g therm`) throttles host encoding |
| **Cold-start / model-load / repack latency** | `10–30 s` startup stalls on server boot, restarts, or benchmark sweeps | Single-threaded CPU `rep movsq` uploading `21.7 GiB` over PCIe BAR2 + scalar CPU `Q8_0→Q4_0` repack writing uncached BAR2 (`19.2 s` Qwen4 cold load), or `MAP_PRIVATE` weight/table `mmap` without `MADV_WILLNEED`/`MADV_SEQUENTIAL` |
| **Background contention / unpinned GPU** | Noisy A/B variance, unexpected VRAM/temperature spikes | A background serving daemon, sibling worker, or display compositor sharing the measured GPU without an exclusive hardware lock |

## 2. How to Measure (Mandatory Pre-Flight Before Any Roofline Claim)

1. **Linux Discrete GPUs (NVIDIA `nvidia-smi` / AMD `sysfs` — zero GPU contention)**:
   - **NVIDIA**: Check `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active --format=csv`.
   - **AMD**:
   - Check `/sys/class/drm/card*/device/{current_link_speed,current_link_width,max_link_speed,max_link_width,power_dpm_force_performance_level,pp_dpm_sclk,pp_dpm_mclk,power/runtime_status,power/control}` and `hwmon/hwmon*/{power1_cap,power1_cap_max,temp*_input}`.
   - Flag any card returning `EBUSY` on `pp_dpm_*`, `runtime_status=suspended`, `current_link_width < max_link_width`, or `sclk`/`mclk` pinned below peak under load.
2. **macOS Apple Silicon**:
   - Check `pmset -g therm` (no CPU speed limit), thermal/fan state, cool-down gate, and wired-memory / page-cache residency.
3. **Cold-start & steady-state split**:
   - Record `load_s` (process start → `READY`), first-prompt `ttft_s` (cold) vs pre-warmed `ttft_s` (steady state). Any cold vs warm gap `> 15%` flags missing `MADV_WILLNEED` or un-prewarmed host `mmap` tables (e.g., cold vs warmed sparse host-`mmap` tables jumping `2.5×`).

## 3. High-ROI Fixes (Ordered)

1. **Pin measured runs to verified full-clock hardware**:
   - On multi-GPU hosts, pin benchmarks to a verified full-clock awake GPU (`CUDA_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` / device index) or disable PCIe runtime PM (`power/control=on`), and run under exclusive GPU access.
2. **Always pre-warm before steady-state measurements**:
   - Run an unmeasured warm-up on representative diverse prompt length (e.g., `16K`, not just `1K`, when host-`mmap` sparse embedding/n-gram tables are touched) and enforce thermal cool-down (`COOL_C=40`) between runs.
3. **Cut cold-start load & repack time**:
   - Add `MADV_SEQUENTIAL` / `MADV_WILLNEED` before reading GGUF shards, use multi-threaded upload / SDMA DMA engine instead of single-core `rep movsq`, and run weight repacking on GPU (or cache pre-repacked shards) instead of scalar CPU writes over uncached PCIe BAR2.

## 4. Verification Checklist

- Log exact GPU card, `sclk`/`mclk` range, `current_link_speed`/`width`, `temp_C`, `load_s`, and pre-warm confirmation alongside every benchmark table.
- Confirm identical hardware state across A and B arms in every ABBA run.
