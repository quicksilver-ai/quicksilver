---
name: perf-lens-platform-state
description: >-
  Hardware, OS, GPU power-state, PCIe link, thermal, power-cap and cold-load
  pre-flight lens. Load BEFORE trusting any roofline % or A/B timing on Linux or
  macOS GPUs, to catch idle or throttled GPUs, link downgrades, thermal or power
  caps, shared GPUs and slow cold starts.
---

# Performance Lens: Platform State and Cold Start

Use this lens **before** you draw conclusions from a roofline `%` or an A/B. The other lenses assume that the GPU runs at its normal clocks, link width and memory bandwidth. If the box is idle, throttled or shared, every kernel looks compute-bound or memory-bound for the wrong reason.

## 1. Failure modes to audit

| Failure mode | Signature | Cause |
|---|---|---|
| **GPU power state or clock throttling** | One GPU runs slower than an identical sibling, or a probe runs slower after a pause | The GPU drops to an idle state between runs, or a discrete GPU stays in a low power state and does not boost. On M5 Ultra, a pause of 60 ms or longer drops the GPU to an idle state (`docs/METAL-EPIC.md`, "Evidence for every performance decision"). |
| **PCIe link downgrade (discrete GPUs)** | Host-device transfers run far below the expected speed | The slot negotiated a narrower link or an older PCIe generation than the card supports. |
| **Thermal or power cap** | Throughput drifts down across runs, or trails peak with the same dispatch profile | The GPU or the CPU reaches a thermal or power limit. A throttled CPU also encodes commands slower. |
| **Slow cold start** | Long stalls on server boot, restart or benchmark sweeps | Single-threaded weight upload or repack on the CPU, or mapped weight files read without a read-ahead hint. |
| **Shared GPU** | Noisy A/B, unexpected memory or temperature spikes | Another server, worker or process uses the measured GPU. |

## 2. How to measure (before any roofline claim)

1. Run timing on a dedicated GPU host, not on a shared development laptop. Record the host, OS, toolchain and runtime commit (`docs/METAL-EPIC.md`, same section).
2. **Linux discrete GPUs:** read the clocks, the PCIe link speed and width, the power cap and the temperature from the vendor tools before and during the run. Flag a card whose link is narrower than its maximum, or whose clocks stay below peak under load.
3. **macOS:** check the thermal state and memory pressure. `qsrv bench` waits until the machine cools to 40 C before each measured run. `--guard-gib <n>` stops a server once the box uses more than `n` GiB.
4. **Cold start against steady state:** record the load time (`load_s` in the `qsrv bench` JSON), the cold first-prompt TTFT and the warm TTFT. A large gap points at page faults on mapped weights or tables.

## 3. Fixes, in order

1. **Pin measured runs to one verified, awake GPU with exclusive access.** On AMD, `ROCR_VISIBLE_DEVICES` selects the GPU ordinal (`docs/ENVIRONMENT.md`).
2. **Pre-warm before a steady-state measurement, and cool down between runs.** `qsrv bench` runs one unmeasured pre-warm per prompt. Pre-warm with prompt lengths that touch the same host tables as the measured run.
3. **Cut cold-start time:** advise read-ahead on mapped weight ranges (`fsopen.adviseWillNeed` in `packages/fsopen/src/fsopen.zig`), upload with several threads or a DMA engine, and repack weights on the GPU or cache the repacked weights.

## 4. Verification checklist

- Log the GPU, its clocks, link speed and width, temperature, load time and pre-warm state with every benchmark table.
- Confirm the same hardware state for the A and B arms of every ABBA run.
