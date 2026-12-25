# qs_formats_quant.qk.hpp

One portable C++14 activation-quantize kernel, `qs_fmt_quant_q8_1_f32`: it turns 32 contiguous float32 activations into one 40-byte Q8_1 F32 block `{ f32 d, f32 s, i8 qs[32] }`. This is the activation format for the RDNA quantized GEMM/GEMV path; it is not the 36-byte f16 GGUF Q8_1 block. One threadgroup of 32 threads handles one block, with tree reductions in shared memory so Wave32 and Wave64 targets give the same bits.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  src["src f32 [num_elems]"] --> unit["qs_fmt_quant_q8_1_f32<br/>1 TG of 32 threads per 32-element block"]
  unit --> amax["smem smax[32]<br/>5-step tree max"]
  amax --> q["q_i = rne_clamp_i8(xf * sc.inv)"]
  q --> sum["smem ssum[32]<br/>5-step tree sum"]
  sum --> out["out u8<br/>40 bytes per block"]
```

`As a KGDAG`: the per-block max and sum reductions and the saturating store fit a `MapCore` kind with an `in` loader reading `src` and a `store` hook that quantizes. That would need a store hook that writes several values and the block header; the current `MapCore` store hook returns one value. So the kernel stays a standalone entry.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: MapCore"]
    in["in slot<br/>src loader"]
    core["MapCore<br/>32-element block max + sum"]
    st["store slot<br/>Q8_1 F32 block (d, s, 32 i8)"]
    in --> core
    core --> st
  end
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `src` | float32 | `[num_elems]` | Row-major contiguous, `num_elems % 32 == 0`. |
| `out` | uint8 | `(num_elems / 32) * 40` bytes | 40-byte blocks, each 8-byte aligned: `f32 d` at byte 0, `f32 s` at byte 4, 32 `i8` at byte 8. |

`QsQ8_1F32QuantParams`: `num_elems` (u32, 4 bytes). `Q8_1F32QuantParams` in `packages/groups/formats/qs_formats_abi.zig` defines it and generates `kernels/qs_formats_abi.h`.

## Parts that can be swapped

None. The single entry is listed in `QUANT_ENTRIES` in `packages/groups/formats/src/root.zig`.

## Dispatch

- Grid: `launchGeometryQ8_1F32` in `packages/groups/formats/src/root.zig` returns `.threadgroups`, `grid_x = num_elems / 32`, `tg_x = 32`.
- Threadgroup memory: `QS_SHARED(float, smax, 32)` and `QS_SHARED(float, ssum, 32)` (256 bytes total).
- Preconditions: `launchGeometryQ8_1F32` calls `std.debug.assert(num_elems % 32 == 0)` (a run-time check in safe builds only). That `out` is at least 4-byte aligned is a comment in the kernel file; no code checks it.
- Chips: no requirement. The unit `kg_formats_quant` declares `backends = metal,cuda,hip,rdna4_hsa`, `modes = precise`, `metal_std = metal3_2`.
- Zig: the launch size is in `packages/groups/formats/src/root.zig`. No runtime dispatcher in `src/` launches it; the GPU test in `src/gpu_tests/kernels.zig` and the AMD HSA parity harness (`packages/groups/rdna_hsa_parity_main.zig`, `--kernel qs_fmt_quant_q8_1_f32`) run it.

## Exactness

- Math mode: `precise` (the only declared mode for the unit).
- The block math is owned by `packages/groups/common/include/qs_kernel.h`: `qs_q8_1_f32_sanitize_lane` (subnormal and non-finite lanes become `+0.0f` for Metal DAZ parity), `qs_q8_1_f32_compute_scale` (gives `d` and `inv`), `qs_round_rne_clamp_i8` (round to nearest even, clamp to int8), and `qs_q8_1_f32_compute_sum` for `s = clamp(d * sum(qs), -FLT_MAX, FLT_MAX)`.
- The max tree and the integer sum tree are fixed 16/8/4/2/1 halving steps with a barrier each, so the result does not depend on wave size.
- The file header states bit-exactness with `quickformats.quantizeQ8_1F32` across all FP32 bit patterns on Metal (FTZ/DAZ), CUDA, HIP and CPU, and with ROCm/plasm `pf_quant_q8_1` for blocks whose `amax` is within the stated normal range with no subnormal or non-finite lanes.

## Tests

- `gpu: quickgroup-formats Metal bit-exact parity on served shapes against quickformats CPU reference` in `src/gpu_tests/kernels.zig`. It asks for equal bytes, also for NaN, infinity, subnormal and very large inputs.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` (checks the precompiled entry for `qs_fmt_quant_q8_1_f32`).
- `quickgroup-formats: support matrix, exact Metal attrs, and launch geometry invariants` in `packages/groups/formats/src/root.zig`.
- `rdna_hsa_parity: qs_fmt_quant_q8_1_f32 green path, 1-byte mismatch failure, planted wrong kernel, and missing ROCr fails closed` in `packages/groups/rdna_hsa_parity_main.zig`.
- `scripts/check-kernel-groups-aot.sh` compiles the unit for CUDA, RDNA and LLVM IR; `QUANT_SUPPORT_MATRIX` lists CUDA and RDNA as `.pending_hardware`.

## Limits

- `num_elems % 32 == 0` is a precondition (only the debug assert in `launchGeometryQ8_1F32` checks it). In the kernel, a trailing partial block is skipped by the run-time check `if (base + 32u > (qs_u64)p.num_elems) return;`.
- `out` must be at least 4-byte aligned (a comment in the kernel file, not checked); the kernel writes `f32` header words through a `float*` cast.
- No dispatcher under `src/ops.zig` or `src/ext/llm.zig` launches this kernel; the callers found are the GPU test in `src/gpu_tests/kernels.zig` and the HSA parity harness.
- CUDA and RDNA status is `.pending_hardware` in `QUANT_SUPPORT_MATRIX`.
- Only Q8_1 F32 is quantized here; no decode is in this file.
