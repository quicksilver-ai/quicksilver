# qs_formats_quant.qk.hpp

`qs_fmt_quant_q8_1_f32` turns blocks of 32 floats into the format Q8_1 F32. A block has 40 bytes: a scale `d`, a scaled sum `s`, and 32 signed bytes. It is not the Q8_1 format of GGUF, whose blocks have 36 bytes.

No code of the runtime starts this kernel. A GPU test and the test program for AMD do.

## Graph

Not built from the KGDAG.

```mermaid
flowchart LR
  src["32 floats"] --> amax["largest absolute value"]
  amax --> scale["scale d"]
  scale --> q["32 rounded bytes"]
  q --> sum["sum of the bytes, times d"]
  scale --> out["block of 40 bytes"]
  q --> out
  sum --> out
```

## Inputs and outputs

| Buffer | Type | Shape | Content |
|---|---|---|---|
| `src` (0) | float32 | `[num_elems]` | The values. `num_elems` must be a multiple of 32. |
| `out` (1) | uint8 | `num_elems / 32 * 40` bytes | Blocks: `f32 d` at byte 0, `f32 s` at byte 4, 32 `i8` from byte 8. |

The parameter (slot 2) is `QsQ8_1F32QuantParams` with one field, `num_elems`. `packages/groups/formats/qs_formats_abi.zig` defines it.

## Parts that can be swapped

None. `QUANT_ENTRIES` in `packages/groups/formats/src/root.zig` lists the kernel.

## Dispatch

- Grid: `num_elems / 32` threadgroups of 32 threads, one per block. `launchGeometryQ8_1F32` in `packages/groups/formats/src/root.zig` returns these numbers.
- Threadgroup memory: two arrays of 32 floats, 256 bytes.
- The unit declares `metal`, `cuda`, `hip` and `rdna4_hsa`. `QUANT_SUPPORT_MATRIX` marks CUDA and AMD as `pending_hardware`.

## Exactness

- Math mode: `precise`.
- `d` is the largest absolute value divided by 127. Each byte is the value times 127, divided by the largest absolute value, and rounded to the nearest integer. When two are equally near, the even one is taken.
- `s` is `d` times the sum of the 32 bytes, limited to the range of a float.
- Subnormal numbers, infinities and NaN count as 0.
- When the largest value is too small for a normal `d`, the whole block is 0.
- The helper functions for this are in `packages/groups/common/include/qs_kernel.h` and start with `qs_q8_1_f32_`.

## Limits

- A last block with fewer than 32 values is skipped. `launchGeometryQ8_1F32` has an assertion against it, which only safe builds check.
- `out` must be aligned to 4 bytes. No code checks this.
