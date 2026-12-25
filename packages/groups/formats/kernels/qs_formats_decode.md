# qs_formats_decode.qk.hpp

Weight-format decode kernels written in portable C++14 for formats that had no GPU kernel: OCP FP8 E5M2, GGUF Q4_0, GGUF Q8_0 and GGUF Q4_K all to BF16. Each is bit-exact with the matching CPU reference codec in `packages/quickformats`. The same source compiles for Metal, CUDA PTX, NVRTC and AMDGPU COV6.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  raw["raw / blocks u8"] --> k1["qs_fmt_decode_fp8_e5m2_bf16<br/>4 elements/thread"]
  sc["scales f32"] --> k1
  k1 --> out["out bf16 [num_elems]"]
  b0["blocks u8<br/>18-byte Q4_0 blocks"] --> k2["qs_fmt_decode_gguf_q4_0_bf16<br/>16 threads/block"]
  k2 --> out
  b1["blocks u8<br/>34-byte Q8_0 blocks"] --> k3["qs_fmt_decode_gguf_q8_0_bf16<br/>8 threads/block"]
  k3 --> out
  b2["blocks u8<br/>144-byte Q4_K super-blocks"] --> k4["qs_fmt_decode_gguf_q4_k_bf16<br/>1 warp/super-block"]
  k4 --> out
```

`As a KGDAG`: the file already carries `QsFmtFp8E5M2Loader`, a prologue loader hook shape (`Params` with `raw`, `scales`, `group_size` and a `load(idx, p)` returning float), meant to fill the `weight` slot of a GEMV or matmul core. No fusion graph names it today. A `GemvCore` with this loader in `weight`, a dense activation loader in `act` and a plain BF16 store hook in `store` is the natural form. The GGUF decoders have no loader-hook shape yet.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: GemvCore"]
    act["act slot<br/>dense BF16 activation loader"]
    pre["act_prepass slot<br/>(empty)"]
    w["weight slot<br/>QsFmtFp8E5M2Loader<br/>(raw + scales, group_size)"]
    kf["k_fold slot<br/>(empty; scale applied in load)"]
    core["GemvCore<br/>BF16 accumulate"]
    st["store slot<br/>plain BF16 store"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["activations bf16"] --> act
  raw["raw u8, scales f32"] --> w
  st --> y["out bf16"]
```

## Inputs and outputs

| Kernel | Input | Output |
|---|---|---|
| `qs_fmt_decode_fp8_e5m2_bf16` | `raw` `u8 [num_elems]` (E5M2 byte), `scales` `f32 [ceil(num_elems / group_size)]` | `out` `bf16 [num_elems]` |
| `qs_fmt_decode_gguf_q4_0_bf16` | `blocks` `u8`, 18 bytes per 32 weights (`f16 d` + 16B split-half nibbles) | `out` `bf16 [num_elems]`, `num_elems % 32 == 0` |
| `qs_fmt_decode_gguf_q8_0_bf16` | `blocks` `u8`, 34 bytes per 32 weights (`f16 d` + 32 `i8`) | `out` `bf16 [num_elems]`, `num_elems % 32 == 0` |
| `qs_fmt_decode_gguf_q4_k_bf16` | `blocks` `u8`, 144 bytes per 256 weights (16B header + 128B nibbles) | `out` `bf16 [num_elems]`, `num_elems % 256 == 0` |

`QsFp8E5M2DecodeParams`: `num_elems`, `group_size` (u32, 8 bytes). `QsGgufDecodeParams`: `num_elems` (u32, 4 bytes). The Zig mirrors are in `packages/groups/formats/src/root.zig`, with comptime size and offset checks.

## Parts that can be swapped

None inside the kernels. `QsFmtFp8E5M2Loader` in this file is a loader-hook candidate for a `weight` slot (`load(idx, p) -> float`); the list of fusion loaders that are actually wired is the `weight` nodes of `packages/groups/nax_bf16/src/graphs.zig`.

## Dispatch

- Grid, threadgroup (single-owner launch geometry in `packages/groups/formats/src/root.zig`):
  - FP8 E5M2 (`launchGeometryFp8E5M2`): `.threads`, `threads = (num_elems + 3) / 4`, `grid_x = threads`, `tg_x = @min(@max(threads, 1), 256)`.
  - GGUF Q4_0 (`launchGeometryGgufQ4_0`): `.threads`, `grid_x = (num_elems / 32) * 16`, `tg_x = @min(@max(threads, 1), 256)`.
  - GGUF Q8_0 (`launchGeometryGgufQ8_0`): `.threads`, `grid_x = (num_elems / 32) * 8`, `tg_x = @min(@max(threads, 1), 256)`.
  - GGUF Q4_K (`launchGeometryGgufQ4K`): `.threadgroups`, `grid_x = num_elems / 256`, `tg_x = 32`.
  - None of these functions checks its input; the alignment and divisibility preconditions are listed under Limits.
- Threadgroup memory: none.
- Chips: no requirement. The unit `kg_formats_decode` declares `backends = metal,cuda,hip,rdna4_hsa`, `modes = precise`, `metal_std = metal3_2`.
- Zig: the Zig ABI types and launch geometry are in `packages/groups/formats/src/root.zig` and `msl.zig`; no runtime dispatcher in `src/` calls these entries today. The GPU test `gpu: quickgroup-formats Metal bit-exact parity on served shapes against quickformats CPU reference` in `src/gpu_tests/kernels.zig` compiles and launches them directly, and the Kernel Groups AOT script compiles the unit for every declared backend.

## Exactness

- Math mode: `precise` (the only declared mode for the unit).
- Every output element is `qs_f32_to_bf16_rne` of the decoded float (round to nearest even), or a packed pair of two such BF16 values.
- The decoders call the single-owner helpers in `packages/groups/common/include/qs_kernel.h`: `qs_fmt_fp8_e5m2_to_f32`, `qs_gguf_q4_0_read_scale` / `qs_gguf_q4_0_decode_pair`, `qs_gguf_q8_0_read_scale` / `qs_gguf_q8_0_decode_val`, and `qs_gguf_q4_k_read_header` / `qs_gguf_q4_k_chunk_scales_lo/hi` / `qs_gguf_q4_k_decode_pair`.
- The GPU test requires bit-exact equality against `quickformats.decode_cpu.WeightPlan.bf16`.

## Tests

- `gpu: quickgroup-formats Metal bit-exact parity on served shapes against quickformats CPU reference` in `src/gpu_tests/kernels.zig` (4x2048 served shape, tail 515, and `group_size` not a multiple of 4 for FP8; GGUF Q4_0, Q8_0 and Q4_K on the same shape).
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` (checks the precompiled entry for `qs_fmt_decode_fp8_e5m2_bf16`).
- `quickgroup-formats: support matrix, exact Metal attrs, and launch geometry invariants` in `packages/groups/formats/src/root.zig`.
- `scripts/check-kernel-groups-aot.sh` compiles the unit for CUDA (Clang and NVRTC), RDNA and LLVM IR; the CUDA and RDNA parity status in `FORMAT_SUPPORT_MATRIX` is `.pending_hardware`, not supported.

## Limits

- CUDA PTX and RDNA HSACO are marked `pending_hardware` in `FORMAT_SUPPORT_MATRIX`; no physical-hardware parity run exists yet.
- Preconditions written as comments in the kernel file and in `root.zig`, checked by no code (the comments say a caller `op_contract` enforces them, but no runtime dispatcher calls these entries): `num_elems % 32 == 0` for Q4_0 and Q8_0, `num_elems % 256 == 0` for Q4_K; `raw` and `out` 4-byte aligned for the FP8 vec4 path, `out` 4-byte aligned for Q8_0, `blocks` 4-byte aligned for Q4_K.
- Run-time checks inside the kernels: every kernel returns when its first element `base >= p.num_elems`. `qs_fmt_decode_fp8_e5m2_bf16` also returns first when `p.group_size == 0u`, writing nothing, and takes the packed 4-element path only when `base + 4u <= p.num_elems && in_grp + 4u <= gs`; otherwise it decodes up to 4 elements one by one through `QsFmtFp8E5M2Loader::load`.
- `qs_fmt_decode_gguf_q4_k_bf16` uses the threadgroup position (`QS_FMT_TG1_IDX`) as the super-block index and the simdgroup lane (`QS_FMT_LANE1_IDX`) as the offset, and writes 8 outputs per lane, so it needs 32 lanes per threadgroup. On CUDA/HIP targets the macros fall back to `QS_BLOCK_IDX_X()` and `QS_LANE_ID()`.
- No fused epilogue, bias or store hook exists in this file.
