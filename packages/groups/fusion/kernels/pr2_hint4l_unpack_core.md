# pr2_hint4l_unpack_core

This file holds the HINT4L MoE-to-INT8 unpack core `Hint4lUnpackV43Core` (MOE-19, UNPACK_V4=3) and its two hooks, `Hint4lMoeG16Loader` and `StoreHint4lMoeI8`. It unpacks HINT4L 4-bit packed weights with per-16-bit-group mode nibbles into INT8 using a 16-entry LUT per mode, building an 8 KiB lookup table in threadgroup memory once per threadgroup.

## Graph

One real graph, `graph_qwen4_moe19_unpack_hint4l_g16_v4_3` (`packages/groups/fusion/src/graphs.zig`): `Hint4lUnpackV43Core` with `.in = Hint4lMoeG16Loader` and `.store = StoreHint4lMoeI8`.

```mermaid
flowchart LR
  wp["w_packed buffer<br/>u8, 2 per 4 weights"] --> in["in slot<br/>Hint4lMoeG16Loader<br/>(pass-through of w_packed)"]
  ms["mscales buffer<br/>u64, one per 16 chunks"] --> core["Hint4lUnpackV43Core<br/>256 threads, 8 KiB LUT"]
  in --> core
  p["total_chunks16<br/>u32"] --> core
  core --> store["store slot<br/>StoreHint4lMoeI8<br/>(pass-through of q_out)"]
  store --> out["q_out buffer<br/>i8"]
```

The graph is in both matrices with tag `qwen4`, backend Metal only.

## Inputs and outputs

| Buffer / scalar | Type | Shape | Layout |
|---|---|---|---|
| `w_packed` | u8 | `2 * n_weights` bytes = one `uint2` (8 bytes = 16 INT8 values) per chunk16 | `W[idx16]` chunk-major |
| `mscales` | u64 | one entry per 16 consecutive chunks: `mscales[idx16 >> 4]` | each chunk's 4-bit mode is `(m64 >> ((idx16 & 15) * 4)) & 0xF` |
| `q_out` | i8 | `16 * total_chunks16` values | `Q[idx16]` as `uint4` (16 bytes) |
| `total_chunks16` | u32 scalar | number of 16-element chunks | `ceil(total_weights / 16)` |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | a `source_loader` i8 -> i8 (`Hint4lMoeG16Loader`: returns `w_packed[col_idx]`, a pass-through binding that the core does not use for the body) | `packages/groups/fusion/src/graphs.zig`: `node_moe19_loader` |
| `store` | a `hook_epilogue` i8 -> i8 (`StoreHint4lMoeI8`: writes `q_out[col_idx]`; binding pass-through) | `packages/groups/fusion/src/graphs.zig`: `node_moe19_store` |

The core itself reads the `w_packed`, `mscales` and `q_out` buffers through `Bindings` directly; `Binding::eval_in` and `Binding::eval_store` are not called by `Hint4lUnpackV43Core`. The two hooks supply the declared operands and the type pairs for the contract and ABI check.

## Dispatch

- Grid `(ceil(total_chunks16 / (256 * 32)), 1, 1)`, threadgroup `(256, 1, 1)`, threadgroup memory 8192 bytes (set in the graph as `smem_bytes = 8192` and declared by the generated entry point as a `QS_SHARED(qs_u8, ...)` array).
- Each threadgroup fills `lut_u16[4096]` (ushort pairs, 8 KiB): thread `tid` writes 16 entries, one per mode `m`, from the shared 256-entry `qs_hint4_lut_g16`, then a threadgroup barrier. `lut_u16[(m << 8) | tid]` packs two LUT bytes `v0 | (v1 << 8)` for nibbles `lo_nib = tid & 15` and `hi_nib = tid >> 4`.
- Each thread processes `CHUNKS16_PER_THREAD = 32` chunks with stride 256 threads: `idx16 = block_idx * (256 * 32) + tid + u * 256`. A fast path runs when the whole simdgroup range is in bounds; it prefetches `W[idx16 + 256]` and the next scale word one chunk ahead and broadcasts the mode with `simd_shuffle(mu_cur, lane >> 4)`. A tail path checks `idx16 < total_chunks16` per chunk.
- Dispatched by `launchDagMoe19` in `packages/groups/qwen4/src/candidates_pr2.zig`, which computes `total_chunks16 = e * n * (k / 16)` and `ntgs = ceil(total_chunks16 / (256 * 32))`.
- The body is Metal-only (`#if defined(__METAL_VERSION__)`); other backends compile an empty body.

## Exactness

Unpack only: the core looks up each byte-pair's two bytes through the per-mode 16-entry table and writes the resulting INT8 values unchanged. `q_out` is written as raw `uint4` bytes; the loader and store perform no arithmetic. Compile mode is `mlx_safe` (`qwen4` tag). The parity target is bit-exact equality with the two-pass unpack and with the pre-unpacked INT8 NAX GEMM (the GPU tests compare both).

## Tests

- `src/gpu_tests/fusion_nax_int8.zig`: `gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs 2-pass unpack + INT8 NAX GEMM` and `gpu: nax_int8 swappable residual-add epilogue on HINT4L_G16 vs f64 reference` (both dispatch the unpack kernel directly and compare against the unpacked reference).
- `packages/groups/qwen4/src/tests_parity.zig`: `qwen4_fus: MOE-19 unpackHint4lMoeToI8` (bit-exact against the bespoke control, three shapes including a non-aligned tail `5 x 131 x 256`).
- `packages/groups/qwen4/src/tests_bench.zig`: `qwen4_fus: MOE-19 unpackHint4lMoeToI8`.

## Limits

- Metal only; other backends have an empty body.
- Threadgroup size must be 256: the LUT fill assumes `tid` in `[0, 256)` and the fast path assumes a 32-lane simdgroup at `tid & 31`.
- `total_chunks16` must fit `u32`; the fast path's bounds check uses `sg_base16 + (CHUNKS16_PER_THREAD - 1) * 256 + 31 < total_chunks16`.
- `w_packed` must hold 8 bytes per chunk and `mscales` one u64 per 16 chunks; the kernel does not validate the buffer sizes.
