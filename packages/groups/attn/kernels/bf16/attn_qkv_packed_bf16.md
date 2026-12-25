# attn_qkv_packed_bf16.metal

Packed-page affine quantized KV attention for Apple Metal 4.0 NAX matrix units. `Q`, `K` and `V` are BF16 queries with K and V caches stored as packed affine 4-bit or 8-bit weights (`GS = 64`, BF16 scales and biases per group). Each threadgroup handles one KV head and one split of the key pages, computes online-softmax partial output, max and sum in fp32, and the merge kernel in `attn_merge.qk.hpp` combines the splits. The Zig dispatch `qkvPackedAttn` in `packages/groups/attn/src/bf16.zig` records it. The file expects `attn_tiles.h` prepended.

## Graph

Not built from the KGDAG yet. It is the standalone unit `kg_attn_qkv_packed_bf16`, declared by its sidecar `attn_qkv_packed_bf16.metal.unit` (`modes = mlx_safe`); `scripts/metal_flatten.zig` generates the unit table that `src/metal_units.zig` imports.

```mermaid
flowchart LR
  q["q_padded bf16 [HKV, 16, DK]"] --> packed["qs_attn_qkv_packed_*<br/>dequant K page to tile,<br/>Q@K^T, mask by tq/lim, online softmax,<br/>dequant V page, P@V"]
  kq["kq u32, ksc bf16, kbi bf16<br/>[HKV, TK, ...]"] --> packed
  vq["vq u32, vsc bf16, vbi bf16<br/>[HKV, TK, ...]"] --> packed
  packed --> po["po, pm, pl f32 splits"]
  po --> merge["qs_attn_split_merge_d128/d256_bf16<br/>(in attn_merge.qk.hpp)"]
  merge --> out["out bf16 [HKV*GQA, TQ, DK]"]
```

As a KGDAG:

```mermaid
flowchart LR
  subgraph K["As a KGDAG: attention core (proposed; no attention core kind exists yet)"]
    pre["act_prepass slot<br/>(empty)"] -.-> core["attention core kind<br/>(not in tree.Root)"]
    act["act slot<br/>q_padded tile loader"] --> core
    w["weight slot<br/>packed K/V affine dequant loader, softmax hook"] --> core
    kf["k_fold slot<br/>(empty)"] -.-> core
    core --> st["store slot<br/>o_out, m_out, l_out split partials"]
  end
```

The KGDAG core kinds (`GemvCore`, `MapCore`, `RopeCore`, `MatmulCore`) do not describe attention yet, so the kernel is not composed of KGDAG nodes.

## Inputs and outputs

| Buffer | Index | Type | Shape | Layout |
|---|---|---|---|---|
| `q` | 0 | bfloat16 | `[HKV, 16, DK]` | Row-major padded query; first `GQA * TQ` rows live. |
| `kq`, `vq` | 1, 4 | uint32 | `[HKV, TK, DK * BITS / 32]` | Packed affine words along K, LSB first. |
| `ksc`, `kbi`, `vsc`, `vbi` | 2, 3, 5, 6 | bfloat16 | `[HKV, TK, DK / 64]` | Per-64-element scale and bias. |
| `o_out` | 7 | float32 | `[HKV * nsplit, 16, DK]` | Split partial output. |
| `m_out`, `l_out` | 8, 9 | float32 | `[HKV * nsplit, 16]` | Split max (clamped at `-1e30f`) and sum. |
| `params` | 10 | `QsAttnQkvPackedParams` | 88 bytes | `packages/groups/attn/src/shared.zig`. |

## Parts that can be swapped

| Slot | What it must provide | Owner |
|---|---|---|
| Kernel variants | Four instantiations: `(DK, BITS)` in `{(128,4), (128,8), (256,4), (256,8)}`, `GS = 64` | `attn_qkv_packed_bf16.metal` and `QKV_PACKED_ENTRIES` in `packages/groups/attn/src/bf16.zig` |
| Dequant helper | `qs_affine_kv_dequant_bf16(word, u, bits, mask, scale, bias)` | `packages/groups/common/include/qs_kernel.h` |
| Merge kernel | `qs_attn_split_merge_d128_bf16`, `qs_attn_split_merge_d256_bf16` | `packages/groups/attn/kernels/shared/attn_merge.qk.hpp` |

## Dispatch

- Grid: `qkvPackedAttn` launches `.{ 1, plan.hkv, nsplit }` threadgroups of `.{ 256, 1, 1 }` threads; the matmuls run as `execution_simdgroups<8>`.
- Page size: the four `QS_ATTN_DEFINE_QKV_PACKED` instantiations use `PAGE_N = 32` for `DK = 128` and `PAGE_N = 16` for `DK = 256`, with `MPAD = 16`. Each split takes `per = (pages + nsplit - 1) / nsplit` pages, `pages = (p.tk + PAGE_N - 1) / PAGE_N`.
- Threadgroup memory: the macro declares `tile[(PAGE_N) * (DK)]` bfloat, `scores` and `probs[(MPAD) * (PAGE_N)]` float, and `rmax`, `rsum`, `pscale[(MPAD)]` float: 12,480 bytes for `DK = 128` and 10,432 bytes for `DK = 256`. The conformance test checks both values from the parsed MSL.
- Template parameters: `DK`, `BITS`, `GS`, `PAGE_N`, `MPAD`; no function constants.
- Chips: Apple GPU with Metal 4.0 NAX. `qkvPackedAttn` returns `UnsupportedOperation` at run time when `!dev.info.supportsNax()`.
- Zig dispatch: `qkvPackedAttn` and `validateQkvPackedMeta` in `packages/groups/attn/src/bf16.zig`; the split merge runs right after with grid `.{ plan.hkv, gqa * tq, 1 }` and threadgroup `.{ 32, 1, 1 }`.

## Exactness

- Math mode: `mlx_safe` (unit sidecar `attn_qkv_packed_bf16.metal.unit`).
- Scores are `scores[m, n] * scale` with masking by `lim = tk - tq + 1 + (m % tq)` for live queries; softmax uses `metal::exp(score - next)` and `qs_softmax_rescale_one_mode_f32`.
- Dequantized K and V tiles are BF16 (`qs_affine_kv_dequant_bf16`), then multiplied by `matmul2d` with fp32 accumulators; the P @ V step reads the fp32 probability tile `probs` and the BF16 dequantized V tile.
- The GPU test compares against the f64 reference `refDenseSdpaF64` inside an error bound and requires a planted wrong-head control to fail.

## Tests

- `gpu: quickgroup-attn BF16 QKV packed-page affine 4/8-bit KV f64 parity + planted control` in `src/gpu_tests/attn.zig` (listed in the skip allowlist for non-NAX runners).
- In `packages/groups/attn/test/conformance_tests.zig`: `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31` (checks 12,480 and 10,432 bytes) and `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)`.
- `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` in `src/tests.zig` checks that `kg_attn_qkv_packed_bf16` is precompiled in `mlx_safe` mode.

## Limits

All checks below are run-time checks in `validateQkvPackedMeta`.

- Kernel choice: only `dk == 128 or dk == 256` with `bits == 4 or bits == 8` selects a kernel; anything else returns `UnsupportedOperation`. `GS = 64` is fixed by the instantiations.
- `InvalidShape` when `hkv == 0 or tk == 0 or tq == 0 or tk < tq or gqa == 0 or nsplit == 0 or m_pad != 16 or gqa * tq > m_pad`.
- `kq`, `vq` must have shape `[hkv, tk, dk * bits / 32]`; `ksc`, `kbi`, `vsc`, `vbi` shape `[hkv, tk, dk / 64]`; `kbi` and `vbi` must share the first two strides of `ksc` and `vsc`.
- `strides[2] == 1` on `kq`, `vq`, `ksc`, `kbi`, `vsc` and `vbi`; `q_padded`, `out`, `po`, `pm` and `pl` must be `isRowContiguous()`.
- With `split_rows = hkv * nsplit * m_pad`: `po.elemCount() >= split_rows * dk`, `pm` and `pl` at least `split_rows`.
- `out` shape must be exactly `[hkv * gqa, tq, dk]`.
- No per-key mask except the `lim` rule; sliding window and sinks are not supported.
- Metal 4.0 only.
