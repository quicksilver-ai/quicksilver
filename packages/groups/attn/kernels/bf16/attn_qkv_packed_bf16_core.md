# attn_qkv_packed_bf16_core.qkh.hpp

Packed-page affine quantized KV attention for Apple Metal 4.0 NAX matrix units. `Q` is a BF16 query block. The K and V caches are packed affine 4-bit or 8-bit words with one BF16 scale and bias per 64 elements (`GS = 64`). Each threadgroup handles one KV head and one split of the key pages. It writes online-softmax partial output, max and sum in fp32. The split merge graph from `packages/groups/attn/kernels/shared/attn_merge_core.qkh.hpp` then combines the splits into BF16. The Zig dispatch `qkvPackedAttn` in `packages/groups/attn/src/bf16.zig` records both kernels.

## Graph

Built from the KGDAG. The 4 graphs are in `packages/groups/attn/src/graphs.zig` (`graph_attn_qkv_packed_d128_b4_g64_bf16`, `_d128_b8_g64_bf16`, `_d256_b4_g64_bf16`, `_d256_b8_g64_bf16`). Each one is a `core_map` graph with core `AttnQkvPackedBf16Core`, Metal 4.0 (`metal4_0`), attribute profile `minimal_tidx`. The build matrix (`DEVICE_SMOKE_GRAPHS`, also `PHASE1_AOT_MATRIX`) lists them with math order `fast_lossless`, backend `metal` and group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the `attn` tag to `mlx_safe`.

```mermaid
flowchart LR
  subgraph G["KGDAG: AttnQkvPackedBf16Core"]
    pro["in prologue<br/>AttnNaxTilePrologue"] --> ld["in slot<br/>AttnQkvPacked*Loader<br/>dequant K/V page"]
    ld --> core["AttnQkvPackedBf16Core<br/>Q@K^T, mask, online softmax, P@V"]
    core --> st["store slot<br/>AttnQkvPackedPartialStore"]
  end
  q["q bf16 [HKV, 16, DK]"] --> ld
  kv["kq/vq u32, ksc/kbi/vsc/vbi bf16"] --> ld
  st --> part["o_out, m_out, l_out f32"]
  part --> merge["attn_split_merge_d128/d256_bf16"]
  merge --> out["out bf16 [HKV*GQA, TQ, DK]"]
```

## Inputs and outputs

| Operand | Type | Shape | Layout |
|---|---|---|---|
| `q` | bfloat16 | `[HKV, 16, DK]` | Row-contiguous padded query; the first `GQA * TQ` rows are live. |
| `kq`, `vq` | uint32 | `[HKV, TK, DK * BITS / 32]` | Packed affine words along DK; last stride 1. |
| `ksc`, `kbi`, `vsc`, `vbi` | bfloat16 | `[HKV, TK, DK / 64]` | Scale and bias per 64 elements; last stride 1. |
| `o_out` | float32 | `[HKV * nsplit, 16, DK]` | Split partial output. |
| `m_out`, `l_out` | float32 | `[HKV * nsplit, 16]` | Split max (clamped at `-1e30f`) and sum. |

Params: `AttnQkvPackedParams`, derived by `HostParamsType` from the graph: `hkv`, `gqa`, `tq`, `tk`, `nsplit`, `scale`, and the head and row strides of `kq`, `ksc`, `vq`, `vsc` as `_lo`/`_hi` u32 pairs. The dispatcher binds every buffer by name through `bufSlot`; a comptime assert in `bf16.zig` pins the params slot at buffer 10.

## Parts that can be swapped

- `.in` prologue: `AttnNaxTilePrologue` (`packages/groups/attn/kernels/shared/attn_tiles.qkh.hpp`).
- `.in`: `AttnQkvPackedD128B4G64Loader`, `AttnQkvPackedD128B8G64Loader`, `AttnQkvPackedD256B4G64Loader`, `AttnQkvPackedD256B8G64Loader`. Each sets `DK`, `BITS`, `GS = 64`, `PAGE_N` and `MPAD = 16`, and dequantizes a K or V page with `qs_affine_kv_dequant_bf16` from `packages/groups/common/include/qs_kernel.h`.
- `.store`: `AttnQkvPackedPartialStore`.

## Dispatch

- Grid: `qkvPackedAttn` launches `.{ 1, hkv, nsplit }` threadgroups of `.{ 256, 1, 1 }` threads. The P @ V matmul runs as `execution_simdgroups<8>`. The Q @ K^T matmul runs on 2 simdgroups when `PAGE_N >= 32`, else on 1.
- Page size: `PAGE_N = 32` for `DK = 128` and `PAGE_N = 16` for `DK = 256`. Each split takes `per = (pages + nsplit - 1) / nsplit` pages, with `pages = (tk + PAGE_N - 1) / PAGE_N`.
- Threadgroup memory: `tile` (`PAGE_N * DK` bf16), `scores` and `probs` (`MPAD * PAGE_N` f32 each), and `rmax`, `rsum`, `pscale` (`MPAD` f32 each). That is 12,480 B for `DK = 128` and 10,432 B for `DK = 256`, the `smem_bytes` of each graph. A `static_assert` in the core keeps it at or below 16 KiB.
- The core loads Q once into a register `cooperative_tensor` (`qT`) before the page loop, so no `matmul2d` mixes a device operand with a threadgroup operand.
- Before launch, `checkPsoOccupancy` refuses a pipeline whose thread execution width is not 32, whose thread limit is below 256, or whose static threadgroup memory is above `shared.TGP_SRAM_LIMIT_BYTES`.
- Merge: right after, with a buffer barrier between them, `qkvPackedAttn` records `attn_split_merge_d128_bf16` or `attn_split_merge_d256_bf16` with grid `.{ hkv, gqa * tq, 1 }` and threadgroup `.{ 32, 1, 1 }`.
- Chips: Apple GPU with Metal 4.0 NAX. `qkvPackedAttn` returns `UnsupportedOperation` when `!dev.info.supportsNax()`.

## Exactness

- Math mode: `mlx_safe` (group tag `attn`). The conformance test checks the generated math mode of the `d128_b4` graph only.
- Scores are `scores[m, n] * scale`. Live query rows mask keys with `lim = tk - tq + 1 + (m % tq)`. Softmax uses `metal::exp(score - next)` and rescales with `qs_softmax_rescale_one_mode_f32`.
- K and V tiles are dequantized to BF16, then multiplied by `matmul2d` with fp32 accumulators. P @ V reads the fp32 probability tile and the BF16 V tile.
- The GPU test checks the merged output of this core and the split merge against the f64 reference `refDenseSdpaF64` inside a per-element bound. No test checks the split partials on their own.

## Tests

- The QKV packed test in `src/gpu_tests/attn.zig` (`gpu: quickgroup-attn BF16 QKV packed-page affine 4/8-bit KV f64 parity + planted control`). It calls `qkvPackedAttn`, which records this core and then the split merge. It needs NAX.
  - Four cases reach all four graphs: `DK = 128` with 4 and 8 bits (`TK = 140`), and `DK = 256` with 4 and 8 bits (`TK = 100`). All use `HKV = 2`, `GQA = 4`, `TQ = 2`, `nsplit = 4`.
  - The test quantizes K and V on the host with group size 64. Each output element must be within `1.5 * bound + 1e-3` of `refDenseSdpaF64` (causal) on the host-dequantized K and V. The reference gives the per-element bound.
  - Wrong-head control: head 0's output must differ from head 1's reference by more than 0.05 in some element. It does not perturb an input.
- In `packages/groups/attn/test/conformance_tests.zig` (host only, no GPU): the manifest and KGDAG header test checks the core source text for `qk.run(qT, tk_sub, page_scores)` and the absence of `qk.run(q0, t0`; the generated-unit test pins `smem_bytes` at 12,480 (`DK = 128`) and 10,432 (`DK = 256`) and the `mlx_safe` math mode of `d128_b4`; `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)` checks that `validateQkvPackedMeta` refuses a wrong `kq` word count, a 2-D `kbi`, a wrong `vbi` group count, short `po` and `pm`, a wrong `out` shape and a strided `out`.

## Limits

All checks below run at run time in `validateQkvPackedMeta`.

- Only `dk == 128 or dk == 256` with `bits == 4 or bits == 8` selects a graph. Anything else returns `UnsupportedOperation`. `GS = 64` is fixed by the loaders.
- `InvalidShape` when `hkv == 0 or tk == 0 or tq == 0 or tk < tq or gqa == 0 or nsplit == 0 or m_pad != 16 or gqa * tq > m_pad`.
- `kq` and `vq` must have shape `[hkv, tk, dk * bits / 32]`. `ksc`, `kbi`, `vsc`, `vbi` must have shape `[hkv, tk, dk / 64]`. `kbi` and `vbi` must share the first two strides of `ksc` and `vsc`.
- `strides[2] == 1` on `kq`, `vq`, `ksc`, `kbi`, `vsc` and `vbi`. `q_padded`, `out`, `po`, `pm` and `pl` must be row-contiguous.
- With `split_rows = hkv * nsplit * m_pad`: `po` needs at least `split_rows * dk` elements, `pm` and `pl` at least `split_rows`.
- `out` shape must be exactly `[hkv * gqa, tq, dk]`.
- No per-key mask except the `lim` rule. Sliding window and sinks are not supported.
