# nax_int8_q80_loader.qkh.hpp

Weight loader that reads native INT8 GGUF Q8_0 weights into the threadgroup tiles of the Fast 8-bit NAX matrix core. Q8_0 stores each 32-element group as a 2-byte little-endian f16 scale followed by 32 signed bytes in a 34-byte block. The loader copies only the 32 payload bytes; a separate fold hook reads the inline scale. It is used when a Q8_0 checkpoint is multiplied without first dequantizing it to BF16.

## Graph

The loader fills the `weight` slot of `NaxMatmulCore` in `graph_nax_int8_gemm_q8_0_bf16` (`packages/groups/nax_int8/src/graphs.zig`). Its companion `GgufQ80InlineScaleFold` fills the `k_fold` slot of the same graph. No MoE or GEMV graph uses this loader.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemm_q8_0_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>GgufQ80Int8TgpWeightLoader"]
    kf["k_fold slot<br/>GgufQ80InlineScaleFold"]
    core["NaxMatmulCore<br/>NAX INT8, BM 64, BN 64, FG 32"]
    st["store slot<br/>NaxStoreBf16"]
    act --> core
    pre -.-> core
    w --> core
    kf --> core
    core --> st
  end
  xq["x_q i8"] --> act
  wp["w_packed u8<br/>34-byte Q8_0 blocks"] --> w
  xs["x_scale f32"] --> kf
  st --> yout["y_out bf16"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_q` | int8 | `[M, K]` | Row-major; INT8 activations already quantized per 32-element block. |
| `w_packed` | gguf_q8_0 (raw bytes) | `[N, K/32]` blocks, 34 bytes each | Each block is 2 bytes f16 scale then 32 bytes int8, low index first. Read with 2-byte-aligned loads. |
| `x_scale` | float32 | `[M, K/32]` | Row-major activation scales, one per 32-element block. |
| `y_out` | bfloat16 | `[M, N]` | Row-major output. |

`Params` holds `m_dim`, `n_dim`, `k_dim` (u32), 12 bytes.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `k_quantum == T::FG` (32 here), `tgp_bk` dividing `FG`, `has_inline_w_scales = true`, `stage_tgp`, `apply` | `packages/groups/nax_int8/src/graphs.zig` (`NAX_MATMUL_SLOT_CONTRACTS.weight`, `node_gguf_q8_0_int8_tgp_weight_loader`) |
| `k_fold` | `stage_scales_inline` (when the loader has inline scales), `fold_elem`, `uses_w_scales = true` | Same file (`NAX_MATMUL_SLOT_CONTRACTS.k_fold`, `node_gguf_q8_0_inline_scale_fold`) |
| `act` | Direct int8 tensor loader with `make_tensor` | Same file (`node_int8_dense_act_loader`) |
| `store` | `store_tile` from f32 accumulators to BF16 | Same file (`node_nax_store_bf16`) |

The weight loader and the fold hook must be paired: the loader skips the scale bytes and the fold hook reads them from the same `w_packed` buffer.

## Dispatch

- Grid: `planDispatch` sets `.{ ceil(m / 64) * ceil(n / 64), 1, 1 }` because the tile config has `swz = 2`.
- Threadgroup: `planDispatch` sets `.{ nsg * 32, 1, 1 }`, 128 threads (4 simdgroups).
- Threadgroup memory (`NaxMatmulDispatch<false, false>::smem_bytes`): scale staging `sg_b * (BM + BN) * 4 = 4 * 128 * 4 = 2,048` bytes plus double-buffered staging `2 * (BM + BN) * (tgp_bk + 16) = 2 * 128 * 48 = 12,288` bytes, total 14,336 bytes. Compile-time check: `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)` on the TGP-staged path of `NaxMatmulDispatch<false, false>::run`.
- Function constants or template arguments: none; the graph is a plain single core. `FG = 32`, `SG_B = 4`, `tgp_bk = 32`, `mode2_pipe = false`.
- Chips: Apple GPU with Metal 4.0 NAX matrix units. The graph is `METAL_ONLY_BACKEND`.
- Zig dispatch: `selectGraph(.gguf_q8_0, .none)` and `planDispatch` in `packages/groups/nax_int8/src/dispatch.zig`; the generated kernel symbol is `qs_fus__nax_int8_gemm_q8_0_bf16`.

## Exactness

- Math mode: `mlx_safe` (`groupMathMode` in `src/backend/math_mode.zig` maps `.nax_int8` to `.mlx_safe`: `MTLMathModeSafe` with FP contraction on).
- The fold step is `metal::fma(c_val, sxb[r] * swb[n], acc)` over f32 threadgroup scales. The activation scale is staged as float32; the weight scale is the block's f16 scale converted to float32.
- Each 32-element block integer dot product is scaled once, then added to the running f32 accumulator. The final store converts f32 to BF16; a cooperative-tensor overflow writes a BF16 quiet NaN.
- `gpu: nax_int8 native INT8 GGUF Q8_0 (FG=32) loader vs f64 reference` (`src/gpu_tests/fusion_nax_int8.zig`) checks each element with `ulp <= 1` against an f64 reference rounded to BF16, and requires `nonzero_ulp <= @max(@as(usize, 2), (M * N) / 100)`. It also requires two runs to match bit for bit (`expectEqual(got[idx], det[idx])`).

## Tests

- `gpu: nax_int8 native INT8 GGUF Q8_0 (FG=32) loader vs f64 reference` in `src/gpu_tests/fusion_nax_int8.zig`.
- `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` in `packages/groups/nax_int8/src/root.zig` (checks the loader, its `k_quantum = 32`, and the fold's scale reader).
- `nax_int8 dispatch: selection tables cover all 29 graphs with exact symbols, tiles, and bundles` in `packages/groups/nax_int8/src/dispatch.zig`.
- Zero-overhead proof `metal4-air-nax-int8-q8-0` in `packages/groups/nax_int8/air_proofs.zig`.

## Limits

- Dense GEMM only, no epilogue other than plain BF16 store: `selectGraph` returns `error.UnsupportedComposition` for `residual_add` and `bias_add` with `gguf_q8_0`, and `selectMoeGraph` and `selectGemvGraph` return it for `gguf_q8_0` in every case.
- `K` must be a multiple of 32: the loader sets `k_quantum = 32u`, and `planDispatch` returns `error.InvalidShape` when `(k % sel.tile.k_quantum) != 0`. `NaxMatmulCore` has no runtime `K` check of its own.
- Only the 34-byte `Q8_0` block layout (`QS_BLOCK_BYTES_GGUF_Q8_0`) with a 2-byte little-endian f16 scale is read; `stage_tgp` reads the payload at `blk_idx * QS_BLOCK_BYTES_GGUF_Q8_0 + 2ul + k_in_blk + k_ch * 16u`. Other GGUF types are not handled by this file.
- `stage_tgp` stages zero for rows with `n_global >= N`.
