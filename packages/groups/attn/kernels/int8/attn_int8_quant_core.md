# attn_int8_quant_core.qkh.hpp

Symmetric per-block INT8 quantizer for attention Q and K. It reads BF16 `x [B, H, L, D]`, subtracts an optional per-channel mean, and writes INT8 codes plus one float32 scale per block of `ROWS` rows. Its outputs feed the cores in `attn_dense_nax_256q8_core.qkh.hpp` and `attn_flash_int8_d128_core.qkh.hpp`. The file holds the core `AttnInt8QuantCore`, five loaders and the store `AttnInt8QuantStore`.

## Graph

Built from the KGDAG. The graph file is `packages/groups/attn/src/graphs.zig`. Each of the five graphs is a map graph: one loader in `.in`, the core, and `AttnInt8QuantStore` in `.store`. Build matrix entry for every graph: math order `fast_lossless`, backend `metal`, group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the tag `attn` to math mode `mlx_safe`. Metal standard: Metal 3.2.

```mermaid
flowchart LR
  x["x bf16 [B, H, L, D]<br/>mean bf16 [B*H, D] (K variants)"] --> ld["in slot<br/>AttnInt8Quant*Loader"]
  ld --> core["AttnInt8QuantCore"]
  core --> st["store slot<br/>AttnInt8QuantStore"]
  st --> q["q int8 [B, H, L, D]"]
  st --> s["scales f32 [B*H*ceil(L/ROWS)]"]
```

## Inputs and outputs

| Graph (`qs_fus__<id>`) | Loader | `D` | `ROWS` | Mean | Scale step |
|---|---|---|---|---|---|
| `attn_int8_quant_q1_d128` | `AttnInt8QuantQ1D128Loader` | 128 | 1 | no | divide by scale |
| `attn_int8_quant_k32_d128_mean` | `AttnInt8QuantK32D128MeanLoader` | 128 | 32 | yes | divide by scale |
| `attn_int8_quant_q64_d256` | `AttnInt8QuantQ64D256Loader` | 256 | 64 | no | multiply by `1/scale` |
| `attn_int8_quant_q32_d256` | `AttnInt8QuantQ32D256Loader` | 256 | 32 | no | multiply by `1/scale` |
| `attn_int8_quant_k32_d256_mean` | `AttnInt8QuantK32D256MeanLoader` | 256 | 32 | yes | multiply by `1/scale` |

- `x`: BF16, rank 4, `[B, H, L, D]`. Any strides. The core takes a fast path when `x` is row-contiguous (`contig = 1`).
- `mean`: BF16 `[B*H, D]`, row-contiguous. Only the two mean variants bind it.
- `q`: INT8 `[B, H, L, D]`, row-contiguous.
- `scales`: float32, one value per block, index `bh * ceil(L/ROWS) + block`, row-contiguous.
- Params (`AttnInt8QuantParams`, derived by `HostParamsType`): `B`, `H`, `L`, `sg_per_tg`, `contig`, `eps`, and the four `x` strides split into `s0..s3` `_lo`/`_hi` u32 pairs. The params buffer is slot 3 for the no-mean graphs and slot 4 for the mean graphs (comptime checks in `packages/groups/attn/src/int8.zig`).

## Parts that can be swapped

- `.in`: `AttnInt8QuantQ1D128Loader`, `AttnInt8QuantK32D128MeanLoader`, `AttnInt8QuantQ64D256Loader`, `AttnInt8QuantQ32D256Loader`, `AttnInt8QuantK32D256MeanLoader`. Each sets `kD`, `kRows`, `kHasMean` and `kDivide`.
- `.store`: `AttnInt8QuantStore`.

## Dispatch

- Zig owner: `int8BlockQuant` in `packages/groups/attn/src/int8.zig`. It checks shapes in `validateInt8QuantMeta`, then runs `op_contract.validate`, then binds the generated function from `qs_fusion_generated` and launches.
- Grid: `(ceil(B * H * ceil(L/ROWS) / 4), 1, 1)` threadgroups. Threadgroup: `(128, 1, 1)`, that is `sg_per_tg = 4` simdgroups of 32 lanes.
- Each simdgroup quantizes one block of `ROWS` rows. Each lane owns `4 * D/128` channels.
- Threadgroup memory: 0 B.
- The dispatcher refuses a pipeline whose execution width is not 32, whose thread limit is below 128, or whose static threadgroup memory is above 16 KiB.

## Exactness

- The block scale is `max(amax, eps) / 127`, where `amax` is the `simd_max` of `|x - mean|` over the block.
- Codes are `clamp(rint(v), -127, 127)`. `rint` rounds half to even.
- When `ROWS * D/128 <= 32`, the core keeps the centred values in registers between the two passes. Otherwise it reloads `x` for the second pass.
- No float atomics. Each block has one fixed reduction order.
- The GPU test compares codes and scale bits against `refInt8Quant` in `packages/groups/attn/src/shared.zig` and requires exact equality.

## Tests

- `src/gpu_tests/attn.zig`: the INT8 block quant test calls `int8BlockQuant` for all 5 variants, so it runs all 5 graphs. It uses `B = 2`, `H = 3`, `L = 73` (not a multiple of 32 or 64) and a random mean for the two mean variants. Codes must equal `refInt8Quant` exactly, and each scale must equal it bit for bit. The test has no planted control for this core and does not need NAX.
- `packages/groups/attn/test/conformance_tests.zig` (host only): `validateInt8QuantMeta` accepts good shapes and refuses a missing mean, an unexpected mean, `eps = 0` and a wrong head dimension. It also checks the CPU reference rounds `-63.5` to `-64`, pins 0 B threadgroup memory for all 5 graphs, and pins `mlx_safe` for `attn_int8_quant_q1_d128`.
- `src/zigcheck/kernel_gpu_coverage.tsv`: one `gpu-test` row per graph.

## Limits

- `D` must equal the variant's head dimension (128 or 256). `B`, `H` and `L` must be non-zero and fit in u32.
- `eps` must be finite and greater than 0.
- Metal only. The CPU `apply` methods in the hooks are stubs for the KGDAG contract; the real work is the Metal `run`.
