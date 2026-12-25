# attn_flash_int8_d128_core.qkh.hpp

Metal 4.0 NAX attention with INT8 Q, K, V and P, head dimension 128. Q has one float32 scale per row. K has one float32 scale per 32-key block. V has one float32 absolute maximum per channel (`vm`). The core quantizes the softmax probabilities P to INT8 per key block, so both `Q @ K^T` and `P @ V` run on the NAX INT8 path. It writes token-major output `[LQ, H, 128]` in BF16 or FP16. There is no mask: every query sees every key. The file holds the core `AttnFlashInt8D128Core`, the loader `AttnFlashInt8D128QkvLoader` and two stores.

## Graph

Built from the KGDAG. The graph file is `packages/groups/attn/src/graphs.zig`. Both graphs are map graphs. The `.in` slot is a chain of the prologue `AttnNaxTileI8Prologue` (from `packages/groups/attn/kernels/shared/attn_tiles.qkh.hpp`) and `AttnFlashInt8D128QkvLoader`, with no epilogue hook. Build matrix entry for both graphs: math order `fast_lossless`, backend `metal`, group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the tag `attn` to math mode `mlx_safe`. Metal standard: Metal 4.0.

## Inputs and outputs

| Graph (`qs_fus__<id>`) | Store | `out` |
|---|---|---|
| `attn_flash_int8_d128_bf16` | `AttnFlashInt8Bf16Store` | BF16 `[LQ, H, 128]` |
| `attn_flash_int8_d128_f16` | `AttnFlashInt8F16Store` | FP16 `[LQ, H, 128]` |

| Buffer | Type | Shape |
|---|---|---|
| `qi` | INT8 | `[H, LQ, 128]` or `[1, H, LQ, 128]` |
| `ki` | INT8 | `[KVH, L, 128]` or `[1, KVH, L, 128]` |
| `vi` | INT8 | `[KVH, L, 128]` |
| `qs` | float32 | `[H, LQ]` |
| `ks` | float32 | `[KVH, ceil(L/32)]` |
| `vm` | float32 | `[KVH, 128]` |

- All buffers must be row-contiguous.
- The inputs match the outputs of `attn_int8_quant_core.qkh.hpp` (`q1_d128` for Q, `k32_d128_mean` for K) and `attn_int8_vprep_core.qkh.hpp` (V).
- Params (`AttnFlashInt8D128Params`): `H`, `LQ`, `L`, `KVH`, `scale_log2e = scale * log2(e)`. The params buffer is slot 7.

## Parts that can be swapped

- `.in`: `AttnFlashInt8D128QkvLoader` behind the prologue `AttnNaxTileI8Prologue`.
- `.store`: `AttnFlashInt8Bf16Store`, `AttnFlashInt8F16Store`.

## Dispatch

- Zig owner: `flashInt8D128` in `packages/groups/attn/src/int8.zig`. It refuses non-NAX devices, checks shapes in `validateFlashInt8D128Meta`, runs `op_contract.validate`, and picks the graph from the `out` dtype.
- Grid: `(ceil(LQ / 64), H, 1)` threadgroups. Threadgroup: `(128, 1, 1)`, that is 4 simdgroups.
- Each simdgroup owns 16 query rows and walks all 32-key blocks. `Q @ K^T` uses a `16x32x128` `matmul2d`; `P @ V` uses a `16x128x32` `matmul2d`.
- Q and P sit in register cooperative tensors. K and V slices are device tensors.
- Threadgroup memory: 0 B.

## Exactness

- Both matmuls accumulate in int32.
- For each key block the core finds the row max `mb` of the scaled scores. It sets `P = rint(2^(s - mb + log2(127)))`, so P lies in `[0, 127]`. Keys past `L` get P = 0.
- The running max, row sums `l` and the output accumulate in float32 with fixed `fma` order and simdgroup shuffles. No float atomics.
- The final output is `acc * max(vm, 1e-20) / (127 * l)`, then converted to BF16 or FP16.
- The GPU test allows `1.5e-2 * |ref| + 4e-3` (BF16) and `5e-3 * |ref| + 2e-3` (FP16) against an f64 reference.

## Tests

- `src/gpu_tests/attn.zig`: part B of the NAX INT8 test (`H = 8`, `KVH = 2`, `LQ = 73`, `L = 105`). The host builds `qi`, `ki` with `refInt8Quant` and `vi` with `refInt8Vprep`. `flashInt8D128` runs once with a BF16 `out` (the `bf16` graph) and once with an FP16 `out` (the `f16` graph). Each output element must be within `1.5e-2 * |ref| + 4e-3` (BF16) or `5e-3 * |ref| + 2e-3` (FP16) of `refFlashInt8D128F64` in `packages/groups/attn/src/shared.zig`. A planted control negates the first row of `vi`, reruns only the BF16 graph, and requires the first 128 outputs to change. It needs a NAX device.
- `packages/groups/attn/test/conformance_tests.zig` (host only): `validateFlashInt8D128Meta` returns `grid_x = 2` for `LQ = 70`, accepts BF16 and FP16 output, and refuses float32 output and `scale = 0`. A CPU reference check confirms constant V gives output equal to V. It also pins 0 B threadgroup memory and math mode `mlx_safe` for both graphs.
- `src/zigcheck/kernel_gpu_coverage.tsv`: one `gpu-test` row per graph, marked `nax`.

## Limits

- Metal 4.0 NAX devices only (`dev.info.supportsNax()`).
- Head dimension 128 only. A rank-4 `qi` or `ki` must have a leading dimension of 1.
- `H` must be a multiple of `KVH`. `scale` must be finite and greater than 0.
- No causal mask, no window, no sinks.
