# attn_int8_vprep_core.qkh.hpp

Per-channel INT8 quantizer for attention V with head dimension 128. It reads BF16 `v [KVH, L, 128]` and a float32 per-channel absolute maximum `vm [KVH, 128]`, and writes INT8 `vi [KVH, L, 128]`. The output feeds `attn_flash_int8_d128_core.qkh.hpp`. The file holds the core `AttnInt8VprepCore`, the loader `AttnInt8VprepD128Loader` and the store `AttnInt8VprepStore`.

## Graph

Built from the KGDAG. The graph file is `packages/groups/attn/src/graphs.zig`. The graph `attn_int8_vprep_d128` is a map graph: `AttnInt8VprepD128Loader` in `.in`, the core, and `AttnInt8VprepStore` in `.store`. Build matrix entry: math order `fast_lossless`, backend `metal`, group tag `attn`. `pipelineMathMode` in `src/backend/math_mode.zig` maps the tag `attn` to math mode `mlx_safe`. Metal standard: Metal 3.2.

## Inputs and outputs

| Buffer | Type | Shape |
|---|---|---|
| `v` | BF16, read | `[KVH, L, 128]` or `[1, KVH, L, 128]` |
| `vm` | float32, read | `[KVH, 128]` |
| `vi` | INT8, write | same element count as `v` |

- All three buffers must be row-contiguous.
- Params (`AttnInt8VprepParams`): `kvh`, `L`. The params buffer is slot 3.

## Parts that can be swapped

- `.in`: `AttnInt8VprepD128Loader` (the only loader).
- `.store`: `AttnInt8VprepStore`.

## Dispatch

- Zig owner: `int8VprepD128` in `packages/groups/attn/src/int8.zig`. It checks shapes in `validateInt8VprepMeta`, then runs `op_contract.validate`, then launches.
- Grid: `(ceil(KVH * L / 8), 1, 1)` threadgroups. Threadgroup: `(256, 1, 1)`, that is 8 simdgroups.
- Each simdgroup handles one `(kvh, row)` pair. Each lane handles 4 channels.
- Threadgroup memory: 0 B.

## Exactness

- Per channel: `scale = max(vm, 1e-20) / 127` and `vi = rint(v / scale)`. `rint` rounds half to even.
- The core does not clamp. The result stays in `[-127, 127]` only when `vm` holds the true per-channel absolute maximum of `v`.
- No reductions and no atomics.
- The GPU test requires exact equality with `refInt8Vprep` in `packages/groups/attn/src/shared.zig`.

## Tests

- `src/gpu_tests/attn.zig`: the V-prep part of the INT8 block quant test calls `int8VprepD128` with `KVH = 3`, `L = 45` and `vm` set to the true per-channel absolute maximum. `vi` must equal `refInt8Vprep` exactly. A planted control flips the sign of `v[0]`, reruns the kernel, and requires the first row of `vi` to differ from the reference. The test does not need NAX.
- `packages/groups/attn/test/conformance_tests.zig` (host only): `validateInt8VprepMeta` returns `grid_x = 9` for `KVH = 2`, `L = 33`, and refuses head dimension 256. It also pins 0 B threadgroup memory and math mode `mlx_safe`.
- `src/zigcheck/kernel_gpu_coverage.tsv`: one `gpu-test` row.

## Limits

- Head dimension 128 only. A rank-4 `v` must have a leading dimension of 1.
- `KVH` and `L` must be non-zero, fit in u32, and `KVH * L` must fit in u32.
- Metal only.
