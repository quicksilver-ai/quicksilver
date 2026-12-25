# nax_int8_gemv_core.qkh.hpp

Decode GEMV core for the Fast 8-bit tier. It multiplies BF16 pre-rotated activations by INT8 or quantized weights, one or a few rows at a time, and writes BF16 outputs. It is used for small-batch decode when the weight format is held in quantized form. The file also holds the two BF16 activation loaders that select the decode batch size.

## Graph

The core fills the middle of the graphs made by `makeNaxInt8GemvGraph` in `packages/groups/nax_int8/src/graphs.zig`. The example below is `graph_nax_int8_gemv_i8_b256f_m1_bf16`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemv_i8_b256f_m1_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Bf16GemvM1ActLoader"]
    w["weight slot<br/>Int8TileWeightLoader"]
    kf["k_fold slot<br/>W8a16B256fScaleFold"]
    core["NaxInt8GemvCore<br/>BM 1, BN 8, FG 256, NSG 4"]
    st["store slot<br/>NaxStoreBf16"]
    act --> core
    pre -.-> core
    w --> core
    kf --> core
    core --> st
  end
  xr["x_rot bf16"] --> act
  wq["w_q i8"] --> w
  ws["w_s f32"] --> kf
  st --> yout["y_out bf16"]
```

Other graphs swap the `act` loader to `Bf16GemvM4ActLoader` (`gemv_i8_b256f_m4_bf16`), swap the weight loader and fold hook for the format (`Hint4lG16TgpWeightLoader`, `Hint4mG32TgpWeightLoader`, `Hint8PackedTgpWeightLoader`, `Mxfp4Int8TgpWeightLoader`, `Mxfp4SplitInt8TgpWeightLoader`), or use `NaxResidualAddStoreBf16` in the `store` slot (`gemv_hint4l_g16_m1_residual_bf16`).

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_rot` | bfloat16 | `[M, K]` | Row-major, already rotated by the caller. `K` is a multiple of `FG`. |
| `w_q` or packed blocks | int8 or packed | `[N, K]` or format blocks | Format-specific; see the loader file. |
| `w_s` or inline scale | float32 or in-block | `[K/FG, N]` or in-block | Block-major weight scale for `B256F`; other formats read inline scales. |
| `y_out` | bfloat16 | `[M, N]` | Row-major. |

`Params` holds `m_dim`, `n_dim`, `k_dim` (u32), 12 bytes. `Tile::BM` stores lanes per row (`FG / 16`) for the core; the decode batch size (1 or 4) is `ActLoader::gemv_bm` on the bindings.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `act` | `gemv_bm` in 1..8, `is_direct_tensor`, `uses_tgp_staging = false`, `x_rot` access | `packages/groups/nax_int8/src/graphs.zig` (`node_bf16_gemv_m1_act_loader`, `node_bf16_gemv_m4_act_loader`) |
| `weight` | `k_quantum == FG`, `load_gemv_16` returning 16 decoded int8 bytes, `load_gemv_scale` returning one float | Same file (`NAX_MATMUL_SLOT_CONTRACTS.weight`) |
| `k_fold` | `fold_gemv(acc, d, ws)` | Same file (`NAX_MATMUL_SLOT_CONTRACTS.k_fold`) |
| `store` | `store_gemv_elem(b, m, n, N, acc)` | Same file (`NAX_MATMUL_SLOT_CONTRACTS.store`) |

## Dispatch

- Grid: `planGemvDispatch` (dispatch.zig) sets `.{ tn, tm, 1 }` with `tn = ceil(n / bn)` and `tm = ceil(m / bm)`, where `bm` is the batch tile (1 or 4). In the kernel, `BN = NSG * ROWS_SG` with `ROWS_SG = 32 / (FG / 16)`: 8 for `FG = 256`, 64 for `FG = 32`; `QS_STATIC_ASSERT(T::BN == BN, ...)` holds the graph's `bn` to that value.
- Threadgroup: `planGemvDispatch` sets `.{ nsg * 32, 1, 1 }`; `QS_STATIC_ASSERT(NSG == 4u, ...)` in `NaxInt8GemvCore::run`, so 128 threads.
- Threadgroup memory: `smem_bytes` returns `(2 * gemv_bm * FG * 2 + 15) & ~15`: 1,024 bytes for `gemv_bm = 1`, `FG = 256`; 4,096 bytes for `gemv_bm = 4`. `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)` in `NaxInt8GemvCore::run`.
- Function constants or template arguments: none; slot traits are compile-time template parameters of the generated kernel.
- Chips: Apple GPU with Metal 4.0 NAX. `compileAndValidatePipeline` checks the PSO's threads, SIMD width and static threadgroup memory before any launch.
- Zig dispatch: `selectGemvGraph`, `planGemvDispatch` and `encodeGemv` in `packages/groups/nax_int8/src/dispatch.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Each 16-element step converts the int8 bytes to `float4` and computes `metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3)` in float32, then calls `KFold::fold_gemv(acc, d, ws)`. The standard fold is `metal::fma(d, ws, acc)`.
- The MXFP4 folds scale the dot product by `0.25f` and multiply by `2^(e8m0 - 126)` before the FMA, so `e8m0` 0 and 1 lose no subnormal bits.
- After the K loop, each lane sums across the `FG / 16` lanes with `metal::simd_shuffle_xor`; only lane group 0 stores. Output is converted to BF16 with `qs_f32_to_nbf16`.
- The core claims 0-ULP parity with an f64 reference on its test shapes.

## Tests

- `gpu: nax_int8 Wave-31B 0-ULP ping-pong NaxInt8GemvCore (all 7 decode GEMV graphs) vs f64 reference` in `src/gpu_tests/fusion_nax_int8.zig`.
- `gpu: nax_int8 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, GEMV, and skewed MoE` in the same file.
- `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)` in the same file.
- Zero-overhead proof `metal4-air-nax-int8-gemv-b256f-m1` in `packages/groups/nax_int8/air_proofs.zig`.
- `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` in `packages/groups/nax_int8/src/root.zig`.

## Limits

- Runtime returns in `NaxInt8GemvCore::run`, with no write: `if (M <= 0 || N <= 0 || K <= 0) return;`, `if ((K % (int)FG) != 0) return;` and `if (m0 >= M) return;`. `planGemvDispatch` returns `error.InvalidShape` first for `m == 0 or n == 0 or k == 0` and for `(k % sel.tile.k_quantum) != 0`.
- `N` not a multiple of `BN`: the core reads weights at `n_safe = live_n ? n_row : (N - 1)` and stores only when `lk == 0 && live_n` (`live_n = n_row < N`). Rows of `M` past the end are read at `m_safe = (m_row < M) ? m_row : (M - 1)` and not stored.
- Compile-time `QS_STATIC_ASSERT`s in `NaxInt8GemvCore::run`: `BM >= 1u && BM <= 8u` (`BM = ActLoader::gemv_bm`), `FG == 32u || FG == 64u || FG == 128u || FG == 256u`, `NSG == 4u`, `WeightLoader::k_quantum == FG`, `T::BN == BN`, and the 16,384-byte memory limit.
- Activations must arrive already rotated; this core does not rotate.
- No FP16 path; activations are BF16 only.
