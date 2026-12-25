# `pr3a_hint8_gemv_core`

This file holds the `LIN-01` Qwen4 HINT8 decode cores: `Hint8RotateCore` (`rotateH8X`) and `Hint8GemvCore` (`gemvH8PreRotated`), plus all their loaders and the store hook. `Hint8RotateCore` applies a SplitMix64 sign flip and a radix-2 FWHT-256 per 256 activation values. `Hint8GemvCore` multiplies rotated activations by an INT8 weight matrix with float block scales and writes the BF16 result `y`. The served decode shapes (N, K, block, row-mode, pair-lookahead) are comptime constants in the loader structs, so the graphs emit no scalar parameters.

## Graph

Two graph families, both `MapCore` kind built with `makePr3aMapGraph` in `packages/groups/fusion/src/graphs.zig` (`metal_attrs = .minimal`).

Graph `qwen4_lin01_rotate_k2048` (`Hint8RotateCore`):

```mermaid
flowchart LR
  subgraph G1["graph qwen4_lin01_rotate_k2048"]
    in1["in slot<br/>Hint8RotateK2048Loader<br/>(source loader)"]
    core1["MapCore<br/>Hint8RotateCore"]
    st1["store slot<br/>Hint8RotateStore<br/>(store hook)"]
    x["x (ro)"] --> in1
    in1 --> core1
    core1 --> st1
    st1 --> xr["x_rot (wo)"]
  end
```

The other rotate graphs are `qwen4_lin01_rotate_k1024` and `qwen4_lin01_rotate_k4096`, with `Hint8RotateK1024Loader` and `Hint8RotateK4096Loader`.

Graph `qwen4_lin01_gemv_qkvi_m1` (`Hint8GemvCore`):

```mermaid
flowchart LR
  subgraph G2["graph qwen4_lin01_gemv_qkvi_m1"]
    in2["in slot<br/>Hint8GemvQkviM1PairLoader<br/>(source loader)"]
    core2["MapCore<br/>Hint8GemvCore"]
    st2["store slot<br/>Hint8GemvStore<br/>(store hook)"]
    xr["x_rot (ro)"] --> in2
    wq["wq (ro)"] --> in2
    ws["ws (ro)"] --> in2
    in2 --> core2
    core2 --> st2
    st2 --> y["y (wo)"]
  end
```

There are 16 GEMV graphs, all built by `makeLin01GemvGraph` in `graphs.zig`. They differ only in the loader constants:

| Graph suffix | Loader | N | K | Block | Row scale | Pair lookahead | M (`kBm`) |
|---|---|---:|---:|---:|---|---|---:|
| `qkvi_m1`, `qkvi_m8`, `qkvi_m16` | `Hint8GemvQkvi{M1Pair,M8Base,M16Base}Loader` | 9856 | 2048 | 256 | no | m1 only | 1 / 8 / 16 |
| `qkvz_m1`, `qkvz_m8`, `qkvz_m16` | `Hint8GemvQkvz{M1Pair,M8Base,M16Base}Loader` | 12288 | 2048 | 256 | no | m1 only | 1 / 8 / 16 |
| `oproj_m1`, `oproj_m8`, `oproj_m16` | `Hint8GemvOproj{M1Pair,M8Base,M16Base}Loader` | 2048 | 4096 | 256 | no | m1 only | 1 / 8 / 16 |
| `oproj_rf_m1`, `oproj_rf_m8` | `Hint8GemvOprojRf{M1Pair,M8B128}Loader` | 2048 | 4096 | 256 / 128 | yes | m1 only | 1 / 8 |
| `ple_kv_m1`, `ple_kv_m8`, `ple_kv_m16` | `Hint8GemvPleKv{M1Base,M8Base,M16Base}Loader` | 10240 | 1024 | 256 | no | no | 1 / 8 / 16 |
| `mtp_fc_m1`, `mtp_fc_m2` | `Hint8GemvMtpFc{M1Pair,M2Base}Loader` | 2048 | 2048 | 256 | no | m1 only | 1 / 2 |

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | `bfloat16` | `[M, K]` | rotate input, contiguous |
| `x_rot` | `bfloat16` | `[M, K]` | rotated activations (rotate output, GEMV input) |
| `wq` | `int8` | `[N, K]` | row-major weight, read as `uint4` (16 bytes per lane) |
| `ws` | `float32` | `[nb, N]` (`nb = K / BBlk`) when row scale is off; `[N]` per-row scale when row scale is on | block scales |
| `y` | `bfloat16` | `[M, N]` | output, row-major |

## Parts that can be swapped

| Slot | What it must provide | File that owns the list |
|---|---|---|
| `in` (rotate) | A source loader with `QS_STATIC_CONSTEXPR qs_u32 kStaticK` and scalar `apply(ctx)` returning `x[col_idx]`. Three loaders via the `QS_PR3A_DEFINE_ROT_LOADER` macro. | `node_lin01_rot_k1024_loader`, `node_lin01_rot_k2048_loader`, `node_lin01_rot_k4096_loader` in `packages/groups/fusion/src/graphs.zig` |
| `in` (GEMV) | A source loader defining `kBm`, `kN`, `kK`, `kBBlk`, `kIsRowMode`, `kUsePair`, and scalar `apply(ctx)`. Sixteen loaders via the `QS_PR3A_DEFINE_GEMV_LOADER` macro. | `makeLin01GemvGraph` callers in `packages/groups/fusion/src/graphs.zig` |
| `store` | `Hint8RotateStore` writes `x_rot`; `Hint8GemvStore` writes `y`. Both provide `apply(v, ctx)`. | `node_lin01_rot_store`, `node_lin01_gemv_store` in `packages/groups/fusion/src/graphs.zig` |

All nodes are Metal only. The core reads every operand from its bindings; the `apply()` functions exist for the graph contract.

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `Hint8RotateCore` | `.{ tgs_x, m_rows, 1 }` with `tgs_x = comptime @divExact(k_dim, 1024)` | `.{ 128, 1, 1 }` (4 SIMD groups) | 0 bytes |
| `Hint8GemvCore` | `.{ tgs_x, 1, 1 }` with `bn = comptime 4 * @divExact(32, @divExact(b_blk, 16))` and `tgs_x = comptime (n_dim + bn - 1) / bn` (`bn` is 8 output rows for block 256, 16 for block 128) | `.{ 128, 1, 1 }` (4 SIMD groups) | 0 bytes |

- `launchDagLin01Rotate` accepts only `k_dim` 1024, 2048 or 4096; any other value hits `@compileError("unsupported LIN-01 rotate K")`. In the core, a SIMD group returns at runtime when `seg >= NB` (`seg = QS_BLOCK_IDX_X() * NSG + sgi`, `NB = K / 256`).
- In `Hint8GemvImpl`, rows past `N` are clamped for loads (`n_safe = metal::min(n_row, N - 1)`) and skipped at the store (`if (lk == 0 && live_n)`, `live_n = n_row < N`).

- Template arguments: none at the core level; `Hint8GemvCore` instantiates `Hint8GemvImpl<kBm, kN, kK, kBBlk, kIsRowMode, kUsePair>` from the loader.
- Metal attributes: minimal set (`.metal_attrs = .minimal`).
- Chips: Metal only. Both use `simd_shuffle_xor`, `simd_sum` or SIMD group ids.
- Zig dispatch: `launchDagLin01Rotate` and `launchDagLin01Gemv` in `packages/groups/qwen4/src/candidates_pr3a.zig`. `launchDagLin01Gemv` sets `b_blk: u32 = if (row_scale and bm >= 4 and (k_dim % 128 == 0)) 128 else 256` for its grid, and picks the graph from `(row_scale, n_dim, k_dim, bm)`; an unknown tuple hits `@compileError("unsupported LIN-01 GEMV served shape")`.

## Exactness

- `Hint8RotateCore`: each lane owns `RR = 8` values of a 256 block; sign comes from `qs_fwht::splitmix64_sign(k)`, then `qs_fwht::fwht256_in_reg(v, lane)` reduces across the 32 lanes of a SIMD group. Output is stored as `vec<bfloat, 2>` pairs.
- `Hint8GemvCore` (non-pair): each output row has `LPR = BBlk / 16` lanes; each lane covers 16 K values per block (`uint4` = 16 `int8`), decodes to `float4`, computes `metal::dot` of four pairs in K order, and `acc[m] = metal::fma(d, w_scale, acc[m])` with `w_scale = ws[size_t(b) * size_t(N) + size_t(n_safe)]`. The `LPR` lanes of a row reduce with `simd_shuffle_xor` (`for (ushort off = 1; off < ushort(LPR); off <<= 1)`); this 16-value chunk order is the `B256F`/`RF` order.
- Row mode (`kIsRowMode = true`): the loop adds `acc[m] += d` with no block scale, and the per-row scale `ws[n_row]` multiplies the sum once at the store. Pair mode (`kUsePair = true`) preloads the next two blocks and their scales to hide load latency; the arithmetic order is the same as the base path (block `b`, then `b + 1`).
- Output is rounded to `bfloat16` once at the store (`bfloat(acc[m] * w_scale)` in row mode, `bfloat(acc[m])` otherwise).
- Math mode: the graphs carry the `qwen4` tag, so they compile in `mlx_safe` mode. A `comptime` block in `packages/groups/qwen4/src/candidates_pr3a.zig` raises `@compileError` if any of the 19 graphs' `_metal_math_mode` is not `.mlx_safe`, or if one emits a `Params` binding.
- The `LIN-01` row (`runLin01Part` in `packages/groups/qwen4/src/rows.zig`) compares outputs bit for bit (`h.compareTensorsBitExact`) with the bespoke control.

## Tests

- `qwen4_fus: LIN-01 rotateH8X+gemvH8PreRotated` in `packages/groups/qwen4/src/tests_parity.zig`.
- `qwen4_fus: #667 bespoke-owned and remaining candidate KGDAG dispatch coverage` in `packages/groups/qwen4/src/tests_parity.zig`.
- All 19 graphs (`3` rotate + `16` GEMV) are in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` in `packages/groups/fusion/src/graphs.zig`.

## Limits

- Shapes are fixed: each GEMV graph accepts one served `(N, K, bm)` tuple. A new shape needs a new loader and graph (`launchDagLin01Gemv` fails to compile for an unknown tuple).
- There is no assert that `K` is a multiple of `BBlk`: `Hint8GemvImpl` computes `nb = K / BBlk` and drops any remainder. All served loaders use a `K` that divides evenly. `M` is the loader's `kBm` (1, 2, 8 or 16); the batch loop is fully unrolled over `Bm`.
- The weight is assumed to be `int8` row-major with the scales in the layouts above; row-mode `ws` is `[N]` and block mode `ws` is `[nb, N]`.
- The cores read buffers directly; `apply()` in the loaders and stores is not called.
- Outside `__METAL_VERSION__` the bodies are empty.
