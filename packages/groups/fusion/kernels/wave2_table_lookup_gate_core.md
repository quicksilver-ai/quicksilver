# wave2_table_lookup_gate_core

`wave2_table_lookup_gate_core.qkh.hpp` holds `TableLookupGateCore` and two hooks. The core computes, for every token row `l` and stream `j`, a scalar gate from an RMS-normalized dot product of the BF16 input `x_in[l, j, :]` with a per-stream F32 vector `qk_w[j, :]`, then adds the mean of `n_slots` table lookups for each column `d` of the row: `out = bf16(x + gate * mean_slot(lut_lookup(row_ids[l, s], d)))`. It is used by the DeepSeek-V4.1 engram HINT4XL lookup-gate graph `wave2_ds41_engram_hint4xl_lookup_gate`. The core has no table-format logic; the `in` hook decodes a 148-byte HINT4XL record through a 4 KiB constant LUT.

## Graph

Graph `wave2_ds41_engram_hint4xl_lookup_gate` (`graph_wave2_ds41_engram_hint4xl_lookup_gate` in `packages/groups/fusion/src/wave2b_graphs.zig`):

```mermaid
flowchart LR
  subgraph G["graph wave2_ds41_engram_hint4xl_lookup_gate"]
    rec["records buffer<br/>u8 [table_rows * 148]"]
    lut["lut buffer<br/>i8 [4096] constant"]
    rids["row_ids buffer<br/>u32 [l_rows, n_slots]"]
    x["x_in buffer<br/>bf16 [l_rows, hc, d_dim]"]
    qkw["qk_w buffer<br/>f32 [hc, d_dim]"]
    in["in slot<br/>Wave2Hint4xlRecordLoader"]
    core["TableLookupGateCore<br/>256 threads, 96 B smem"]
    st["store slot<br/>Wave2TableLookupGateStoreBf16"]
    out["out_buf buffer<br/>bf16 [l_rows, hc, d_dim]"]
    rec --> in
    lut --> in
    in --> core
    rids --> core
    x --> core
    qkw --> core
    core --> st
    st --> out
  end
```

The graph is a single `MapCore` graph with slots `in` and `store` and 96 bytes of threadgroup memory. `x_in`, `qk_w`, `row_ids` enter the core directly; the loader returns the decoded table value for a row id and column.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `records` | u8 | `[table_rows, 148]` | row-major; each record is `[0..128)` 4-bit nibble codes, `[128..144)` 16 group selectors (u8), `[144..148)` little-endian f32 row scale |
| `lut` | i8 | `[4096]` | constant address space; indexed as `(selector << 4) \| code` |
| `row_ids` | u32 | `[l_rows, n_slots]` | one row id per slot; values are clamped to `table_rows - 1` |
| `x_in` | bf16 | `[l_rows, hc, d_dim]` | row-major |
| `qk_w` | f32 | `[hc, d_dim]` | one vector per stream |
| `out_buf` (out) | bf16 | `[l_rows, hc, d_dim]` | row-major, same index as `x_in` |

Scalars in `Params`: `l_rows`, `hc`, `d_dim`, `n_slots`, `table_rows`, `width`, `eps`.

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader hook `static float apply(ctx)`. It receives `ctx.k_idx` = record row, `ctx.col_idx` = column within the row (mod `width`). Any table format can fill this slot; `Wave2Hint4xlRecordLoader` decodes HINT4XL. | Node and graph: `packages/groups/fusion/src/wave2b_graphs.zig` (family 7, `ALL_WAVE2B_GRAPHS`). Header list: `packages/groups/fusion/units.zig`. |
| `store` | An epilogue hook `static qs_bf16 apply(float v, ctx)`. `Wave2TableLookupGateStoreBf16` rounds to BF16 with RNE and writes `out_buf` at `(row, head, col)`. | Same files. CPU reference: `cpu_ref.ds41EngramHint4xlLookupGate` in `packages/groups/fusion/src/wave2b_ops.zig`. |

## Dispatch

- Grid: `(hc, l_rows, 1)`. Threadgroup: `(256, 1, 1)`, eight 32-lane sub-groups. Threadgroup memory: 96 bytes (`part0[8]`, `part1[8]`, `shared_gate`).
- Threads: `tid = warp_id * warp_size + lane_id`; the core returns on `tid >= 256u`, and before that on `l >= l_rows || j >= hc || d_dim == 0u || n_slots == 0u || table_rows == 0u || width == 0u`.
- Zig encoder: `encodeDs41EngramHint4xlLookupGate`, a member of `pub fn Dispatcher(comptime fusion_gen: type) type` in `packages/groups/fusion/src/wave2b_ops.zig`. It launches `.{ hc, l_rows, 1 }` threadgroups of `.{ 256, 1, 1 }`. Build-matrix entry: `graph_wave2_ds41_engram_hint4xl_lookup_gate`, tag `qwen4`, order `fast_lossless`, backend Metal only.
- No template argument or function constant. Uses `QS_METAL_MIN_ATTRS`; the GPU test calls `requireNax` before running.

## Exactness

- Math mode: `mlx_safe`. `pipelineMathMode` in `src/backend/math_mode.zig` takes it from `groupMathMode(.qwen4)`, which wins over the matrix math order `fast_lossless`.
- Gate computation in f32: `sh = fma(hv, hv, sh)`, `sd = fma(hv * wv, hv, sd)` per thread over `d = tid; d < d_dim; d += 256`; each is reduced with `qs_simd32_sum_precise` and the 8 sub-group sums are added in order 0 to 7 by thread 0.
- `r = rsqrt(th * inv_d + eps)` with `inv_d = 1.0f / d_dim`, `dot = (td * r * r) * rsqrt(d_dim)`, `ad = |dot|`, `mg = sqrt((isnan(ad) || ad > 1e-6f) ? ad : 1e-6f)` (a NaN passes through), `signed_g = -mg if dot < 0 else mg`, `y = 1 / (1 + exp(|signed_g|))`, `gate = y if signed_g < 0 else 1 - y`. Uses `qs_rsqrt_precise`, `qs_sqrt_precise_f32`, `qs_exp_precise_f32`.
- Lookup: row id is clamped with `min(row_id, table_rows - 1)`. Record decode: nibble `(rec[col >> 1] >> ((col & 1) * 4)) & 0xF`, selector `rec[128 + (col >> 4)]`, scale `read_f32_le(rec + 144)`, value `bf16_to_f32(bf16_rne(scale * float(lut[(sel << 4) | code])))`.
- Mean over `n_slots` in f32, then `out = bf16_rne(fma(gate, v_mean, x_val))`.
- The GPU test allows at most 1 BF16 ULP against the CPU reference (`expectUlp` with tolerance 1).

## Tests

- `gpu: wave2 family7 TableLookupGateCore HINT4XL lookup+gate parity (1 KGDAG graph)` in `src/gpu_tests/fusion_wave2b.zig` (item 22: `d_dim = 512 > width`, both signs of `dot`, out-of-range row id clamping).
- `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` in `src/gpu_tests/fusion_wave2b.zig`.
- `wave2b_ops: fail-closed InvalidShape validation across Families 4-7 (PROBE-A, PROBE-B, all kernel limits)` in `packages/groups/fusion/src/wave2b_ops.zig`.

## Limits

- Runtime checks in `validate.ds41EngramHint4xlLookupGate` (`packages/groups/fusion/src/wave2b_ops.zig`), called first by the encoder. It returns `InvalidShape` for `l_rows == 0 or hc == 0 or d_dim == 0 or n_slots == 0 or table_rows == 0`, and for `width == 0 or width > HINT4XL_MAX_WIDTH or !std.math.isFinite(eps) or eps < 0.0` (`HINT4XL_MAX_WIDTH = 256`). `checkTensor` then checks dtype, `row_contiguous` layout and a minimum element count for every tensor: `records` u8 at least `table_rows * HINT4XL_RECORD_BYTES` (148), `row_ids` u32 `l_rows * n_slots`, `x_in` and `out` bf16 `l_rows * hc * d_dim`, `qk_w` f32 `hc * d_dim`, `lut` i8 `HINT4XL_LUT_ELEMS` (4096).
- Since `col = d % width` and `width <= 256`, `col >> 1` stays inside the 128 code bytes and `col >> 4` inside the 16 selectors.
- The loader reads the record row from `ctx.k_idx`, which the core sets to the clamped row id; it assumes the record is at least 148 bytes, which the validator enforces.
- No runtime path calls this graph today; only the GPU tests do.
