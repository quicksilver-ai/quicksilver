---
name: kgdag-row-fold-and-tile-reuse
description: >-
  Amortizing inline 4-bit/quantized weight-tile unpacking and SRAM/SLC traffic
  across row blocks (row folding, tile reuse, occupancy vs SMEM tradeoffs) in
  fuseable KGDAG MoE and GEMM kernels. Load when optimizing inline-dequant
  weight hooks across short and long prefill lengths.
---

# KGDAG Tile Reuse & Row-Folding for Inline-Dequant Kernels

Use this skill whenever an inline-dequantization `WeightHook` (4-bit LUT, MXFP4, Q4-G64, HINT4L-G16) eliminates a standalone unpack pass + scratch buffer, and you must make it win across **both** short prompts (`M ~ 1K`) and long prompts (`M ~ 16K–32K`).

## 1. The Tile-Reuse Trap (Measured on M5 Ultra)

When a GEMM / MoE kernel has `BM = 64` rows per threadgroup and `E = 256` experts (`top_k = 8`):

- At **`M = 1,024`**: `rows_per_expert = 1024 * 8 / 256 = 32 <= BM` -> **1 threadgroup per expert**. Every weight tile is unpacked **once**. Inline unpack crushes standalone unpack (`0.810 ms` vs `1.566 ms`, **1.93× faster**, nearly matching pre-unpacked INT8 `0.734 ms`).
- At **`M = 17,724`**: `rows_per_expert = 17724 * 8 / 256 = 554` -> **8–9 threadgroups per expert**! Without row folding, every `BM = 64` threadgroup re-unpacks the exact same `BN x BK` (`64 x 128`) weight tile ~8.7×, turning `0.28 ms` of unpack into `~2.4 ms` and **losing** to standalone unpack (`6.400 ms` vs `4.799 ms`).

**Rule:** Always compute `R_blocks = ceil(rows_per_expert / BM)` at both `M = 1K` and `M = 18K` BEFORE choosing a threadgroup-to-row mapping!

## 2. Row Folding: Unpack Once, Sweep `F` Row Blocks

Instead of 1 threadgroup per `BM`-row tile (`fold = 1`), assign **one threadgroup to up to `F` consecutive `BM`-row tiles (`fold = 2, 4, 8`) of the SAME expert** and keep the unpacked `BN x BK` weight tile in threadgroup SRAM across all `F` row blocks:

```text
For each K-group b_i in 0..KG-1:
  For each half hk in 0..1:
    1. Cooperatively unpack weight tile W_gate[BN x BK] ONCE -> tgp wb[8 KiB]
       (barrier)
    2. For each folded row block f in 0..F_eff-1:
         Load/gather activation tile Xa[BM x BK] for row block (tile_base + f)
         (barrier)
         matmul2d(Xa, wb) -> accumulate into acc_g[f]
         (barrier if Xa is reused in-place)
    3. Cooperatively unpack weight tile W_up[BN x BK] ONCE -> tgp wb[8 KiB]
       (barrier)
    4. For each folded row block f in 0..F_eff-1:
         Load/gather Xa (or reuse if Xa fits!) -> matmul2d(Xa, wb) -> acc_u[f]
```

### Critical Design Choice: Accumulator Storage vs K-Loop Order

Watch the register/alloca budget carefully when `F > 1`:

1. **Holding `F` sets of `acc_g[CAP]` + `acc_u[CAP]` in registers simultaneously** multiplies accumulator state by `F` (`2 * 16 = 32` floats at `F=1` -> `128` floats at `F=4` -> `256` floats at `F=8` — **guaranteed register spill / occupancy cliff at `F >= 4`!**).
2. **Avoid register explosion via either:**
   - **Small-F register fold (`F = 2`)** if `64` floats fit with `max_tg_threads >= 512` and 0 extra spills, OR
   - **SRAM/scratch partial-accumulator fold** or **K-outer / `F`-inner with `wb_g` + `wb_u` kept in SRAM** (e.g., for Stage 2 where only ONE accumulator `acc[CAP]` exists instead of two, `F=2` only needs 32 floats!), OR
   - **Persistent-weight-tile / SLC-pinned sub-chunking**: if `F = 2..4` hits a register cliff before beating the standalone pass, measure `fold = 1, 2, 4, 8` and compare against a compact SLC-resident unpacked strip (fitting in L2/SLC so DRAM traffic stays `0`!).

## 3. Occupancy & Grid-Saturation Floor Check

Row folding reduces the number of threadgroups in the grid by `~F×`:

- Check `grid_tgs = total_folded_tiles * (INTER / BN)` against `gpu_cores * 4` (on M5 Ultra: `80 cores * 4 = 320 TGs` minimum for good wave balance!).
- Example at `M = 17,724`, `E = 256`, `INTER/BN = 8`:
  - `fold = 1`: `~2,300 * 8 = 18,400 TGs` (massive surplus).
  - `fold = 4`: `~640 * 8 = 5,120 TGs` (still 64 TGs/core — saturated!).
  - `fold = 8`: `~384 * 8 = 3,072 TGs` (still 38 TGs/core — saturated!).
- At `M = 1,024`, most experts only have 1 row block (`tr <= 64`), so `F_eff = 1` automatically — zero wasted work and full `256 * 8 = 2,048 TGs` grid saturation!

## 4. Mandatory Sweep & Decision Protocol

1. **Parameterize `FOLD` as a compile-time constant (`1, 2, 4, 8`)** in the KGDAG graph (zero runtime branch overhead; `turbonax-air-check` verifies `alloca` count and `max_tg_threads` for every `FOLD`).
2. **Verify 0-ULP bit-exact parity** for every `FOLD` value against the unfused reference (`unpack + GEMM`).
3. **Bench `FOLD = 1, 2, 4, 8`** at **`M = 1024, 4096, 17724`** in ONE run against BOTH:
   - `now` (standalone unpack + GEMM)
   - `cached` (pre-unpacked INT8 GEMM floor)
4. **Ship ONE path if one `FOLD` wins everywhere**; only add a single crossover switch at the measured `M*` if short and long prompts genuinely require different folds.
