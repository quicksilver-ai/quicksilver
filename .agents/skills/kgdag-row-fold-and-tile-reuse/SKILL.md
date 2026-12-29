---
name: kgdag-row-fold-and-tile-reuse
description: >-
  Amortizing inline 4-bit/quantized weight-tile unpacking across row blocks
  (row folding, tile reuse, registers and grid size against SMEM) in fuseable
  KGDAG MoE and GEMM kernels. Load when optimizing inline-dequant weight hooks
  across short and long prefill lengths.
---

# KGDAG Tile Reuse and Row Folding for Inline-Dequant Kernels

Use this skill when an inline-dequant weight hook (for example a 4-bit LUT, `mxfp4` or `mlx_q4_g64` loader) removes a separate unpack pass and its scratch buffer, and the kernel must win at both short and long prompts.

## 1. The Tile-Reuse Trap

Take a MoE kernel with `BM` rows per threadgroup, `E` experts and `top_k` experts per token. With `M` prompt tokens:

- `rows_per_expert = M * top_k / E` (for an even routing).
- `R_blocks = ceil(rows_per_expert / BM)` threadgroups work on the same expert.
- Without row folding, each of these `R_blocks` threadgroups unpacks the same `BN x BK` weight tile. Unpack work grows by `R_blocks`.

At a short prompt `R_blocks` is often 1, so each weight tile is unpacked once and inline unpack wins. At a long prompt `R_blocks` can be large, and inline unpack can lose to a separate unpack pass.

Example (one MoE model, 256 experts, top-8, `BM = 64`): inline unpack was about 1.9x faster than a separate unpack pass at a 1K prompt, where `R_blocks = 1`. It was slower at a long prompt, where each expert had about 9 row blocks.

**Rule:** compute `R_blocks` at the shortest and the longest served prompt length before you choose a threadgroup-to-row mapping.

## 2. Row Folding: Unpack Once, Sweep `F` Row Blocks

Instead of one threadgroup per `BM`-row tile (`fold = 1`), give one threadgroup up to `F` consecutive `BM`-row tiles of the same expert (`fold = 2, 4, 8`). Keep the unpacked `BN x BK` weight tile in threadgroup memory across all `F` row blocks:

```text
For each K step:
  1. Cooperatively unpack weight tile W[BN x BK] once into threadgroup memory
     (barrier)
  2. For each folded row block f in 0..F_eff-1:
       Load or gather activation tile Xa[BM x BK] for row block (tile_base + f)
       (barrier)
       matmul2d(Xa, W) -> accumulate into acc[f]
       (barrier if Xa is reused in place)
```

For a paired gate/up kernel, repeat steps 1 and 2 for the second weight tile.

### Accumulator Storage and K-Loop Order

Holding `F` sets of accumulators at once multiplies the accumulator registers by `F`. A paired gate/up kernel holds two sets per row block. High `F` can spill or cut occupancy. Choose one of these, and check each in the AIR and with a timed A/B:

- **A small register fold** (for example `F = 2`) if the AIR shows no new allocas and `Pipeline.max_tg_threads` still meets the kernel's threadgroup size.
- **A partial-accumulator fold in threadgroup memory**, or K-outer and `F`-inner order with the unpacked tiles kept in threadgroup memory. A kernel with only one accumulator set needs half the registers of a paired one.
- **A compact unpacked strip that stays in the last-level cache**, if `F = 2..4` reaches a register limit before it beats the separate pass. Measure `fold = 1, 2, 4, 8` against it.

## 3. Grid-Size Check

Row folding cuts the number of threadgroups in the grid by about `F`.

- Compute `grid_tgs = folded_tiles * (N / BN)` at each served prompt length.
- Compare it with the GPU core count of the box. If a fold leaves too few threadgroups per core, cores go idle. Measure where that point is on the box; do not assume a fixed threadgroups-per-core figure.
- At a short prompt most experts have one row block, so `F_eff = 1` and the grid does not shrink.

## 4. Sweep and Decision Protocol

1. **Make `FOLD` a compile-time constant (`1, 2, 4, 8`)** in the KGDAG graph, so it costs no run-time branch. Check the AIR of each `FOLD` for unexpected allocas and outlined helpers (see `kgdag-air-zero-overhead`).
2. **Prove 0-ULP parity** for each `FOLD` against the unfused reference (unpack + GEMM). See `kgdag-verification-parity`.
3. **Time `FOLD = 1, 2, 4, 8`** at short, medium and the longest served prompt lengths, in one run, against both:
   - the current path (separate unpack + GEMM), and
   - the pre-unpacked INT8 GEMM, as the floor.
   Use our paired speed test and its rules (see `kernel-port-speed`, section 4).
4. **Ship one path if one `FOLD` wins at every length.** Add one crossover switch at the measured `M*` only if short and long prompts truly need different folds. Put that switch in the one serving-policy function (see `kgdag-op-contract-dispatch`, section 3).
