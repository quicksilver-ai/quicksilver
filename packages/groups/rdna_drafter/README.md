# quickgroup-rdna-drafter

This group holds DFlash-2 speculative-drafter and batched `Q8_0` INT8-WMMA decode kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), ported from `ROCm/plasm` (`03a86340` and `63fd4bb`).

## Status

- **Legacy `03a86340` dual-chip kernels (12 files):** not wired into the standalone Quicksilver runtime and not verified on hardware via this group's standalone runner ([PROVENANCE.tsv](PROVENANCE.tsv)).
- **Wave 2A-1 `63fd4bb` `gfx1151` INT8-WMMA kernel (`k_df_q8_wmma_i8`):** verified on live Strix Halo (`gfx1151`) via `scripts/run-rdna-plasm63-df-wmma-hsa-parity.sh` across `B = 1, 4, 6, 8, 16`, Split-K (`split_k = 1, 3, 4`), padded `y_stride`/`x_stride`, amplitude sweep (`0.004`, `1.0`, `32.0`), full-vocab `output.weight` (`N = 248320, K = 2048`, 540 MB weight offset proof), `0xA5` OOB output guards, and planted late-row + split-K negative checks.
- The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

`qpk` does not install this package on its own: it is an internal part of this repository. Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | Role / User |
| --- | --- | --- | --- | --- | --- |
| `k_df_q8_wmma_i8` | `gfx1151` | 0 B | 80 B | 32 | Native RDNA 3.5 pure INT8-WMMA `Q8_0 x Q8_1` GEMM (`B = 1..16`, Split-K, 64 VGPRs) for DFlash-2 draft layers (`B=6/8`) and trunk dense `Q8_0` decode/verify (`B=4` MTP=3, `B=6` DFlash-2, `output.weight`). |
| `k_df_causal_gqa` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Causal grouped-query attention over a ring KV cache. |
| `k_df_dyn_conv` | `gfx1151`, `gfx1201` | 0 B | 56 B | 32 | 2-tap grouped causal conv (128 groups of 16 channels, base plus dynamic taps for `t` and `t-1`), optional residual add, and optional inline `Q8_1`. |
| `k_df_gemv_q4_0_b8` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | Batch-8 `Q4_0` x `Q8_1` matrix-vector multiply. |
| `k_df_gemv_q8_b8` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | Batch-8 `Q8_0` x `Q8_1` matrix-vector multiply. |
| `k_df_lmhead_q4_0_b7_topk16_r128` | `gfx1151`, `gfx1201` | 8,448 B | 48 B | 32 | 128-row chunked batch-7 draft LM head writing per-chunk top-16 `(val, idx)`. |
| `k_df_topk16_s2_r128` | `gfx1151`, `gfx1201` | 64 B | 48 B | 32 | Stage-2 merge across chunked top-16 partials. |

## Limits (`k_df_q8_wmma_i8`)

Enforced fail-closed by `validateDfQ8WmmaI8Dispatch` in [root.zig](root.zig):

- `N > 0`, `N % 64 == 0`, `n_nb == N / 64`.
- `K > 0`, `K % 32 == 0`.
- `1 <= n_tok <= 16` (`DF_Q8_WMMA_MAX_BATCH`).
- `split_k >= 1`, `blk32_per_split >= 1`, `blk32_per_split * split_k == K / 32`.
- Grid workgroup count `(N / 64) * split_k < 2^24` (exact `v_rcp_f32` `tgid / n_nb` division).
- `y_stride >= N * 4` (`% 4 == 0`), `x_stride >= (K / 32) * 40`, `split_stride >= n_tok * y_stride` (`% 4 == 0`) when `split_k > 1`, and all 32-bit internal byte offsets fit in `u32` (weight base offset is 64-bit).

## Verification

- `zig build quickgroup-rdna-drafter-test -Dprecompile-metal=false` checks all 13 `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, `validateDfQ8WmmaI8Dispatch` boundary checks, and CPU references in [root.zig](root.zig) without a GPU.
- `python3 scripts/gen-rdna-plasm63-df-wmma.py --plasm-dir <plasm-63fd4bb> --check` verifies `kernels/gfx1151/k_df_q8_wmma_i8.s` reproduces byte-identically from pinned `ROCm/plasm` `63fd4bb`.
- `scripts/run-rdna-plasm63-df-wmma-hsa-parity.sh` runs live Strix Halo (`gfx1151`) direct-ROCr HSA parity and microbenchmarks on `k_df_q8_wmma_i8`.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
