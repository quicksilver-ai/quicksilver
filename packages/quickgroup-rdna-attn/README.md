# quickgroup-rdna-attn

This group holds Query-Sparse Attention (QSA) and prefill flash/dense attention kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), ported from `ROCm/plasm` (`03a86340` and `63fd4bb`).

## Status

- **Legacy `03a86340` F32-KV kernels (10 files):** not wired into the standalone Quicksilver runtime and not verified on hardware via this group's standalone runner ([PROVENANCE.tsv](PROVENANCE.tsv)).
- **Wave 1B `63fd4bb` KV16 QSA kernels (`gfx1151` 3 files, `gfx1201` 3 files — one active kernel per role per chip):** verified on live Strix Halo (`gfx1151`) via `scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh` with both peaked (even heads) and spread-out (odd heads) RMS-normalized Q/K inputs, two-step incremental `pf_qsa_fattn_kv16` mode 1 split across an incomplete 4-token block border, a full 2,048-row dense-to-sparse crossing chunk (`pos0=1024`), long-context sparse+tail with gapped random block selections (`pos0=16384`), `k_qsa_qk_rope_kv16` at `nrows=2011 > 1820`, `k_qsa_attn_kv16` at max `nrows=64` (33-chunk split-K), OOB output-tail guards, and planted negative checks (late row + dropped selected block on a spread-out head); `gfx1201` (3 files) are assembly/disassembly verified.
- **Wave 2R `63fd4bb` kernel `k_qsa_attn_pf_i8_kv16` (`gfx1151`, 1 file, from `gen_qsa_attn_pf_i8.py --kv16` through `scripts/gen-rdna-plasm63-dec-wave2r.py`):** `scripts/run-rdna-wave2r-hsa-parity.sh` compares it on live Strix Halo with `pf_qsa_fattn_kv16`, dense and across the 2,048-row sparse crossing, within a tolerance, not bit for bit. `root.zig` has no CPU reference or launch validator for it.
- The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

Add `quickgroup-rdna-attn` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | Role / User |
| --- | --- | --- | --- | --- | --- |
| `pf_qsa_fattn_kv16` | `gfx1151` | 18,960 B | 64 B | 32 | `gfx1151` prefill flash attention (3-WMMA FP16 hi/lo split over F16 KV cache; mode 1 split + mode 0 gathered attention). |
| `k_qsa_qk_rope_kv16` | `gfx1151`, `gfx1201` | 0 B | 80 B | 32 | Both chips: Q/K RMSNorm + partial RoPE (`theta=1e7` built in) + F16 KV cache write (`mul_hi` exact WG division up to 4.7M WGs). |
| `k_qsa_attn_kv16` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Both chips: decode split-KV attention over F16 KV cache (`64` VGPRs, **`nrows <= 64`**). |
| `k_qsa_attn_pf_kv16` | `gfx1201` | 0 B | 64 B | 32 | `gfx1201` prefill & short-context decode single-pass attention over F16 KV cache (`64` VGPRs). |
| `k_qsa_attn_pf_i8_kv16` | `gfx1151` | 14,352 B | 64 B | 32 | `gfx1151` FP16-WMMA QSA prefill attention over F16 KV cache (Wave 2R). |
| `k_qsa_score` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Scores each 4-token block from the query and mean-pooled block keys. |
| `k_qsa_topk` | `gfx1151`, `gfx1201` | 17,920 B | 32 B | 32 | Picks the top 512 blocks in ascending block-index order. |
| `k_qsa_attn` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Legacy split-KV attention over F32 KV cache. |
| `k_qsa_combine` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Merges split-KV partials with online softmax and applies the sigmoid output gate. |
| `k_qsa_attn_pf` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Legacy single-pass prefill attention over F32 KV cache. |

[kernels/](kernels/) has one folder per chip (`gfx1151` and `gfx1201`). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv).

[root.zig](root.zig) holds the CPU references (following each kernel's exact order) and fail-closed launch validators (`validateScoreDispatch`, `validateDispatch`, `validateAttnDispatch`, `validateCombineDispatch`, `validateAttnPfDispatch`, `validateQsaAttnKv16Dispatch`, `validateQsaAttnPfKv16Dispatch`, `validateQsaQkRopeKv16Dispatch`, `validatePfQsaFattnKv16Dispatch`, `validatePfQsaFattnKv16SplitDispatch`).

## Limits

A block holds 4 tokens and is visible once complete before the query position:

- `k_qsa_attn_kv16`: **`1 <= nrows <= 64`** (`ATTN_KV16_MAX_ROWS`; its fast row division is exact only up to 64 rows — enforced by `validateQsaAttnKv16Dispatch`).
- `pf_qsa_fattn_kv16`: mode 0 requires `1 <= nrows <= 2048` (`FATTN_KV16_MAX_ROWS`) and persistent `KS` (`nblocks * 4 * 2 * 512` f16) and `VS` (`nblocks * 2 * 2 * 256 * 4` f16) split buffers (`validatePfQsaFattnKv16Dispatch`). Mode 1 converts whole 4-token blocks `[first_block .. first_block + n_blocks)`, so K and V caches must be readable up to `(first_block + n_blocks) * 4` rows (up to 3 rows past the last token), and `KS`/`VS` must cover `first_block + n_blocks` blocks (`validatePfQsaFattnKv16SplitDispatch`). After any KV rewind, callers must re-run mode 1 from the block containing the rewind position.
- `k_qsa_qk_rope_kv16`: `1 <= nrows <= 261,111` (`QK_ROPE_KV16_MAX_ROWS`, `mul_hi` exact division bound); RoPE base **`theta = 1e7`** is built into the kernel (callers must refuse model configs with any other `rope_theta`).
- `k_qsa_topk` accepts up to 1,048,560 visible blocks per row; `k_qsa_score` up to 16,777,215.
- Score rows must be padded to a multiple of 4 floats (`StrideTooSmall` otherwise).

## Verification

- `zig build quickgroup-rdna-attn-test -Dprecompile-metal=false` checks all 17 `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, launch validator bounds (including `k_qsa_attn_kv16` rejecting `nrows = 65`), and CPU references without a GPU.
- `python3 scripts/gen-rdna-plasm63-pf-aux.py --plasm-dir <plasm-63fd4bb> --check` regenerates and byte-compares all 20 Wave 1B `.s` files (`rdna_recurrent` + `rdna_attn`).
- `scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh` runs live Strix Halo (`gfx1151`) direct-ROCr HSA parity on all 11 `gfx1151` Wave 1B kernels.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.
- `scripts/run-rdna-hsa-parity.sh` runs legacy Direct-ROCr HSA parity on `gfx1151` hardware.

Depends on [common](../quickgroup-common/README.md). See [NOTICE](NOTICE) for upstream license notices.
