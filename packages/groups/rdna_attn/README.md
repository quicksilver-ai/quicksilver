# quickgroup-rdna-attn

This group holds Query-Sparse Attention (QSA) and prefill flash/dense attention kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), ported from `ROCm/plasm` (`03a86340` and `63fd4bb`).

## Status

- **Legacy `03a86340` F32-KV kernels (10 files):** not wired into the standalone Quicksilver runtime and not verified on hardware via this group's standalone runner ([PROVENANCE.tsv](PROVENANCE.tsv)).
- **Wave 1B `63fd4bb` KV16 & dense prefill kernels (`gfx1151` 6 files):** verified on live Strix Halo (`gfx1151`) via `scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh` in both dense and sparse+tail regimes (plus `k_qsa_qk_rope_kv16` at `nrows=2011 > 1820`), with OOB output-tail guards and planted late-row negative checks; `gfx1201` (5 files) are assembly/disassembly verified.
- The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

`qpk` does not install this package on its own: it is an internal part of this repository. Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | What it does |
| --- | --- | --- | --- | --- | --- |
| `pf_qsa_fattn_kv16` | `gfx1151` | 18,960 B | 64 B | 32 | 3-WMMA FP16 hi/lo-split prefill flash attention over F16 KV cache (mode 1 split + mode 0 gathered attention). |
| `k_qsa_attn_pf_i8_kv16` | `gfx1151`, `gfx1201` | 14,352 B | 64 B | 32 | Direct FP16 WMMA 2-row-union prefill attention over F16 KV cache (no persistent KS/VS split buffer). |
| `k_qsa_qk_rope_kv16` | `gfx1151`, `gfx1201` | 0 B | 80 B | 32 | Q/K RMSNorm + partial RoPE + F16 KV cache write (`mul_hi` exact WG division up to 4.7M WGs). |
| `k_qsa_attn_kv16` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Split-KV decode attention over F16 KV cache (`64` VGPRs). |
| `k_qsa_attn_pf_kv16` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Single-pass prefill attention with fused sigmoid gate over F16 KV cache (`64` VGPRs). |
| `pf_misc_attn_dense` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | Short-context dense causal attention with fused sigmoid gate. |
| `k_qsa_score` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Scores each 4-token block from the query and mean-pooled block keys. |
| `k_qsa_topk` | `gfx1151`, `gfx1201` | 17,920 B | 32 B | 32 | Picks the top 512 blocks in ascending block-index order. |
| `k_qsa_attn` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Legacy split-KV attention over F32 KV cache. |
| `k_qsa_combine` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Merges split-KV partials with online softmax and applies the sigmoid output gate. |
| `k_qsa_attn_pf` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Legacy single-pass prefill attention over F32 KV cache. |

[kernels/](kernels/) has one folder per chip (`gfx1151` and `gfx1201`). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv).

[root.zig](root.zig) holds the CPU references (following each kernel's exact order) and launch validators (`validateScoreDispatch`, `validateDispatch`, `validateAttnDispatch`, `validateCombineDispatch`, `validateAttnPfDispatch`).

## Limits

A block holds 4 tokens and is visible once complete before the query position:

- `k_qsa_topk` accepts up to 1,048,560 visible blocks per row; `k_qsa_score` up to 16,777,215.
- Score rows must be padded to a multiple of 4 floats (`StrideTooSmall` otherwise).

## Verification

- `zig build quickgroup-rdna-attn-test -Dprecompile-metal=false` checks all 21 `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and CPU references without a GPU.
- `python3 scripts/gen-rdna-plasm63-pf-aux.py --plasm-dir <plasm-63fd4bb> --check` regenerates and byte-compares all 24 Wave 1B `.s` files (`rdna_recurrent` + `rdna_attn`).
- `scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh` runs live Strix Halo (`gfx1151`) direct-ROCr HSA parity on all 14 `gfx1151` Wave 1B kernels with OOB output-tail guards and planted late-row negative checks (measured `rms_rel`: `k_qsa_qk_rope_kv16` at `nrows=2011` `q_rope` `7.581e-6`, `k_f16` `2.100e-4`, `gate`/`v_f16` `0.0`; dense/sparse+tail `pf_qsa_fattn_kv16` `1.003e-7`/`1.884e-7`, `k_qsa_attn_pf_kv16` `9.278e-8`/`1.041e-6`, `k_qsa_attn_pf_i8_kv16` `1.230e-4`/`1.763e-4`, `k_qsa_attn_kv16` `7.640e-8`/`1.469e-7`; `pf_misc_attn_dense` `9.397e-8`).
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.
- `scripts/run-rdna-hsa-parity.sh` runs legacy Direct-ROCr HSA parity on `gfx1151` hardware.

Depends on [common](../common/README.md). See [NOTICE](NOTICE) for upstream license notices.
