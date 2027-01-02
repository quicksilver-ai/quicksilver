# quickgroup-rdna-recurrent

This group holds Gated DeltaNet (GDN, `head_dim = 128`, 32 V-heads grouped 2:1 onto 16 Q/K heads) recurrent and prefill auxiliary (HC, PLE, conv) kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), ported from `ROCm/plasm` (`03a86340` and `63fd4bb`).

## Status

- **Legacy `03a86340` kernels (`pf_gdn_scan`, `k_delta128_*`):** not wired into the standalone Quicksilver runtime and not verified on hardware via this group's standalone runner ([PROVENANCE.tsv](PROVENANCE.tsv)).
- **Wave 1B `63fd4bb` `gfx1151` kernels (8 files) & Wave 2A–2R `gfx1151` decode/MTP kernels (4 files):** verified on live Strix Halo (`gfx1151`) via `scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh`, `scripts/run-rdna-plasm63-dec-wave2a-hsa-parity.sh`, and `scripts/run-rdna-wave2r-hsa-parity.sh` (0-ULP `B=1 == B=4 == B=8`, `rms_rel <= 6.2e-8`, OOB guards).
- **Modern `63fd4bb` `gfx1201` kernels (9 files: 5 prefill aux + `pf_misc_mtp_pack`, `k_delta128_b4_fast`, `k_hc_comb_norm`, `k_hc_norm`):** decode/MTP kernels verified on live R9700 (`gfx1201`) via `scripts/run-rdna-plasm63-gfx1201-parity.sh` (CPU-ref accuracy, OOB guards, planted-error checks, and 0-ULP `b4 == b8` / `B=1..8` row identity).
- The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

Add `quickgroup-rdna-recurrent` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | What it does |
| --- | --- | --- | --- | --- | --- |
| `pf_gdn_scan_h` | `gfx1151` | 41,472 B | 96 B | 32 | Fused conv4 + SiLU + Q/K L2 norm + GDN delta-rule + RMSNorm + `sigmoid(z)` + Q8_1 from F16 `QKVZ` (`C <= 2048`). |
| `pf_conv_c` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Depthwise conv4 + SiLU (mode 0) and conv-state carry from F32 (mode 1) or F16 `QKVZ` (mode 2). |
| `pf_hc_cn` | `gfx1151` | 1,024 B | 96 B | 32 | Fused MoE combine (`Ypair` F16 in ascending `j=0..7`) + `sigmoid(shexp_gate)*shexp` + HC combine + grouped RMSNorm (`rstd`, `xn`, Q8_1). |
| `pf_hc_silu` | `gfx1151` | 0 B | 24 B | 32 | Scaled SiLU + Q8_1 quantization on `hc_dn` rows. |
| `pf_misc_ple_gate` | `gfx1151`, `gfx1201` | 32 B | 32 B | 32 | PLE key-query scaled dot-product gate. |
| `pf_misc_ple_conv` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | PLE dilated conv4 + SiLU residual add (mode 0) and 9-row state carry (mode 1). |
| `pf_misc_rowdot` | `gfx1151`, `gfx1201` | 0 B | 24 B | 32 | F32 row dot product (`K=2048`). |
| `pf_misc_rowcopy` | `gfx1151`, `gfx1201` | 0 B | 32 B | 32 | Strided 16-byte vector row copy. |
| `k_dec_hc_comb_norm` | `gfx1151` | 1,024 B | 64 B | 32 | Wave 2A fused decode HC combine (`shexp=0` or `shexp!=0`) + grouped RMSNorm (`eps=1e-6`) + Q8_1 (`3.3-4.3x` faster than `qs_fusion`, 0-ULP `B=1==B=4==B=8`). |
| `k_dec_hc_norm` | `gfx1151` | 1,024 B | 40 B | 32 | Wave 2G fused decode HC grouped RMSNorm + optional Q8_1. |
| `k_hc_comb_norm` | `gfx1201` | 1,024 B | 64 B | 32 | Modern `63fd4bb` R9700 fused decode HC combine + grouped RMSNorm + Q8_1 (0-ULP `B=1..8`). |
| `k_hc_norm` | `gfx1201` | 1,024 B | 40 B | 32 | Modern `63fd4bb` R9700 fused decode HC grouped RMSNorm + optional Q8_1 (0-ULP `B=1..8`). |
| `k_delta128_b4_fast` | `gfx1151`, `gfx1201` | 0 B | 96 B | 32 | Batch-4 speculative-verify GDN step (always processes 4 rows; 0-ULP identical on rows 0..3 to `k_delta128_b8_fast`). |
| `pf_misc_mtp_pack` | `gfx1151`, `gfx1201` | 0 B | 24 B | 32 | MTP `eh_proj` row packer `[e_q8(t) \| h_q8(t, c)]` (bit-exact across `N=1..2048`). |
| `pf_gdn_scan` | `gfx1151`, `gfx1201` | 20,736 B | 72 B | 32 | Legacy chunked prefill GDN recurrence scan (`C <= 512`). |
| `k_delta128_b8_fast` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | Batch-8 speculative-verify GDN step with per-token state checkpoints. |
| `k_delta128_b8_sparse` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | Batch-8 sparse-checkpoint GDN step with rollback replay. |
| `k_delta128_cb` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | Continuous-batching multi-slot GDN decode step. |
| `pf_gdn_scan_hf` | `gfx1151`, `gfx1201` | 20,736 B | 72 B | 32 | `pf_gdn_scan` for the Hugging Face head order of SafeTensors HINT packs (Q/K head `hv >> 1` instead of `hv & 15`). |
| `k_delta128_cb_hf` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | `k_delta128_cb` in the Hugging Face head order. |
| `k_delta128_b4_fast_hf` | `gfx1151`, `gfx1201` | 0 B | 96 B | 32 | `k_delta128_b4_fast` in the Hugging Face head order. |
| `pf_gdn_scan_h_hf_f32` | `gfx1151` | 41,472 B | 96 B | 32 | `pf_gdn_scan_h` in the Hugging Face head order, with F32 inputs and outputs. `scripts/gen-rdna-hint-gfx1151-asm.py` writes it from `pf_gdn_scan_h.s`. |

## Limits

- `pf_gdn_scan_h`: `1 <= n_tok <= 2048` (`GDN_SCAN_H_MAX_TOKENS`), requires `qkvz` padded to `ceil16(n_tok)` addressable rows and `524,288 B` (`32 * 16 KiB`) global `qk_scratch` (enforced by `validatePfGdnScanHDispatch`).
- `pf_conv_c`: `1 <= n_tok <= 2048`, `mode in {0, 1, 2}`, requires `3 * 8192` f32 `conv_state` (enforced by `validatePfConvCDispatch`).
- `pf_misc_ple_conv`: `1 <= n_tok <= 2048`, `mode in {0, 1}`, requires `9 * 8192` f32 `hist` (enforced by `validatePfMiscPleConvDispatch`).

## Verification

- `zig build quickgroup-rdna-recurrent-test -Dprecompile-metal=false` checks all 36 `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, launch validator bounds, and kernel-order CPU references without a GPU.
- `python3 scripts/gen-rdna-plasm63-pf-aux.py --plasm-dir <plasm-63fd4bb> --check` regenerates and byte-compares all 20 Wave 1B + MTP-pack `.s` files (`rdna_recurrent` + `rdna_attn`).
- `python3 scripts/gen-rdna-plasm63-gfx1201-dec.py --plasm-dir <plasm-63fd4bb> --check` verifies assembled `.text` identity for `gfx1201` decode kernels against `ROCm/plasm@63fd4bb`, and `scripts/run-rdna-plasm63-gfx1201-parity.sh` runs live R9700 (`gfx1201`) parity and `#204` row-identity tests.
- `scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh` runs live Strix Halo (`gfx1151`) direct-ROCr HSA parity on all 11 `gfx1151` Wave 1B kernels at `N=2048`, `N=2011`, and short-tail chunks (`N=1, 2` for GDN/conv; `N=1, 8` for PLE conv) with OOB output-tail guards and planted late-row negative checks.
- `qs-rdna-hint-verify` ([rdna_matmul](../quickgroup-rdna-matmul/README.md#verification)) runs the four `_hf` kernels in the Hugging Face head order. It compares `pf_gdn_scan_hf`, `k_delta128_cb_hf` and `k_delta128_b4_fast_hf` with CPU references or with each other, and checks that a CPU reference in the GGUF head order does not match the GPU output. It compares `pf_gdn_scan_h_hf_f32` with `pf_conv_c` followed by `pf_gdn_scan_hf` on the GPU. There `pf_conv_c` only builds the reference; its own CPU check is in the Wave 1B parity script. `pf_conv_c` and `pf_gdn_scan_h_hf_f32` run only on `gfx1151`.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../quickgroup-common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
