# quickgroup-rdna-matmul

This group holds dense matrix-multiply kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4). Most are ported from `ROCm/plasm` (`03a86340` and `63fd4bb`). The kernels for HINT weights are written in this repository.

## Status

- **Legacy `c512` and decode kernels (`03a86340`):** not wired into the standalone Quicksilver runtime and not verified on hardware via this group's standalone runner ([PROVENANCE.tsv](PROVENANCE.tsv)).
- **Wave 1A `c2048` `gfx1151` kernels (`63fd4bb`, 16 files):** verified on live Strix Halo (`gfx1151`) via `scripts/run-rdna-plasm63-hsa-parity.sh` against float64 CPU references (including small/normal/large input amplitudes, OOB guard canaries, and planted wrong-kernel & late-row negative checks).
- **Wave 2A–2R decode `gfx1151` kernels (`63fd4bb`, 11 files):** `k_gemv_bf16`, `k_gemv_q8_b4_k256`, `k_dec_q8hc_k8192`, `k_gemv_q4_0_b4_fast`, `k_gemv_q8_b4_fast`, `k_gemv_bf16_b4_fast`, `k_gemv_q5k_b4`, `k_lmhead_q4_0_b4_r128` (exact 4-row target LM head, 4 KiB LDS), plus **MTP 64K draft-only** screen kernels (`k_lmh_screen_b1`, `k_lmh_pick`, `k_head_pick_toph` — used exclusively for speculative drafts verified by the full exact target LM head; never used by plain, greedy-verify, or sampled target paths).
- **Modern `gfx1201` decode kernels (`63fd4bb`, 4 files):** `k_gemv_q4_0_b4_fast`, `k_gemv_q8_b4_fast`, `k_gemv_q8_b4_k8192`, `k_lmhead_q4_0_b4_r128` (all 4-row kernels always process 4 rows; verified on live R9700 `gfx1201` via `scripts/run-rdna-plasm63-gfx1201-parity.sh` for CPU-ref accuracy, OOB guards, planted-error rejection, and 0-ULP row 0..3 identity against their 8-row counterparts).
- **HINT kernels (this repository):** the C++ kernels in [kernels/qs_rdna_hint_gemv.qk.hpp](kernels/qs_rdna_hint_gemv.qk.hpp) and [kernels/qs_rdna_hint_wmma_i8.qk.hpp](kernels/qs_rdna_hint_wmma_i8.qk.hpp) compile for both chips. Twelve `gfx1151` assembly kernels come from `scripts/gen-rdna-hint-gfx1151-asm.py`. `qs-rdna-hint-verify` ran them on live Strix Halo (`gfx1151`) and R9700 (`gfx1201`) for #2276.
- The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

Add `quickgroup-rdna-matmul` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Kernels

Covers 23 dual-chip `c512` prefill GEMMs, 14 dual-chip decode GEMVs, 21 `gfx1151` modern `c2048` prefill kernels (including 4 `blk.40` MTP `Q5_K` kernels), 11 `gfx1151` modern Wave 2A–2R decode & MTP draft-only LM-head screen kernels, 4 `gfx1201` modern decode GEMV & exact full-vocab LM-head kernels (`Q4_0`, native `Q8_0`, `Q5_K`, `BF16`, 2-bit draft-only screen), and 12 `gfx1151` HINT kernels (122 assembly units total):

- Modern `gfx1201` decode kernels (`63fd4bb`, 4 files; always process 4 rows): `k_gemv_q4_0_b4_fast`, `k_gemv_q8_b4_fast`, `k_gemv_q8_b4_k8192`, `k_lmhead_q4_0_b4_r128` (exact full-vocab target LM head; no 2-bit screen)

- Modern `gfx1151` Wave 2A–2R decode & MTP draft-only LM-head screen kernels (`63fd4bb`): `k_gemv_bf16`, `k_gemv_q8_b4_k256`, `k_dec_q8hc_k8192`, `k_gemv_q4_0_b4_fast`, `k_gemv_q8_b4_fast`, `k_gemv_bf16_b4_fast`, `k_gemv_q5k_b4`, `k_lmhead_q4_0_b4_r128` (exact target LM head), and **drafts-only** `k_lmh_screen_b1` + `k_lmh_pick` + `k_head_pick_toph` (175 us 64K MTP draft head; drafts are always verified by the exact full-vocab target LM head)

- Modern `gfx1151` FP16 WMMA `c2048` (`Q4_0` and native `Q8_0` weights; weight `d * q` and activation `d * q` are each rounded to FP16 once before FP32 WMMA accumulation): `pf_gemm_h16o_gdn_in{,_q8}_c2048`, `pf_gemm_h16_qsa_in{,_q8}_c2048`, `pf_gemm_h16_out{,_q8}_c2048`, `pf_gemm_h16_shexp_gu{,_q8}_c2048`, `pf_gemm_h16a_shexp_dn{,_q8}_c2048`
- Modern `gfx1151` `Q8_0` & fused HC `c2048`: `pf_gemm_ba_c2048`, `pf_gemm_hc_dn_c2048`, `pf_gemm_hc_upmix_c2048`
- Modern `gfx1151` BF16 WMMA projections: `pf_gemm_bf16_{router,ba,ple,indexer}_c2048`
- Modern `gfx1151` `blk.40` MTP `Q5_K` `c2048` (Wave 2C): `pf_gemm_mtp_eh_c2048`, `pf_gemm_mtp_hc_dn_c2048`, `pf_gemm_mtp_hc_up_c2048`, `pf_gemm_mtp_kv_c2048`
- Legacy dual-chip `c512` prefill GEMMs and decode GEMVs (`k_gemv_*`, `k_hc_up_mix_b8`, `k_shexp_gu_q4_0_b8`, `k_lmhead_*`)
- `gfx1151` HINT INT8 WMMA assembly (`HINT4`, `HINT5`, `HINT6`, `HINT8`; 256 threads): `qs_rdna_hint_gemm_wmma_b{4,5,6,8}_i8_w256` (128 x 128 tiles, 32 KiB LDS), `qs_rdna_hint_gemm_wmma_b{4,5,6,8}_i8_n256` (32 x 256 tiles, 36 KiB LDS), and `qs_rdna_hint_hc_up_mix_rn_b{4,5,6,8}_i8_w256` (HC up-mix that applies the RMS norm itself; 64 x 128 tiles, 32 KiB LDS)

The HINT C++ kernels include the HINT decode headers of the [formats](../quickgroup-formats/README.md) group.

| File | Kernels | What they do |
| --- | --- | --- |
| [qs_rdna_hint_gemv.qk.hpp](kernels/qs_rdna_hint_gemv.qk.hpp) | 35 | Decode: INT8 matrix-vector multiply (`qs_rdna_hint_gemv_q8_*`), HC up-mix (`qs_rdna_hint_hc_up_mix_q8_*`), LM head with a fused argmax (`qs_rdna_hint_lmhead_argmax_*`), and the 4-bit draft LM head (`qs_rdna_hint_pack_lmh_s4*`, `qs_rdna_hint_lmh_draft_s4*`). |
| [qs_rdna_hint_wmma_i8.qk.hpp](kernels/qs_rdna_hint_wmma_i8.qk.hpp) | 16 | Prefill: INT8 WMMA matrix multiply (`qs_rdna_hint_gemm_wmma_*`) and HC up-mix (`qs_rdna_hint_hc_up_mix_b*_i8`, `qs_rdna_hint_hc_up_mix_rn_b*_i8`). |

## Verification

- `zig build quickgroup-rdna-matmul-test -Dprecompile-metal=false` checks all 122 `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and `f64`-accumulated CPU references (`pfGemmQ8Ref`, `pfGemmBf16Ref`, `pfGemmSwigluQ8Ref`, `pfGemmH16SwigluF16SigmaRef`, `pfGemmH16ARef`, `pfGemmHcUpmixRef`) without a GPU.
- `python3 scripts/gen-rdna-plasm63-gfx1201-dec.py --plasm-dir <plasm-63fd4bb> --check` verifies assembled `.text` identity against `ROCm/plasm@63fd4bb` (plus the verified 4-row lowest-index tie-break patch on `k_lmhead_q4_0_b4_r128.s` and 1:1 VOPD expansion on `k_delta128_b4_fast.s`), and `scripts/run-rdna-plasm63-gfx1201-parity.sh` runs live R9700 (`gfx1201`) direct-KFD parity, OOB guards, planted-error checks, exact-tie checks, and `#204` 0-ULP `b4 == b8` row identity.
- `python3 scripts/gen-rdna-plasm63-dec-wave2a.py --plasm-dir <plasm-63fd4bb> --check` and `python3 scripts/gen-rdna-plasm63-lmh-screen.py --plasm-dir <plasm-63fd4bb> --check` regenerate and byte-compare all Wave 2A/2B `.s` files; `scripts/run-rdna-plasm63-dec-wave2a-hsa-parity.sh` and `scripts/run-rdna-plasm63-lmh-screen-hsa-parity.sh` run live Strix Halo HSA parity and `#204` 0-ULP bit-identity checks.
- `python3 scripts/gen-rdna-plasm63-pf-wmma.py --plasm-dir <plasm-63fd4bb> --check` regenerates and byte-compares all 22 Wave 1A `.s` files (`rdna_matmul` + `rdna_moe`).
- `scripts/run-rdna-plasm63-hsa-parity.sh` runs live Strix Halo (`gfx1151`) direct-ROCr HSA parity on all 22 `gfx1151` Wave 1A kernels at full chunk sizes (`C=2048` and `C=2011`, checking 16 spread rows including first and last, plus canary guard bytes after every output buffer), including:
  - BF16 projections (`C=2048`: `router` `rms_rel=1.532e-5`; `ple` `s0`/`s1` `1.513e-5`/`1.515e-5`; `indexer` `s0`/`s1` `1.510e-5`/`1.542e-5`; matching at `C=2011`),
  - amplitude sweep on `pf_gemm_h16_out_q8_c2048` at `C=2011` (`amp=0.004` `rms_rel=6.313e-4`, `amp=1.0` `rms_rel=3.302e-4`, `amp=32.0` `rms_rel=3.317e-4`), and
  - mandatory planted negative checks (wrong-kernel dispatch and single-element late-row corruption at dense row `2010` and MoE token `8191`).
- `python3 scripts/gen-rdna-hint-gfx1151-asm.py --check` regenerates the 26 `.s` files that the script writes (here the 12 HINT kernels and `pf_gemm_bf16_ba_c2048`, 12 in `rdna_moe`, 1 in `rdna_recurrent`) and compares the bytes. CI runs it in the `pr-fast-gate` and `static-checks-linux` jobs.
- `zig build qs-rdna-hint-verify` builds the HINT hardware check. On a `gfx1151` or `gfx1201` host with ROCm, `zig-out/bin/qs-rdna-hint-verify <hsaco>` loads a code object with the HINT kernels, runs each one against a CPU reference or a GPU kernel that it checked before, and fails if a kernel in its list did not run. The `.s` kernels and `pf_gemm_bf16_ba_c2048` are in the list only on `gfx1151`. `--bench` also runs its speed gate. CI does not run it.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../quickgroup-common/README.md), the group [formats](../quickgroup-formats/README.md) and [quickformats](../quickformats/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
