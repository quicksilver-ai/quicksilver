# quickgroup-rdna-matmul

This group holds dense matrix-multiply kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), ported from `ROCm/plasm` (`03a86340` and `63fd4bb`).

## Status

The modern `ROCm/plasm` `63fd4bb` `gfx1151` `c2048` FP16/INT8 WMMA, fused `hc_upmix`, `ba`, `dot_f32`, and MTP kernels (32 files, including native lossless `Q8_0` FP16 WMMA variants) are verified on live Strix Halo (`gfx1151`) via direct-ROCr HSA against float64 CPU references ([PROVENANCE.tsv](PROVENANCE.tsv)). The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

`qpk` does not install this package on its own: it is an internal part of this repository. Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

Covers 23 dual-chip `c512` prefill GEMMs, 14 dual-chip decode GEMVs, 32 `gfx1151` modern `c2048` / `dot_f32` kernels (`Q4_0`, native lossless `Q8_0`, `Q5_K`, `BF16`, `F32`), and 4 `gfx1201` INT8 WMMA `c512` / `dot_f32` kernels (110 assembly units total):

- Modern `gfx1151` FP16 WMMA `c2048` (`Q4_0` and native lossless `Q8_0`): `pf_gemm_h16{,o}_gdn_in{,_q8}_c2048`, `pf_gemm_h16_qsa_in{,_q8}_c2048`, `pf_gemm_h16_out{,_q8}_c2048`, `pf_gemm_h16_shexp_gu{,_q8}_c2048`, `pf_gemm_h16{,a}_shexp_dn{,_q8}_c2048`
- Modern `gfx1151` `Q8_0` & fused HC `c2048`: `pf_gemm_ba_c2048`, `pf_gemm_hc_dn_c2048`, `pf_gemm_hc_up_c2048`, `pf_gemm_hc_upmix_c2048`
- Modern INT8 & BF16 WMMA projections: `pf_gemm_{i8,bf16}_{router,ple,indexer}_c2048` (`gfx1151`), `pf_gemm_i8_{router,ple,indexer}_c512` (`gfx1201`), plus `pf_gemm_dot_f32_k2048` (dual-chip)
- Modern `gfx1151` MTP (`blk.40`, `Q5_K`) `c2048`: `pf_gemm_mtp_{eh,hc_dn,hc_up,kv,out,shexp_gu,shexp_dn}_c2048`
- Legacy dual-chip `c512` prefill GEMMs and decode GEMVs (`k_gemv_*`, `k_hc_up_mix_b8`, `k_shexp_gu_q4_0_b8`, `k_lmhead_*`)

## Verification

- `zig build quickgroup-rdna-matmul-test -Dprecompile-metal=false` checks all 110 `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and `f64`-accumulated CPU references (`pfGemmQ8Ref`, `pfGemmBf16Ref`, `pfGemmSwigluQ8Ref`, `pfGemmH16SwigluF16SigmaRef`, `pfGemmH16ARef`, `pfGemmHcUpmixRef`, `pfGemmDotF32Ref`) without a GPU.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
