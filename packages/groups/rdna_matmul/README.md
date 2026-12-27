# quickgroup-rdna-matmul

This group holds dense matrix-multiply kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), ported from `ROCm/plasm` (`03a86340` and `63fd4bb`).

## Status

- **Legacy `c512` and decode kernels (`03a86340`):** not wired into the standalone Quicksilver runtime and not verified on hardware via this group's standalone runner ([PROVENANCE.tsv](PROVENANCE.tsv)).
- **Wave 1A `c2048` `gfx1151` kernels (`63fd4bb`, 19 files):** verified on live Strix Halo (`gfx1151`) via `scripts/run-rdna-plasm63-hsa-parity.sh` against float64 CPU references (including small/normal/large input amplitudes and a planted wrong-kernel negative check); `gfx1201` `i8_*_c512` (3 files) are assembly/disassembly verified.
- The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

`qpk` does not install this package on its own: it is an internal part of this repository. Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

Covers 23 dual-chip `c512` prefill GEMMs, 14 dual-chip decode GEMVs, 19 `gfx1151` modern `c2048` kernels (`Q4_0`, native `Q8_0`, `BF16`), and 3 `gfx1201` INT8 WMMA `c512` kernels (96 assembly units total):

- Modern `gfx1151` FP16 WMMA `c2048` (`Q4_0` and native `Q8_0` weights; weight `d * q` and activation `d * q` are each rounded to FP16 once before FP32 WMMA accumulation): `pf_gemm_h16o_gdn_in{,_q8}_c2048`, `pf_gemm_h16_qsa_in{,_q8}_c2048`, `pf_gemm_h16_out{,_q8}_c2048`, `pf_gemm_h16_shexp_gu{,_q8}_c2048`, `pf_gemm_h16a_shexp_dn{,_q8}_c2048`
- Modern `gfx1151` `Q8_0` & fused HC `c2048`: `pf_gemm_ba_c2048`, `pf_gemm_hc_dn_c2048`, `pf_gemm_hc_upmix_c2048`
- Modern BF16 & INT8 WMMA projections: `pf_gemm_bf16_{router,ple,indexer}_c2048` (`gfx1151`), `pf_gemm_i8_{router,ple,indexer}_c2048` (`gfx1151`), `pf_gemm_i8_{router,ple,indexer}_c512` (`gfx1201`). Note: the `pf_gemm_i8_*` kernels dynamically quantize each 128-element tile row of F32 inputs and BF16 weights to signed INT8 in LDS; they are an 8-bit approximation of `pf_gemm_bf16_*`, not a bit-equal drop-in (see `scripts/run-rdna-plasm63-hsa-parity.sh` for side-by-side `bf16` vs `i8` output RMS relative error on identical inputs).
- Legacy dual-chip `c512` prefill GEMMs and decode GEMVs (`k_gemv_*`, `k_hc_up_mix_b8`, `k_shexp_gu_q4_0_b8`, `k_lmhead_*`)

## Verification

- `zig build quickgroup-rdna-matmul-test -Dprecompile-metal=false` checks all 96 `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and `f64`-accumulated CPU references (`pfGemmQ8Ref`, `pfGemmBf16Ref`, `pfGemmSwigluQ8Ref`, `pfGemmH16SwigluF16SigmaRef`, `pfGemmH16ARef`, `pfGemmHcUpmixRef`) without a GPU.
- `python3 scripts/gen-rdna-plasm63-pf-wmma.py --plasm-dir <plasm-63fd4bb> --check` regenerates and byte-compares all 28 Wave 1A `.s` files (`rdna_matmul` + `rdna_moe`).
- `scripts/run-rdna-plasm63-hsa-parity.sh` runs live Strix Halo (`gfx1151`) direct-ROCr HSA parity on all 25 `gfx1151` Wave 1A kernels at full chunk sizes (`C=2048` and `C=2011`, checking 16 spread rows including first and last, plus canary guard bytes after every output buffer), including:
  - side-by-side `pf_gemm_bf16_*_c2048` vs `pf_gemm_i8_*_c2048` on identical inputs (`C=2048`: `router` `rms_rel` `1.532e-5` vs `5.579e-3`; `ple` `s0`/`s1` `1.513e-5`/`1.515e-5` vs `5.464e-3`/`5.471e-3`; `indexer` `s0`/`s1` `1.510e-5`/`1.542e-5` vs `5.449e-3`/`5.646e-3`; matching at `C=2011`),
  - amplitude sweep on `pf_gemm_h16_out_q8_c2048` at `C=2011` (`amp=0.004` `rms_rel=6.313e-4`, `amp=1.0` `rms_rel=3.302e-4`, `amp=32.0` `rms_rel=3.317e-4`), and
  - mandatory planted negative checks (wrong-kernel dispatch and single-element late-row corruption at dense row `2010` and MoE token `8191`).
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
