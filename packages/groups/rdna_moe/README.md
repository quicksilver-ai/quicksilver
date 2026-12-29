# quickgroup-rdna-moe

This group holds kernels for AMD GPUs, written in assembly. They compute the expert layers of the Qwen4 model.

A model with a *mixture of experts* (MoE) has many small networks, the experts, and sends each token to a few of them. Here a layer has 256 experts, and each token uses 8. *Prefill* reads the prompt. *Decoding* produces new tokens.

## When to use it

Use it to study or to test the kernels. The runtime of Quicksilver cannot run them. Only the eight `63fd4bb` prefill kernels have a recorded run on AMD hardware, on a Strix Halo (`scripts/run-rdna-plasm63-hsa-parity.sh`).

The group has no public Zig module. Only its own tests import it.

## Install with qpk

`qpk` does not install this package on its own: it is an internal part of this repository. Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

Each of the 15 older kernels (`c512` prefill, `pf_gemm_moe_combine` and decode) has two source files: one in [kernels/gfx1151/](kernels/gfx1151/) for `gfx1151` (Strix Halo), and one in [kernels/gfx1201/](kernels/gfx1201/) for `gfx1201` (RDNA 4). The eight `63fd4bb` prefill kernels have only a `gfx1151` file.

An expert has three weight matrices: *gate*, *up* and *down*. The name of a kernel shows the weight format, for example `q5k` for the GGUF format Q5_K.

For prefill (`gfx1151` FP16 WMMA `ROCm/plasm` `63fd4bb`, up to `PF_MOE_C = 8192` tokens at a time, and MoE routing up to `C = 16384`, verified on live Strix Halo via `scripts/run-rdna-plasm63-hsa-parity.sh` with OOB output-tail guards, tight `3.0e-3` RMS tolerance, and planted negative checks):

| Kernel | What it does |
| --- | --- |
| `pf_moe_topk` | Wave32 router softmax + top-8 + renormalization for `1 <= C <= 16384` (exact halving-tree tie rule). |
| `pf_moe_group` | Single-WG (`1024` threads, `53248` B LDS) deterministic `(token, expert)` grouping for `1 <= C <= 16384` with zero global atomics. |
| `pf_gemm_moe_hgu_iq4xs_c2048`, `pf_gemm_moe_hgu_q4k_c2048`, `pf_gemm_moe_hgu_q5k_c2048` | FP16 WMMA gate+up+SwiGLU into FP16 sigma-order `H` (`c0 c2 c1 c3`, 1024 B/slot). |
| `pf_gemm_moe_hdn_q5k_y16_c2048`, `pf_gemm_moe_hdn_q6k_y16_c2048` | FP16 WMMA down projection from FP16 sigma `H` into saturated weighted FP16 `Ypair` (2x smaller). |
| `pf_gemm_moe_combine_h` | Reduces weighted FP16 `Ypair` in ascending `j = 0..7` order into FP32 `out`. |

Measured live `gfx1151` parity (`scripts/run-rdna-plasm63-hsa-parity.sh`): `pf_moe_topk` (`C=1..16384`) exact top-8 IDs (including 4-way ties) with `max_w_err <= 3.642e-8`; `pf_moe_group` (`C=1..16384`, up to `131,072` slots) bit-exact on `einfo`, `slot_tok`, `slot_w`, `tok_slot`; output RMS relative errors (`||got - ref||_2 / ||ref||_2` against float64 CPU references, 16 spread tokens including first and last, fed from GPU `pf_moe_group`): `iq4xs + q5k` (`C=19` `7.530e-4`, `C=8192` `9.231e-4`), `q4k + q6k` (`C=19` `7.556e-4`), `q5k + q5k` (`C=19` `5.184e-4`), `q4k + q5k` (`C=8192` `3.312e-4`), and `q5k + q6k` (`C=8192` `8.759e-4`).

For legacy dual-chip `c512` prefill, with up to 512 tokens at a time:

| Kernel | What it does |
| --- | --- |
| `pf_gemm_moe_group_c512` | Groups the tokens by expert. |
| `pf_gemm_moe_gu_iq4xs_c512`, `pf_gemm_moe_gu_q4k_c512`, `pf_gemm_moe_gu_q5k_c512` | Multiply by the gate and up weights, and join the two results (SwiGLU). The output is in the format `q8_1_f32`. |
| `pf_gemm_moe_dn_q5k_c512`, `pf_gemm_moe_dn_q6k_c512` | Multiply by the down weights, and by the weight of the expert for the token. |
| `pf_gemm_moe_combine` | Adds the 8 results of each token. |

For decoding, with up to 8 tokens at a time:

| Kernel | What it does |
| --- | --- |
| `k_moe_gu_iq4xs_b8_sr`, `k_moe_gu_q4k_b8_sr`, `k_moe_gu_q5k_b8_sr` | Multiply by the gate and up weights, and join the two results (SwiGLU). The output is in 32-bit floats. |
| `k_moe_gu_iq4xs_b8_sr_q8`, `k_moe_gu_q4k_b8_sr_q8`, `k_moe_gu_q5k_b8_sr_q8` | The same, with the output in the format `q8_1_f32`. |
| `k_moe_dn_q5k_b8_pipe`, `k_moe_dn_q6k_b8_pipe` | Multiply by the down weights, and add the 8 weighted results of each token. |
| `k_dec_moe_dn_q5k_b128`, `k_dec_moe_dn_q6k_b128` (`gfx1151`, `63fd4bb`) | Native `gfx1151` double-buffered 4-token (`1 <= B <= 4`) MoE down-projection (`0` B LDS, `wg=32`, preloads `uniq_*` and `topk_w` into wave lanes once; drop-in 64-byte kernarg ABI matching `k_moe_dn_*_b8_pipe` for `B <= 4`). |
| `k_dec_router_dedup` (`gfx1151`, `63fd4bb`) | Wave 2A fused single-WG (`B * 32` threads, `1 <= B <= 4`) softmax + top-8 + renormalization + first-appearance expert dedup (`uniq_*[48]`, `4.2-4.9x` faster than `qs_fusion_moe_router_f32 + qs_fusion_moe_dedup_u32`, verified bit-exact + 0-ULP `B=1==B=4` on live Strix Halo via `scripts/run-rdna-plasm63-dec-wave2a-hsa-parity.sh`). |
| `k_router_dedup_b8` (`gfx1151`, `gfx1201`, `63fd4bb`) | Fused single-WG (`256` threads, `1 <= B <= 8`) softmax + top-8 + renormalization + unique-expert dedup (`uniq_*[64]`, verified bit-exact + 0-ULP `B=1..8` on live Strix Halo via `scripts/run-rdna-wave2r-hsa-parity.sh` and on live R9700 `gfx1201` via `scripts/run-rdna-plasm63-gfx1201-parity.sh`). |

The decode kernels read the weights of each expert once, also when several tokens use it. They need a list of these experts, which `qs_fusion_moe_dedup_u32` in the group [fusion](../fusion/README.md) makes.

[root.zig](root.zig) has the arguments of each kernel and CPU versions. [asm_contracts.tsv](asm_contracts.tsv) has the memory and the registers that each kernel uses.

An *endpoint* is the name of a backend that `qpk` installs for. The endpoints `hip` and `rdna4` in [quickpack.yaml](quickpack.yaml) are only labels. They do not mean that these [backends](../../backends/README.md) can run the kernels.

## Where the kernels come from

They come from the project ROCm/plasm. [PROVENANCE.tsv](PROVENANCE.tsv) has the exact version and the checksum of each file. [NOTICE](NOTICE) has the license, and says what Quicksilver changed.

## Test and dependents

Run `zig build quickgroup-rdna-moe-test -Dprecompile-metal=false` in the repository root. It checks the files against their checksums and tests the CPU versions. It needs no GPU and does not run the kernels.

It needs [common](../common/README.md), [fusion](../fusion/README.md) and [quickformats](../../quickformats/README.md). Nothing else depends on it.
