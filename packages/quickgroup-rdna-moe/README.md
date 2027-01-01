# quickgroup-rdna-moe

This group holds kernels for AMD GPUs, most of them written in assembly. They compute the expert layers of the Qwen4 model.

A model with a *mixture of experts* (MoE) has many small networks, the experts, and sends each token to a few of them. Here a layer has 256 experts, and each token uses 8. *Prefill* reads the prompt. *Decoding* produces new tokens.

## When to use it

Use it to study or to test the kernels. The runtime of Quicksilver cannot run them. These kernels have a recorded run on AMD hardware:

- the eight `63fd4bb` prefill kernels, on a Strix Halo (`scripts/run-rdna-plasm63-hsa-parity.sh`);
- the two router kernels in the decoding table, with the scripts that their rows name;
- the kernels for HINT weights, on a Strix Halo and an R9700 (`qs-rdna-hint-verify`, for #2276).

The group has no public Zig module. Only its own tests import it.

## Install with qpk

Add `quickgroup-rdna-moe` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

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
| `k_dec_router_dedup` (`gfx1151`, `63fd4bb`) | Wave 2A fused single-WG (`B * 32` threads, `1 <= B <= 4`) softmax + top-8 + renormalization + first-appearance expert dedup (`uniq_*[48]`, `4.2-4.9x` faster than `qs_fusion_moe_router_f32 + qs_fusion_moe_dedup_u32`, verified bit-exact + 0-ULP `B=1==B=4` on live Strix Halo via `scripts/run-rdna-plasm63-dec-wave2a-hsa-parity.sh`). |
| `k_router_dedup_b8` (`gfx1151`, `gfx1201`, `63fd4bb`) | Fused single-WG (`256` threads, `1 <= B <= 8`) softmax + top-8 + renormalization + unique-expert dedup (`uniq_*[64]`, verified bit-exact + 0-ULP `B=1..8` on live Strix Halo via `scripts/run-rdna-wave2r-hsa-parity.sh` and on live R9700 `gfx1201` via `scripts/run-rdna-plasm63-gfx1201-parity.sh`). |

The decode kernels read the weights of each expert once, also when several tokens use it. They need a list of these experts, which `qs_fusion_moe_dedup_u32` in the group [fusion](../quickgroup-fusion/README.md) makes.

The kernels for weights in the HINT formats (`HINT2` to `HINT8`) are written in this repository. The C++ kernels compile for both chips and include the HINT decode headers of the [formats](../quickgroup-formats/README.md) group.

| Source | Kernels | What they do |
| --- | --- | --- |
| [qs_rdna_hint_moe_dec.qk.hpp](kernels/qs_rdna_hint_moe_dec.qk.hpp) | 24 | Decoding: gate+up (`qs_rdna_hint_moe_gu_q8_*`, `qs_rdna_hint_moe_gu_dedup_q8_*`) and down (`qs_rdna_hint_moe_dn_q8_*`, `qs_rdna_hint_moe_dn_dedup_q8_*`) with INT8 activations. |
| [qs_rdna_hint_moe_wmma_i8.qk.hpp](kernels/qs_rdna_hint_moe_wmma_i8.qk.hpp) | 36 | Prefill: INT8 WMMA gate+up and down (`qs_rdna_hint_moe_{gu,dn}_wmma_*`) in four tile sizes, and the work list of tiles (`qs_rdna_hint_moe_tiles`, `qs_rdna_hint_moe_group_any`). |
| `kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b{2,3,4,5,6,8}_i8_w256.s`, `kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b{2,3,4,5,6,8}_y16_w256.s` | 12 | Prefill on `gfx1151` only, from `scripts/gen-rdna-hint-gfx1151-asm.py`: gate+up, and down with a weighted FP16 output (`y16`). 256 threads, 128 x 128 tiles, 32 KiB LDS. |

[root.zig](root.zig) has the arguments of each kernel and CPU versions. [asm_contracts.tsv](asm_contracts.tsv) has the memory and the registers that each kernel uses.

An *endpoint* is the name of a backend that `qpk` installs for. The endpoints `hip` and `rdna4` in [quickpack.yaml](quickpack.yaml) are only labels. They do not mean that these [backends](../backends/README.md) can run the kernels.

## Where the kernels come from

The assembly kernels come from the project ROCm/plasm, except the 12 HINT kernels, which `scripts/gen-rdna-hint-gfx1151-asm.py` in this repository writes. `python3 scripts/gen-rdna-hint-gfx1151-asm.py --check` compares them with the script's output, in CI. [PROVENANCE.tsv](PROVENANCE.tsv) has the exact version and the checksum of each file. [NOTICE](NOTICE) has the license, and says what Quicksilver changed.

## Test and dependents

Run `zig build quickgroup-rdna-moe-test -Dprecompile-metal=false` in the repository root. It checks the files against their checksums and tests the CPU versions. It needs no GPU and does not run the kernels.

It needs [common](../quickgroup-common/README.md), [fusion](../quickgroup-fusion/README.md), the group [formats](../quickgroup-formats/README.md) and [quickformats](../quickformats/README.md). Only the [catalog](../quickgroup-catalog/README.md) depends on it.
