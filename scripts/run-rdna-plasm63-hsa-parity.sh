#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Assemble and link all 24 gfx1151 Wave 1A + Wave 1.5 ROCm/plasm 63fd4bb prefill GEMM, MoE, and
# MoE-routing (`pf_moe_group`, `pf_moe_topk`) kernels from packages/quickgroup-rdna-{matmul,moe}/kernels/gfx1151/,
# verify 0 bad decodes and 0 private spills, and run live direct-ROCr HSA parity (C=2048/2011, C=1..16384
# routing, all 3 MoE pairs at C=8192, small/normal/large amplitudes, OOB output-tail guards, and planted
# wrong-kernel, late-row, routing-swap, and topk-perturb rejection).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
ROCM="${ROCM:-/opt/rocm}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-wave1a-hsa.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

MATMUL_KERNELS=(
  pf_gemm_h16o_gdn_in_c2048
  pf_gemm_h16_qsa_in_c2048
  pf_gemm_h16_out_c2048
  pf_gemm_h16_shexp_gu_c2048
  pf_gemm_h16a_shexp_dn_c2048
  pf_gemm_h16o_gdn_in_q8_c2048
  pf_gemm_h16_qsa_in_q8_c2048
  pf_gemm_h16_out_q8_c2048
  pf_gemm_h16_shexp_gu_q8_c2048
  pf_gemm_h16a_shexp_dn_q8_c2048
  pf_gemm_ba_c2048
  pf_gemm_hc_dn_c2048
  pf_gemm_hc_upmix_c2048
  pf_gemm_bf16_router_c2048
  pf_gemm_bf16_ple_c2048
  pf_gemm_bf16_indexer_c2048
  pf_gemm_mtp_eh_c2048
  pf_gemm_mtp_hc_dn_c2048
  pf_gemm_mtp_hc_up_c2048
  pf_gemm_mtp_kv_c2048
)
MOE_KERNELS=(
  pf_gemm_moe_hgu_iq4xs_c2048
  pf_gemm_moe_hgu_q4k_c2048
  pf_gemm_moe_hgu_q5k_c2048
  pf_gemm_moe_hdn_q5k_y16_c2048
  pf_gemm_moe_hdn_q6k_y16_c2048
  pf_gemm_moe_combine_h
  pf_moe_group
  pf_moe_topk
)

OBJS=()
for k in "${MATMUL_KERNELS[@]}"; do
  s="$REPO/packages/quickgroup-rdna-matmul/kernels/gfx1151/${k}.s"
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj "$s" -o "$TMP/${k}.o"
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "$TMP/${k}.o" > "$TMP/${k}.dis"
  if grep -qiE 'invalid|<unknown>' "$TMP/${k}.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  OBJS+=("$TMP/${k}.o")
done
for k in "${MOE_KERNELS[@]}"; do
  s="$REPO/packages/quickgroup-rdna-moe/kernels/gfx1151/${k}.s"
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj "$s" -o "$TMP/${k}.o"
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "$TMP/${k}.o" > "$TMP/${k}.dis"
  if grep -qiE 'invalid|<unknown>' "$TMP/${k}.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  OBJS+=("$TMP/${k}.o")
done

"$LLVM/ld.lld" -shared "${OBJS[@]}" -o "$TMP/wave1a_gfx1151.hsaco"
sha256sum "$TMP/wave1a_gfx1151.hsaco"

cc -O2 -Wall -Wextra -Werror \
  -I"$ROCM/include" \
  "$REPO/scripts/rdna-plasm63-hsa-parity.c" \
  -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lhsa-runtime64 -lm \
  -o "$TMP/rdna-plasm63-hsa-parity"

"$TMP/rdna-plasm63-hsa-parity" "$TMP/wave1a_gfx1151.hsaco"
