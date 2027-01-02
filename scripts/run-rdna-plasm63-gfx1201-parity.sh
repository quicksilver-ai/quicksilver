#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Assemble and link all 9 new ROCm/plasm 63fd4bb gfx1201 decode/MTP kernels + their 8-row
# baselines + k_gemv_bf16_b8_fast, verify 0 bad decodes and 0 private spills, and run live
# R9700 (gfx1201) direct-/dev/kfd parity, OOB guard-byte, planted-error, and #204 0-ULP
# b4 == b8 / B=1..8 row-invariance checks.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${LLVM:-}" ]; then
  for d in /opt/rocm/llvm/bin /usr/lib/llvm-21/bin /usr/lib/llvm-20/bin /usr/lib/llvm-19/bin /usr/bin; do
    if [ -x "$d/llvm-mc" ]; then LLVM="$d"; break; fi
  done
fi
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-g12-parity.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

SOURCES=(
  # 9 new ROCm/plasm 63fd4bb gfx1201 kernels (4 rdna_matmul + 1 rdna_moe + 4 rdna_recurrent)
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q4_0_b4_fast.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q8_b4_fast.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q8_b4_k8192.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_lmhead_q4_0_b4_r128.s"
  "packages/quickgroup-rdna-moe/kernels/gfx1201/k_router_dedup_b8.s"
  "packages/quickgroup-rdna-recurrent/kernels/gfx1201/k_delta128_b4_fast.s"
  "packages/quickgroup-rdna-recurrent/kernels/gfx1201/k_hc_comb_norm.s"
  "packages/quickgroup-rdna-recurrent/kernels/gfx1201/k_hc_norm.s"
  "packages/quickgroup-rdna-recurrent/kernels/gfx1201/pf_misc_mtp_pack.s"
  # 8-row baselines + uniform B=1..8 BF16 GEMV compared for #204 bit-exact row invariance
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q4_0_b8_fast.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q8_b8_fast.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q8_b8_k8192.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_lmhead_q4_0_b1_r128.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_lmhead_q4_0_b8_r128.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_bf16_b8_fast.s"
  "packages/quickgroup-rdna-recurrent/kernels/gfx1201/k_delta128_b8_fast.s"
  # Drafter top-16 LM-head + stage-2 reduction kernels (exact lowest-index tie-break)
  "packages/quickgroup-rdna-drafter/kernels/gfx1201/k_df_lmhead_q4_0_b7_topk16_r128.s"
  "packages/quickgroup-rdna-drafter/kernels/gfx1201/k_df_topk16_s2_r128.s"
)

OBJS=()
for rel in "${SOURCES[@]}"; do
  k="$(basename "$rel" .s)"
  s="$REPO/$rel"
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize32 -filetype=obj "$s" -o "$TMP/${k}.o"
  "$LLVM/llvm-objdump" -d --mcpu=gfx1201 "$TMP/${k}.o" > "$TMP/${k}.dis"
  if grep -qiE 'invalid|<unknown>' "$TMP/${k}.dis"; then
    echo "BAD DECODE in $k" >&2
    exit 1
  fi
  if grep -E 'amdhsa_private_segment_fixed_size[[:space:]]+[1-9]' "$s" >/dev/null; then
    echo "SPILL DETECTED in $k" >&2
    exit 1
  fi
  OBJS+=("$TMP/${k}.o")
done

"$LLVM/ld.lld" -shared "${OBJS[@]}" -o "$TMP/plasm63_gfx1201_parity.hsaco"
sha256sum "$TMP/plasm63_gfx1201_parity.hsaco"

cc -O2 -Wall -Wextra -Werror \
  "$REPO/scripts/rdna-plasm63-gfx1201-parity.c" \
  -lm -o "$TMP/rdna-plasm63-gfx1201-parity"

"$TMP/rdna-plasm63-gfx1201-parity" "$TMP/plasm63_gfx1201_parity.hsaco"
