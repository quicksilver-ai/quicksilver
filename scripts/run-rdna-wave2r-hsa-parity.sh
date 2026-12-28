#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Assemble and link all 19 Wave 2D-2R gfx1151 ROCm/plasm 63fd4bb kernels + their baseline
# counterparts + Form A fusion/formats baselines, verify 0 bad decodes and 0 private spills,
# and run live direct-ROCr HSA parity, B=1==B=b, OOB guard, and A B B A timing on Strix Halo.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
ROCM="${ROCM:-/opt/rocm}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-wave2r-hsa.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

SOURCES=(
  # 19 Wave 2D-2R kernels under test (4 rdna_attn + 5 rdna_matmul + 3 rdna_moe + 7 rdna_recurrent)
  "packages/groups/rdna_attn/kernels/gfx1151/qsa_score.s"
  "packages/groups/rdna_attn/kernels/gfx1151/k_qsa_iprep.s"
  "packages/groups/rdna_attn/kernels/gfx1151/k_qsa_combine_q8.s"
  "packages/groups/rdna_attn/kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_bf16_b8_fast.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_bf16_b4_fast.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q4_0_b4.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q5k_b4.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q8_b4_fast.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_router_dedup_b8.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_dec_moe_dn_q5k_b128.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_dec_moe_dn_q6k_b128.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_dec_hc_norm.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_dec_hc_pre_mix.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_dec_quant_q8_1.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_dec_scale_silu.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_dec_swiglu.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_delta128_b4_fast.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_gdn_norm_gate_q8.s"
  # Existing baseline asm kernels replaced by Wave 2D-2R
  "packages/groups/rdna_attn/kernels/gfx1151/qsa_combine.s"
  "packages/groups/rdna_attn/kernels/gfx1151/pf_qsa_fattn_kv16.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q4_0_b8_k512.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q5k.s"
  "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q8_b8_fast.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_moe_dn_q5k_b8_pipe.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_moe_dn_q6k_b8_pipe.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_moe_gu_iq4xs_b8_sr_q8.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_moe_gu_q4k_b8_sr_q8.s"
  "packages/groups/rdna_moe/kernels/gfx1151/k_moe_gu_q5k_b8_sr_q8.s"
  "packages/groups/rdna_recurrent/kernels/gfx1151/k_delta128_b8_fast.s"
)

OBJS=()
for rel in "${SOURCES[@]}"; do
  k="$(basename "$rel" .s)"
  s="$REPO/$rel"
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj "$s" -o "$TMP/${k}.o"
  "$LLVM/llvm-objdump" -d --mcpu=gfx1151 "$TMP/${k}.o" > "$TMP/${k}.dis"
  if grep -qiE 'invalid|<unknown>' "$TMP/${k}.dis"; then echo "BAD DECODE in $k" >&2; exit 1; fi
  OBJS+=("$TMP/${k}.o")
done

QK_UNITS=(
  "packages/groups/formats/kernels/qs_formats_quant.qk.hpp"
  "packages/groups/fusion/kernels/qs_fusion_moe_group_dedup.qk.hpp"
  "packages/groups/fusion/kernels/qs_fusion_rdna_decode_ops.qk.hpp"
  "packages/groups/fusion/kernels/qs_fusion_rdna_qwen4_aux.qk.hpp"
)
for rel in "${QK_UNITS[@]}"; do
  k="$(basename "$rel" .qk.hpp)"
  "$LLVM/clang" -x hip --offload-arch=gfx1151 --cuda-device-only --no-offload-new-driver \
    -S -nogpulib -nogpuinc -O3 -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off \
    -I "$REPO/packages/groups/common/include" \
    -I "$REPO/src/metal" \
    -I "$REPO/packages/groups/fusion/kernels" \
    -I "$REPO/packages/groups/formats/kernels" \
    "$REPO/$rel" -o "$TMP/${k}.s"
  if grep -E 'amdhsa_private_segment_fixed_size[[:space:]]+[1-9]' "$TMP/${k}.s" >/dev/null; then
    echo "SPILL DETECTED in $k" >&2
    exit 1
  fi
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$TMP/${k}.s" -o "$TMP/${k}.o"
  OBJS+=("$TMP/${k}.o")
done

"$LLVM/ld.lld" -shared "${OBJS[@]}" -o "$TMP/wave2r_gfx1151.hsaco"
sha256sum "$TMP/wave2r_gfx1151.hsaco"

cc -O2 -Wall -Wextra -Werror \
  -I"$ROCM/include" \
  "$REPO/scripts/rdna-wave2r-hsa-parity.c" \
  -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lhsa-runtime64 -lm \
  -o "$TMP/rdna-wave2r-hsa-parity"

"$TMP/rdna-wave2r-hsa-parity" "$TMP/wave2r_gfx1151.hsaco"
