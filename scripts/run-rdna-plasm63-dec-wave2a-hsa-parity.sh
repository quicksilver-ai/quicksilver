#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Assemble and link all 6 gfx1151 Wave 2A ROCm/plasm 63fd4bb decode kernels (plus reference
# k_hc_up_mix_b8 and k_gemv_q4_0_b8_fast for 0-ULP bit-identity checks), verify 0 bad decodes
# and 0 private spills, and run live direct-ROCr HSA parity on Strix Halo.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
ROCM="${ROCM:-/opt/rocm}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-wave2a-hsa.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

SOURCES=(
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_bf16.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q8_b4_k256.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_dec_q8hc_k8192.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q4_0_b4_fast.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_hc_up_mix_b8.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q4_0_b8_fast.s"
  "packages/quickgroup-rdna-recurrent/kernels/gfx1151/k_dec_hc_comb_norm.s"
  "packages/quickgroup-rdna-moe/kernels/gfx1151/k_dec_router_dedup.s"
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

"$LLVM/ld.lld" -shared "${OBJS[@]}" -o "$TMP/wave2a_gfx1151.hsaco"
sha256sum "$TMP/wave2a_gfx1151.hsaco"

cc -O2 -Wall -Wextra -Werror \
  -I"$ROCM/include" \
  "$REPO/scripts/rdna-plasm63-dec-wave2a-hsa-parity.c" \
  -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lhsa-runtime64 -lm \
  -o "$TMP/rdna-plasm63-dec-wave2a-hsa-parity"

"$TMP/rdna-plasm63-dec-wave2a-hsa-parity" "$TMP/wave2a_gfx1151.hsaco"
