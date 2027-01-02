#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Assemble and link all 4 gfx1151 Wave 2B ROCm/plasm 63fd4bb MTP draft-only & pack kernels
# (k_lmh_screen_b1, k_lmh_pick, k_head_pick_toph, pf_misc_mtp_pack + qs_fusion_embed_q5k_idx_f32
# plus reference k_lmhead_q4_0_b1_r128), verify 0 bad decodes and 0 private spills,
# and run live direct-ROCr HSA parity on Strix Halo.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LLVM="${LLVM:-/opt/rocm/llvm/bin}"
ROCM="${ROCM:-/opt/rocm}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-wave2b-hsa.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

SOURCES=(
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_lmh_screen_b1.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_lmh_pick.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_head_pick_toph.s"
  "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_lmhead_q4_0_b1_r128.s"
  "packages/quickgroup-rdna-recurrent/kernels/gfx1151/pf_misc_mtp_pack.s"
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

# Compile Form A portable `qs_fusion_head_pick.qk.hpp` on BOTH gfx1151 and gfx1201,
# enforcing -Wall -Wextra -Werror and 0 private stack spills.
for chip in gfx1151 gfx1201; do
  "$LLVM/clang" -x hip --offload-arch="$chip" --cuda-device-only --no-offload-new-driver \
    -S -nogpulib -nogpuinc -O3 -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off \
    -I "$REPO/packages/quickgroup-common/include" \
    -I "$REPO/packages/qs_nonfinite" \
    -I "$REPO/packages/quickgroup-fusion/kernels" \
    "$REPO/packages/quickgroup-fusion/kernels/qs_fusion_head_pick.qk.hpp" \
    -o "$TMP/head_pick_${chip}.s"
  if grep -E 'amdhsa_private_segment_fixed_size[[:space:]]+[1-9]' "$TMP/head_pick_${chip}.s" >/dev/null; then
    echo "SPILL DETECTED in qs_fusion_head_pick.qk.hpp ($chip)" >&2
    grep -n 'amdhsa_private_segment_fixed_size' "$TMP/head_pick_${chip}.s" >&2
    exit 1
  fi
  "$LLVM/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu="$chip" -filetype=obj "$TMP/head_pick_${chip}.s" -o "$TMP/head_pick_${chip}.o"
done
OBJS+=("$TMP/head_pick_gfx1151.o")

"$LLVM/ld.lld" -shared "${OBJS[@]}" -o "$TMP/wave2b_gfx1151.hsaco"
sha256sum "$TMP/wave2b_gfx1151.hsaco"

cc -O2 -Wall -Wextra -Werror \
  -I"$ROCM/include" \
  "$REPO/scripts/rdna-plasm63-lmh-screen-hsa-parity.c" \
  -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lhsa-runtime64 -lm \
  -o "$TMP/rdna-plasm63-lmh-screen-hsa-parity"

"$TMP/rdna-plasm63-lmh-screen-hsa-parity" "$TMP/wave2b_gfx1151.hsaco"
