#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Assemble all 14 gfx1151 Wave 1B ROCm/plasm 63fd4bb prefill auxiliary & KV16 QSA `.s` files
# into a single COv6 HSACO and run live direct-ROCr HSA parity on gfx1151 hardware.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLVM_BIN="${LLVM_BIN:-/opt/rocm/llvm/bin}"
ROCM_DIR="${ROCM_DIR:-/opt/rocm}"
TMP_DIR="$(mktemp -d /tmp/qs-wave1b-hsa.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

ASM_FILES=(
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_gdn_scan_h.s"
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_conv_c.s"
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_hc_cn.s"
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_hc_silu.s"
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_misc_ple_gate.s"
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_misc_ple_conv.s"
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_misc_rowdot.s"
  "$REPO_ROOT/packages/groups/rdna_recurrent/kernels/gfx1151/pf_misc_rowcopy.s"
  "$REPO_ROOT/packages/groups/rdna_attn/kernels/gfx1151/pf_qsa_fattn_kv16.s"
  "$REPO_ROOT/packages/groups/rdna_attn/kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s"
  "$REPO_ROOT/packages/groups/rdna_attn/kernels/gfx1151/qsa_qk_rope_kv16.s"
  "$REPO_ROOT/packages/groups/rdna_attn/kernels/gfx1151/qsa_attn_kv16.s"
  "$REPO_ROOT/packages/groups/rdna_attn/kernels/gfx1151/qsa_attn_pf_kv16.s"
  "$REPO_ROOT/packages/groups/rdna_attn/kernels/gfx1151/pf_misc_attn_dense.s"
)

OBJS=()
for src in "${ASM_FILES[@]}"; do
  base="$(basename "$src" .s)"
  obj="$TMP_DIR/${base}.o"
  "$LLVM_BIN/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$src" -o "$obj"
  "$LLVM_BIN/llvm-objdump" -d --mcpu=gfx1151 "$obj" > "$TMP_DIR/${base}.dis"
  if grep -qiE 'invalid|<unknown>' "$TMP_DIR/${base}.dis"; then
    echo "FAIL: bad decode in $src" >&2
    exit 1
  fi
  OBJS+=("$obj")
done

HSACO="$TMP_DIR/wave1b_gfx1151.hsaco"
"$LLVM_BIN/ld.lld" -shared -o "$HSACO" "${OBJS[@]}"
sha256sum "$HSACO"

BIN="$TMP_DIR/rdna-plasm63-pf-aux-hsa-parity"
gcc -O2 -Wall -Wextra -I"$ROCM_DIR/include" \
  "$REPO_ROOT/scripts/rdna-plasm63-pf-aux-hsa-parity.c" \
  -L"$ROCM_DIR/lib" -Wl,-rpath,"$ROCM_DIR/lib" -lhsa-runtime64 -lm -o "$BIN"

"$BIN" "$HSACO"
