#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Assemble `k_df_q8_wmma_i8` (+ `k_df_gemv_q8_b8` for comparison) into a single COv6 HSACO
# and run live Strix Halo (gfx1151) direct-ROCr HSA parity + microbenchmark.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLVM_BIN="${LLVM_BIN:-/opt/rocm/llvm/bin}"
ROCM_DIR="${ROCM_DIR:-/opt/rocm}"
WORK="$(mktemp -d /tmp/qs-wave2a1-hsa.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

SRCS=(
  "$REPO_ROOT/packages/groups/rdna_drafter/kernels/gfx1151/k_df_q8_wmma_i8.s"
  "$REPO_ROOT/packages/groups/rdna_drafter/kernels/gfx1151/k_df_gemv_q8_b8.s"
)

OBJS=()
for s in "${SRCS[@]}"; do
  base="$(basename "$s" .s)"
  obj="$WORK/$base.o"
  "$LLVM_BIN/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -mattr=+wavefrontsize32 -filetype=obj "$s" -o "$obj"
  OBJS+=("$obj")
done

HSACO="$WORK/wave2a1_gfx1151.hsaco"
"$LLVM_BIN/ld.lld" -shared "${OBJS[@]}" -o "$HSACO"
"$LLVM_BIN/llvm-objdump" -d --mcpu=gfx1151 "$HSACO" > "$WORK/wave2a1.dis"
if grep -qiE 'invalid|<unknown>' "$WORK/wave2a1.dis"; then
  echo "FAIL: bad decode in $HSACO" >&2
  exit 1
fi
sha256sum "$HSACO"

BIN="$WORK/rdna-plasm63-df-wmma-hsa-parity"
gcc -O2 -Wall -Wextra -Werror \
  -I"$ROCM_DIR/include" -L"$ROCM_DIR/lib" -Wl,-rpath,"$ROCM_DIR/lib" \
  "$REPO_ROOT/scripts/rdna-plasm63-df-wmma-hsa-parity.c" -lhsa-runtime64 -lm -o "$BIN"

"$BIN" "$HSACO"
