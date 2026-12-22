#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone direct-ROCr HSA parity step script for AMD gfx1151 (Strix Halo) (#207, #310).
#
# Builds the checked-in kernels with the pinned LLVM AOT toolchain (verified via
# `scripts/ci/fetch-pinned.sh --verify llvm-aot-toolchain`, matching CI AOT flags including
# `-cuid=0000000000000000` for deterministic C++ HSACOs), generates one 1-instruction / 1-line
# planted wrong copy per kernel, verifies the exact CI-printed HSACO SHA-256 before loading,
# dispatches both kernels directly through ROCr HSA (`qs-rdna-hsa-parity`), and writes the
# structured five-hash audit log (`hsaco`, `wrong_hsaco`, `inputs`, `expected_outputs`, `script`).
#
# Never runs in CI or on non-AMD hosts; run only on a gfx1151 host under the box GPU lock.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

CHIP="gfx1151"
PARITY_BIN="${ROOT_DIR}/zig-out/bin/qs-rdna-hsa-parity"
HSA_LIB=""
EXPECTED_TOPK_SHA=""
EXPECTED_Q8_SHA=""
LOG_FILE=""
SEED=""

usage() {
    cat >&2 <<'EOF'
usage: scripts/run-rdna-hsa-parity.sh \
  --expected-topk-sha256 <64-hex> \
  --expected-q8-sha256 <64-hex> \
  [--chip gfx1151] \
  [--parity-bin zig-out/bin/qs-rdna-hsa-parity] \
  [--hsa-lib /opt/rocm/lib/libhsa-runtime64.so.1] \
  [--seed 0x5153414d44503201] \
  [--log-file <path>]
EOF
    exit 2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --chip) CHIP="$2"; shift 2 ;;
        --parity-bin) PARITY_BIN="$2"; shift 2 ;;
        --hsa-lib) HSA_LIB="$2"; shift 2 ;;
        --expected-topk-sha256) EXPECTED_TOPK_SHA="$2"; shift 2 ;;
        --expected-q8-sha256) EXPECTED_Q8_SHA="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --log-file) LOG_FILE="$2"; shift 2 ;;
        *) usage ;;
    esac
done

if [ -z "$EXPECTED_TOPK_SHA" ] || [ -z "$EXPECTED_Q8_SHA" ]; then
    usage
fi

LLVM_VERIFY_LINE="$(bash "${ROOT_DIR}/scripts/ci/fetch-pinned.sh" --verify llvm-aot-toolchain)"
IFS=$'\t' read -r CLANG_CXX CLANG_C LLD_BIN READOBJ_BIN CLANG_VER <<< "$LLVM_VERIFY_LINE"
if [ -z "${CLANG_CXX:-}" ] || [ -z "${CLANG_C:-}" ] || [ -z "${LLD_BIN:-}" ] || [ -z "${READOBJ_BIN:-}" ] || [ -z "${CLANG_VER:-}" ]; then
    echo "[run-rdna-hsa-parity] ERROR: fetch-pinned.sh --verify llvm-aot-toolchain returned malformed output" >&2
    exit 1
fi
for tool in "$CLANG_C" "$CLANG_CXX" "$LLD_BIN" "$READOBJ_BIN" "$PARITY_BIN"; do
    if [ ! -x "$tool" ]; then
        echo "[run-rdna-hsa-parity] ERROR: required executable missing: ${tool}" >&2
        exit 1
    fi
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

INC_DIR="${ROOT_DIR}/packages/groups/common/include"
TOPK_SRC="${ROOT_DIR}/packages/groups/rdna_sampling/kernels/${CHIP}/qsa_samp_topk.s"
Q8_SRC="${ROOT_DIR}/packages/groups/formats/kernels/qs_formats_quant.qk.hpp"

# 1. Assemble k_qsa_samp_topk (real + 1-instruction planted wrong copy that corrupts NaN sanitization).
"$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
    -c -o "${TMP_DIR}/topk.o" -- "$TOPK_SRC"
"$LLD_BIN" -shared "${TMP_DIR}/topk.o" -o "${TMP_DIR}/topk.hsaco"

TOPK_WRONG_SRC="${TMP_DIR}/qsa_samp_topk_wrong.s"
sed 's/v_cndmask_b32 v\[34 + \\k\], 0xff800000, v\[8 + \\k\], vcc_lo/v_cndmask_b32 v[34 + \\k], 0x00000000, v[8 + \\k], vcc_lo/' \
    "$TOPK_SRC" > "$TOPK_WRONG_SRC"
if cmp -s "$TOPK_SRC" "$TOPK_WRONG_SRC"; then
    echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qsa_samp_topk.s" >&2
    exit 1
fi
"$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
    -c -o "${TMP_DIR}/topk_wrong.o" -- "$TOPK_WRONG_SRC"
"$LLD_BIN" -shared "${TMP_DIR}/topk_wrong.o" -o "${TMP_DIR}/topk_wrong.hsaco"
TOPK_WRONG_SHA="$(sha256sum "${TMP_DIR}/topk_wrong.hsaco" | awk '{print $1}')"

# 2. Compile qs_fmt_quant_q8_1_f32 (real + 1-line planted wrong copy that zeroes block sum hdr[1]).
"$CLANG_CXX" -x hip --offload-arch="$CHIP" -mcode-object-version=6 \
    --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
    -cuid=0000000000000000 \
    -std=c++14 -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
    -I"$INC_DIR" "$Q8_SRC" -o "${TMP_DIR}/q8.hsaco"

Q8_WRONG_SRC="${TMP_DIR}/qs_formats_quant_wrong.qk.hpp"
sed 's/hdr\[1\] = qs_q8_1_f32_compute_sum(sc\.d, ssum\[0\]);/hdr[1] = 0.0f;/' "$Q8_SRC" > "$Q8_WRONG_SRC"
if cmp -s "$Q8_SRC" "$Q8_WRONG_SRC"; then
    echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qs_formats_quant.qk.hpp" >&2
    exit 1
fi
"$CLANG_CXX" -x hip --offload-arch="$CHIP" -mcode-object-version=6 \
    --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
    -cuid=0000000000000000 \
    -std=c++14 -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
    -I"$INC_DIR" "$Q8_WRONG_SRC" -o "${TMP_DIR}/q8_wrong.hsaco"
Q8_WRONG_SHA="$(sha256sum "${TMP_DIR}/q8_wrong.hsaco" | awk '{print $1}')"

EXTRA_ARGS=()
if [ -n "$HSA_LIB" ]; then EXTRA_ARGS+=(--hsa-lib "$HSA_LIB"); fi
if [ -n "$SEED" ]; then EXTRA_ARGS+=(--seed "$SEED"); fi

run_both() {
    echo "[run-rdna-hsa-parity] clang_version=${CLANG_VER}"
    "$PARITY_BIN" \
        --kernel k_qsa_samp_topk \
        --chip "$CHIP" \
        --hsaco-fd 3 \
        --expected-hsaco-sha256 "$EXPECTED_TOPK_SHA" \
        --planted-wrong-fd 4 \
        --expected-wrong-hsaco-sha256 "$TOPK_WRONG_SHA" \
        --script-fd 5 \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        3<"${TMP_DIR}/topk.hsaco" \
        4<"${TMP_DIR}/topk_wrong.hsaco" \
        5<"$SCRIPT_PATH"

    "$PARITY_BIN" \
        --kernel qs_fmt_quant_q8_1_f32 \
        --chip "$CHIP" \
        --hsaco-fd 3 \
        --expected-hsaco-sha256 "$EXPECTED_Q8_SHA" \
        --planted-wrong-fd 4 \
        --expected-wrong-hsaco-sha256 "$Q8_WRONG_SHA" \
        --script-fd 5 \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        3<"${TMP_DIR}/q8.hsaco" \
        4<"${TMP_DIR}/q8_wrong.hsaco" \
        5<"$SCRIPT_PATH"
}

if [ -n "$LOG_FILE" ]; then
    run_both | tee "$LOG_FILE"
else
    run_both
fi
