#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone direct-ROCr HSA parity batch script for AMD gfx1151 (Strix Halo) (#207, #310).
#
# Runs preflight checks, builds all three checked-in Batch-1 kernels with the pinned LLVM AOT
# toolchain (verified via `scripts/ci/fetch-pinned.sh --verify llvm-aot-toolchain`, matching CI
# AOT flags including `-cuid=0000000000000000` for deterministic C++ HSACOs), generates one
# 1-instruction / 1-line planted wrong copy per kernel, verifies the exact CI-printed HSACO
# SHA-256 BEFORE loading, dispatches all three kernels directly through ROCr HSA
# (`qs-rdna-hsa-parity`, zero HIP / `libamdhip64`), compares bit-for-bit against the single-owner
# Zig CPU references, and writes all receipts into a dedicated output directory:
#   - `k_qsa_samp_topk`        (`packages/groups/rdna_sampling/kernels/gfx1151/qsa_samp_topk.s`)
#   - `qs_fmt_quant_q8_1_f32`  (`packages/groups/formats/kernels/qs_formats_quant.qk.hpp`)
#   - `k_qsa_topk`             (`packages/groups/rdna_attn/kernels/gfx1151/qsa_topk.s`)
#
# Never runs in CI or on non-AMD hosts; run only on a gfx1151 host under the box GPU lock.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

CHIP="gfx1151"
PARITY_BIN="${ROOT_DIR}/zig-out/bin/qs-rdna-hsa-parity"
HSA_LIB=""
EXPECTED_SAMP_TOPK_SHA=""
EXPECTED_Q8_SHA=""
EXPECTED_ATTN_TOPK_SHA=""
OUT_DIR=""
LOG_FILE=""
SEED=""
PREFLIGHT_ONLY=0

usage() {
    cat >&2 <<'EOF'
usage: scripts/run-rdna-hsa-parity.sh \
  --expected-samp-topk-sha256 <64-hex> \
  --expected-q8-sha256 <64-hex> \
  --expected-attn-topk-sha256 <64-hex> \
  [--chip gfx1151] \
  [--parity-bin zig-out/bin/qs-rdna-hsa-parity] \
  [--hsa-lib /opt/rocm/lib/libhsa-runtime64.so.1] \
  [--seed 0x5153414d44503201] \
  [--out-dir zig-out/rdna-hsa-parity/<timestamp>-<chip>] \
  [--log-file <path>] \
  [--preflight-only]

Notes:
  --expected-topk-sha256 is accepted as an alias for --expected-samp-topk-sha256.
  --preflight-only checks host OS, /dev/kfd, KFD GPU topology, direct ROCr HSA library,
  pinned LLVM AOT toolchain, parity binary, kernel sources, and output directory, then exits
  without compiling or dispatching any GPU work.
EOF
    exit 2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --chip) CHIP="$2"; shift 2 ;;
        --parity-bin) PARITY_BIN="$2"; shift 2 ;;
        --hsa-lib) HSA_LIB="$2"; shift 2 ;;
        --expected-samp-topk-sha256|--expected-topk-sha256) EXPECTED_SAMP_TOPK_SHA="$2"; shift 2 ;;
        --expected-q8-sha256) EXPECTED_Q8_SHA="$2"; shift 2 ;;
        --expected-attn-topk-sha256) EXPECTED_ATTN_TOPK_SHA="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --log-file) LOG_FILE="$2"; shift 2 ;;
        --preflight-only) PREFLIGHT_ONLY=1; shift ;;
        *) usage ;;
    esac
done

validate_sha64() {
    local label="$1"
    local val="$2"
    if ! [[ "$val" =~ ^[0-9a-f]{64}$ ]]; then
        echo "[run-rdna-hsa-parity] ERROR: ${label} must be 64 lowercase hex digits (got '${val}')" >&2
        exit 2
    fi
}

if [ "$PREFLIGHT_ONLY" -eq 0 ]; then
    if [ -z "$EXPECTED_SAMP_TOPK_SHA" ] || [ -z "$EXPECTED_Q8_SHA" ] || [ -z "$EXPECTED_ATTN_TOPK_SHA" ]; then
        usage
    fi
    validate_sha64 "--expected-samp-topk-sha256" "$EXPECTED_SAMP_TOPK_SHA"
    validate_sha64 "--expected-q8-sha256" "$EXPECTED_Q8_SHA"
    validate_sha64 "--expected-attn-topk-sha256" "$EXPECTED_ATTN_TOPK_SHA"
fi

case "$CHIP" in
    gfx1151) EXPECTED_KFD_GFX_VER="110501" ;;
    gfx1201) EXPECTED_KFD_GFX_VER="120001" ;;
    *)
        echo "[run-rdna-hsa-parity] ERROR: unsupported chip '${CHIP}' (supported: gfx1151, gfx1201)" >&2
        exit 2
        ;;
esac

RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"
if [ -z "$OUT_DIR" ]; then
    OUT_DIR="${ROOT_DIR}/zig-out/rdna-hsa-parity/${RUN_TS}-${CHIP}"
fi

INC_DIR="${ROOT_DIR}/packages/groups/common/include"
SAMP_TOPK_SRC="${ROOT_DIR}/packages/groups/rdna_sampling/kernels/${CHIP}/qsa_samp_topk.s"
Q8_SRC="${ROOT_DIR}/packages/groups/formats/kernels/qs_formats_quant.qk.hpp"
ATTN_TOPK_SRC="${ROOT_DIR}/packages/groups/rdna_attn/kernels/${CHIP}/qsa_topk.s"

resolve_hsa_lib() {
    if [ -n "$HSA_LIB" ]; then
        if [ -r "$HSA_LIB" ]; then
            printf '%s\n' "$HSA_LIB"
            return 0
        fi
        return 1
    fi
    local cand
    for cand in \
        /opt/rocm/lib/libhsa-runtime64.so.1 \
        /opt/rocm/lib/libhsa-runtime64.so \
        /usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1 \
        /usr/lib64/libhsa-runtime64.so.1 \
        /usr/lib/libhsa-runtime64.so.1; do
        if [ -r "$cand" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

PREFLIGHT_FILE="${OUT_DIR}/preflight.txt"
SCRIPT_SHA256="$(sha256sum "$SCRIPT_PATH" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$SCRIPT_PATH" | awk '{print $1}')"

preflight_check() {
    local host_os
    host_os="$(uname -s)"
    if [ "$host_os" != "Linux" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: direct ROCr HSA requires Linux (got ${host_os})" >&2
        exit 3
    fi

    if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: /dev/kfd is not readable/writable (HSA KFD driver unavailable or missing video/render group)" >&2
        exit 3
    fi

    local found_gfx_node=""
    local prop
    for prop in /sys/class/kfd/kfd/topology/nodes/*/properties; do
        [ -r "$prop" ] || continue
        if grep -Eq "^gfx_target_version[[:space:]]+${EXPECTED_KFD_GFX_VER}$" "$prop"; then
            found_gfx_node="$(dirname "$prop")"
            break
        fi
    done
    if [ -z "$found_gfx_node" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: no KFD GPU node with gfx_target_version=${EXPECTED_KFD_GFX_VER} (${CHIP}) found under /sys/class/kfd/kfd/topology/nodes" >&2
        exit 3
    fi

    local resolved_hsa=""
    if ! resolved_hsa="$(resolve_hsa_lib)"; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: direct ROCr libhsa-runtime64.so not found (pass --hsa-lib; HIP runtime is not used)" >&2
        exit 3
    fi

    LLVM_VERIFY_LINE="$(bash "${ROOT_DIR}/scripts/ci/fetch-pinned.sh" --verify llvm-aot-toolchain)"
    IFS=$'\t' read -r CLANG_CXX CLANG_C LLD_BIN READOBJ_BIN CLANG_VER <<< "$LLVM_VERIFY_LINE"
    if [ -z "${CLANG_CXX:-}" ] || [ -z "${CLANG_C:-}" ] || [ -z "${LLD_BIN:-}" ] || [ -z "${READOBJ_BIN:-}" ] || [ -z "${CLANG_VER:-}" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: fetch-pinned.sh --verify llvm-aot-toolchain returned malformed output" >&2
        exit 1
    fi

    local tool
    for tool in "$CLANG_C" "$CLANG_CXX" "$LLD_BIN" "$READOBJ_BIN" "$PARITY_BIN"; do
        if [ ! -x "$tool" ]; then
            echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: required executable missing: ${tool}" >&2
            exit 1
        fi
    done

    local src
    for src in "$SAMP_TOPK_SRC" "$Q8_SRC" "$ATTN_TOPK_SRC"; do
        if [ ! -r "$src" ]; then
            echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: required kernel source missing: ${src}" >&2
            exit 1
        fi
    done

    mkdir -p "$OUT_DIR"
    if [ ! -d "$OUT_DIR" ] || [ ! -w "$OUT_DIR" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: output directory is not writable: ${OUT_DIR}" >&2
        exit 1
    fi

    {
        echo "status=PASS"
        echo "timestamp_utc=${RUN_TS}"
        echo "chip=${CHIP}"
        echo "kfd_gfx_target_version=${EXPECTED_KFD_GFX_VER}"
        echo "kfd_node=${found_gfx_node}"
        echo "kernel_release=$(uname -r)"
        echo "hsa_lib=${resolved_hsa}"
        echo "loader=direct_rocr_hsa_no_hip"
        echo "clang_version=${CLANG_VER}"
        echo "parity_bin=${PARITY_BIN}"
        echo "script_sha256=${SCRIPT_SHA256}"
        echo "out_dir=${OUT_DIR}"
        echo "batch_kernels=k_qsa_samp_topk,qs_fmt_quant_q8_1_f32,k_qsa_topk"
    } > "$PREFLIGHT_FILE"

    echo "[run-rdna-hsa-parity] preflight=PASS chip=${CHIP} kfd_node=${found_gfx_node} hsa_lib=${resolved_hsa} clang_version=${CLANG_VER} out_dir=${OUT_DIR}"
}

preflight_check

if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
    echo "[run-rdna-hsa-parity] --preflight-only requested; exiting before build/dispatch (receipt: ${PREFLIGHT_FILE})"
    exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

# 1. Assemble k_qsa_samp_topk (real + 1-instruction planted wrong copy that corrupts NaN sanitization).
"$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
    -c -o "${TMP_DIR}/samp_topk.o" -- "$SAMP_TOPK_SRC"
"$LLD_BIN" -shared "${TMP_DIR}/samp_topk.o" -o "${TMP_DIR}/samp_topk.hsaco"

SAMP_TOPK_WRONG_SRC="${TMP_DIR}/qsa_samp_topk_wrong.s"
sed 's/v_cndmask_b32 v\[34 + \\k\], 0xff800000, v\[8 + \\k\], vcc_lo/v_cndmask_b32 v[34 + \\k], 0x00000000, v[8 + \\k], vcc_lo/' \
    "$SAMP_TOPK_SRC" > "$SAMP_TOPK_WRONG_SRC"
if cmp -s "$SAMP_TOPK_SRC" "$SAMP_TOPK_WRONG_SRC"; then
    echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qsa_samp_topk.s" >&2
    exit 1
fi
"$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
    -c -o "${TMP_DIR}/samp_topk_wrong.o" -- "$SAMP_TOPK_WRONG_SRC"
"$LLD_BIN" -shared "${TMP_DIR}/samp_topk_wrong.o" -o "${TMP_DIR}/samp_topk_wrong.hsaco"
SAMP_TOPK_WRONG_SHA="$(sha256sum "${TMP_DIR}/samp_topk_wrong.hsaco" | awk '{print $1}')"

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

# 3. Assemble k_qsa_topk (real + 1-instruction planted wrong copy omitting OKEY negative-float inversion).
"$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
    -c -o "${TMP_DIR}/attn_topk.o" -- "$ATTN_TOPK_SRC"
"$LLD_BIN" -shared "${TMP_DIR}/attn_topk.o" -o "${TMP_DIR}/attn_topk.hsaco"

ATTN_TOPK_WRONG_SRC="${TMP_DIR}/qsa_topk_wrong.s"
sed 's/v_or_b32        \\tmp, 0x80000000, \\tmp/v_mov_b32       \\tmp, 0x80000000/' \
    "$ATTN_TOPK_SRC" > "$ATTN_TOPK_WRONG_SRC"
if cmp -s "$ATTN_TOPK_SRC" "$ATTN_TOPK_WRONG_SRC"; then
    echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qsa_topk.s" >&2
    exit 1
fi
"$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
    -c -o "${TMP_DIR}/attn_topk_wrong.o" -- "$ATTN_TOPK_WRONG_SRC"
"$LLD_BIN" -shared "${TMP_DIR}/attn_topk_wrong.o" -o "${TMP_DIR}/attn_topk_wrong.hsaco"
ATTN_TOPK_WRONG_SHA="$(sha256sum "${TMP_DIR}/attn_topk_wrong.hsaco" | awk '{print $1}')"

EXTRA_ARGS=()
if [ -n "$HSA_LIB" ]; then EXTRA_ARGS+=(--hsa-lib "$HSA_LIB"); fi
if [ -n "$SEED" ]; then EXTRA_ARGS+=(--seed "$SEED"); fi

run_one() {
    local kernel="$1"
    local good_hsaco="$2"
    local expected_sha="$3"
    local wrong_hsaco="$4"
    local wrong_sha="$5"
    local klog="${OUT_DIR}/${kernel}.log"

    "$PARITY_BIN" \
        --kernel "$kernel" \
        --chip "$CHIP" \
        --hsaco-fd 3 \
        --expected-hsaco-sha256 "$expected_sha" \
        --planted-wrong-fd 4 \
        --expected-wrong-hsaco-sha256 "$wrong_sha" \
        --script-fd 5 \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        3<"$good_hsaco" \
        4<"$wrong_hsaco" \
        5<"$SCRIPT_PATH" | tee "$klog"
}

run_batch() {
    echo "[run-rdna-hsa-parity] clang_version=${CLANG_VER} out_dir=${OUT_DIR}"
    run_one k_qsa_samp_topk \
        "${TMP_DIR}/samp_topk.hsaco" "$EXPECTED_SAMP_TOPK_SHA" \
        "${TMP_DIR}/samp_topk_wrong.hsaco" "$SAMP_TOPK_WRONG_SHA"
    run_one qs_fmt_quant_q8_1_f32 \
        "${TMP_DIR}/q8.hsaco" "$EXPECTED_Q8_SHA" \
        "${TMP_DIR}/q8_wrong.hsaco" "$Q8_WRONG_SHA"
    run_one k_qsa_topk \
        "${TMP_DIR}/attn_topk.hsaco" "$EXPECTED_ATTN_TOPK_SHA" \
        "${TMP_DIR}/attn_topk_wrong.hsaco" "$ATTN_TOPK_WRONG_SHA"
    echo "[run-rdna-hsa-parity] batch_status=PASS kernels=3 out_dir=${OUT_DIR}"
}

SUMMARY_LOG="${OUT_DIR}/summary.log"
if [ -n "$LOG_FILE" ]; then
    run_batch | tee "$SUMMARY_LOG" "$LOG_FILE"
else
    run_batch | tee "$SUMMARY_LOG"
fi
