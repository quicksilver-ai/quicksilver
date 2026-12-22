#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone direct-ROCr HSA parity batch script for AMD gfx1151 (Strix Halo) (#207, #310).
#
# Runs preflight checks, builds all three checked-in Batch-1 kernels with the pinned LLVM AOT
# toolchain (verified via `scripts/ci/fetch-pinned.sh --verify llvm-aot-toolchain`, matching CI
# AOT flags including `-cuid=0000000000000000` for deterministic C++ HSACOs) into
# `<out-dir>/build` (kept as audit evidence; this script never deletes files), generates one
# 1-instruction / 1-line planted wrong copy per kernel, verifies the exact CI-printed HSACO
# SHA-256 BEFORE loading, dispatches all three kernels directly through ROCr HSA
# (`qs-rdna-hsa-parity`, zero HIP / `libamdhip64`), compares bit-for-bit against the single-owner
# Zig CPU references, fails fast on the first mismatch/timeout/error, and writes all receipts
# into a dedicated output directory:
#   - `k_qsa_samp_topk`        (`packages/groups/rdna_sampling/kernels/gfx1151/qsa_samp_topk.s`)
#   - `qs_fmt_quant_q8_1_f32`  (`packages/groups/formats/kernels/qs_formats_quant.qk.hpp`)
#   - `k_qsa_topk`             (`packages/groups/rdna_attn/kernels/gfx1151/qsa_topk.s`)
#
# Hang safety (two layers):
#   1. Inner per-dispatch timeout inside `qs-rdna-hsa-parity` (`DISPATCH_TIMEOUT_NS = 10s` in
#      `packages/groups/rdna_hsa_parity_main.zig`): bounds each AQL wait; on timeout it skips
#      freeing in-flight coarse buffers (preventing DMA use-after-free) and exits 1.
#   2. Outer per-kernel process timeout (`timeout --signal=TERM --kill-after=5s`, default 60s,
#      configurable via `--kernel-timeout-sec`): catches hangs in HSA init, load, or KFD wait;
#      sends SIGTERM then SIGKILL (+5s), exiting 124/137 so the kernel closes `/dev/kfd`,
#      preempts/evicts the process's HSA queues, and reclaims its GPU memory before stopping.
#
# Never runs in CI or on non-AMD hosts; run only on a gfx1151 host under the box GPU lock.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

CHIP="gfx1151"
PARITY_BIN="${ROOT_DIR}/zig-out/bin/qs-rdna-hsa-parity"
HSA_LIB=""
RESOLVED_HSA_LIB=""
EXPECTED_SAMP_TOPK_SHA=""
EXPECTED_SAMP_TOPK_FLAG=""
EXPECTED_Q8_SHA=""
EXPECTED_ATTN_TOPK_SHA=""
OUT_DIR=""
LOG_FILE=""
SEED=""
KERNEL_TIMEOUT_SEC="60"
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
  [--kernel-timeout-sec 60] \
  [--out-dir zig-out/rdna-hsa-parity/<timestamp>-<chip>] \
  [--log-file <path>] \
  [--preflight-only]

Notes:
  --expected-topk-sha256 is accepted as an alias for --expected-samp-topk-sha256
  (supplying both flags is rejected).
  --kernel-timeout-sec sets the outer per-kernel `timeout` limit in seconds (default: 60).
  --preflight-only checks host OS, /dev/kfd access, direct ROCr HSA library, `timeout`,
  pinned LLVM AOT toolchain, parity binary, kernel sources, and output directory, then exits
  without compiling or dispatching any GPU work. GPU ISA matching is owned by the HSA
  runtime inside `qs-rdna-hsa-parity` (`UnexpectedGpuIsa`).
EOF
    exit 2
}

validate_sha64() {
    local label="$1"
    local val="$2"
    if ! [[ "$val" =~ ^[0-9a-f]{64}$ ]]; then
        echo "[run-rdna-hsa-parity] ERROR: ${label} must be 64 lowercase hex digits (got '${val}')" >&2
        exit 2
    fi
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --chip) CHIP="$2"; shift 2 ;;
            --parity-bin) PARITY_BIN="$2"; shift 2 ;;
            --hsa-lib) HSA_LIB="$2"; shift 2 ;;
            --expected-samp-topk-sha256|--expected-topk-sha256)
                if [ -n "$EXPECTED_SAMP_TOPK_FLAG" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate/conflicting flag '$1' (already set by '${EXPECTED_SAMP_TOPK_FLAG}')" >&2
                    exit 2
                fi
                EXPECTED_SAMP_TOPK_FLAG="$1"
                EXPECTED_SAMP_TOPK_SHA="$2"
                shift 2
                ;;
            --expected-q8-sha256)
                if [ -n "$EXPECTED_Q8_SHA" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate flag '--expected-q8-sha256'" >&2
                    exit 2
                fi
                EXPECTED_Q8_SHA="$2"
                shift 2
                ;;
            --expected-attn-topk-sha256)
                if [ -n "$EXPECTED_ATTN_TOPK_SHA" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate flag '--expected-attn-topk-sha256'" >&2
                    exit 2
                fi
                EXPECTED_ATTN_TOPK_SHA="$2"
                shift 2
                ;;
            --seed) SEED="$2"; shift 2 ;;
            --kernel-timeout-sec) KERNEL_TIMEOUT_SEC="$2"; shift 2 ;;
            --out-dir) OUT_DIR="$2"; shift 2 ;;
            --log-file) LOG_FILE="$2"; shift 2 ;;
            --preflight-only) PREFLIGHT_ONLY=1; shift ;;
            *) usage ;;
        esac
    done

    if ! [[ "$KERNEL_TIMEOUT_SEC" =~ ^[1-9][0-9]*$ ]]; then
        echo "[run-rdna-hsa-parity] ERROR: --kernel-timeout-sec must be a positive integer (got '${KERNEL_TIMEOUT_SEC}')" >&2
        exit 2
    fi

    if [ -n "$HSA_LIB" ] && [[ "$HSA_LIB" != /* ]]; then
        echo "[run-rdna-hsa-parity] ERROR: --hsa-lib must be an absolute path (got '${HSA_LIB}')" >&2
        exit 2
    fi

    if [ "$PREFLIGHT_ONLY" -eq 0 ]; then
        if [ -z "$EXPECTED_SAMP_TOPK_SHA" ] || [ -z "$EXPECTED_Q8_SHA" ] || [ -z "$EXPECTED_ATTN_TOPK_SHA" ]; then
            usage
        fi
        validate_sha64 "$EXPECTED_SAMP_TOPK_FLAG" "$EXPECTED_SAMP_TOPK_SHA"
        validate_sha64 "--expected-q8-sha256" "$EXPECTED_Q8_SHA"
        validate_sha64 "--expected-attn-topk-sha256" "$EXPECTED_ATTN_TOPK_SHA"
    fi

    case "$CHIP" in
        gfx1151) ;;
        *)
            echo "[run-rdna-hsa-parity] ERROR: unsupported chip '${CHIP}' (supported: gfx1151)" >&2
            exit 2
            ;;
    esac

    RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"
    if [ -z "$OUT_DIR" ]; then
        OUT_DIR="${ROOT_DIR}/zig-out/rdna-hsa-parity/${RUN_TS}-${CHIP}"
    fi
    BUILD_DIR="${OUT_DIR}/build"
    PREFLIGHT_FILE="${OUT_DIR}/preflight.txt"
    SUMMARY_LOG="${OUT_DIR}/summary.log"

    INC_DIR="${ROOT_DIR}/packages/groups/common/include"
    SAMP_TOPK_SRC="${ROOT_DIR}/packages/groups/rdna_sampling/kernels/${CHIP}/qsa_samp_topk.s"
    Q8_SRC="${ROOT_DIR}/packages/groups/formats/kernels/qs_formats_quant.qk.hpp"
    ATTN_TOPK_SRC="${ROOT_DIR}/packages/groups/rdna_attn/kernels/${CHIP}/qsa_topk.s"
    SCRIPT_SHA256="$(sha256sum "$SCRIPT_PATH" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$SCRIPT_PATH" | awk '{print $1}')"
}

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

emit_line() {
    local line="$1"
    printf '%s\n' "$line"
    printf '%s\n' "$line" >> "$SUMMARY_LOG"
    if [ -n "$LOG_FILE" ]; then
        printf '%s\n' "$line" >> "$LOG_FILE"
    fi
}

emit_file() {
    local file="$1"
    cat "$file"
    cat "$file" >> "$SUMMARY_LOG"
    if [ -n "$LOG_FILE" ]; then
        cat "$file" >> "$LOG_FILE"
    fi
}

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

    if ! RESOLVED_HSA_LIB="$(resolve_hsa_lib)"; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: direct ROCr libhsa-runtime64.so not found (pass --hsa-lib; HIP runtime is not used)" >&2
        exit 3
    fi

    if ! command -v timeout >/dev/null 2>&1; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: required 'timeout' utility not found in PATH" >&2
        exit 1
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
        echo "kernel_release=$(uname -r)"
        echo "hsa_lib=${RESOLVED_HSA_LIB}"
        echo "loader=direct_rocr_hsa_no_hip"
        echo "clang_version=${CLANG_VER}"
        echo "parity_bin=${PARITY_BIN}"
        echo "script_sha256=${SCRIPT_SHA256}"
        echo "out_dir=${OUT_DIR}"
        echo "build_dir=${BUILD_DIR}"
        echo "inner_dispatch_timeout_sec=10"
        echo "outer_kernel_timeout_sec=${KERNEL_TIMEOUT_SEC}"
        echo "batch_kernels=k_qsa_samp_topk,qs_fmt_quant_q8_1_f32,k_qsa_topk"
    } > "$PREFLIGHT_FILE"

    echo "[run-rdna-hsa-parity] preflight=PASS chip=${CHIP} hsa_lib=${RESOLVED_HSA_LIB} clang_version=${CLANG_VER} kernel_timeout_sec=${KERNEL_TIMEOUT_SEC} out_dir=${OUT_DIR}"
}

build_batch_hsacos() {
    mkdir -p "$BUILD_DIR"

    # 1. Assemble k_qsa_samp_topk (real + 1-instruction planted wrong copy that corrupts NaN sanitization).
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${BUILD_DIR}/samp_topk.o" -- "$SAMP_TOPK_SRC"
    "$LLD_BIN" -shared "${BUILD_DIR}/samp_topk.o" -o "${BUILD_DIR}/samp_topk.hsaco"

    SAMP_TOPK_WRONG_SRC="${BUILD_DIR}/qsa_samp_topk_wrong.s"
    sed 's/v_cndmask_b32 v\[34 + \\k\], 0xff800000, v\[8 + \\k\], vcc_lo/v_cndmask_b32 v[34 + \\k], 0x00000000, v[8 + \\k], vcc_lo/' \
        "$SAMP_TOPK_SRC" > "$SAMP_TOPK_WRONG_SRC"
    if cmp -s "$SAMP_TOPK_SRC" "$SAMP_TOPK_WRONG_SRC"; then
        echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qsa_samp_topk.s" >&2
        exit 1
    fi
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${BUILD_DIR}/samp_topk_wrong.o" -- "$SAMP_TOPK_WRONG_SRC"
    "$LLD_BIN" -shared "${BUILD_DIR}/samp_topk_wrong.o" -o "${BUILD_DIR}/samp_topk_wrong.hsaco"
    SAMP_TOPK_WRONG_SHA="$(sha256sum "${BUILD_DIR}/samp_topk_wrong.hsaco" | awk '{print $1}')"

    # 2. Compile qs_fmt_quant_q8_1_f32 (real + 1-line planted wrong copy that zeroes block sum hdr[1]).
    "$CLANG_CXX" -x hip --offload-arch="$CHIP" -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
        -I"$INC_DIR" "$Q8_SRC" -o "${BUILD_DIR}/q8.hsaco"

    Q8_WRONG_SRC="${BUILD_DIR}/qs_formats_quant_wrong.qk.hpp"
    sed 's/hdr\[1\] = qs_q8_1_f32_compute_sum(sc\.d, ssum\[0\]);/hdr[1] = 0.0f;/' "$Q8_SRC" > "$Q8_WRONG_SRC"
    if cmp -s "$Q8_SRC" "$Q8_WRONG_SRC"; then
        echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qs_formats_quant.qk.hpp" >&2
        exit 1
    fi
    "$CLANG_CXX" -x hip --offload-arch="$CHIP" -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
        -I"$INC_DIR" "$Q8_WRONG_SRC" -o "${BUILD_DIR}/q8_wrong.hsaco"
    Q8_WRONG_SHA="$(sha256sum "${BUILD_DIR}/q8_wrong.hsaco" | awk '{print $1}')"

    # 3. Assemble k_qsa_topk (real + 1-instruction planted wrong copy omitting OKEY negative-float inversion).
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${BUILD_DIR}/attn_topk.o" -- "$ATTN_TOPK_SRC"
    "$LLD_BIN" -shared "${BUILD_DIR}/attn_topk.o" -o "${BUILD_DIR}/attn_topk.hsaco"

    ATTN_TOPK_WRONG_SRC="${BUILD_DIR}/qsa_topk_wrong.s"
    sed 's/v_or_b32        \\tmp, 0x80000000, \\tmp/v_mov_b32       \\tmp, 0x80000000/' \
        "$ATTN_TOPK_SRC" > "$ATTN_TOPK_WRONG_SRC"
    if cmp -s "$ATTN_TOPK_SRC" "$ATTN_TOPK_WRONG_SRC"; then
        echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qsa_topk.s" >&2
        exit 1
    fi
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${BUILD_DIR}/attn_topk_wrong.o" -- "$ATTN_TOPK_WRONG_SRC"
    "$LLD_BIN" -shared "${BUILD_DIR}/attn_topk_wrong.o" -o "${BUILD_DIR}/attn_topk_wrong.hsaco"
    ATTN_TOPK_WRONG_SHA="$(sha256sum "${BUILD_DIR}/attn_topk_wrong.hsaco" | awk '{print $1}')"
}

run_one() {
    local kernel="$1"
    local good_hsaco="$2"
    local expected_sha="$3"
    local wrong_hsaco="$4"
    local wrong_sha="$5"
    local klog="${OUT_DIR}/${kernel}.log"
    local rc=0

    set +e
    timeout --signal=TERM --kill-after=5s "${KERNEL_TIMEOUT_SEC}s" \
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
        5<"$SCRIPT_PATH" >"$klog" 2>&1
    rc=$?
    set -e

    emit_file "$klog"
    if [ "$rc" -ne 0 ]; then
        local reason="error"
        if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
            reason="timeout"
        fi
        emit_line "[run-rdna-hsa-parity] FAIL kernel=${kernel} reason=${reason} exit_code=${rc} log=${klog}"
        emit_line "[run-rdna-hsa-parity] batch_status=FAIL failed_kernel=${kernel} exit_code=${rc} out_dir=${OUT_DIR}"
        exit "$rc"
    fi
    emit_line "[run-rdna-hsa-parity] PASS kernel=${kernel} log=${klog}"
}

run_batch() {
    if [ -z "$RESOLVED_HSA_LIB" ]; then
        echo "[run-rdna-hsa-parity] ERROR: RESOLVED_HSA_LIB is unset (preflight_check must run first)" >&2
        exit 1
    fi
    EXTRA_ARGS=(--hsa-lib "$RESOLVED_HSA_LIB")
    if [ -n "$SEED" ]; then EXTRA_ARGS+=(--seed "$SEED"); fi

    mkdir -p "$OUT_DIR"
    : > "$SUMMARY_LOG"
    if [ -n "$LOG_FILE" ]; then
        mkdir -p "$(dirname "$LOG_FILE")"
        : > "$LOG_FILE"
    fi

    emit_line "[run-rdna-hsa-parity] clang_version=${CLANG_VER} kernel_timeout_sec=${KERNEL_TIMEOUT_SEC} out_dir=${OUT_DIR} build_dir=${BUILD_DIR}"
    run_one k_qsa_samp_topk \
        "${BUILD_DIR}/samp_topk.hsaco" "$EXPECTED_SAMP_TOPK_SHA" \
        "${BUILD_DIR}/samp_topk_wrong.hsaco" "$SAMP_TOPK_WRONG_SHA"
    run_one qs_fmt_quant_q8_1_f32 \
        "${BUILD_DIR}/q8.hsaco" "$EXPECTED_Q8_SHA" \
        "${BUILD_DIR}/q8_wrong.hsaco" "$Q8_WRONG_SHA"
    run_one k_qsa_topk \
        "${BUILD_DIR}/attn_topk.hsaco" "$EXPECTED_ATTN_TOPK_SHA" \
        "${BUILD_DIR}/attn_topk_wrong.hsaco" "$ATTN_TOPK_WRONG_SHA"
    emit_line "[run-rdna-hsa-parity] batch_status=PASS kernels=3 out_dir=${OUT_DIR}"
}

main() {
    parse_args "$@"
    preflight_check
    if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
        echo "[run-rdna-hsa-parity] --preflight-only requested; exiting before build/dispatch (receipt: ${PREFLIGHT_FILE})"
        exit 0
    fi
    build_batch_hsacos
    run_batch
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
