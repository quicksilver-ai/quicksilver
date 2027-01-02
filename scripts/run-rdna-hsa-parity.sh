#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone direct-ROCr HSA parity batch script for AMD gfx1151 (Strix Halo) (#207, #310).
#
# Supports three modes:
#   1. Default (on-host build + run): verifies pinned LLVM AOT toolchain, builds all three
#      checked-in Batch-1 kernels plus 1-instruction / 1-line planted-wrong copies into
#      `<out-dir>/build` (kept as audit evidence; this script never deletes files), verifies
#      the exact CI-printed HSACO SHA-256 BEFORE loading, dispatches all three directly through
#      ROCr HSA (`qs-rdna-hsa-parity`, zero HIP / `libamdhip64`), and fails fast on first error.
#   2. `--build-bundle <dir>` (offline laptop / pinned-Docker build, no `/dev/kfd` or HSA):
#      verifies the pinned LLVM AOT toolchain, builds the 3 good and 3 planted-wrong HSACOs,
#      checks the 3 good HSACOs against `--expected-*-sha256`, packages them alongside the
#      cross-compiled `--parity-bin` and this script into `<dir>`, and writes `<dir>/bundle.sha256`
#      and `<dir>/bundle-meta.txt`.
#   3. `--prebuilt-dir <dir>` (zero-install, zero-compile box run):
#      skips compiler/Zig/source checks, verifies `<dir>/bundle.sha256` (including all required
#      files) and `--expected-*-sha256` on the host, then runs the prebuilt parity binary and
#      HSACOs directly under outer `timeout` with zero package installs or compilation on the box.
#
# Batch-1 kernels:
#   - `k_qsa_samp_topk`        (`packages/quickgroup-rdna-sampling/kernels/gfx1151/qsa_samp_topk.s`)
#   - `qs_fmt_quant_q8_1_f32`  (`packages/quickgroup-formats/kernels/qs_formats_quant.qk.hpp`)
#   - `k_qsa_topk`             (`packages/quickgroup-rdna-attn/kernels/gfx1151/qsa_topk.s`)
#
# Hang safety (two layers):
#   1. Inner per-dispatch timeout inside `qs-rdna-hsa-parity` (`DISPATCH_TIMEOUT_NS = 10s` in
#      `tools/rdna_hsa_parity_main.zig`): bounds each AQL wait; on timeout it skips
#      freeing in-flight coarse buffers (preventing DMA use-after-free) and exits 1.
#   2. Outer per-kernel process timeout (`timeout --signal=TERM --kill-after=5s`, default 60s,
#      configurable via `--kernel-timeout-sec`): catches hangs in HSA init, load, or KFD wait;
#      sends SIGTERM then SIGKILL (+5s), exiting 124/137 so the kernel closes `/dev/kfd`,
#      preempts/evicts the process's HSA queues, and reclaims its GPU memory before stopping.
#
# Never runs in CI or on non-AMD hosts (except `--build-bundle`, which builds artifacts offline);
# run GPU dispatch modes only on a gfx1151 host under the box GPU lock.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

CHIP="gfx1151"
PARITY_BIN="${ROOT_DIR}/zig-out/bin/qs-rdna-hsa-parity"
PARITY_BIN_EXPLICIT=0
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
BUILD_BUNDLE_DIR=""
PREBUILT_DIR=""
kernel_h_path=""

REQUIRED_BUNDLE_FILES=(
    "run-rdna-hsa-parity.sh"
    "bin/qs-rdna-hsa-parity"
    "hsacos/samp_topk.hsaco"
    "hsacos/samp_topk_wrong.hsaco"
    "hsacos/q8.hsaco"
    "hsacos/q8_wrong.hsaco"
    "hsacos/attn_topk.hsaco"
    "hsacos/attn_topk_wrong.hsaco"
)

usage() {
    cat >&2 <<'EOF'
usage: scripts/run-rdna-hsa-parity.sh \
  --expected-samp-topk-sha256 <64-hex> \
  --expected-q8-sha256 <64-hex> \
  --expected-attn-topk-sha256 <64-hex> \
  [--chip gfx1151] \
  [--build-bundle <dir> | --prebuilt-dir <dir>] \
  [--parity-bin zig-out/bin/qs-rdna-hsa-parity] \
  [--hsa-lib /opt/rocm/lib/libhsa-runtime64.so.1] \
  [--seed 0x5153414d44503201] \
  [--kernel-timeout-sec 60] \
  [--out-dir <dir>] \
  [--log-file <path>] \
  [--preflight-only]

Notes:
  --expected-topk-sha256 is accepted as an alias for --expected-samp-topk-sha256
  (supplying both flags is rejected).
  --build-bundle <dir> builds the 3 good + 3 planted-wrong HSACOs offline with the pinned
  LLVM AOT toolchain, checks the 3 good HSACOs against --expected-*-sha256, packages
  --parity-bin and this script into <dir>, writes <dir>/bundle.sha256, and exits without
  touching /dev/kfd or HSA.
  --prebuilt-dir <dir> runs directly from a prebuilt bundle created by --build-bundle:
  verifies <dir>/bundle.sha256 and --expected-*-sha256 on the target host with zero
  compilers, Zig, or repo checkout required.
  --kernel-timeout-sec sets the outer per-kernel `timeout` limit in seconds (default: 60).
  --preflight-only checks host prerequisites (and bundle hashes in --prebuilt-dir mode),
  then exits without compiling or dispatching any GPU work. GPU ISA matching is owned by
  the HSA runtime inside `qs-rdna-hsa-parity` (`UnexpectedGpuIsa`).
EOF
    exit 2
}

require_arg() {
    if [ "$1" -lt 2 ] || [ -z "${2:-}" ]; then
        usage
    fi
}

validate_sha64() {
    local label="$1"
    local val="$2"
    if ! [[ "$val" =~ ^[0-9a-f]{64}$ ]]; then
        echo "[run-rdna-hsa-parity] ERROR: ${label} must be 64 lowercase hex digits (got '${val}')" >&2
        exit 2
    fi
}

file_sha256() {
    local path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$path" | awk '{print $1}'
    else
        shasum -a 256 "$path" | awk '{print $1}'
    fi
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --chip) require_arg "$#" "${2:-}"; CHIP="$2"; shift 2 ;;
            --parity-bin) require_arg "$#" "${2:-}"; PARITY_BIN="$2"; PARITY_BIN_EXPLICIT=1; shift 2 ;;
            --hsa-lib) require_arg "$#" "${2:-}"; HSA_LIB="$2"; shift 2 ;;
            --build-bundle)
                require_arg "$#" "${2:-}"
                if [ -n "$BUILD_BUNDLE_DIR" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate flag '--build-bundle'" >&2
                    exit 2
                fi
                BUILD_BUNDLE_DIR="$2"
                shift 2
                ;;
            --prebuilt-dir)
                require_arg "$#" "${2:-}"
                if [ -n "$PREBUILT_DIR" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate flag '--prebuilt-dir'" >&2
                    exit 2
                fi
                PREBUILT_DIR="$2"
                shift 2
                ;;
            --expected-samp-topk-sha256|--expected-topk-sha256)
                require_arg "$#" "${2:-}"
                if [ -n "$EXPECTED_SAMP_TOPK_FLAG" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate/conflicting flag '$1' (already set by '${EXPECTED_SAMP_TOPK_FLAG}')" >&2
                    exit 2
                fi
                EXPECTED_SAMP_TOPK_FLAG="$1"
                EXPECTED_SAMP_TOPK_SHA="$2"
                shift 2
                ;;
            --expected-q8-sha256)
                require_arg "$#" "${2:-}"
                if [ -n "$EXPECTED_Q8_SHA" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate flag '--expected-q8-sha256'" >&2
                    exit 2
                fi
                EXPECTED_Q8_SHA="$2"
                shift 2
                ;;
            --expected-attn-topk-sha256)
                require_arg "$#" "${2:-}"
                if [ -n "$EXPECTED_ATTN_TOPK_SHA" ]; then
                    echo "[run-rdna-hsa-parity] ERROR: duplicate flag '--expected-attn-topk-sha256'" >&2
                    exit 2
                fi
                EXPECTED_ATTN_TOPK_SHA="$2"
                shift 2
                ;;
            --seed) require_arg "$#" "${2:-}"; SEED="$2"; shift 2 ;;
            --kernel-timeout-sec) require_arg "$#" "${2:-}"; KERNEL_TIMEOUT_SEC="$2"; shift 2 ;;
            --out-dir) require_arg "$#" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
            --log-file) require_arg "$#" "${2:-}"; LOG_FILE="$2"; shift 2 ;;
            --qs-kernel-h) require_arg "$#" "${2:-}"; kernel_h_path="$2"; shift 2 ;;
            --preflight-only) PREFLIGHT_ONLY=1; shift ;;
            *) usage ;;
        esac
    done

    if [ -n "$BUILD_BUNDLE_DIR" ] && [ -n "$PREBUILT_DIR" ]; then
        echo "[run-rdna-hsa-parity] ERROR: --build-bundle and --prebuilt-dir are mutually exclusive" >&2
        exit 2
    fi
    if [ -n "$PREBUILT_DIR" ] && [ "$PARITY_BIN_EXPLICIT" -eq 1 ]; then
        echo "[run-rdna-hsa-parity] ERROR: --parity-bin cannot be combined with --prebuilt-dir (prebuilt mode executes only the bundle-verified binary)" >&2
        exit 2
    fi
    if [ -n "$BUILD_BUNDLE_DIR" ] && [ "$PREFLIGHT_ONLY" -eq 1 ]; then
        echo "[run-rdna-hsa-parity] ERROR: --build-bundle cannot be combined with --preflight-only" >&2
        exit 2
    fi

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
    else
        if [ -n "$EXPECTED_SAMP_TOPK_SHA" ]; then validate_sha64 "$EXPECTED_SAMP_TOPK_FLAG" "$EXPECTED_SAMP_TOPK_SHA"; fi
        if [ -n "$EXPECTED_Q8_SHA" ]; then validate_sha64 "--expected-q8-sha256" "$EXPECTED_Q8_SHA"; fi
        if [ -n "$EXPECTED_ATTN_TOPK_SHA" ]; then validate_sha64 "--expected-attn-topk-sha256" "$EXPECTED_ATTN_TOPK_SHA"; fi
    fi

    case "$CHIP" in
        gfx1151) ;;
        *)
            echo "[run-rdna-hsa-parity] ERROR: unsupported chip '${CHIP}' (supported: gfx1151)" >&2
            exit 2
            ;;
    esac

    RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"
    if [ -n "$PREBUILT_DIR" ]; then
        if [ ! -d "$PREBUILT_DIR" ]; then
            echo "[run-rdna-hsa-parity] ERROR: --prebuilt-dir is not a directory: ${PREBUILT_DIR}" >&2
            exit 1
        fi
        PREBUILT_DIR="$(cd "$PREBUILT_DIR" && pwd)"
        PARITY_BIN="${PREBUILT_DIR}/bin/qs-rdna-hsa-parity"
        if [ -z "$OUT_DIR" ]; then
            OUT_DIR="${PREBUILT_DIR}/results/${RUN_TS}-${CHIP}"
        fi
        HSACO_DIR="${PREBUILT_DIR}/hsacos"
        BUILD_DIR="$HSACO_DIR"
    else
        if [ -z "$OUT_DIR" ]; then
            OUT_DIR="${ROOT_DIR}/zig-out/rdna-hsa-parity/${RUN_TS}-${CHIP}"
        fi
        BUILD_DIR="${OUT_DIR}/build"
        HSACO_DIR="$BUILD_DIR"
    fi

    PREFLIGHT_FILE="${OUT_DIR}/preflight.txt"
    SUMMARY_LOG="${OUT_DIR}/summary.log"

    RAW_COMMON_INC_DIR="${ROOT_DIR}/packages/quickgroup-common/include"
    SAMP_TOPK_SRC="${ROOT_DIR}/packages/quickgroup-rdna-sampling/kernels/${CHIP}/qsa_samp_topk.s"
    Q8_SRC="${ROOT_DIR}/packages/quickgroup-formats/kernels/qs_formats_quant.qk.hpp"
    ATTN_TOPK_SRC="${ROOT_DIR}/packages/quickgroup-rdna-attn/kernels/${CHIP}/qsa_topk.s"
    SCRIPT_SHA256="$(file_sha256 "$SCRIPT_PATH")"
    CLANG_VER="prebuilt"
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

verify_llvm_toolchain_and_sources() {
    LLVM_VERIFY_LINE="$(bash "${ROOT_DIR}/scripts/ci/fetch-pinned.sh" --verify llvm-aot-toolchain)"
    IFS=$'\t' read -r CLANG_CXX CLANG_C LLD_BIN READOBJ_BIN CLANG_VER <<< "$LLVM_VERIFY_LINE"
    if [ -z "${CLANG_CXX:-}" ] || [ -z "${CLANG_C:-}" ] || [ -z "${LLD_BIN:-}" ] || [ -z "${READOBJ_BIN:-}" ] || [ -z "${CLANG_VER:-}" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: fetch-pinned.sh --verify llvm-aot-toolchain returned malformed output" >&2
        exit 1
    fi

    local tool
    for tool in "$CLANG_C" "$CLANG_CXX" "$LLD_BIN" "$READOBJ_BIN"; do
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
}

verify_prebuilt_bundle() {
    local manifest="${PREBUILT_DIR}/bundle.sha256"
    if [ ! -r "$manifest" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: missing bundle manifest: ${manifest}" >&2
        exit 1
    fi
    if ! command -v sha256sum >/dev/null 2>&1; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: required 'sha256sum' utility not found in PATH" >&2
        exit 1
    fi

    # Ensure every required bundle member is explicitly covered by bundle.sha256.
    local rel
    for rel in "${REQUIRED_BUNDLE_FILES[@]}"; do
        if [ ! -r "${PREBUILT_DIR}/${rel}" ]; then
            echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: missing prebuilt bundle file: ${PREBUILT_DIR}/${rel}" >&2
            exit 1
        fi
        if ! grep -Fqx -e "$(file_sha256 "${PREBUILT_DIR}/${rel}")  ${rel}" "$manifest"; then
            echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: bundle.sha256 missing or mismatched entry for '${rel}'" >&2
            exit 1
        fi
    done

    if ! (cd "$PREBUILT_DIR" && sha256sum -c --quiet bundle.sha256); then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: bundle.sha256 verification failed in ${PREBUILT_DIR}" >&2
        exit 1
    fi

    if [ -r "${PREBUILT_DIR}/bundle-meta.txt" ]; then
        local meta_clang
        meta_clang="$(awk -F= '$1=="clang_version"{print $2; exit}' "${PREBUILT_DIR}/bundle-meta.txt")"
        if [ -n "$meta_clang" ]; then
            CLANG_VER="prebuilt(${meta_clang})"
        fi
    fi

    local actual_samp actual_q8 actual_attn
    actual_samp="$(file_sha256 "${HSACO_DIR}/samp_topk.hsaco")"
    actual_q8="$(file_sha256 "${HSACO_DIR}/q8.hsaco")"
    actual_attn="$(file_sha256 "${HSACO_DIR}/attn_topk.hsaco")"

    SAMP_TOPK_WRONG_SHA="$(file_sha256 "${HSACO_DIR}/samp_topk_wrong.hsaco")"
    Q8_WRONG_SHA="$(file_sha256 "${HSACO_DIR}/q8_wrong.hsaco")"
    ATTN_TOPK_WRONG_SHA="$(file_sha256 "${HSACO_DIR}/attn_topk_wrong.hsaco")"

    if [ -n "$EXPECTED_SAMP_TOPK_SHA" ] && [ "$actual_samp" != "$EXPECTED_SAMP_TOPK_SHA" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: prebuilt samp_topk.hsaco sha256 mismatch (got ${actual_samp}, expected ${EXPECTED_SAMP_TOPK_SHA})" >&2
        exit 1
    fi
    if [ -n "$EXPECTED_Q8_SHA" ] && [ "$actual_q8" != "$EXPECTED_Q8_SHA" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: prebuilt q8.hsaco sha256 mismatch (got ${actual_q8}, expected ${EXPECTED_Q8_SHA})" >&2
        exit 1
    fi
    if [ -n "$EXPECTED_ATTN_TOPK_SHA" ] && [ "$actual_attn" != "$EXPECTED_ATTN_TOPK_SHA" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: prebuilt attn_topk.hsaco sha256 mismatch (got ${actual_attn}, expected ${EXPECTED_ATTN_TOPK_SHA})" >&2
        exit 1
    fi

    if [ "$SAMP_TOPK_WRONG_SHA" = "$actual_samp" ] || [ "$Q8_WRONG_SHA" = "$actual_q8" ] || [ "$ATTN_TOPK_WRONG_SHA" = "$actual_attn" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: planted-wrong HSACO matches good HSACO" >&2
        exit 1
    fi

    BUNDLE_MANIFEST_SHA256="$(file_sha256 "$manifest")"
    PREBUILT_PARITY_BIN_SHA256="$(file_sha256 "${PREBUILT_DIR}/bin/qs-rdna-hsa-parity")"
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

    if [ -n "$PREBUILT_DIR" ]; then
        verify_prebuilt_bundle
    else
        verify_llvm_toolchain_and_sources
    fi

    if [ ! -x "$PARITY_BIN" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: required executable missing: ${PARITY_BIN}" >&2
        exit 1
    fi

    mkdir -p "$OUT_DIR"
    if [ ! -d "$OUT_DIR" ] || [ ! -w "$OUT_DIR" ]; then
        echo "[run-rdna-hsa-parity] PREFLIGHT FAIL: output directory is not writable: ${OUT_DIR}" >&2
        exit 1
    fi

    {
        echo "status=PASS"
        echo "mode=$([ -n "$PREBUILT_DIR" ] && echo prebuilt || echo on_host_build)"
        echo "timestamp_utc=${RUN_TS}"
        echo "chip=${CHIP}"
        echo "kernel_release=$(uname -r)"
        echo "hsa_lib=${RESOLVED_HSA_LIB}"
        echo "loader=direct_rocr_hsa_no_hip"
        echo "clang_version=${CLANG_VER}"
        echo "parity_bin=${PARITY_BIN}"
        echo "script_sha256=${SCRIPT_SHA256}"
        echo "out_dir=${OUT_DIR}"
        echo "hsaco_dir=${HSACO_DIR}"
        if [ -n "$PREBUILT_DIR" ]; then
            echo "prebuilt_dir=${PREBUILT_DIR}"
            echo "bundle_manifest_sha256=${BUNDLE_MANIFEST_SHA256}"
            echo "parity_bin_sha256=${PREBUILT_PARITY_BIN_SHA256}"
            echo "samp_topk_wrong_hsaco_sha256=${SAMP_TOPK_WRONG_SHA}"
            echo "q8_wrong_hsaco_sha256=${Q8_WRONG_SHA}"
            echo "attn_topk_wrong_hsaco_sha256=${ATTN_TOPK_WRONG_SHA}"
        fi
        echo "inner_dispatch_timeout_sec=10"
        echo "outer_kernel_timeout_sec=${KERNEL_TIMEOUT_SEC}"
        echo "batch_kernels=k_qsa_samp_topk,qs_fmt_quant_q8_1_f32,k_qsa_topk"
    } > "$PREFLIGHT_FILE"

    echo "[run-rdna-hsa-parity] preflight=PASS mode=$([ -n "$PREBUILT_DIR" ] && echo prebuilt || echo on_host_build) chip=${CHIP} hsa_lib=${RESOLVED_HSA_LIB} clang_version=${CLANG_VER} kernel_timeout_sec=${KERNEL_TIMEOUT_SEC} out_dir=${OUT_DIR}"
}

build_batch_hsacos() {
    local target_dir="$1"
    mkdir -p "$target_dir"

    # 1. Assemble k_qsa_samp_topk (real + 1-instruction planted wrong copy that corrupts NaN sanitization).
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${target_dir}/samp_topk.o" -- "$SAMP_TOPK_SRC"
    "$LLD_BIN" -shared "${target_dir}/samp_topk.o" -o "${target_dir}/samp_topk.hsaco"

    SAMP_TOPK_WRONG_SRC="${target_dir}/qsa_samp_topk_wrong.s"
    sed 's/v_cndmask_b32 v\[34 + \\k\], 0xff800000, v\[8 + \\k\], vcc_lo/v_cndmask_b32 v[34 + \\k], 0x00000000, v[8 + \\k], vcc_lo/' \
        "$SAMP_TOPK_SRC" > "$SAMP_TOPK_WRONG_SRC"
    if cmp -s "$SAMP_TOPK_SRC" "$SAMP_TOPK_WRONG_SRC"; then
        echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qsa_samp_topk.s" >&2
        exit 1
    fi
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${target_dir}/samp_topk_wrong.o" -- "$SAMP_TOPK_WRONG_SRC"
    "$LLD_BIN" -shared "${target_dir}/samp_topk_wrong.o" -o "${target_dir}/samp_topk_wrong.hsaco"
    SAMP_TOPK_WRONG_SHA="$(file_sha256 "${target_dir}/samp_topk_wrong.hsaco")"

    # 2. Compile qs_fmt_quant_q8_1_f32 (real + 1-line planted wrong copy that zeroes block sum hdr[1]).
    # Read single-owner precise flags from `packages/quickgroup-common/math-mode-args.tsv` (#520 MM-3).
    local mm_tsv="${ROOT_DIR}/packages/quickgroup-common/math-mode-args.tsv"
    if [ ! -f "$mm_tsv" ]; then
        echo "[run-rdna-hsa-parity] ERROR: missing single-owner math-mode args file: ${mm_tsv}" >&2
        exit 1
    fi
    local mm_raw="" mm_t mm_m mm_flags
    while IFS=$'\t' read -r mm_t mm_m mm_flags; do
        case "$mm_t" in
            ""|\#*) continue ;;
        esac
        if [ "$mm_t" = "zig_nvptx" ] && [ "$mm_m" = "precise" ]; then
            mm_raw="$mm_flags"
            break
        fi
    done < "$mm_tsv"
    if [ -z "$mm_raw" ]; then
        echo "[run-rdna-hsa-parity] ERROR: missing zig_nvptx/precise entry in ${mm_tsv}" >&2
        exit 1
    fi
    local -a precise_mm_flags=()
    # shellcheck disable=SC2206
    precise_mm_flags=($mm_raw)

    # Resolve the single-owner flattened `qs_kernel.h` artifact (never read raw disk `qs_kernel.h`).
    local flat_qs_hdr=""
    if [ -n "$kernel_h_path" ]; then
        if [ ! -r "$kernel_h_path" ]; then
            echo "[run-rdna-hsa-parity] ERROR: --qs-kernel-h file missing or unreadable: ${kernel_h_path}" >&2
            exit 1
        fi
        flat_qs_hdr="$kernel_h_path"
    elif [ -r "${ROOT_DIR}/zig-out/include/qs_kernel.h" ]; then
        flat_qs_hdr="${ROOT_DIR}/zig-out/include/qs_kernel.h"
    elif [ -f "${ROOT_DIR}/build.zig" ] && command -v "${ZIG_BIN:-zig}" >/dev/null 2>&1; then
        (cd "$ROOT_DIR" && "${ZIG_BIN:-zig}" build qs-kernel-h -Dprecompile-metal=false)
        flat_qs_hdr="${ROOT_DIR}/zig-out/include/qs_kernel.h"
    else
        echo "[run-rdna-hsa-parity] ERROR: flattened qs_kernel.h artifact missing; pass --qs-kernel-h <path> or run 'zig build qs-kernel-h'" >&2
        exit 1
    fi
    if grep -Fq '#include "qs_nonfinite.h"' "$flat_qs_hdr"; then
        echo "[run-rdna-hsa-parity] ERROR: qs_kernel.h artifact is unflattened: ${flat_qs_hdr}" >&2
        exit 1
    fi
    local staged_inc_dir="${target_dir}/inc"
    mkdir -p "$staged_inc_dir"
    local aux aux_base
    for aux in "${RAW_COMMON_INC_DIR}"/*; do
        [ -f "$aux" ] || continue
        aux_base="$(basename "$aux")"
        [ "$aux_base" = "qs_kernel.h" ] && continue
        cp "$aux" "${staged_inc_dir}/${aux_base}"
    done
    cp "$flat_qs_hdr" "${staged_inc_dir}/qs_kernel.h"

    "$CLANG_CXX" -x hip --offload-arch="$CHIP" -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 "${precise_mm_flags[@]}" \
        -I"$staged_inc_dir" "$Q8_SRC" -o "${target_dir}/q8.hsaco"

    Q8_WRONG_SRC="${target_dir}/qs_formats_quant_wrong.qk.hpp"
    sed 's/qs_tg_store_q8_1_f32_block_last_use(out, boff, t, src\[base + t\], smem, true);/qs_tg_store_q8_1_f32_block_last_use(out, boff, t, src[base + t], smem, true); if (t == 0u) { ((QS_GLOBAL_PTR(float))\&out[boff])[1] = 0.0f; }/' "$Q8_SRC" > "$Q8_WRONG_SRC"
    if cmp -s "$Q8_SRC" "$Q8_WRONG_SRC"; then
        echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qs_formats_quant.qk.hpp" >&2
        exit 1
    fi
    "$CLANG_CXX" -x hip --offload-arch="$CHIP" -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 "${precise_mm_flags[@]}" \
        -I"$staged_inc_dir" -I"${ROOT_DIR}/packages/quickgroup-formats/kernels" "$Q8_WRONG_SRC" -o "${target_dir}/q8_wrong.hsaco"
    Q8_WRONG_SHA="$(file_sha256 "${target_dir}/q8_wrong.hsaco")"

    # 3. Assemble k_qsa_topk (real + 1-instruction planted wrong copy omitting OKEY negative-float inversion).
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${target_dir}/attn_topk.o" -- "$ATTN_TOPK_SRC"
    "$LLD_BIN" -shared "${target_dir}/attn_topk.o" -o "${target_dir}/attn_topk.hsaco"

    ATTN_TOPK_WRONG_SRC="${target_dir}/qsa_topk_wrong.s"
    sed 's/v_or_b32        \\tmp, 0x80000000, \\tmp/v_mov_b32       \\tmp, 0x80000000/' \
        "$ATTN_TOPK_SRC" > "$ATTN_TOPK_WRONG_SRC"
    if cmp -s "$ATTN_TOPK_SRC" "$ATTN_TOPK_WRONG_SRC"; then
        echo "[run-rdna-hsa-parity] ERROR: planted wrong mutation did not alter qsa_topk.s" >&2
        exit 1
    fi
    "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 \
        -c -o "${target_dir}/attn_topk_wrong.o" -- "$ATTN_TOPK_WRONG_SRC"
    "$LLD_BIN" -shared "${target_dir}/attn_topk_wrong.o" -o "${target_dir}/attn_topk_wrong.hsaco"
    ATTN_TOPK_WRONG_SHA="$(file_sha256 "${target_dir}/attn_topk_wrong.hsaco")"
}

build_bundle() {
    verify_llvm_toolchain_and_sources

    if [ ! -f "$PARITY_BIN" ] || [ ! -r "$PARITY_BIN" ]; then
        echo "[run-rdna-hsa-parity] ERROR: --parity-bin is missing or unreadable: ${PARITY_BIN}" >&2
        exit 1
    fi

    mkdir -p "${BUILD_BUNDLE_DIR}/bin" "${BUILD_BUNDLE_DIR}/hsacos"
    local abs_bundle
    abs_bundle="$(cd "$BUILD_BUNDLE_DIR" && pwd)"

    build_batch_hsacos "${abs_bundle}/hsacos"

    local actual_samp actual_q8 actual_attn
    actual_samp="$(file_sha256 "${abs_bundle}/hsacos/samp_topk.hsaco")"
    actual_q8="$(file_sha256 "${abs_bundle}/hsacos/q8.hsaco")"
    actual_attn="$(file_sha256 "${abs_bundle}/hsacos/attn_topk.hsaco")"

    if [ "$actual_samp" != "$EXPECTED_SAMP_TOPK_SHA" ]; then
        echo "[run-rdna-hsa-parity] ERROR: built samp_topk.hsaco sha256 mismatch (got ${actual_samp}, expected ${EXPECTED_SAMP_TOPK_SHA})" >&2
        exit 1
    fi
    if [ "$actual_q8" != "$EXPECTED_Q8_SHA" ]; then
        echo "[run-rdna-hsa-parity] ERROR: built q8.hsaco sha256 mismatch (got ${actual_q8}, expected ${EXPECTED_Q8_SHA})" >&2
        exit 1
    fi
    if [ "$actual_attn" != "$EXPECTED_ATTN_TOPK_SHA" ]; then
        echo "[run-rdna-hsa-parity] ERROR: built attn_topk.hsaco sha256 mismatch (got ${actual_attn}, expected ${EXPECTED_ATTN_TOPK_SHA})" >&2
        exit 1
    fi

    cp "$PARITY_BIN" "${abs_bundle}/bin/qs-rdna-hsa-parity"
    chmod 0755 "${abs_bundle}/bin/qs-rdna-hsa-parity"
    cp "$SCRIPT_PATH" "${abs_bundle}/run-rdna-hsa-parity.sh"
    chmod 0755 "${abs_bundle}/run-rdna-hsa-parity.sh"

    local manifest="${abs_bundle}/bundle.sha256"
    : > "$manifest"
    local rel
    for rel in "${REQUIRED_BUNDLE_FILES[@]}"; do
        printf '%s  %s\n' "$(file_sha256 "${abs_bundle}/${rel}")" "$rel" >> "$manifest"
    done

    {
        echo "chip=${CHIP}"
        echo "timestamp_utc=${RUN_TS}"
        echo "clang_version=${CLANG_VER}"
        echo "script_sha256=${SCRIPT_SHA256}"
        echo "parity_bin_sha256=$(file_sha256 "${abs_bundle}/bin/qs-rdna-hsa-parity")"
        echo "samp_topk_hsaco_sha256=${actual_samp}"
        echo "samp_topk_wrong_hsaco_sha256=${SAMP_TOPK_WRONG_SHA}"
        echo "q8_hsaco_sha256=${actual_q8}"
        echo "q8_wrong_hsaco_sha256=${Q8_WRONG_SHA}"
        echo "attn_topk_hsaco_sha256=${actual_attn}"
        echo "attn_topk_wrong_hsaco_sha256=${ATTN_TOPK_WRONG_SHA}"
        echo "bundle_manifest_sha256=$(file_sha256 "$manifest")"
    } > "${abs_bundle}/bundle-meta.txt"

    echo "[run-rdna-hsa-parity] bundle=READY chip=${CHIP} clang_version=${CLANG_VER} bundle_dir=${abs_bundle} manifest_sha256=$(file_sha256 "$manifest")"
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

    emit_line "[run-rdna-hsa-parity] mode=$([ -n "$PREBUILT_DIR" ] && echo prebuilt || echo on_host_build) clang_version=${CLANG_VER} kernel_timeout_sec=${KERNEL_TIMEOUT_SEC} out_dir=${OUT_DIR} hsaco_dir=${HSACO_DIR}"
    run_one k_qsa_samp_topk \
        "${HSACO_DIR}/samp_topk.hsaco" "$EXPECTED_SAMP_TOPK_SHA" \
        "${HSACO_DIR}/samp_topk_wrong.hsaco" "$SAMP_TOPK_WRONG_SHA"
    run_one qs_fmt_quant_q8_1_f32 \
        "${HSACO_DIR}/q8.hsaco" "$EXPECTED_Q8_SHA" \
        "${HSACO_DIR}/q8_wrong.hsaco" "$Q8_WRONG_SHA"
    run_one k_qsa_topk \
        "${HSACO_DIR}/attn_topk.hsaco" "$EXPECTED_ATTN_TOPK_SHA" \
        "${HSACO_DIR}/attn_topk_wrong.hsaco" "$ATTN_TOPK_WRONG_SHA"
    emit_line "[run-rdna-hsa-parity] batch_status=PASS kernels=3 out_dir=${OUT_DIR}"
}

main() {
    parse_args "$@"
    if [ -n "$BUILD_BUNDLE_DIR" ]; then
        build_bundle
        exit 0
    fi
    preflight_check
    if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
        echo "[run-rdna-hsa-parity] --preflight-only requested; exiting before build/dispatch (receipt: ${PREFLIGHT_FILE})"
        exit 0
    fi
    if [ -z "$PREBUILT_DIR" ]; then
        build_batch_hsacos "$BUILD_DIR"
    fi
    run_batch
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
