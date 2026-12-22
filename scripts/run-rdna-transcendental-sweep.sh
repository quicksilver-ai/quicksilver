#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone direct-ROCr HSA 4-instruction unary transcendental sweep script for AMD gfx1151
# (`v_rcp_f32_e32`, `v_rsq_f32_e32`, `v_exp_f32_e32`, `v_log_f32_e32`) (#207, #310).
#
# Modes:
#   1. `--build-bundle <dir>` (offline laptop / pinned-LLVM-19 container, no `/dev/kfd` or HSA):
#      verifies pinned LLVM AOT toolchain via `scripts/ci/fetch-pinned.sh --verify llvm-aot-toolchain`,
#      assembles and links all 4 minimal `gfx1151` COv6 sweep HSACOs, packages the cross-compiled
#      `qs-rdna-transcendental-sweep` binary and this script into `<dir>`, and writes
#      `<dir>/bundle.sha256` and `<dir>/bundle-meta.txt`.
#   2. `--prebuilt-dir <dir>` (zero-install, zero-compile box run):
#      verifies `/dev/kfd` R/W, single resolved direct-ROCr `libhsa-runtime64.so`, `timeout`,
#      and `<dir>/bundle.sha256` (fail-closed on tampered file or truncated manifest), then runs
#      all 4 sweeps under outer `timeout --signal=TERM --kill-after=5s` (default 300s per op),
#      writing self-verified `v_{rcp,rsq,exp,log}_f32.bin`, `tables.sha256`, and `summary.log`
#      into `<out-dir>`.
#      Pass `--verify-rcp-sha256 <hex> --verify-rsq-sha256 <hex> --verify-exp-sha256 <hex>
#      --verify-log-sha256 <hex>` on a second `gfx1151` box for verify-only silicon confirmation.
#
# Never deletes files (`rm`/`mktemp` unused). Run GPU dispatch modes only on a gfx1151 host
# under the box GPU lock.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

CHIP="gfx1151"
SWEEP_BIN="${ROOT_DIR}/zig-out/bin/qs-rdna-transcendental-sweep"
SWEEP_BIN_EXPLICIT=0
HSA_LIB=""
RESOLVED_HSA_LIB=""
BUILD_BUNDLE_DIR=""
PREBUILT_DIR=""
OUT_DIR=""
OP_TIMEOUT_SEC="300"
PREFLIGHT_ONLY=0
VERIFY_RCP_SHA=""
VERIFY_RSQ_SHA=""
VERIFY_EXP_SHA=""
VERIFY_LOG_SHA=""

OPS=(rcp rsq exp log)
REQUIRED_BUNDLE_FILES=(
    "run-rdna-transcendental-sweep.sh"
    "bin/qs-rdna-transcendental-sweep"
    "hsacos/sweep_rcp_f32.hsaco"
    "hsacos/sweep_rsq_f32.hsaco"
    "hsacos/sweep_exp_f32.hsaco"
    "hsacos/sweep_log_f32.hsaco"
)

usage() {
    cat >&2 <<'EOF'
usage: scripts/run-rdna-transcendental-sweep.sh \
  (--build-bundle <dir> | --prebuilt-dir <dir>) \
  [--chip gfx1151] \
  [--sweep-bin zig-out/bin/qs-rdna-transcendental-sweep] \
  [--hsa-lib /opt/rocm/lib/libhsa-runtime64.so.1] \
  [--op-timeout-sec 300] \
  [--out-dir <dir>] \
  [--preflight-only] \
  [--verify-rcp-sha256 <64-hex> --verify-rsq-sha256 <64-hex> \
   --verify-exp-sha256 <64-hex> --verify-log-sha256 <64-hex>]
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
        echo "[run-rdna-sweep] ERROR: ${label} must be 64 lowercase hex digits (got '${val}')" >&2
        exit 2
    fi
}

file_sha256() {
    local path="$1"
    if [ ! -f "$path" ]; then
        echo "[run-rdna-sweep] ERROR: file_sha256 target missing: ${path}" >&2
        return 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$path" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$path" | awk '{print $1}'
    else
        echo "[run-rdna-sweep] ERROR: neither sha256sum nor shasum found in PATH" >&2
        return 1
    fi
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --chip) require_arg "$#" "${2:-}"; CHIP="$2"; shift 2 ;;
            --sweep-bin) require_arg "$#" "${2:-}"; SWEEP_BIN="$2"; SWEEP_BIN_EXPLICIT=1; shift 2 ;;
            --hsa-lib) require_arg "$#" "${2:-}"; HSA_LIB="$2"; shift 2 ;;
            --build-bundle)
                require_arg "$#" "${2:-}"
                [ -z "$BUILD_BUNDLE_DIR" ] || { echo "[run-rdna-sweep] ERROR: duplicate --build-bundle" >&2; exit 2; }
                BUILD_BUNDLE_DIR="$2"
                shift 2
                ;;
            --prebuilt-dir)
                require_arg "$#" "${2:-}"
                [ -z "$PREBUILT_DIR" ] || { echo "[run-rdna-sweep] ERROR: duplicate --prebuilt-dir" >&2; exit 2; }
                PREBUILT_DIR="$2"
                shift 2
                ;;
            --out-dir) require_arg "$#" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
            --op-timeout-sec) require_arg "$#" "${2:-}"; OP_TIMEOUT_SEC="$2"; shift 2 ;;
            --preflight-only) PREFLIGHT_ONLY=1; shift ;;
            --verify-rcp-sha256) require_arg "$#" "${2:-}"; [ -z "$VERIFY_RCP_SHA" ] || exit 2; VERIFY_RCP_SHA="$2"; shift 2 ;;
            --verify-rsq-sha256) require_arg "$#" "${2:-}"; [ -z "$VERIFY_RSQ_SHA" ] || exit 2; VERIFY_RSQ_SHA="$2"; shift 2 ;;
            --verify-exp-sha256) require_arg "$#" "${2:-}"; [ -z "$VERIFY_EXP_SHA" ] || exit 2; VERIFY_EXP_SHA="$2"; shift 2 ;;
            --verify-log-sha256) require_arg "$#" "${2:-}"; [ -z "$VERIFY_LOG_SHA" ] || exit 2; VERIFY_LOG_SHA="$2"; shift 2 ;;
            *) usage ;;
        esac
    done

    if [ -n "$BUILD_BUNDLE_DIR" ] && [ -n "$PREBUILT_DIR" ]; then
        echo "[run-rdna-sweep] ERROR: --build-bundle and --prebuilt-dir are mutually exclusive" >&2
        exit 2
    fi
    if [ -n "$PREBUILT_DIR" ] && [ "$SWEEP_BIN_EXPLICIT" -eq 1 ]; then
        echo "[run-rdna-sweep] ERROR: --sweep-bin cannot be combined with --prebuilt-dir (prebuilt mode executes only the bundle-verified binary)" >&2
        exit 2
    fi
    if [ -z "$BUILD_BUNDLE_DIR" ] && [ -z "$PREBUILT_DIR" ]; then
        usage
    fi
    if [ -n "$BUILD_BUNDLE_DIR" ] && [ "$PREFLIGHT_ONLY" -eq 1 ]; then
        echo "[run-rdna-sweep] ERROR: --build-bundle cannot be combined with --preflight-only" >&2
        exit 2
    fi
    if ! [[ "$OP_TIMEOUT_SEC" =~ ^[1-9][0-9]*$ ]]; then
        echo "[run-rdna-sweep] ERROR: --op-timeout-sec must be a positive integer" >&2
        exit 2
    fi
    if [ -n "$HSA_LIB" ] && [[ "$HSA_LIB" != /* ]]; then
        echo "[run-rdna-sweep] ERROR: --hsa-lib must be an absolute path" >&2
        exit 2
    fi
    case "$CHIP" in
        gfx1151) ;;
        *)
            echo "[run-rdna-sweep] ERROR: unsupported chip '${CHIP}' (supported: gfx1151)" >&2
            exit 2
            ;;
    esac

    VERIFY_COUNT=0
    [ -n "$VERIFY_RCP_SHA" ] && VERIFY_COUNT=$((VERIFY_COUNT + 1))
    [ -n "$VERIFY_RSQ_SHA" ] && VERIFY_COUNT=$((VERIFY_COUNT + 1))
    [ -n "$VERIFY_EXP_SHA" ] && VERIFY_COUNT=$((VERIFY_COUNT + 1))
    [ -n "$VERIFY_LOG_SHA" ] && VERIFY_COUNT=$((VERIFY_COUNT + 1))
    if [ "$VERIFY_COUNT" -ne 0 ] && [ "$VERIFY_COUNT" -ne 4 ]; then
        echo "[run-rdna-sweep] ERROR: all four --verify-{rcp,rsq,exp,log}-sha256 flags must be supplied together" >&2
        exit 2
    fi
    if [ "$VERIFY_COUNT" -eq 4 ]; then
        if [ -n "$BUILD_BUNDLE_DIR" ]; then
            echo "[run-rdna-sweep] ERROR: --verify-*-sha256 cannot be combined with --build-bundle" >&2
            exit 2
        fi
        validate_sha64 "--verify-rcp-sha256" "$VERIFY_RCP_SHA"
        validate_sha64 "--verify-rsq-sha256" "$VERIFY_RSQ_SHA"
        validate_sha64 "--verify-exp-sha256" "$VERIFY_EXP_SHA"
        validate_sha64 "--verify-log-sha256" "$VERIFY_LOG_SHA"
    fi

    RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"
    SCRIPT_SHA256="$(file_sha256 "$SCRIPT_PATH")"
    if [ -n "$PREBUILT_DIR" ]; then
        if [ ! -d "$PREBUILT_DIR" ]; then
            echo "[run-rdna-sweep] ERROR: --prebuilt-dir is not a directory: ${PREBUILT_DIR}" >&2
            exit 1
        fi
        PREBUILT_DIR="$(cd "$PREBUILT_DIR" && pwd)"
        SWEEP_BIN="${PREBUILT_DIR}/bin/qs-rdna-transcendental-sweep"
        if [ -z "$OUT_DIR" ]; then
            OUT_DIR="${PREBUILT_DIR}/results/${RUN_TS}-${CHIP}"
        fi
        HSACO_DIR="${PREBUILT_DIR}/hsacos"
        PREFLIGHT_FILE="${OUT_DIR}/preflight.txt"
        SUMMARY_LOG="${OUT_DIR}/summary.log"
    fi
}

resolve_hsa_lib() {
    if [ -n "$HSA_LIB" ]; then
        [ -r "$HSA_LIB" ] && { printf '%s\n' "$HSA_LIB"; return 0; }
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

build_bundle() {
    LLVM_VERIFY_LINE="$(bash "${ROOT_DIR}/scripts/ci/fetch-pinned.sh" --verify llvm-aot-toolchain)"
    IFS=$'\t' read -r _ CLANG_C LLD_BIN _ CLANG_VER <<< "$LLVM_VERIFY_LINE"
    if [ -z "${CLANG_C:-}" ] || [ -z "${LLD_BIN:-}" ] || [ -z "${CLANG_VER:-}" ]; then
        echo "[run-rdna-sweep] ERROR: fetch-pinned.sh --verify llvm-aot-toolchain returned malformed output" >&2
        exit 1
    fi
    if [ ! -x "$CLANG_C" ] || [ ! -x "$LLD_BIN" ]; then
        echo "[run-rdna-sweep] ERROR: pinned clang/ld.lld missing" >&2
        exit 1
    fi
    if [ ! -f "$SWEEP_BIN" ] || [ ! -r "$SWEEP_BIN" ]; then
        echo "[run-rdna-sweep] ERROR: --sweep-bin missing or unreadable: ${SWEEP_BIN}" >&2
        exit 1
    fi

    mkdir -p "${BUILD_BUNDLE_DIR}/bin" "${BUILD_BUNDLE_DIR}/hsacos"
    local abs_bundle
    abs_bundle="$(cd "$BUILD_BUNDLE_DIR" && pwd)"

    local op src obj hsaco
    for op in "${OPS[@]}"; do
        src="${ROOT_DIR}/tools/rdna_transcendental_sweep/${CHIP}/sweep_${op}_f32.s"
        if [ ! -r "$src" ]; then
            echo "[run-rdna-sweep] ERROR: missing sweep kernel source: ${src}" >&2
            exit 1
        fi
        obj="${abs_bundle}/hsacos/sweep_${op}_f32.o"
        hsaco="${abs_bundle}/hsacos/sweep_${op}_f32.hsaco"
        "$CLANG_C" --target=amdgcn-amd-amdhsa -mcpu="$CHIP" -mcode-object-version=6 -c -o "$obj" -- "$src"
        "$LLD_BIN" -shared "$obj" -o "$hsaco"
    done

    cp "$SWEEP_BIN" "${abs_bundle}/bin/qs-rdna-transcendental-sweep"
    chmod 0755 "${abs_bundle}/bin/qs-rdna-transcendental-sweep"
    cp "$SCRIPT_PATH" "${abs_bundle}/run-rdna-transcendental-sweep.sh"
    chmod 0755 "${abs_bundle}/run-rdna-transcendental-sweep.sh"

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
        echo "sweep_bin_sha256=$(file_sha256 "${abs_bundle}/bin/qs-rdna-transcendental-sweep")"
        for op in "${OPS[@]}"; do
            echo "sweep_${op}_hsaco_sha256=$(file_sha256 "${abs_bundle}/hsacos/sweep_${op}_f32.hsaco")"
        done
        echo "bundle_manifest_sha256=$(file_sha256 "$manifest")"
    } > "${abs_bundle}/bundle-meta.txt"

    echo "[run-rdna-sweep] bundle=READY chip=${CHIP} clang_version=${CLANG_VER} bundle_dir=${abs_bundle} manifest_sha256=$(file_sha256 "$manifest")"
}

verify_prebuilt_bundle() {
    local manifest="${PREBUILT_DIR}/bundle.sha256"
    if [ ! -r "$manifest" ]; then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: missing bundle manifest: ${manifest}" >&2
        exit 1
    fi
    if ! command -v sha256sum >/dev/null 2>&1; then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: sha256sum not found" >&2
        exit 1
    fi
    local rel
    for rel in "${REQUIRED_BUNDLE_FILES[@]}"; do
        if [ ! -r "${PREBUILT_DIR}/${rel}" ]; then
            echo "[run-rdna-sweep] PREFLIGHT FAIL: missing bundle file: ${PREBUILT_DIR}/${rel}" >&2
            exit 1
        fi
        if ! grep -Fqx -e "$(file_sha256 "${PREBUILT_DIR}/${rel}")  ${rel}" "$manifest"; then
            echo "[run-rdna-sweep] PREFLIGHT FAIL: bundle.sha256 missing or mismatched entry for '${rel}'" >&2
            exit 1
        fi
    done
    if ! (cd "$PREBUILT_DIR" && sha256sum -c --quiet bundle.sha256); then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: bundle.sha256 verification failed" >&2
        exit 1
    fi
    BUNDLE_MANIFEST_SHA256="$(file_sha256 "$manifest")"
    PREBUILT_SWEEP_BIN_SHA256="$(file_sha256 "${PREBUILT_DIR}/bin/qs-rdna-transcendental-sweep")"
}

preflight_check() {
    local host_os
    host_os="$(uname -s)"
    if [ "$host_os" != "Linux" ]; then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: direct ROCr HSA requires Linux (got ${host_os})" >&2
        exit 3
    fi
    if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: /dev/kfd not readable/writable" >&2
        exit 3
    fi
    if ! RESOLVED_HSA_LIB="$(resolve_hsa_lib)"; then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: libhsa-runtime64.so not found" >&2
        exit 3
    fi
    if ! command -v timeout >/dev/null 2>&1; then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: timeout utility not found" >&2
        exit 1
    fi
    verify_prebuilt_bundle
    if [ ! -x "$SWEEP_BIN" ]; then
        echo "[run-rdna-sweep] PREFLIGHT FAIL: sweep binary not executable: ${SWEEP_BIN}" >&2
        exit 1
    fi

    mkdir -p "$OUT_DIR"
    OUT_DIR="$(cd "$OUT_DIR" && pwd)"
    PREFLIGHT_FILE="${OUT_DIR}/preflight.txt"
    SUMMARY_LOG="${OUT_DIR}/summary.log"
    {
        echo "status=PASS"
        echo "mode=$([ "$VERIFY_COUNT" -eq 4 ] && echo verify || echo capture)"
        echo "timestamp_utc=${RUN_TS}"
        echo "chip=${CHIP}"
        echo "kernel_release=$(uname -r)"
        echo "hsa_lib=${RESOLVED_HSA_LIB}"
        echo "loader=direct_rocr_hsa_no_hip"
        echo "sweep_bin=${SWEEP_BIN}"
        echo "script_sha256=${SCRIPT_SHA256}"
        echo "prebuilt_dir=${PREBUILT_DIR}"
        echo "bundle_manifest_sha256=${BUNDLE_MANIFEST_SHA256}"
        echo "sweep_bin_sha256=${PREBUILT_SWEEP_BIN_SHA256}"
        for op in "${OPS[@]}"; do
            echo "sweep_${op}_hsaco_sha256=$(file_sha256 "${HSACO_DIR}/sweep_${op}_f32.hsaco")"
        done
        echo "op_timeout_sec=${OP_TIMEOUT_SEC}"
    } > "$PREFLIGHT_FILE"
    echo "[run-rdna-sweep] preflight=PASS mode=$([ "$VERIFY_COUNT" -eq 4 ] && echo verify || echo capture) chip=${CHIP} hsa_lib=${RESOLVED_HSA_LIB} out_dir=${OUT_DIR}"
}

verify_sha_for_op() {
    case "$1" in
        rcp) printf '%s\n' "$VERIFY_RCP_SHA" ;;
        rsq) printf '%s\n' "$VERIFY_RSQ_SHA" ;;
        exp) printf '%s\n' "$VERIFY_EXP_SHA" ;;
        log) printf '%s\n' "$VERIFY_LOG_SHA" ;;
    esac
}

run_sweep_batch() {
    : > "$SUMMARY_LOG"
    local tables_sha="${OUT_DIR}/tables.sha256"
    : > "$tables_sha"

    local op hsaco hsaco_sha klog rc reason out_bin vsha
    for op in "${OPS[@]}"; do
        hsaco="${HSACO_DIR}/sweep_${op}_f32.hsaco"
        hsaco_sha="$(file_sha256 "$hsaco")"
        klog="${OUT_DIR}/v_${op}_f32.log"
        rc=0

        if [ "$VERIFY_COUNT" -eq 4 ]; then
            vsha="$(verify_sha_for_op "$op")"
            set +e
            timeout --signal=TERM --kill-after=5s "${OP_TIMEOUT_SEC}s" \
                "$SWEEP_BIN" \
                --op "$op" \
                --chip "$CHIP" \
                --hsaco-fd 3 \
                --expected-hsaco-sha256 "$hsaco_sha" \
                --verify-sha256 "$vsha" \
                --hsa-lib "$RESOLVED_HSA_LIB" \
                3<"$hsaco" >"$klog" 2>&1
            rc=$?
            set -e
        else
            out_bin="v_${op}_f32.bin"
            set +e
            (
                cd "$OUT_DIR" &&
                timeout --signal=TERM --kill-after=5s "${OP_TIMEOUT_SEC}s" \
                    "$SWEEP_BIN" \
                    --op "$op" \
                    --chip "$CHIP" \
                    --hsaco-fd 3 \
                    --expected-hsaco-sha256 "$hsaco_sha" \
                    --out-table "$out_bin" \
                    --hsa-lib "$RESOLVED_HSA_LIB" \
                    3<"$hsaco" >"$klog" 2>&1
            )
            rc=$?
            set -e
        fi

        cat "$klog"
        cat "$klog" >> "$SUMMARY_LOG"
        if [ "$rc" -ne 0 ]; then
            reason="error"
            if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
                reason="timeout"
            fi
            printf '[run-rdna-sweep] FAIL op=%s reason=%s exit_code=%d log=%s\n' "$op" "$reason" "$rc" "$klog" | tee -a "$SUMMARY_LOG"
            printf '[run-rdna-sweep] batch_status=FAIL failed_op=%s exit_code=%d out_dir=%s\n' "$op" "$rc" "$OUT_DIR" | tee -a "$SUMMARY_LOG"
            exit "$rc"
        fi
        if [ "$VERIFY_COUNT" -eq 0 ]; then
            local out_path="${OUT_DIR}/v_${op}_f32.bin"
            if [ ! -f "$out_path" ] || [ ! -s "$out_path" ]; then
                printf '[run-rdna-sweep] FAIL op=%s reason=missing_or_empty_table path=%s log=%s\n' "$op" "$out_path" "$klog" | tee -a "$SUMMARY_LOG"
                printf '[run-rdna-sweep] batch_status=FAIL failed_op=%s exit_code=1 out_dir=%s\n' "$op" "$OUT_DIR" | tee -a "$SUMMARY_LOG"
                exit 1
            fi
            local tbl_sha=""
            if ! tbl_sha="$(file_sha256 "$out_path")" || ! [[ "$tbl_sha" =~ ^[0-9a-f]{64}$ ]]; then
                printf '[run-rdna-sweep] FAIL op=%s reason=table_hash_failed path=%s log=%s\n' "$op" "$out_path" "$klog" | tee -a "$SUMMARY_LOG"
                printf '[run-rdna-sweep] batch_status=FAIL failed_op=%s exit_code=1 out_dir=%s\n' "$op" "$OUT_DIR" | tee -a "$SUMMARY_LOG"
                exit 1
            fi
            printf '%s  v_%s_f32.bin\n' "$tbl_sha" "$op" >> "$tables_sha"
        fi
        printf '[run-rdna-sweep] PASS op=%s log=%s\n' "$op" "$klog" | tee -a "$SUMMARY_LOG"
    done
    printf '[run-rdna-sweep] batch_status=PASS ops=4 out_dir=%s\n' "$OUT_DIR" | tee -a "$SUMMARY_LOG"
}

main() {
    parse_args "$@"
    if [ -n "$BUILD_BUNDLE_DIR" ]; then
        build_bundle
        exit 0
    fi
    preflight_check
    if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
        echo "[run-rdna-sweep] --preflight-only requested; exiting before dispatch (receipt: ${PREFLIGHT_FILE})"
        exit 0
    fi
    run_sweep_batch
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
