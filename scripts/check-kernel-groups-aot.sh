#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Headless AOT compile checks for all .qk.hpp group kernels and fusion kernels/headers
# (compile-only; no precision or bit-exact claims — MLX rounding-order evidence comes from
# GPU bit-exact parity vs stock MLX, dispatch-plan comparison, and #274 build lint).
#
# Single owner of backend portability, Metal language standard, and runtime math modes:
# `qs-fusion-gen --device-msl` emits `manifest.tsv` beside the generated `.metal` units
# directly from each graph's declared `.impls` (`ALL_BACKENDS` vs `METAL_ONLY_BACKEND`),
# root kind (`MatmulCore` -> `metal4.0`, else `metal3.2`), and `contract.pipelineMathMode(order, group)`.
# Zero source-regex classification and zero hard-coded AOT math modes.
#
# Modes: --zig-cuda | --metal | default (Linux CI Clang + NVRTC + AMDGPU COv6 + LLVM IR).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "${ROOT_DIR}/scripts/ci/test-lib.sh"

MODE="clang"
FUSION_DIR=""
VALIDATOR_BIN=""
kernel_h_path=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --zig-cuda|--metal)
            MODE="${1#--}"
            shift
            ;;
        --fusion-dir)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "ERROR: --fusion-dir requires a directory argument" >&2
                exit 2
            fi
            FUSION_DIR="$2"
            shift 2
            ;;
        --fusion-dir=*)
            FUSION_DIR="${1#--fusion-dir=}"
            if [ -z "$FUSION_DIR" ]; then
                echo "ERROR: --fusion-dir requires a directory argument" >&2
                exit 2
            fi
            shift
            ;;
        --validator)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "ERROR: --validator requires a binary path argument" >&2
                exit 2
            fi
            VALIDATOR_BIN="$2"
            shift 2
            ;;
        --validator=*)
            VALIDATOR_BIN="${1#--validator=}"
            if [ -z "$VALIDATOR_BIN" ]; then
                echo "ERROR: --validator requires a binary path argument" >&2
                exit 2
            fi
            shift
            ;;
        --qs-kernel-h)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "ERROR: --qs-kernel-h requires a file path argument" >&2
                exit 2
            fi
            kernel_h_path="$2"
            shift 2
            ;;
        --qs-kernel-h=*)
            kernel_h_path="${1#--qs-kernel-h=}"
            if [ -z "$kernel_h_path" ]; then
                echo "ERROR: --qs-kernel-h requires a file path argument" >&2
                exit 2
            fi
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done

RAW_COMMON_INC_DIR="${ROOT_DIR}/packages/quickgroup-common/include"
FUSION_HDR_INC_DIR="${ROOT_DIR}/packages/quickgroup-fusion/kernels"
FORMATS_HDR_INC_DIR="${ROOT_DIR}/packages/quickgroup-formats/kernels"
# The group `nax_bf16` lies in packages/quickgroup-nax-bf16. The glob also matches the packages that only
# hold host code, where a kernel file is checked too.
GROUP_DIRS=("${ROOT_DIR}"/packages/quickgroup-*)
if [ ! -d "${GROUP_DIRS[0]}" ]; then
    echo "ERROR: no packages/quickgroup-* folder in ${ROOT_DIR}" >&2
    exit 1
fi
ZIG_BIN="${ZIG_BIN:-zig}"
CLANG_BIN="${CLANG_BIN:-clang++}"

KERNEL_SRCS=()
if [ "$#" -gt 0 ]; then
    for arg in "$@"; do
        KERNEL_SRCS+=("$arg")
    done
else
    while IFS= read -r kfile; do
        [ -n "$kfile" ] && KERNEL_SRCS+=("$kfile")
    done < <(find "${GROUP_DIRS[@]}" -type f -name '*.qk.hpp' | sort)
fi

if [ "${#KERNEL_SRCS[@]}" -eq 0 ]; then
    echo "ERROR: no .qk.hpp kernel sources found under packages/quickgroup-*/" >&2
    exit 1
fi

backends_has() {
    local list="$1"
    local needle="$2"
    case ",${list}," in
        *",${needle},"*) return 0 ;;
        *) return 1 ;;
    esac
}

validate_backends_list() {
    local list="$1"
    if [ -z "$list" ]; then
        return 1
    fi
    local old_ifs="$IFS"
    IFS=','
    for tok in $list; do
        case "$tok" in
            metal|cuda|hip|rdna4_hsa) ;;
            *)
                IFS="$old_ifs"
                return 1
                ;;
        esac
    done
    IFS="$old_ifs"
    return 0
}

validate_manifest_math_modes_list() {
    local list="$1"
    local backends="$2"
    if [ -z "$list" ]; then
        return 1
    fi
    case ",${list}," in
        *",,"*) return 1 ;;
    esac
    local seen=","
    local old_ifs="$IFS"
    IFS=','
    for tok in $list; do
        case "$tok" in
            fast|precise|mlx_safe|mlx_stock) ;;
            *)
                IFS="$old_ifs"
                return 1
                ;;
        esac
        case "$seen" in
            *",${tok},"*)
                IFS="$old_ifs"
                return 1
                ;;
        esac
        seen="${seen}${tok},"
        if { [ "$tok" = "mlx_safe" ] || [ "$tok" = "mlx_stock" ]; } && ! backends_has "$backends" metal; then
            IFS="$old_ifs"
            return 1
        fi
    done
    IFS="$old_ifs"
    return 0
}

validate_backends_tsv_row() {
    local rel_path="$1"
    local backends="$2"
    local math_modes="$3"
    local extra="$4"
    if [ -n "${extra:-}" ] || [ -z "${backends:-}" ] || [ -z "${math_modes:-}" ]; then
        echo "ERROR: malformed backends.tsv row (expected 3 tab-separated columns <rel_path><TAB><backends><TAB><math_mode>): ${rel_path}" >&2
        return 1
    fi
    if ! validate_backends_list "$backends"; then
        echo "ERROR: invalid backend token for ${rel_path}: '${backends}'" >&2
        return 1
    fi
    case ",${math_modes}," in
        *",,"*)
            echo "ERROR: invalid math_mode list for ${rel_path}: '${math_modes}'" >&2
            return 1
            ;;
    esac
    local seen=","
    local old_ifs="$IFS"
    local tok
    IFS=','
    for tok in $math_modes; do
        case "$tok" in
            fast|precise|mlx_safe|mlx_stock) ;;
            *)
                IFS="$old_ifs"
                echo "ERROR: invalid math_mode for ${rel_path}: '${tok}' (expected fast|precise|mlx_safe|mlx_stock)" >&2
                return 1
                ;;
        esac
        case "$seen" in
            *",${tok},"*)
                IFS="$old_ifs"
                echo "ERROR: duplicate math_mode for ${rel_path}: '${tok}'" >&2
                return 1
                ;;
        esac
        seen="${seen}${tok},"
        if { [ "$tok" = "mlx_safe" ] || [ "$tok" = "mlx_stock" ]; } && [ "$backends" != "metal" ]; then
            IFS="$old_ifs"
            echo "ERROR: math_mode=${tok} for ${rel_path} is Metal-only (got backends='${backends}')" >&2
            return 1
        fi
    done
    IFS="$old_ifs"
    return 0
}

# Single-owner per-unit `.unit` sidecar backend & math-mode declarations (`packages/quickgroup-<group>/kernels/**/*.unit`, #1424).
# Fail closed: any `.qk.hpp` with no declaration compiles on ALL backends in `precise` mode.
DECL_QK_PATHS=()
DECL_QK_BACKENDS=()
DECL_QK_MATH_MODES=()
while IFS= read -r ufile; do
    [ -n "$ufile" ] || continue
    full_qk="${ufile%.unit}"
    if [ ! -f "$full_qk" ]; then
        echo "ERROR: ${ufile} has no matching kernel unit file: ${full_qk}" >&2
        exit 1
    fi
    backends=""
    modes=""
    while IFS= read -r uline; do
        case "$uline" in
            ""|\#*) continue ;;
        esac
        key="${uline%%=*}"
        val="${uline#*=}"
        key="$(printf '%s' "$key" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
        val="$(printf '%s' "$val" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
        case "$key" in
            backends) backends="$val" ;;
            modes) modes="$val" ;;
        esac
    done < "$ufile"
    math_modes="$(printf '%s' "$modes" | sed 's/[[:space:]]*,[[:space:]]*/,/g; s/^[[:space:]]*//; s/[[:space:]]*$//')"
    rel_path="${full_qk#"${ROOT_DIR}/packages/quickgroup-"}"
    if ! validate_backends_tsv_row "$rel_path" "${backends:-}" "${math_modes:-}" ""; then
        echo "ERROR: failed to parse ${ufile}" >&2
        exit 1
    fi
    for prev in "${DECL_QK_PATHS[@]+"${DECL_QK_PATHS[@]}"}"; do
        if [ "$prev" = "$full_qk" ]; then
            echo "ERROR: duplicate declaration: ${full_qk}" >&2
            exit 1
        fi
    done
    DECL_QK_PATHS+=("$full_qk")
    DECL_QK_BACKENDS+=("$backends")
    DECL_QK_MATH_MODES+=("$math_modes")
done < <(find "${GROUP_DIRS[@]}" -path '*/kernels/*' -type f -name '*.unit' | sort)

lookup_qk_backends() {
    local target="$1"
    local i
    for i in "${!DECL_QK_PATHS[@]}"; do
        if [ "${DECL_QK_PATHS[$i]}" = "$target" ]; then
            printf '%s\n' "${DECL_QK_BACKENDS[$i]}"
            return 0
        fi
    done
    # Fail closed: undeclared `.qk.hpp` compiles on every backend.
    printf '%s\n' "metal,cuda,hip,rdna4_hsa"
}

lookup_qk_math_mode() {
    local target="$1"
    local i
    for i in "${!DECL_QK_PATHS[@]}"; do
        if [ "${DECL_QK_PATHS[$i]}" = "$target" ]; then
            printf '%s\n' "${DECL_QK_MATH_MODES[$i]}"
            return 0
        fi
    done
    # Fail closed: undeclared `.qk.hpp` compiles in strict `precise` mode.
    printf '%s\n' "precise"
}

KERNEL_BACKENDS=()
KERNEL_MATH_MODES=()
for KSRC in "${KERNEL_SRCS[@]}"; do
    KERNEL_BACKENDS+=("$(lookup_qk_backends "$KSRC")")
    KERNEL_MATH_MODES+=("$(lookup_qk_math_mode "$KSRC")")
done

# Single-owner FP contraction policy: `KernelBundle.math_mode` and `backends.tsv` own
# `QS_FP_CONTRACT_ON`; kernel sources must never `#define QS_FP_CONTRACT_ON`.
check_no_source_fp_contract_define() {
    local f="$1"
    if grep -Eq '^[[:space:]]*#[[:space:]]*define[[:space:]]+QS_FP_CONTRACT_ON([^A-Za-z0-9_]|$)' "$f"; then
        echo "[kg-aot] ERROR: forbidden '#define QS_FP_CONTRACT_ON' in kernel source ${f} (owned exclusively by math_mode / AOT manifest)" >&2
        return 1
    fi
    return 0
}

for KSRC in "${KERNEL_SRCS[@]}"; do
    check_no_source_fp_contract_define "$KSRC"
done
while IFS= read -r qkh_all; do
    [ -n "$qkh_all" ] || continue
    check_no_source_fp_contract_define "$qkh_all"
done < <(find "${GROUP_DIRS[@]}" -type f -name '*.qkh.hpp' | sort)

QKH_PATHS=()
QKH_BACKENDS=()
QKH_MSTDS=()
QKH_MATH_MODES=()
UNIT_PATHS=()
UNIT_BACKENDS=()
UNIT_MSTDS=()
UNIT_MATH_MODES=()

if [ -n "$FUSION_DIR" ] || [ -d "${ROOT_DIR}/packages/quickgroup-fusion" ]; then
    if [ -z "$FUSION_DIR" ]; then
        echo "ERROR: packages/quickgroup-fusion present; --fusion-dir containing manifest.tsv is required" >&2
        exit 1
    fi
    if [ ! -d "$FUSION_DIR" ]; then
        echo "ERROR: --fusion-dir does not exist: ${FUSION_DIR}" >&2
        exit 1
    fi
    MANIFEST_FILE="${FUSION_DIR}/manifest.tsv"
    if [ ! -r "$MANIFEST_FILE" ]; then
        echo "ERROR: fusion manifest missing or unreadable: ${MANIFEST_FILE}" >&2
        exit 1
    fi
    if [ ! -d "$FUSION_HDR_INC_DIR" ]; then
        echo "ERROR: packages/quickgroup-fusion/kernels directory missing" >&2
        exit 1
    fi

    line_no=0
    while IFS=$'\t' read -r kind rel_path graphs_col backends_col metal_std_col math_modes_col extra_col; do
        line_no=$((line_no + 1))
        if [ "$line_no" -eq 1 ]; then
            if [ "${kind}" != "kind" ] || [ "${rel_path}" != "path" ] || [ "${graphs_col}" != "graphs" ] || \
               [ "${backends_col}" != "backends" ] || [ "${metal_std_col}" != "metal_std" ] || \
               [ "${math_modes_col}" != "math_modes" ] || [ -n "${extra_col:-}" ]; then
                echo "ERROR: invalid manifest.tsv header in ${MANIFEST_FILE}" >&2
                exit 1
            fi
            continue
        fi
        if [ -z "$kind" ] && [ -z "$rel_path" ]; then
            continue
        fi
        if [ -n "${extra_col:-}" ] || [ -z "$rel_path" ] || [ -z "$graphs_col" ] || ! validate_backends_list "$backends_col"; then
            echo "ERROR: malformed manifest.tsv row ${line_no} in ${MANIFEST_FILE}" >&2
            exit 1
        fi
        case "$metal_std_col" in
            metal3.2|metal4.0) ;;
            *)
                echo "ERROR: invalid metal_std '${metal_std_col}' at manifest.tsv row ${line_no}" >&2
                exit 1
                ;;
        esac
        if ! validate_manifest_math_modes_list "${math_modes_col:-}" "$backends_col"; then
            echo "ERROR: invalid math_modes '${math_modes_col:-}' at manifest.tsv row ${line_no}" >&2
            exit 1
        fi
        case "$kind" in
            unit)
                full_unit="${FUSION_DIR}/${rel_path}"
                if [ ! -f "$full_unit" ]; then
                    echo "ERROR: manifest.tsv lists missing unit file: ${full_unit}" >&2
                    exit 1
                fi
                check_no_source_fp_contract_define "$full_unit"
                UNIT_PATHS+=("$full_unit")
                UNIT_BACKENDS+=("$backends_col")
                UNIT_MSTDS+=("$metal_std_col")
                UNIT_MATH_MODES+=("$math_modes_col")
                ;;
            header)
                case "$rel_path" in
                    *..*|/*)
                        echo "ERROR: unsafe manifest.tsv header path '${rel_path}' at row ${line_no}" >&2
                        exit 1
                        ;;
                    */*)
                        pkg_name="${rel_path%%/*}"
                        hdr_rel="${rel_path#*/}"
                        # The manifest writes the group name with '_', its folder has '-'.
                        if [ -z "$pkg_name" ] || [[ "$pkg_name" == *-* ]] || [ -z "$hdr_rel" ]; then
                            echo "ERROR: malformed multi-package header path '${rel_path}' at row ${line_no}" >&2
                            exit 1
                        fi
                        if [[ "$hdr_rel" == */* ]]; then
                            hdr_sub="${hdr_rel%%/*}"
                            hdr_base="${hdr_rel#*/}"
                            if [ -z "$hdr_base" ] || [[ "$hdr_base" == */* ]] || { [ "$hdr_sub" != "shared" ] && [ "$hdr_sub" != "bf16" ] && [ "$hdr_sub" != "int8" ]; }; then
                                echo "ERROR: malformed multi-package header path '${rel_path}' at row ${line_no}" >&2
                                exit 1
                            fi
                        fi
                        full_hdr="${ROOT_DIR}/packages/quickgroup-${pkg_name//_/-}/kernels/${hdr_rel}"
                        ;;
                    *)
                        full_hdr="${FUSION_HDR_INC_DIR}/${rel_path}"
                        ;;
                esac
                if [ ! -f "$full_hdr" ]; then
                    echo "ERROR: manifest.tsv lists missing header file: ${full_hdr}" >&2
                    exit 1
                fi
                check_no_source_fp_contract_define "$full_hdr"
                QKH_PATHS+=("$full_hdr")
                QKH_BACKENDS+=("$backends_col")
                QKH_MSTDS+=("$metal_std_col")
                QKH_MATH_MODES+=("$math_modes_col")
                ;;
            *)
                echo "ERROR: unknown manifest.tsv kind '${kind}' at row ${line_no}" >&2
                exit 1
                ;;
        esac
    done < "$MANIFEST_FILE"

    if [ "${#UNIT_PATHS[@]}" -eq 0 ]; then
        echo "ERROR: manifest.tsv contains zero generated unit entries: ${MANIFEST_FILE}" >&2
        exit 1
    fi
    if [ "${#QKH_PATHS[@]}" -eq 0 ]; then
        echo "ERROR: manifest.tsv contains zero .qkh.hpp header entries: ${MANIFEST_FILE}" >&2
        exit 1
    fi

    # Fail closed if any .metal file in --fusion-dir is missing from manifest.tsv.
    while IFS= read -r disk_unit; do
        [ -z "$disk_unit" ] && continue
        found=0
        for u in "${UNIT_PATHS[@]}"; do
            if [ "$u" = "$disk_unit" ]; then
                found=1
                break
            fi
        done
        if [ "$found" -eq 0 ]; then
            echo "ERROR: generated .metal unit missing from manifest.tsv: ${disk_unit}" >&2
            exit 1
        fi
    done < <(find "$FUSION_DIR" -maxdepth 1 -type f -name '*.metal' | sort)

    # Fail closed if any .qkh.hpp header on disk under packages/quickgroup-*/ is missing from manifest.tsv.
    while IFS= read -r disk_hdr; do
        [ -z "$disk_hdr" ] && continue
        found=0
        for h in "${QKH_PATHS[@]}"; do
            if [ "$h" = "$disk_hdr" ]; then
                found=1
                break
            fi
        done
        if [ "$found" -eq 0 ]; then
            echo "ERROR: .qkh.hpp header missing from manifest.tsv: ${disk_hdr}" >&2
            exit 1
        fi
    done < <(find "${GROUP_DIRS[@]}" -type f -name '*.qkh.hpp' | sort)
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/qs_kg_aot.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

# Resolve the single-owner flattened `qs_kernel.h` artifact (never read raw disk
# `packages/quickgroup-common/include/qs_kernel.h`, which carries `#include "qs_nonfinite.h"`).
if [ -n "$kernel_h_path" ]; then
    if [ ! -r "$kernel_h_path" ]; then
        echo "ERROR: --qs-kernel-h file missing or unreadable: ${kernel_h_path}" >&2
        exit 1
    fi
elif [ -n "$FUSION_DIR" ] && [ -r "${FUSION_DIR}/qs_kernel.h" ]; then
    kernel_h_path="${FUSION_DIR}/qs_kernel.h"
elif [ -r "${ROOT_DIR}/zig-out/include/qs_kernel.h" ]; then
    kernel_h_path="${ROOT_DIR}/zig-out/include/qs_kernel.h"
elif [ -f "${ROOT_DIR}/build.zig" ] && command -v "$ZIG_BIN" >/dev/null 2>&1; then
    (cd "$ROOT_DIR" && "$ZIG_BIN" build qs-kernel-h -Dprecompile-metal=false)
    kernel_h_path="${ROOT_DIR}/zig-out/include/qs_kernel.h"
else
    echo "ERROR: flattened qs_kernel.h artifact missing; pass --qs-kernel-h <path>, run qs-fusion-gen --device-msl, or run 'zig build qs-kernel-h'" >&2
    exit 1
fi
if grep -Fq '#include "qs_nonfinite.h"' "$kernel_h_path"; then
    echo "ERROR: qs_kernel.h artifact is unflattened (contains raw #include \"qs_nonfinite.h\"): ${kernel_h_path}" >&2
    exit 1
fi

INC_DIR="${TMP_DIR}/common_inc"
mkdir -p "$INC_DIR"
for aux in "${RAW_COMMON_INC_DIR}"/*; do
    [ -f "$aux" ] || continue
    aux_base="$(basename "$aux")"
    if [ "$aux_base" = "qs_kernel.h" ]; then
        continue
    fi
    cp "$aux" "${INC_DIR}/${aux_base}"
done
cp "$kernel_h_path" "${INC_DIR}/qs_kernel.h"
for i in "${!KERNEL_SRCS[@]}"; do
    if [ "$(dirname "${KERNEL_SRCS[i]}")" = "$RAW_COMMON_INC_DIR" ]; then
        KERNEL_SRCS[i]="${INC_DIR}/$(basename "${KERNEL_SRCS[i]}")"
    fi
done

make_qkh_wrapper() {
    local qsrc="$1"
    local out_file="$2"
    {
        echo '#include "qs_kernel.h"'
        if grep -Fq 'qs_rope_math.h' "$qsrc"; then
            echo '#include "qs_rope_math.h"'
        fi
        if grep -Fq 'qs_ops_abi.h' "$qsrc"; then
            echo '#include "qs_ops_abi.h"'
        fi
        cat "$qsrc"
        cat <<'EOF'
QS_KERNEL qs_aot_qkh_probe(QS_BUF_OUT(float, y, 0) QS_METAL_ATTRS) {
    y[0] = 0.0f;
}
EOF
    } > "$out_file"
}

expect_compile_error() {
    local label="$1"
    local expected_re="$2"
    shift 2
    local err_file="${TMP_DIR}/neg_err.log"
    if "$@" >/dev/null 2>"$err_file"; then
        echo "ERROR: ${label} unexpectedly compiled!" >&2
        exit 1
    fi
    if ! grep -Eq "$expected_re" "$err_file"; then
        echo "ERROR: ${label} failed with unexpected diagnostic (expected /${expected_re}/):" >&2
        cat "$err_file" >&2
        exit 1
    fi
}

run_nvrtc_check() {
    local ksrc="$1"
    local ktag="$2"
    local kmm="$3"
    local out_ptx="${TMP_DIR}/${ktag}_${kmm}_nvrtc_sm86.ptx"
    qs_run_python_block python3 - "$NVRTC_LIB" "$INC_DIR" "$FUSION_HDR_INC_DIR" "$ksrc" "$out_ptx" "$kmm" "$MATH_MODE_ARGS_TSV" <<'PY'
import ctypes, os, re, sys
lib_path, inc_dir, fusion_dir, src_path, out_path, mode, args_tsv = sys.argv[1:8]
inc_re = re.compile(r'^\s*#\s*include\s+"([^"]+)"\s*$')
def expand(path, depth=0):
    if depth > 16:
        raise SystemExit(f"include nesting too deep at {path}")
    cur_dir = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = inc_re.match(line)
            if m:
                rel = m.group(1)
                found = None
                for base in (cur_dir, inc_dir, fusion_dir):
                    cand = os.path.join(base, rel)
                    if os.path.isfile(cand):
                        found = cand
                        break
                if found is None:
                    raise SystemExit(f'missing #include "{rel}" from {path}')
                out.append(expand(found, depth + 1))
                out.append("\n")
            else:
                out.append(line)
    return "".join(out)
src = expand(src_path)
nvrtc_flags = None
for raw_line in open(args_tsv, "r", encoding="utf-8"):
    line = raw_line.strip()
    if not line or line.startswith("#"):
        continue
    cols = line.split("\t")
    if len(cols) >= 3 and cols[0] == "nvrtc" and cols[1] == mode:
        nvrtc_flags = [tok.encode() for tok in cols[2].split()]
        break
if nvrtc_flags is None:
    raise SystemExit(f"unsupported NVRTC math_mode: {mode}")
nvrtc = ctypes.CDLL(lib_path)
prog = ctypes.c_void_p()
rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"qs_kernel.cu", 0, None, None)
assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
raw_opts = [b"--gpu-architecture=compute_86"] + nvrtc_flags
opts = (ctypes.c_char_p * len(raw_opts))(*raw_opts)
rc = nvrtc.nvrtcCompileProgram(prog, len(raw_opts), opts)
if rc != 0:
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    buf = ctypes.create_string_buffer(log_sz.value)
    nvrtc.nvrtcGetProgramLog(prog, buf)
    raise SystemExit(f"nvrtcCompileProgram failed ({rc}):\n{buf.value.decode()}")
ptx_sz = ctypes.c_size_t()
nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
ptx = ctypes.create_string_buffer(ptx_sz.value)
nvrtc.nvrtcGetPTX(prog, ptx)
nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
open(out_path, "wb").write(ptx.raw.rstrip(b"\x00"))
PY
    test -s "$out_ptx"
    echo "[kg-aot] compiled target=nvrtc kernel=${ktag} math_mode=${kmm}"
}

BAD_CPP="${TMP_DIR}/bad_bf16.qk.hpp"
cat > "$BAD_CPP" <<'EOF'
#include "qs_kernel.h"
QS_KERNEL bad_bf16(QS_BUF_IN(qs_bf16, x, 0), QS_BUF_OUT(qs_bf16, y, 1) QS_METAL_ATTRS) {
    y[0] = x[0] * 2;
}
EOF

BAD_FAST_IN_PRECISE="${TMP_DIR}/bad_fast_precise.qk.hpp"
cat > "$BAD_FAST_IN_PRECISE" <<'EOF'
#define QS_FAST_MATH 1
#include "qs_kernel.h"
QS_KERNEL bad_fp(QS_BUF_OUT(float, y, 0) QS_METAL_ATTRS) { y[0] = 1.0f; }
EOF

# Negative portability fixture: a unit declared portable (ALL_BACKENDS) that calls metal::
# must fail CUDA/NVPTX compilation instead of being silently skipped by source regexes.
BAD_METAL_IN_PORTABLE="${TMP_DIR}/bad_metal_in_portable.qk.hpp"
cat > "$BAD_METAL_IN_PORTABLE" <<'EOF'
#include "qs_kernel.h"
QS_KERNEL bad_metal_portable(QS_BUF_IN(float, x, 0), QS_BUF_OUT(float, y, 1) QS_METAL_ATTRS) {
    y[0] = metal::exp(x[0]);
}
EOF

# Negative portability fixture: an undeclared `.qk.hpp` (which fails closed to ALL_BACKENDS)
# calling a freestanding-deleted transcendental (`qs_exp_f32`) must fail CUDA/NVPTX compile.
BAD_UNDECLARED_TRANSCENDENTAL="${TMP_DIR}/bad_undeclared_transcendental.qk.hpp"
cat > "$BAD_UNDECLARED_TRANSCENDENTAL" <<'EOF'
#include "qs_kernel.h"
QS_KERNEL bad_undeclared_exp(QS_BUF_IN(float, x, 0), QS_BUF_OUT(float, y, 1) QS_METAL_ATTRS) {
    y[0] = qs_exp_f32(x[0]);
}
EOF

BF16_ERR_RE="invalid operands to binary expression|no match for .operator\\*"
FAST_PRECISE_ERR_RE="QS_FAST_MATH is forbidden when QS_REQUIRE_PRECISE is set"
METAL_PORTABLE_ERR_RE="use of undeclared identifier 'metal'|'metal' is not a class, namespace, or enumeration"
DELETED_EXP_ERR_RE="call to deleted function 'qs_exp_f32'"

BAD_FP_CONTRACT_DEFINE="${TMP_DIR}/bad_fp_contract_define.qk.hpp"
cat > "$BAD_FP_CONTRACT_DEFINE" <<'EOF'
#define QS_FP_CONTRACT_ON 1
#include "qs_kernel.h"
EOF
if check_no_source_fp_contract_define "$BAD_FP_CONTRACT_DEFINE" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (forbidden #define QS_FP_CONTRACT_ON in source) unexpectedly passed!" >&2
    exit 1
fi
echo "[kg-aot] negative fixture PASS: forbidden #define QS_FP_CONTRACT_ON in kernel source rejected"

if validate_backends_tsv_row "kernels/a.qk.hpp" "metal" "" "" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (2-column backends.tsv row) unexpectedly passed!" >&2
    exit 1
fi
if validate_backends_tsv_row "kernels/a.qk.hpp" "metal" "bogus" "" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (invalid math_mode token) unexpectedly passed!" >&2
    exit 1
fi
if validate_backends_tsv_row "kernels/a.qk.hpp" "metal" "precise,bogus" "" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (invalid second math_mode token) unexpectedly passed!" >&2
    exit 1
fi
if validate_backends_tsv_row "kernels/a.qk.hpp" "metal" "precise,precise" "" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (duplicate math_mode token) unexpectedly passed!" >&2
    exit 1
fi
if validate_backends_tsv_row "kernels/a.qk.hpp" "metal" "precise," "" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (trailing comma math_mode list) unexpectedly passed!" >&2
    exit 1
fi
if validate_backends_tsv_row "kernels/a.qk.hpp" "metal,cuda" "mlx_safe" "" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (non-Metal mlx_safe) unexpectedly passed!" >&2
    exit 1
fi
if validate_backends_tsv_row "kernels/a.qk.hpp" "metal,cuda" "precise,mlx_stock" "" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (non-Metal second-token mlx_stock) unexpectedly passed!" >&2
    exit 1
fi
if ! validate_backends_tsv_row "kernels/a.qk.hpp" "metal" "precise,mlx_stock" "" || \
   ! validate_backends_tsv_row "kernels/a.metal" "metal" "mlx_stock,fast" "" || \
   ! validate_backends_tsv_row "kernels/a.qk.hpp" "metal,cuda" "precise,fast" ""; then
    echo "[kg-aot] ERROR: valid multi-mode unit declaration unexpectedly rejected!" >&2
    exit 1
fi
echo "[kg-aot] negative fixture PASS: malformed 2-column / invalid or duplicate math_mode / non-Metal mlx_safe|mlx_stock unit rows rejected"

if validate_manifest_math_modes_list "" "metal" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (empty manifest math_modes) unexpectedly passed!" >&2
    exit 1
fi
if validate_manifest_math_modes_list "bogus" "metal" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (invalid manifest math_mode token) unexpectedly passed!" >&2
    exit 1
fi
if validate_manifest_math_modes_list "fast,fast" "metal" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (duplicate manifest math_mode) unexpectedly passed!" >&2
    exit 1
fi
if validate_manifest_math_modes_list "mlx_safe" "cuda" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (non-Metal mlx_safe in manifest) unexpectedly passed!" >&2
    exit 1
fi
if validate_manifest_math_modes_list "relaxed" "metal" 2>/dev/null; then
    echo "[kg-aot] ERROR: negative fixture (deleted relaxed math_mode in manifest) unexpectedly passed!" >&2
    exit 1
fi
echo "[kg-aot] negative fixture PASS: malformed manifest.tsv math_modes (empty / invalid / duplicate / relaxed / non-Metal mlx_safe) rejected"

# Single-owner compiler flags read from `packages/quickgroup-common/math-mode-args.tsv`
# (byte-checked against `packages/quicksilver-core/backend/math_mode.zig` by `qs-test`, #520 MM-3).
MATH_MODE_ARGS_TSV="${ROOT_DIR}/packages/quickgroup-common/math-mode-args.tsv"
if [ ! -f "$MATH_MODE_ARGS_TSV" ]; then
    echo "[kg-aot] ERROR: missing single-owner math-mode args file: ${MATH_MODE_ARGS_TSV}" >&2
    exit 1
fi

lookup_math_mode_flags() {
    local want_target="$1"
    local want_mode="$2"
    local t m flags
    while IFS=$'\t' read -r t m flags; do
        case "$t" in
            ""|\#*) continue ;;
        esac
        if [ "$t" = "$want_target" ] && [ "$m" = "$want_mode" ]; then
            printf '%s' "$flags"
            return 0
        fi
    done < "$MATH_MODE_ARGS_TSV"
    return 1
}

metal_mm_flags_for_mode() {
    local mode="$1"
    local raw
    if ! raw="$(lookup_math_mode_flags "metal_cli" "$mode")" || [ -z "$raw" ]; then
        echo "[kg-aot] ERROR: unsupported Metal math_mode '${mode}'" >&2
        return 1
    fi
    # shellcheck disable=SC2206
    METAL_MM_FLAGS=($raw)
}

# Portable (CUDA / NVPTX / NVRTC) modes: strictly a superset of main's baseline (`precise`)
# unioned with every non-Metal-only runtime mode declared for the unit/header (`mlx_safe`
# and `mlx_stock` are Metal-only and map to `precise` on non-Metal).
resolve_non_metal_modes() {
    local mode_list="$1"
    local out="precise"
    local old_ifs="$IFS"
    IFS=','
    for mm in $mode_list; do
        if [ "$mm" = "mlx_safe" ] || [ "$mm" = "mlx_stock" ] || [ "$mm" = "precise" ]; then
            continue
        fi
        case ",${out}," in
            *",${mm},"*) ;;
            *) out="${out},${mm}" ;;
        esac
    done
    IFS="$old_ifs"
    printf '%s\n' "$out"
}

# AMDGPU modes: strictly a superset of main's baseline (`precise` + `fast` for Wave32/Wave64)
# unioned with every non-Metal-only runtime mode declared for the unit/header.
resolve_amdgpu_modes() {
    local mode_list="$1"
    local out="precise,fast"
    local old_ifs="$IFS"
    IFS=','
    for mm in $mode_list; do
        if [ "$mm" = "mlx_safe" ] || [ "$mm" = "mlx_stock" ] || [ "$mm" = "precise" ] || [ "$mm" = "fast" ]; then
            continue
        fi
        case ",${out}," in
            *",${mm},"*) ;;
            *) out="${out},${mm}" ;;
        esac
    done
    IFS="$old_ifs"
    printf '%s\n' "$out"
}

if [ "$(resolve_non_metal_modes "fast")" != "precise,fast" ] || \
   [ "$(resolve_non_metal_modes "fast,mlx_safe")" != "precise,fast" ] || \
   [ "$(resolve_non_metal_modes "fast,mlx_stock")" != "precise,fast" ] || \
   [ "$(resolve_non_metal_modes "mlx_safe")" != "precise" ] || \
   [ "$(resolve_non_metal_modes "mlx_stock")" != "precise" ] || \
   [ "$(resolve_non_metal_modes "precise")" != "precise" ] || \
   [ "$(resolve_amdgpu_modes "precise")" != "precise,fast" ] || \
   [ "$(resolve_amdgpu_modes "mlx_safe")" != "precise,fast" ] || \
   [ "$(resolve_amdgpu_modes "mlx_stock")" != "precise,fast" ] || \
   [ "$(resolve_amdgpu_modes "fast,mlx_safe")" != "precise,fast" ] || \
   [ "$(resolve_amdgpu_modes "fast,mlx_stock")" != "precise,fast" ]; then
    echo "[kg-aot] ERROR: non-Metal mode union self-check failed" >&2
    exit 1
fi

portable_clang_mm_flags_for_mode() {
    local mode="$1"
    local raw
    if ! raw="$(lookup_math_mode_flags "zig_nvptx" "$mode")" || [ -z "$raw" ]; then
        echo "[kg-aot] ERROR: unsupported portable math_mode '${mode}'" >&2
        return 1
    fi
    # shellcheck disable=SC2206
    PORTABLE_MM_FLAGS=($raw)
}

portable_clang_mm_flags_for_mode "precise"
PORTABLE_PRECISE_FLAGS=("${PORTABLE_MM_FLAGS[@]}")

run_metal_compile() {
    local mstd="$1"
    local kind="$2"
    local src="$3"
    local out="$4"
    shift 4
    "$VALIDATOR_BIN" metal-compile "$METAL_BIN" "$METAL_SDK" "-std=${mstd}" "$kind" "$src" "$out" -- "$@"
}

verify_metal_math_mode_probe() {
    local mstd="$1"
    local mm="$2"
    local tag="$3"
    shift 3
    local probe_file="${TMP_DIR}/${tag}_${mm}_mm_probe.metal"
    case "$mm" in
        fast)
            cat > "$probe_file" <<'EOF'
#include "qs_kernel.h"
#if !defined(QS_FAST_MATH) || (QS_FAST_MATH != 1)
#error "fast AOT compile must pass -DQS_FAST_MATH=1"
#endif
#if defined(QS_REQUIRE_PRECISE) || defined(QS_FP_CONTRACT_ON)
#error "fast AOT compile must not define QS_REQUIRE_PRECISE or QS_FP_CONTRACT_ON"
#endif
QS_KERNEL qs_mm_probe(QS_BUF_OUT(float, o, 0) QS_METAL_ATTRS) { o[0] = 1.0f; }
EOF
            ;;
        mlx_safe)
            cat > "$probe_file" <<'EOF'
#include "qs_kernel.h"
#if !defined(QS_REQUIRE_PRECISE) || (QS_REQUIRE_PRECISE != 1) || !defined(QS_FP_CONTRACT_ON) || (QS_FP_CONTRACT_ON != 1)
#error "mlx_safe AOT compile must pass -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1"
#endif
#if defined(QS_FAST_MATH)
#error "mlx_safe AOT compile must not define QS_FAST_MATH"
#endif
QS_KERNEL qs_mm_probe(QS_BUF_OUT(float, o, 0) QS_METAL_ATTRS) { o[0] = 1.0f; }
EOF
            ;;
        mlx_stock)
            cat > "$probe_file" <<'EOF'
#include "qs_kernel.h"
#if !defined(QS_REQUIRE_PRECISE) || (QS_REQUIRE_PRECISE != 1) || !defined(QS_FP_CONTRACT_ON) || (QS_FP_CONTRACT_ON != 1)
#error "mlx_stock AOT compile must pass -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1"
#endif
#if defined(QS_FAST_MATH)
#error "mlx_stock AOT compile must not define QS_FAST_MATH"
#endif
QS_KERNEL qs_mm_probe(QS_BUF_OUT(float, o, 0) QS_METAL_ATTRS) { o[0] = 1.0f; }
EOF
            ;;
        precise)
            cat > "$probe_file" <<'EOF'
#include "qs_kernel.h"
#if !defined(QS_REQUIRE_PRECISE) || (QS_REQUIRE_PRECISE != 1)
#error "precise AOT compile must pass -DQS_REQUIRE_PRECISE=1"
#endif
#if defined(QS_FAST_MATH) || defined(QS_FP_CONTRACT_ON)
#error "precise AOT compile must not define QS_FAST_MATH or QS_FP_CONTRACT_ON"
#endif
QS_KERNEL qs_mm_probe(QS_BUF_OUT(float, o, 0) QS_METAL_ATTRS) { o[0] = 1.0f; }
EOF
            ;;
        *)
            echo "[kg-aot] ERROR: unsupported Metal probe math_mode '${mm}'" >&2
            return 1
            ;;
    esac
    metal_mm_flags_for_mode "$mm"
    run_metal_compile "$mstd" air "$probe_file" "${TMP_DIR}/${tag}_${mm}_mm_probe.air" "${METAL_MM_FLAGS[@]}" "$@"
}

# #636 Option A AIR gate: keep `qs_native_bf16` for storage and buffer types only; refuse
# LLVM AIR `fadd`/`fsub`/`fmul`/`fdiv`/`frem`/`fneg` and fused `fma`/`fmuladd` calls on
# scalar `bfloat` or vector `<N x bfloat>` in kernel-group `.qk.hpp` units, except the
# explicit allowlist of intentional MLX-parity bf16 kernels.
check_metal_no_raw_bf16_arith_air() {
    local ll_file="$1"
    local unit_name="$2"
    local label="$3"
    qs_run_python_block python3 - "$ll_file" "$unit_name" "$label" <<'PY'
import re, sys

ll_path, unit_name, label = sys.argv[1], sys.argv[2], sys.argv[3]
ir = open(ll_path, "r", encoding="utf-8", errors="ignore").read()
RAW_BF16_RE = re.compile(
    r"(?:\b(?:fadd|fsub|fmul|fdiv|frem|fneg)\b|@(?:llvm|air)\.(?:fast_)?(?:fmuladd|fma)\.[A-Za-z0-9_$.]*)"
    r"[^\n]*(?:\bbfloat\b|<\s*\d+\s*x\s*bfloat\s*>)"
)
ALLOW = {
    # Intentional MLX-parity bf16 activation, residual-add, elementwise, and RMSNorm kernels.
    "qs_ops_layout.qk.hpp": frozenset({
        "qs_elemwise_bf16",
        "qs_elemwise_bf16_v8",
        "qs_elemwise_bcast_bf16",
        "qs_elemwise_gate_mul_bf16",
        "qs_elemwise_gate_mul_bf16_v8",
        "qs_elemwise_bcast_gate_mul_bf16",
        "qs_sigmoid_bf16",
        "qs_sigmoid_mlx_bf16",
    }),
    "ops_rms_norm_mlx_bf16_metal.metal": frozenset({
        "qs_fus__ops_rms_norm_mlx_bf16",
    }),
}
allowed = ALLOW.get(unit_name, frozenset())
defs = list(re.finditer(r"define\b[^\n]*@([A-Za-z0-9_$.]+)\b.*?\n\}\n", ir, re.S))
if not defs:
    hits = [
        l.strip() for l in ir.splitlines()
        if not l.lstrip().startswith("declare ") and RAW_BF16_RE.search(l)
    ]
    if hits:
        sys.exit(f"[kg-aot] FAIL #636 raw bfloat arithmetic in {label}: {hits[0]}")
else:
    errors = []
    seen_allowed_hits = set()
    for m in defs:
        fn = m.group(1)
        hits = [l.strip() for l in m.group(0).splitlines() if RAW_BF16_RE.search(l)]
        if not hits:
            continue
        if fn in allowed:
            seen_allowed_hits.add(fn)
            continue
        errors.append(f"@{fn}: {hits[0]}")

    for fn in sorted(allowed - seen_allowed_hits):
        errors.append(f"stale #636 allowlist entry @{fn} emitted 0 raw bfloat arithmetic ops")

    if errors:
        for e in errors:
            print(f"[kg-aot] FAIL #636 raw bfloat arithmetic in {label} ({e})", file=sys.stderr)
        sys.exit(1)
PY
}

if [ "$MODE" = "metal" ]; then
    FETCH_PINNED="${ROOT_DIR}/scripts/ci/fetch-pinned.sh"
    VALIDATOR_BIN="${VALIDATOR_BIN:-${ROOT_DIR}/zig-out/bin/qs-kg-validate}"
    if [ ! -f "$VALIDATOR_BIN" ] || [ ! -x "$VALIDATOR_BIN" ]; then
        echo "[kg-aot] ERROR: single-owner record parser '${VALIDATOR_BIN}' is missing (run 'zig build qs-kg-validate' or pass --validator)" >&2
        exit 1
    fi
    VERIFY_RAW_FILE="${TMP_DIR}/fetch_pinned_verify.out"
    bash "$FETCH_PINNED" --verify metal-toolchain > "$VERIFY_RAW_FILE"
    PARSED_VERIFY="$("$VALIDATOR_BIN" parse-verify < "$VERIFY_RAW_FILE")"
    METAL_BIN=""
    METALLIB_BIN=""
    METAL_FULL_VER=""
    METAL_DEV_DIR=""
    while IFS= read -r kv_line; do
        case "$kv_line" in
            metal_bin=*) METAL_BIN="${kv_line#metal_bin=}" ;;
            metallib_bin=*) METALLIB_BIN="${kv_line#metallib_bin=}" ;;
            full_ver=*) METAL_FULL_VER="${kv_line#full_ver=}" ;;
            developer_dir=*) METAL_DEV_DIR="${kv_line#developer_dir=}" ;;
            admitted_ver=*|installed_dir=*) ;;
            *)
                echo "[kg-aot] ERROR: unexpected output from qs-kg-validate parse-verify: ${kv_line}" >&2
                exit 1
                ;;
        esac
    done <<< "$PARSED_VERIFY"
    if [ -z "$METAL_BIN" ] || [ -z "$METALLIB_BIN" ] || [ -z "$METAL_FULL_VER" ] || [ -z "$METAL_DEV_DIR" ]; then
        echo "[kg-aot] ERROR: qs-kg-validate parse-verify returned incomplete named fields" >&2
        exit 1
    fi
    METAL_SDK="$("$VALIDATOR_BIN" metal-sdk "$METAL_DEV_DIR")"
    if [ -z "$METAL_SDK" ]; then
        echo "[kg-aot] ERROR: qs-kg-validate metal-sdk returned empty SDK path" >&2
        exit 1
    fi
    echo "[kg-aot] Metal toolchain verified: ${METAL_FULL_VER} (${METAL_BIN}, sdk=${METAL_SDK})"
    METAL_QK_COUNT=0
    for i in "${!KERNEL_SRCS[@]}"; do
        KSRC="${KERNEL_SRCS[$i]}"
        KBE="${KERNEL_BACKENDS[$i]}"
        KMMS="${KERNEL_MATH_MODES[$i]}"
        KDIR="$(dirname "$KSRC")"
        KTAG="k$((i + 1))_$(basename "$KSRC" .qk.hpp)"
        if ! backends_has "$KBE" metal; then
            echo "[kg-aot] manifest backends=${KBE} kernel=${KTAG} (no metal target)"
            continue
        fi
        MSL_FILE="${TMP_DIR}/${KTAG}.metal"
        cp "$KSRC" "$MSL_FILE"
        OLD_IFS="$IFS"
        IFS=','
        for KMM in $KMMS; do
            IFS="$OLD_IFS"
            AIR_FILE="${TMP_DIR}/${KTAG}_${KMM}.air"
            LIB_FILE="${TMP_DIR}/${KTAG}_${KMM}.metallib"
            metal_mm_flags_for_mode "$KMM"
            run_metal_compile "metal3.2" air "$MSL_FILE" "$AIR_FILE" "${METAL_MM_FLAGS[@]}" -I"$INC_DIR" -I"$KDIR"
            "$METALLIB_BIN" "$AIR_FILE" -o "$LIB_FILE"
            test -s "$LIB_FILE"
            # Prove the declared math_mode actually reached the Metal compile for this unit.
            verify_metal_math_mode_probe "metal3.2" "$KMM" "$KTAG" -I"$INC_DIR" -I"$KDIR"
            # #636 Option A AIR opcode gate: emit LLVM AIR and refuse raw scalar/vector bfloat
            # arithmetic (`fadd`/`fsub`/`fmul`/`fdiv`/`frem`/`fneg` and `fma`/`fmuladd` on
            # `bfloat` or `<N x bfloat>`) outside the explicit MLX-parity bf16 allowlist.
            LL_FILE="${TMP_DIR}/${KTAG}_${KMM}.ll"
            metal_mm_flags_for_mode "$KMM"
            run_metal_compile "metal3.2" ll "$MSL_FILE" "$LL_FILE" "${METAL_MM_FLAGS[@]}" -I"$INC_DIR" -I"$KDIR"
            check_metal_no_raw_bf16_arith_air "$LL_FILE" "$(basename "$KSRC")" "${KTAG}:${KMM}"
            echo "[kg-aot] compiled target=metal std=metal3.2 kernel=${KTAG} math_mode=${KMM} (verified)"
        done
        IFS="$OLD_IFS"
        METAL_QK_COUNT=$((METAL_QK_COUNT + 1))
    done

    METAL_QKH_COUNT=0
    PROBED_QKH_MODES=","
    for i in "${!QKH_PATHS[@]}"; do
        QSRC="${QKH_PATHS[$i]}"
        QBE="${QKH_BACKENDS[$i]}"
        MSTD="${QKH_MSTDS[$i]}"
        QMMS="${QKH_MATH_MODES[$i]}"
        QTAG="qkh$((i + 1))_$(basename "$QSRC" .qkh.hpp)"
        if ! backends_has "$QBE" metal; then
            continue
        fi
        MSL_FILE="${TMP_DIR}/${QTAG}.metal"
        QDIR="$(dirname "$QSRC")"
        make_qkh_wrapper "$QSRC" "$MSL_FILE"
        OLD_IFS="$IFS"
        IFS=','
        for QMM in $QMMS; do
            IFS="$OLD_IFS"
            AIR_FILE="${TMP_DIR}/${QTAG}_${QMM}.air"
            LIB_FILE="${TMP_DIR}/${QTAG}_${QMM}.metallib"
            metal_mm_flags_for_mode "$QMM"
            run_metal_compile "$MSTD" air "$MSL_FILE" "$AIR_FILE" "${METAL_MM_FLAGS[@]}" -I"$INC_DIR" -I"$FUSION_HDR_INC_DIR" -I"$QDIR"
            "$METALLIB_BIN" "$AIR_FILE" -o "$LIB_FILE"
            test -s "$LIB_FILE"
            case "$PROBED_QKH_MODES" in
                *",${MSTD}:${QMM},"*) ;;
                *)
                    verify_metal_math_mode_probe "$MSTD" "$QMM" "${QTAG}" -I"$INC_DIR"
                    PROBED_QKH_MODES="${PROBED_QKH_MODES}${MSTD}:${QMM},"
                    ;;
            esac
            echo "[kg-aot] compiled target=metal std=${MSTD} qkh=${QTAG} math_mode=${QMM} (verified)"
        done
        IFS="$OLD_IFS"
        METAL_QKH_COUNT=$((METAL_QKH_COUNT + 1))
    done

    METAL_UNIT_COUNT=0
    PROBED_FUSION_MODES=","
    for i in "${!UNIT_PATHS[@]}"; do
        FSRC="${UNIT_PATHS[$i]}"
        FBE="${UNIT_BACKENDS[$i]}"
        MSTD="${UNIT_MSTDS[$i]}"
        FMMS="${UNIT_MATH_MODES[$i]}"
        FTAG="fus$((i + 1))_$(basename "$FSRC" .metal)"
        if ! backends_has "$FBE" metal; then
            continue
        fi
        OLD_IFS="$IFS"
        IFS=','
        for FMM in $FMMS; do
            IFS="$OLD_IFS"
            AIR_FILE="${TMP_DIR}/${FTAG}_${FMM}.air"
            LIB_FILE="${TMP_DIR}/${FTAG}_${FMM}.metallib"
            metal_mm_flags_for_mode "$FMM"
            run_metal_compile "$MSTD" air "$FSRC" "$AIR_FILE" "${METAL_MM_FLAGS[@]}" -I"$INC_DIR"
            "$METALLIB_BIN" "$AIR_FILE" -o "$LIB_FILE"
            test -s "$LIB_FILE"
            # #636 raw-bf16 AIR gate + #1190 bf16 NaN canonicalization AIR gate for converted KGDAG ops_* and nax units.
            FBASE="$(basename "$FSRC")"
            case "$FBASE" in
                ops_*_metal.metal|nax_bf16_gemm_*_nax_metal.metal|nax_q4_g64_*_nax*_metal.metal)
                    FLL_FILE="${TMP_DIR}/${FTAG}_${FMM}.ll"
                    metal_mm_flags_for_mode "$FMM"
                    run_metal_compile "$MSTD" ll "$FSRC" "$FLL_FILE" "${METAL_MM_FLAGS[@]}" -I"$INC_DIR"
                    check_metal_no_raw_bf16_arith_air "$FLL_FILE" "$FBASE" "${FTAG}:${FMM}"
                    case "$FBASE" in
                        ops_reduce_axis_small_minmax_bf16_metal.metal|ops_reduce_axis_minmax_bf16_metal.metal)
                            qs_run_python_block python3 - "$FLL_FILE" "$FBASE" <<'PY'
import re, sys
ir = open(sys.argv[1], "r", encoding="utf-8").read()
src = sys.argv[2]
defs = {}
for m in re.finditer(r"define\b[^\n]*@([A-Za-z0-9_$.]+)\b.*?\n\}\n", ir, re.S):
    defs[m.group(1)] = m.group(0)

def collect_ir(root):
    if root not in defs:
        return None
    seen, stack, out = set(), [root], []
    while stack:
        fn = stack.pop()
        if fn in seen or fn not in defs:
            continue
        seen.add(fn)
        body = defs[fn]
        out.append(body)
        for callee in re.findall(r"@([A-Za-z0-9_$.]+)\s*\(", body):
            if callee in defs and callee not in seen:
                stack.append(callee)
    return "\n".join(out)

rules = {
    "ops_reduce_axis_small_minmax_bf16_metal.metal": ("qs_fus__ops_reduce_axis_small_minmax_bf16", {"qnan": 2, "max_fp": 0}),
    "ops_reduce_axis_minmax_bf16_metal.metal": ("qs_fus__ops_reduce_axis_minmax_bf16", {"qnan": 2, "max_fp": 0}),
}
name, req = rules[src]
body = collect_ir(name)
if body is None:
    sys.exit(f"[kg-aot] FAIL #1190 AIR check: missing @{name} in {src}")
lines = body.splitlines()
qnan_hits = sum(1 for l in lines if ("0xR7FC0" in l or "32704" in l))
fp_hits = sum(1 for l in lines if ("fptrunc" in l and "to bfloat" in l))
if qnan_hits < req["qnan"] or fp_hits > req["max_fp"]:
    sys.exit(
        f"[kg-aot] FAIL #1190 AIR check @{name}: 0x7FC0_refs={qnan_hits}, "
        f"fptrunc_to_bfloat={fp_hits}, req={req}"
    )
print(
    f"[kg-aot] verified #1190 bf16 NaN AIR @{name} "
    f"(0x7FC0_refs={qnan_hits}, fptrunc_to_bfloat={fp_hits})"
)
PY
                            ;;
                    esac
                    ;;
            esac
            case "$PROBED_FUSION_MODES" in
                *",${MSTD}:${FMM},"*) ;;
                *)
                    verify_metal_math_mode_probe "$MSTD" "$FMM" "${FTAG}" -I"$INC_DIR"
                    PROBED_FUSION_MODES="${PROBED_FUSION_MODES}${MSTD}:${FMM},"
                    ;;
            esac
            echo "[kg-aot] compiled target=metal std=${MSTD} fusion=${FTAG} math_mode=${FMM} (verified)"
        done
        IFS="$OLD_IFS"
        METAL_UNIT_COUNT=$((METAL_UNIT_COUNT + 1))
    done

    cp "$BAD_CPP" "${TMP_DIR}/bad_bf16.metal"
    expect_compile_error "Metal opaque qs_bf16" "$BF16_ERR_RE" \
        run_metal_compile "metal3.2" air "${TMP_DIR}/bad_bf16.metal" "${TMP_DIR}/bad.air" -I"$INC_DIR"

    # #636 negative fixtures: raw scalar `bfloat` and vector `<4 x bfloat>` arithmetic on
    # `qs_native_bf16` compiles under Metal, so the AIR opcode gate MUST reject both.
    BAD_NBF16_SCALAR="${TMP_DIR}/bad_native_bf16_scalar.metal"
    cat > "$BAD_NBF16_SCALAR" <<'EOF'
#include "qs_kernel.h"
QS_KERNEL bad_native_bf16_scalar(
    QS_BUF_IN(qs_native_bf16, a, 0),
    QS_BUF_IN(qs_native_bf16, b, 1),
    QS_BUF_OUT(qs_native_bf16, out, 2) QS_METAL_ATTRS) {
    out[0] = a[0] + b[0];
}
EOF
    BAD_NBF16_SCALAR_LL="${TMP_DIR}/bad_native_bf16_scalar.ll"
    run_metal_compile "metal3.2" ll "$BAD_NBF16_SCALAR" "$BAD_NBF16_SCALAR_LL" -I"$INC_DIR"
    expect_compile_error "Metal #636 scalar qs_native_bf16 fadd" "FAIL #636 raw bfloat arithmetic" \
        check_metal_no_raw_bf16_arith_air "$BAD_NBF16_SCALAR_LL" "bad_native_bf16_scalar.qk.hpp" "bad_native_bf16_scalar"

    BAD_NBF16_VEC="${TMP_DIR}/bad_native_bf16_vec.metal"
    cat > "$BAD_NBF16_VEC" <<'EOF'
#include "qs_kernel.h"
QS_KERNEL bad_native_bf16_vec(
    const device vec<qs_native_bf16, 4>* a [[buffer(0)]],
    const device vec<qs_native_bf16, 4>* b [[buffer(1)]],
    device vec<qs_native_bf16, 4>* out [[buffer(2)]] QS_METAL_ATTRS) {
    out[0] = a[0] * b[0];
}
EOF
    BAD_NBF16_VEC_LL="${TMP_DIR}/bad_native_bf16_vec.ll"
    run_metal_compile "metal3.2" ll "$BAD_NBF16_VEC" "$BAD_NBF16_VEC_LL" -I"$INC_DIR"
    expect_compile_error "Metal #636 vector qs_native_bf16 fmul" "FAIL #636 raw bfloat arithmetic" \
        check_metal_no_raw_bf16_arith_air "$BAD_NBF16_VEC_LL" "bad_native_bf16_vec.qk.hpp" "bad_native_bf16_vec"

    # #636 contracted FMA negative fixture: under `mlx_safe` (`QS_FP_CONTRACT_ON=1`),
    # `a[0] * b[0] + c[0]` lowers to `call bfloat @llvm.fmuladd.bf16(...)`, not `fmul`/`fadd`.
    BAD_NBF16_FMA="${TMP_DIR}/bad_native_bf16_fma.metal"
    cat > "$BAD_NBF16_FMA" <<'EOF'
#include "qs_kernel.h"
QS_KERNEL bad_native_bf16_fma(
    QS_BUF_IN(qs_native_bf16, a, 0),
    QS_BUF_IN(qs_native_bf16, b, 1),
    QS_BUF_IN(qs_native_bf16, c, 2),
    QS_BUF_OUT(qs_native_bf16, out, 3) QS_METAL_ATTRS) {
    out[0] = a[0] * b[0] + c[0];
}
EOF
    BAD_NBF16_FMA_LL="${TMP_DIR}/bad_native_bf16_fma.ll"
    metal_mm_flags_for_mode "mlx_safe"
    run_metal_compile "metal3.2" ll "$BAD_NBF16_FMA" "$BAD_NBF16_FMA_LL" "${METAL_MM_FLAGS[@]}" -I"$INC_DIR"
    expect_compile_error "Metal #636 contracted qs_native_bf16 fmuladd" "FAIL #636 raw bfloat arithmetic" \
        check_metal_no_raw_bf16_arith_air "$BAD_NBF16_FMA_LL" "bad_native_bf16_fma.qk.hpp" "bad_native_bf16_fma"
    echo "[kg-aot] negative fixture PASS: #636 raw scalar/vector/fma bfloat arithmetic rejected by Metal AIR gate"

    cp "$BAD_FAST_IN_PRECISE" "${TMP_DIR}/bad_fp.metal"
    metal_mm_flags_for_mode "precise"
    expect_compile_error "Metal QS_FAST_MATH+QS_REQUIRE_PRECISE" "$FAST_PRECISE_ERR_RE" \
        run_metal_compile "metal3.2" air "${TMP_DIR}/bad_fp.metal" "${TMP_DIR}/bad_fp.air" "${METAL_MM_FLAGS[@]}" -I"$INC_DIR"

    echo "[kg-aot] Metal AOT compile finished (${METAL_QK_COUNT} .qk.hpp, ${METAL_QKH_COUNT} .qkh.hpp, ${METAL_UNIT_COUNT} generated fusion kernel(s); compile-only, no precision claim)"
elif [ "$MODE" = "zig-cuda" ]; then
    NVRTC_UNVERIFIED=0
    ALL_SRCS=()
    ALL_TAGS=()
    ALL_MODES=()
    PORTABLE_QK_COUNT=0
    for i in "${!KERNEL_SRCS[@]}"; do
        KSRC="${KERNEL_SRCS[$i]}"
        KBE="${KERNEL_BACKENDS[$i]}"
        KMM="$(resolve_non_metal_modes "${KERNEL_MATH_MODES[$i]}")"
        KTAG="k$((i + 1))_$(basename "$KSRC" .qk.hpp)"
        if ! backends_has "$KBE" cuda; then
            echo "[kg-aot] manifest backends=${KBE} kernel=${KTAG} (no cuda target; verified by aot-metal-msl)"
            continue
        fi
        ALL_SRCS+=("$KSRC")
        ALL_TAGS+=("$KTAG")
        ALL_MODES+=("$KMM")
        PORTABLE_QK_COUNT=$((PORTABLE_QK_COUNT + 1))
    done

    PORTABLE_QKH_COUNT=0
    for i in "${!QKH_PATHS[@]}"; do
        QSRC="${QKH_PATHS[$i]}"
        QBE="${QKH_BACKENDS[$i]}"
        QMM="$(resolve_non_metal_modes "${QKH_MATH_MODES[$i]}")"
        QTAG="qkh$((i + 1))_$(basename "$QSRC" .qkh.hpp)"
        if ! backends_has "$QBE" cuda; then
            echo "[kg-aot] manifest backends=${QBE} qkh=${QTAG} (no cuda target; verified by aot-metal-msl)"
            continue
        fi
        WRAP="${TMP_DIR}/${QTAG}.qk.hpp"
        make_qkh_wrapper "$QSRC" "$WRAP"
        ALL_SRCS+=("$WRAP")
        ALL_TAGS+=("$QTAG")
        ALL_MODES+=("$QMM")
        PORTABLE_QKH_COUNT=$((PORTABLE_QKH_COUNT + 1))
    done
    if [ "${#QKH_PATHS[@]}" -gt 0 ] && [ "$PORTABLE_QKH_COUNT" -eq 0 ]; then
        echo "ERROR: manifest.tsv lists zero CUDA-portable .qkh.hpp headers" >&2
        exit 1
    fi

    PORTABLE_FUSION_COUNT=0
    for i in "${!UNIT_PATHS[@]}"; do
        FSRC="${UNIT_PATHS[$i]}"
        FBE="${UNIT_BACKENDS[$i]}"
        FMM="$(resolve_non_metal_modes "${UNIT_MATH_MODES[$i]}")"
        FTAG="fus$((i + 1))_$(basename "$FSRC" .metal)"
        if ! backends_has "$FBE" cuda; then
            echo "[kg-aot] manifest backends=${FBE} fusion=${FTAG} (no cuda target; verified by aot-metal-msl)"
            continue
        fi
        ALL_SRCS+=("$FSRC")
        ALL_TAGS+=("$FTAG")
        ALL_MODES+=("$FMM")
        PORTABLE_FUSION_COUNT=$((PORTABLE_FUSION_COUNT + 1))
    done
    if [ "${#UNIT_PATHS[@]}" -gt 0 ] && [ "$PORTABLE_FUSION_COUNT" -eq 0 ]; then
        echo "ERROR: manifest.tsv lists zero CUDA-portable generated fusion units" >&2
        exit 1
    fi

    echo "[kg-aot] Compiler: $("$ZIG_BIN" version) (zig c++ freestanding NVPTX; ${#ALL_SRCS[@]} unit(s))"
    for i in "${!ALL_SRCS[@]}"; do
        KSRC="${ALL_SRCS[$i]}"
        KDIR="$(dirname "$KSRC")"
        KTAG="${ALL_TAGS[$i]}"
        KMMS="${ALL_MODES[$i]}"
        OLD_IFS="$IFS"
        IFS=','
        for KMM in $KMMS; do
            IFS="$OLD_IFS"
            PTX_OUT="${TMP_DIR}/${KTAG}_${KMM}_sm86.ptx"
            LL_O2="${TMP_DIR}/${KTAG}_${KMM}_sm86_o2.ll"
            portable_clang_mm_flags_for_mode "$KMM"

            "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 \
                -std=c++14 -O2 ${PORTABLE_MM_FLAGS[@]+"${PORTABLE_MM_FLAGS[@]}"} \
                -Wno-unused-command-line-argument -S -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$PTX_OUT"
            test -s "$PTX_OUT"
            echo "[kg-aot] compiled target=zig-nvptx kernel=${KTAG} math_mode=${KMM}"

            "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 \
                -std=c++14 -O2 -gline-tables-only ${PORTABLE_MM_FLAGS[@]+"${PORTABLE_MM_FLAGS[@]}"} \
                -Wno-unused-command-line-argument -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_O2"
            test -s "$LL_O2"

            if [ -z "${NVRTC_LIB:-}" ] || [ ! -r "${NVRTC_LIB}" ]; then
                NVRTC_UNVERIFIED=1
            else
                run_nvrtc_check "$KSRC" "$KTAG" "$KMM"
            fi
        done
        IFS="$OLD_IFS"
    done

    expect_compile_error "NVPTX opaque qs_bf16" "$BF16_ERR_RE" \
        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 -std=c++14 -S -I"$INC_DIR" "$BAD_CPP" -o "${TMP_DIR}/bad.ptx"
    expect_compile_error "NVPTX QS_FAST_MATH+QS_REQUIRE_PRECISE" "$FAST_PRECISE_ERR_RE" \
        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_FAST_IN_PRECISE" -o "${TMP_DIR}/bad_fp.ptx"
    expect_compile_error "NVPTX rejects metal:: in portable unit" "$METAL_PORTABLE_ERR_RE" \
        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_METAL_IN_PORTABLE" -o "${TMP_DIR}/bad_metal.ptx"
    expect_compile_error "NVPTX rejects undeclared transcendental .qk.hpp" "$DELETED_EXP_ERR_RE" \
        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_UNDECLARED_TRANSCENDENTAL" -o "${TMP_DIR}/bad_exp.ptx"

    if [ "$NVRTC_UNVERIFIED" -ne 0 ]; then
        echo "[kg-aot] status=unverified component=nvrtc reason=NVRTC_LIB_unset_or_unreadable" >&2
        echo "[kg-aot] INCOMPLETE: NVRTC verification was unverified (never treated as pass)" >&2
        exit 3
    fi
    echo "[kg-aot] NVPTX + NVRTC AOT compile finished (${PORTABLE_QK_COUNT} CUDA-portable .qk.hpp, ${PORTABLE_QKH_COUNT} CUDA-portable .qkh.hpp, ${PORTABLE_FUSION_COUNT} CUDA-portable fusion kernel(s); compile-only, no precision claim)"
else
    NVRTC_UNVERIFIED=0
    CUDA_SRCS=()
    CUDA_TAGS=()
    CUDA_MODES=()
    AMDGPU_SRCS=()
    AMDGPU_TAGS=()
    AMDGPU_MODES=()
    PORTABLE_QK_COUNT=0
    for i in "${!KERNEL_SRCS[@]}"; do
        KSRC="${KERNEL_SRCS[$i]}"
        KBE="${KERNEL_BACKENDS[$i]}"
        KMM="$(resolve_non_metal_modes "${KERNEL_MATH_MODES[$i]}")"
        KMM_AMD="$(resolve_amdgpu_modes "${KERNEL_MATH_MODES[$i]}")"
        KTAG="k$((i + 1))_$(basename "$KSRC" .qk.hpp)"
        added=0
        if backends_has "$KBE" cuda; then
            CUDA_SRCS+=("$KSRC")
            CUDA_TAGS+=("$KTAG")
            CUDA_MODES+=("$KMM")
            added=1
        fi
        if backends_has "$KBE" hip || backends_has "$KBE" rdna4_hsa; then
            AMDGPU_SRCS+=("$KSRC")
            AMDGPU_TAGS+=("$KTAG")
            AMDGPU_MODES+=("$KMM_AMD")
            added=1
        fi
        if [ "$added" -eq 1 ]; then
            PORTABLE_QK_COUNT=$((PORTABLE_QK_COUNT + 1))
        else
            echo "[kg-aot] manifest backends=${KBE} kernel=${KTAG} (metal-only; verified by aot-metal-msl)"
        fi
    done

    PORTABLE_QKH_COUNT=0
    for i in "${!QKH_PATHS[@]}"; do
        QSRC="${QKH_PATHS[$i]}"
        QBE="${QKH_BACKENDS[$i]}"
        QMM="$(resolve_non_metal_modes "${QKH_MATH_MODES[$i]}")"
        QMM_AMD="$(resolve_amdgpu_modes "${QKH_MATH_MODES[$i]}")"
        QTAG="qkh$((i + 1))_$(basename "$QSRC" .qkh.hpp)"
        WRAP="${TMP_DIR}/${QTAG}.qk.hpp"
        added=0
        if backends_has "$QBE" cuda; then
            make_qkh_wrapper "$QSRC" "$WRAP"
            CUDA_SRCS+=("$WRAP")
            CUDA_TAGS+=("$QTAG")
            CUDA_MODES+=("$QMM")
            added=1
        fi
        if backends_has "$QBE" hip || backends_has "$QBE" rdna4_hsa; then
            [ -f "$WRAP" ] || make_qkh_wrapper "$QSRC" "$WRAP"
            AMDGPU_SRCS+=("$WRAP")
            AMDGPU_TAGS+=("$QTAG")
            AMDGPU_MODES+=("$QMM_AMD")
            added=1
        fi
        if [ "$added" -eq 1 ]; then
            PORTABLE_QKH_COUNT=$((PORTABLE_QKH_COUNT + 1))
        else
            echo "[kg-aot] manifest backends=${QBE} qkh=${QTAG} (metal-only; verified by aot-metal-msl)"
        fi
    done
    if [ "${#QKH_PATHS[@]}" -gt 0 ] && [ "$PORTABLE_QKH_COUNT" -eq 0 ]; then
        echo "ERROR: manifest.tsv lists zero CUDA/AMDGPU-portable .qkh.hpp headers" >&2
        exit 1
    fi

    PORTABLE_FUSION_COUNT=0
    for i in "${!UNIT_PATHS[@]}"; do
        FSRC="${UNIT_PATHS[$i]}"
        FBE="${UNIT_BACKENDS[$i]}"
        FMM="$(resolve_non_metal_modes "${UNIT_MATH_MODES[$i]}")"
        FMM_AMD="$(resolve_amdgpu_modes "${UNIT_MATH_MODES[$i]}")"
        FTAG="fus$((i + 1))_$(basename "$FSRC" .metal)"
        added=0
        if backends_has "$FBE" cuda; then
            CUDA_SRCS+=("$FSRC")
            CUDA_TAGS+=("$FTAG")
            CUDA_MODES+=("$FMM")
            added=1
        fi
        if backends_has "$FBE" hip || backends_has "$FBE" rdna4_hsa; then
            AMDGPU_SRCS+=("$FSRC")
            AMDGPU_TAGS+=("$FTAG")
            AMDGPU_MODES+=("$FMM_AMD")
            added=1
        fi
        if [ "$added" -eq 1 ]; then
            PORTABLE_FUSION_COUNT=$((PORTABLE_FUSION_COUNT + 1))
        else
            echo "[kg-aot] manifest backends=${FBE} fusion=${FTAG} (metal-only; verified by aot-metal-msl)"
        fi
    done
    if [ "${#UNIT_PATHS[@]}" -gt 0 ] && [ "$PORTABLE_FUSION_COUNT" -eq 0 ]; then
        echo "ERROR: manifest.tsv lists zero CUDA/AMDGPU-portable generated fusion units" >&2
        exit 1
    fi

    echo "[kg-aot] Compiler: $("$CLANG_BIN" --version | head -n 1) (cuda=${#CUDA_SRCS[@]}, amdgpu=${#AMDGPU_SRCS[@]})"

    expect_compile_error "Clang CUDA opaque qs_bf16" "$BF16_ERR_RE" \
        "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc -std=c++14 -S -I"$INC_DIR" "$BAD_CPP" -o "${TMP_DIR}/bad.ptx"
    expect_compile_error "Clang CUDA QS_FAST_MATH+QS_REQUIRE_PRECISE" "$FAST_PRECISE_ERR_RE" \
        "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_FAST_IN_PRECISE" -o "${TMP_DIR}/bad_fp.ptx"
    expect_compile_error "Clang CUDA rejects metal:: in portable unit" "$METAL_PORTABLE_ERR_RE" \
        "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_METAL_IN_PORTABLE" -o "${TMP_DIR}/bad_metal.ptx"
    expect_compile_error "Clang CUDA rejects undeclared transcendental .qk.hpp" "$DELETED_EXP_ERR_RE" \
        "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_UNDECLARED_TRANSCENDENTAL" -o "${TMP_DIR}/bad_exp.ptx"

    for i in "${!CUDA_SRCS[@]}"; do
        KSRC="${CUDA_SRCS[$i]}"
        KDIR="$(dirname "$KSRC")"
        KTAG="${CUDA_TAGS[$i]}"
        KMMS="${CUDA_MODES[$i]}"

        OLD_IFS="$IFS"
        IFS=','
        for KMM in $KMMS; do
            IFS="$OLD_IFS"
            portable_clang_mm_flags_for_mode "$KMM"

            PTX_OUT="${TMP_DIR}/${KTAG}_${KMM}_sm86.ptx"
            "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc \
                -std=c++14 -O2 ${PORTABLE_MM_FLAGS[@]+"${PORTABLE_MM_FLAGS[@]}"} -S \
                -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$PTX_OUT"
            test -s "$PTX_OUT"
            echo "[kg-aot] compiled target=cuda_ptx kernel=${KTAG} math_mode=${KMM}"

            if [ -z "${NVRTC_LIB:-}" ] || [ ! -r "${NVRTC_LIB}" ]; then
                NVRTC_UNVERIFIED=1
            else
                run_nvrtc_check "$KSRC" "$KTAG" "$KMM"
            fi

            LL_CUDA_O2="${TMP_DIR}/${KTAG}_${KMM}_sm86_o2.ll"
            "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc \
                -std=c++14 -O2 -gline-tables-only ${PORTABLE_MM_FLAGS[@]+"${PORTABLE_MM_FLAGS[@]}"} \
                -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_CUDA_O2"
            test -s "$LL_CUDA_O2"
        done
        IFS="$OLD_IFS"
    done

    PROD_SMOKE_GFX1151_PRECISE_SHA=""
    for i in "${!AMDGPU_SRCS[@]}"; do
        KSRC="${AMDGPU_SRCS[$i]}"
        KDIR="$(dirname "$KSRC")"
        KTAG="${AMDGPU_TAGS[$i]}"
        KMMS="${AMDGPU_MODES[$i]}"

        for ARCH_SPEC in "gfx1151:w32:" "gfx1201:w32:" "gfx1201:w64:-mwavefrontsize64" "gfx942:w64:"; do
            IFS=":" read -r ARCH TAG EXTRA_FLAG <<< "$ARCH_SPEC"
            EXTRA_ARGS=()
            if [ -n "$EXTRA_FLAG" ]; then EXTRA_ARGS+=("$EXTRA_FLAG"); fi

            OLD_IFS="$IFS"
            IFS=','
            for KMM in $KMMS; do
                IFS="$OLD_IFS"
                portable_clang_mm_flags_for_mode "$KMM"

                HSACO_OUT="${TMP_DIR}/${KTAG}_${KMM}_${ARCH}_${TAG}.hsaco"
                "$CLANG_BIN" -x hip --offload-arch="$ARCH" -mcode-object-version=6 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
                    --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
                    -cuid=0000000000000000 \
                    -std=c++14 -O2 ${PORTABLE_MM_FLAGS[@]+"${PORTABLE_MM_FLAGS[@]}"} \
                    -I"$INC_DIR" -I"$KDIR" -I"$FORMATS_HDR_INC_DIR" "$KSRC" -o "$HSACO_OUT"
                test -s "$HSACO_OUT"
                HSACO_SHA="$(sha256sum "$HSACO_OUT" | awk '{print $1}')"
                echo "[kg-aot] compiled target=amdgpu_hsaco arch=${ARCH}_${TAG} kernel=${KTAG} math_mode=${KMM} sha256=${HSACO_SHA}"
                if [ "$(basename "$KSRC")" = "qs_smoke_kernel.qk.hpp" ] && [ "$ARCH" = "gfx1151" ] && [ "$TAG" = "w32" ] && [ "$KMM" = "precise" ]; then
                    PROD_SMOKE_GFX1151_PRECISE_SHA="$HSACO_SHA"
                fi

                LL_HIP_O2="${TMP_DIR}/${KTAG}_${KMM}_${ARCH}_${TAG}_o2.ll"
                "$CLANG_BIN" -x hip --offload-arch="$ARCH" -mcode-object-version=6 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
                    --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
                    -std=c++14 -O2 -gline-tables-only ${PORTABLE_MM_FLAGS[@]+"${PORTABLE_MM_FLAGS[@]}"} \
                    -S -emit-llvm -I"$INC_DIR" -I"$KDIR" -I"$FORMATS_HDR_INC_DIR" "$KSRC" -o "$LL_HIP_O2"
                test -s "$LL_HIP_O2"
                if [ "$TAG" = "w32" ] && { [ "$ARCH" = "gfx1151" ] || [ "$ARCH" = "gfx1201" ]; }; then
                    EXPECTED_KERNELS=0
                    case "$(basename "$KSRC")" in
                        qs_formats_hint_rot.qk.hpp) EXPECTED_KERNELS=17 ;;
                        qs_rdna_hint_gemv.qk.hpp) EXPECTED_KERNELS=35 ;;
                        qs_rdna_hint_wmma_i8.qk.hpp) EXPECTED_KERNELS=16 ;;
                        qs_rdna_hint_moe_dec.qk.hpp) EXPECTED_KERNELS=24 ;;
                        qs_rdna_hint_moe_wmma_i8.qk.hpp) EXPECTED_KERNELS=36 ;;
                    esac
                    if [ "$EXPECTED_KERNELS" -gt 0 ]; then
                        ACTUAL_KERNELS="$(grep -c '^define .*amdgpu_kernel ' "$LL_HIP_O2" || true)"
                        if [ "$ACTUAL_KERNELS" -ne "$EXPECTED_KERNELS" ]; then
                            echo "[kg-aot] ERROR: $(basename "$KSRC") (${ARCH}_${TAG}, ${KMM}) emitted ${ACTUAL_KERNELS} amdgpu_kernel functions (expected ${EXPECTED_KERNELS}; missing WMMA/sudot4 builtin guard?)" >&2
                            exit 1
                        fi
                    fi
                fi
            done
            IFS="$OLD_IFS"
        done
    done

    # ── Native AMDGPU `.s` assembly gate (always proven on a self-written fixture, plus every checked-in `.s`) (#207, #443) ──
    RESOLVED_CLANG="$(command -v "$CLANG_BIN" || true)"
    if [ -z "$RESOLVED_CLANG" ] || [ ! -x "$RESOLVED_CLANG" ]; then
        echo "[kg-aot] ERROR: CLANG_BIN '${CLANG_BIN}' not found or not executable" >&2
        exit 1
    fi
    LLVM_TOOL_DIR="$(dirname "$RESOLVED_CLANG")"
    CLANG_C_BIN="${CLANG_C_BIN:-${LLVM_TOOL_DIR}/clang}"
    LLD_BIN="${LLD_BIN:-${LLVM_TOOL_DIR}/ld.lld}"
    LLVM_READOBJ_BIN="${LLVM_READOBJ_BIN:-${LLVM_TOOL_DIR}/llvm-readobj}"
    for tool in "$CLANG_C_BIN" "$LLD_BIN" "$LLVM_READOBJ_BIN"; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "[kg-aot] ERROR: required AMDGPU tool missing beside ${RESOLVED_CLANG}: ${tool}" >&2
            exit 1
        fi
    done
    VALIDATOR_BIN="${VALIDATOR_BIN:-${ROOT_DIR}/zig-out/bin/qs-kg-validate}"
    if [ ! -f "$VALIDATOR_BIN" ] || [ ! -x "$VALIDATOR_BIN" ]; then
        echo "[kg-aot] ERROR: single-owner HSACO validator '${VALIDATOR_BIN}' is missing (run 'zig build qs-kg-validate' or pass --validator)" >&2
        exit 1
    fi

    expect_validator_error() {
        local label="$1"
        local expected_re="$2"
        local json_file="$3"
        shift 3
        local err_file="${TMP_DIR}/val_neg_err.log"
        local rc=0
        "$@" < "$json_file" >/dev/null 2>"$err_file" || rc=$?
        if [ "$rc" -ne 1 ]; then
            echo "[kg-aot] ERROR: ${label} exited rc=${rc} (expected exact rc=1):" >&2
            cat "$err_file" >&2
            exit 1
        fi
        if ! grep -Eq "$expected_re" "$err_file"; then
            echo "[kg-aot] ERROR: ${label} failed with unexpected diagnostic (expected /${expected_re}/):" >&2
            cat "$err_file" >&2
            exit 1
        fi
    }

    # Single-owner llvm-readobj flag list exported by the validator (the script owns zero flag copies).
    READOBJ_FLAGS=()
    while IFS= read -r ro_flag; do
        [ -n "$ro_flag" ] && READOBJ_FLAGS+=("$ro_flag")
    done < <("$VALIDATOR_BIN" readobj-flags)
    if [ "${#READOBJ_FLAGS[@]}" -eq 0 ]; then
        echo "[kg-aot] ERROR: qs-kg-validate readobj-flags returned empty flag list" >&2
        exit 1
    fi

    # Negative fixture 1: broken AMDGPU assembly fails clang -c with exact invalid-instruction diagnostic.
    BAD_ASM="${TMP_DIR}/bad_insn.s"
    cat > "$BAD_ASM" <<'EOF'
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl bad_k
bad_k:
    v_not_a_real_instruction v0, v1
    s_endpgm
EOF
    expect_compile_error "AMDGPU invalid instruction" "error: invalid instruction" \
        "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -mcode-object-version=6 -c -o "${TMP_DIR}/bad_insn.o" -- "$BAD_ASM"
    echo "[kg-aot] negative fixture PASS: invalid AMDGPU assembly rejected"

    # Negative fixture 2: `clang++ -x hip -c` emits ET_DYN (SharedObject), not ET_REL — must be rejected by relobj guard.
    SMOKE_DYN="${TMP_DIR}/smoke_et_dyn_gfx1151.o"
    SMOKE_DYN_JSON="${TMP_DIR}/smoke_et_dyn_gfx1151.json"
    "$CLANG_BIN" -x hip --offload-arch=gfx1151 -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -std=c++14 -O2 "${PORTABLE_PRECISE_FLAGS[@]}" \
        -I"$INC_DIR" -c "${INC_DIR}/qs_smoke_kernel.qk.hpp" -o "$SMOKE_DYN"
    "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$SMOKE_DYN" > "$SMOKE_DYN_JSON"
    expect_validator_error "relobj rejects ET_DYN SharedObject" "NotRelocatableObject" "$SMOKE_DYN_JSON" \
        "$VALIDATOR_BIN" relobj gfx1151
    echo "[kg-aot] negative fixture PASS: ET_DYN link input rejected by relobj guard"

    # Positive + negative gate self-test using a self-written gfx1151 `.s` fixture (proves gate green & red without third-party kernels).
    FIX_ASM="${TMP_DIR}/qs_asm_fixture.s"
    cat > "$FIX_ASM" <<'EOF'
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl qs_asm_fixture_noop
.p2align 8
.type qs_asm_fixture_noop,@function
qs_asm_fixture_noop:
    s_endpgm
.Lqs_asm_fixture_noop_end:
.size qs_asm_fixture_noop, .Lqs_asm_fixture_noop_end-qs_asm_fixture_noop

.rodata
.p2align 6
.amdhsa_kernel qs_asm_fixture_noop
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 32
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 16
.end_amdhsa_kernel
EOF
    FIX_OBJ="${TMP_DIR}/qs_asm_fixture.o"
    FIX_HSACO="${TMP_DIR}/qs_asm_fixture.hsaco"
    FIX_HSACO_JSON="${TMP_DIR}/qs_asm_fixture.json"
    FIX_CPP_ASM="${TMP_DIR}/smoke_rel_gfx1151.s"
    FIX_CPP_OBJ="${TMP_DIR}/smoke_rel_gfx1151.o"
    FIX_COMB="${TMP_DIR}/qs_asm_fixture_comb.hsaco"
    SMOKE_ENTRIES="qs_common_smoke_bf16,qs_common_smoke_identity_bf16,qs_common_smoke_sync_u32"

    "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -mcode-object-version=6 -c -o "$FIX_OBJ" -- "$FIX_ASM"
    "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX_OBJ" | "$VALIDATOR_BIN" relobj gfx1151
    "$LLD_BIN" -shared "$FIX_OBJ" -o "$FIX_HSACO"
    "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX_HSACO" > "$FIX_HSACO_JSON"
    "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1151 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x < "$FIX_HSACO_JSON"

    # Reproducibility self-check (P7): compiling the same portable HIP unit from two distinct paths
    # with `-cuid=0000000000000000` must produce byte-identical HSACOs across source paths, AND must
    # equal the digest logged by the production compile loop above for `qs_smoke_kernel.qk.hpp`.
    if [ -z "$PROD_SMOKE_GFX1151_PRECISE_SHA" ]; then
        echo "[kg-aot] ERROR: production AMDGPU loop did not record a gfx1151_w32 precise digest for qs_smoke_kernel.qk.hpp" >&2
        exit 1
    fi
    REPRO_DIR_A="${TMP_DIR}/repro_a"
    REPRO_DIR_B="${TMP_DIR}/repro_b"
    mkdir -p "$REPRO_DIR_A" "$REPRO_DIR_B"
    cp "${INC_DIR}/qs_kernel.h" "${INC_DIR}/qs_smoke_abi.h" "${INC_DIR}/qs_smoke_kernel.qk.hpp" "$REPRO_DIR_A/"
    cp "${INC_DIR}/qs_kernel.h" "${INC_DIR}/qs_smoke_abi.h" "${INC_DIR}/qs_smoke_kernel.qk.hpp" "$REPRO_DIR_B/"
    "$CLANG_BIN" -x hip --offload-arch=gfx1151 -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 "${PORTABLE_PRECISE_FLAGS[@]}" \
        -I"$REPRO_DIR_A" "${REPRO_DIR_A}/qs_smoke_kernel.qk.hpp" -o "${TMP_DIR}/repro_a.hsaco"
    "$CLANG_BIN" -x hip --offload-arch=gfx1151 -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 "${PORTABLE_PRECISE_FLAGS[@]}" \
        -I"$REPRO_DIR_B" "${REPRO_DIR_B}/qs_smoke_kernel.qk.hpp" -o "${TMP_DIR}/repro_b.hsaco"
    REPRO_SHA_A="$(sha256sum "${TMP_DIR}/repro_a.hsaco" | awk '{print $1}')"
    REPRO_SHA_B="$(sha256sum "${TMP_DIR}/repro_b.hsaco" | awk '{print $1}')"
    if [ "$REPRO_SHA_A" != "$REPRO_SHA_B" ] || [ "$REPRO_SHA_A" != "$PROD_SMOKE_GFX1151_PRECISE_SHA" ]; then
        echo "[kg-aot] ERROR: portable HSACO build is non-deterministic across source paths or differs from production loop (repro_a=${REPRO_SHA_A}, repro_b=${REPRO_SHA_B}, prod=${PROD_SMOKE_GFX1151_PRECISE_SHA})" >&2
        exit 1
    fi
    echo "[kg-aot] reproducible portable HSACO self-check PASS (sha256=${REPRO_SHA_A}, matches production loop)"

    FIX_CPP_JSON="${TMP_DIR}/smoke_rel_gfx1151.json"
    "$CLANG_BIN" -x hip --offload-arch=gfx1151 -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 "${PORTABLE_PRECISE_FLAGS[@]}" \
        -I"$INC_DIR" -S "${INC_DIR}/qs_smoke_kernel.qk.hpp" -o "$FIX_CPP_ASM"
    "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -mcode-object-version=6 -c -o "$FIX_CPP_OBJ" -- "$FIX_CPP_ASM"
    "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX_CPP_OBJ" > "$FIX_CPP_JSON"
    "$VALIDATOR_BIN" cpp-relobj gfx1151 "$SMOKE_ENTRIES" < "$FIX_CPP_JSON"
    "$LLD_BIN" -shared "$FIX_OBJ" "$FIX_CPP_OBJ" -o "$FIX_COMB"
    { "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX_COMB"; printf '\0'; cat "$FIX_CPP_JSON"; } | \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1151 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x --cpp-ref-stdin "$SMOKE_ENTRIES"

    # Live CDNA 3 (gfx942) positive self-check: C++ ET_REL + standalone asm + combined HSACO.
    FIX942_ASM="${TMP_DIR}/qs_asm_fixture_gfx942.s"
    cat > "$FIX942_ASM" <<'EOF'
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl qs_asm_fixture_noop
.p2align 8
.type qs_asm_fixture_noop,@function
qs_asm_fixture_noop:
    s_endpgm
.Lqs_asm_fixture_noop_end:
.size qs_asm_fixture_noop, .Lqs_asm_fixture_noop_end-qs_asm_fixture_noop

.rodata
.p2align 6
.amdhsa_kernel qs_asm_fixture_noop
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 32
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_accum_offset 16
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 16
.end_amdhsa_kernel
EOF
    FIX942_OBJ="${TMP_DIR}/qs_asm_fixture_gfx942.o"
    FIX942_HSACO="${TMP_DIR}/qs_asm_fixture_gfx942.hsaco"
    FIX942_CPP_ASM="${TMP_DIR}/smoke_rel_gfx942.s"
    FIX942_CPP_OBJ="${TMP_DIR}/smoke_rel_gfx942.o"
    FIX942_CPP_JSON="${TMP_DIR}/smoke_rel_gfx942.json"
    FIX942_COMB="${TMP_DIR}/combined_gfx942.hsaco"
    "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu=gfx942 -mcode-object-version=6 -c -o "$FIX942_OBJ" -- "$FIX942_ASM"
    "$LLD_BIN" -shared "$FIX942_OBJ" -o "$FIX942_HSACO"
    "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX942_HSACO" | \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx942 4096 32 16 64 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x --sgpr-count 24
    "$CLANG_BIN" -x hip --offload-arch=gfx942 -mcode-object-version=6 \
        --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
        -cuid=0000000000000000 \
        -std=c++14 -O2 "${PORTABLE_PRECISE_FLAGS[@]}" \
        -I"$INC_DIR" -S "${INC_DIR}/qs_smoke_kernel.qk.hpp" -o "$FIX942_CPP_ASM"
    "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu=gfx942 -mcode-object-version=6 -c -o "$FIX942_CPP_OBJ" -- "$FIX942_CPP_ASM"
    "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX942_CPP_OBJ" > "$FIX942_CPP_JSON"
    "$VALIDATOR_BIN" relobj gfx942 < "$FIX942_CPP_JSON"
    "$VALIDATOR_BIN" cpp-relobj gfx942 "$SMOKE_ENTRIES" < "$FIX942_CPP_JSON"
    "$LLD_BIN" -shared "$FIX942_OBJ" "$FIX942_CPP_OBJ" -o "$FIX942_COMB"
    { "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX942_COMB"; printf '\0'; cat "$FIX942_CPP_JSON"; } | \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx942 4096 32 16 64 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x --sgpr-count 24 --cpp-ref-stdin "$SMOKE_ENTRIES"

    # Negative fixture 3: unverified chip, non-precise FP mode (contract + real assembled denorm-flush binary),
    # mutated FP bit, malformed asm_contracts.tsv, and dropped C++ symbols must fail closed with exact diagnostics.
    expect_validator_error "hsaco rejects unadmitted chip gfx1250" "UnknownChip" "$FIX_HSACO_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1250 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x
    expect_validator_error "hsaco rejects cross-chip gfx1151 binary under gfx1201 contract" "ChipMismatch" "$FIX_HSACO_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1201 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x
    expect_validator_error "hsaco rejects cross-chip gfx1151 binary under gfx942 contract" "ChipMismatch" "$FIX_HSACO_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx942 4096 32 16 64 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x --sgpr-count 24
    expect_validator_error "hsaco rejects wave32 on gfx942" "UnsupportedWaveSize" "$FIX_HSACO_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx942 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x --sgpr-count 24
    expect_validator_error "hsaco rejects non-precise denorm flush under precise" "NonPreciseFpMode" "$FIX_HSACO_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1151 4096 32 16 32 precise r32=0,r16=0,d32=0,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x
    expect_validator_error "hsaco rejects mutated FP ieee=1" "FpModeMismatch" "$FIX_HSACO_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1151 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=1,dx10=0 kernarg_ptr,wg_id_x x

    FIX_FTZ_ASM="${TMP_DIR}/qs_asm_fixture_ftz.s"
    sed 's/\.amdhsa_float_denorm_mode_32 3/.amdhsa_float_denorm_mode_32 0/' "$FIX_ASM" > "$FIX_FTZ_ASM"
    FIX_FTZ_OBJ="${TMP_DIR}/qs_asm_fixture_ftz.o"
    FIX_FTZ_HSACO="${TMP_DIR}/qs_asm_fixture_ftz.hsaco"
    FIX_FTZ_JSON="${TMP_DIR}/qs_asm_fixture_ftz.json"
    "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -mcode-object-version=6 -c -o "$FIX_FTZ_OBJ" -- "$FIX_FTZ_ASM"
    "$LLD_BIN" -shared "$FIX_FTZ_OBJ" -o "$FIX_FTZ_HSACO"
    "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX_FTZ_HSACO" > "$FIX_FTZ_JSON"
    expect_validator_error "hsaco rejects real FTZ binary under precise (contract d32=0)" "NonPreciseFpMode" "$FIX_FTZ_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1151 4096 32 16 32 precise r32=0,r16=0,d32=0,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x
    expect_validator_error "hsaco rejects real FTZ binary vs precise contract d32=3" "FpModeMismatch" "$FIX_FTZ_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1151 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x

    BAD_CONTRACT_CHIP="${TMP_DIR}/bad_contract_chip.tsv"
    printf 'rel_path\tchip\tentry\tlds_bytes\tkernarg_bytes\tvgpr_count\tsgpr_count\twave_size\tfp_mode\tsgpr_inputs\tvgpr_inputs\n' > "$BAD_CONTRACT_CHIP"
    printf 'kernels/gfx1250/a.s\tgfx1250\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n' >> "$BAD_CONTRACT_CHIP"
    expect_validator_error "list-contracts rejects unadmitted chip gfx1250" "UnknownChip" "$BAD_CONTRACT_CHIP" \
        "$VALIDATOR_BIN" list-contracts

    BAD_CONTRACT_WAVE="${TMP_DIR}/bad_contract_wave.tsv"
    printf 'rel_path\tchip\tentry\tlds_bytes\tkernarg_bytes\tvgpr_count\tsgpr_count\twave_size\tfp_mode\tsgpr_inputs\tvgpr_inputs\n' > "$BAD_CONTRACT_WAVE"
    printf 'kernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t16\t-\t48\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n' >> "$BAD_CONTRACT_WAVE"
    expect_validator_error "list-contracts rejects invalid wave size 48" "UnsupportedWaveSize" "$BAD_CONTRACT_WAVE" \
        "$VALIDATOR_BIN" list-contracts

    BAD_CONTRACT_SGPR_942="${TMP_DIR}/bad_contract_sgpr_942.tsv"
    printf 'rel_path\tchip\tentry\tlds_bytes\tkernarg_bytes\tvgpr_count\tsgpr_count\twave_size\tfp_mode\tsgpr_inputs\tvgpr_inputs\n' > "$BAD_CONTRACT_SGPR_942"
    printf 'kernels/gfx942/a.s\tgfx942\tk_a\t0\t32\t16\t-\t64\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n' >> "$BAD_CONTRACT_SGPR_942"
    expect_validator_error "list-contracts rejects gfx942 missing sgpr_count" "MalformedContract" "$BAD_CONTRACT_SGPR_942" \
        "$VALIDATOR_BIN" list-contracts

    BAD_CONTRACT_SGPR_1151="${TMP_DIR}/bad_contract_sgpr_1151.tsv"
    printf 'rel_path\tchip\tentry\tlds_bytes\tkernarg_bytes\tvgpr_count\tsgpr_count\twave_size\tfp_mode\tsgpr_inputs\tvgpr_inputs\n' > "$BAD_CONTRACT_SGPR_1151"
    printf 'kernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t16\t24\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n' >> "$BAD_CONTRACT_SGPR_1151"
    expect_validator_error "list-contracts rejects gfx1151 non-dash sgpr_count" "MalformedContract" "$BAD_CONTRACT_SGPR_1151" \
        "$VALIDATOR_BIN" list-contracts

    expect_validator_error "cpp-relobj rejects missing extra kernel entry" "MissingExtraEntrySymbol" "$FIX_CPP_JSON" \
        "$VALIDATOR_BIN" cpp-relobj gfx1151 "${SMOKE_ENTRIES},qs_missing_extra"

    FIX_BAD_COMB="${TMP_DIR}/qs_asm_fixture_bad_comb.hsaco"
    FIX_BAD_COMB_JSON="${TMP_DIR}/qs_asm_fixture_bad_comb.json"
    "$LLD_BIN" -shared "$FIX_OBJ" "$SMOKE_DYN" -o "$FIX_BAD_COMB"
    { "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$FIX_BAD_COMB"; printf '\0'; cat "$FIX_CPP_JSON"; } > "$FIX_BAD_COMB_JSON"
    expect_validator_error "hsaco rejects ET_DYN dropped C++ symbols" "InvalidProgramHeader" "$FIX_BAD_COMB_JSON" \
        "$VALIDATOR_BIN" hsaco qs_asm_fixture_noop gfx1151 4096 32 16 32 precise r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0 kernarg_ptr,wg_id_x x --cpp-ref-stdin "$SMOKE_ENTRIES"
    echo "[kg-aot] negative fixture PASS: unadmitted-chip, non-precise/FTZ binary, FP-mode mutant, bad-contract, missing-extra-entry, and ET_DYN dropped-symbol link rejected"

    ASM_SRCS=()
    while IFS= read -r -d '' afile; do
        [ -n "$afile" ] && ASM_SRCS+=("$afile")
    done < <(find "${GROUP_DIRS[@]}" \( -name '.zig-cache' -o -name 'zig-out' -o -name '.git' \) -prune -o -type f \( -name '*.s' -o -name '*.S' \) -print0 | sort -z)

    # Single-owner `asm_contracts.tsv` validation via `qs-kg-validate list-contracts` (zero bash TSV parsing):
    # validates every contract file strictly and refuses stale rows pointing to missing `.s` files.
    while IFS= read -r -d '' cfile; do
        [ -n "$cfile" ] || continue
        cdir="$(dirname "$cfile")"
        listed_rels="$("$VALIDATOR_BIN" list-contracts < "$cfile")"
        while IFS= read -r c_rel; do
            [ -n "$c_rel" ] || continue
            if [ ! -f "${cdir}/${c_rel}" ]; then
                echo "[kg-aot] ERROR: asm_contracts.tsv declares missing .s file: ${cdir}/${c_rel}" >&2
                exit 1
            fi
        done <<< "$listed_rels"
    done < <(find "${GROUP_DIRS[@]}" \( -name '.zig-cache' -o -name 'zig-out' -o -name '.git' \) -prune -o -type f -name 'asm_contracts.tsv' -print0 | sort -z)

    ASM_COUNT=0
    if [ "${#ASM_SRCS[@]}" -gt 0 ]; then
        for ASRC in "${ASM_SRCS[@]}"; do
            if [[ "$ASRC" == *.S ]]; then
                echo "[kg-aot] ERROR: uppercase .S assembly files are forbidden (use lowercase .s): ${ASRC}" >&2
                exit 1
            fi
            # Require explicit backends.tsv declaration (fail closed if unlisted) and hip-only backend for gfx1151.
            found_btsv=0
            ASM_BE=""
            ASM_MM=""
            for bi in "${!DECL_QK_PATHS[@]}"; do
                if [ "${DECL_QK_PATHS[$bi]}" = "$ASRC" ]; then
                    found_btsv=1
                    ASM_BE="${DECL_QK_BACKENDS[$bi]}"
                    ASM_MM="${DECL_QK_MATH_MODES[$bi]}"
                    break
                fi
            done
            if [ "$found_btsv" -eq 0 ]; then
                echo "[kg-aot] ERROR: assembly file missing from backends.tsv: ${ASRC}" >&2
                exit 1
            fi

            # Extract `<group>` as in the folder name, `<chip>`, and group-relative path `kernels/<chip>/<name>.s`.
            ASM_REL_ALL="${ASRC#"${ROOT_DIR}/packages/quickgroup-"}"
            ASM_GROUP="${ASM_REL_ALL%%/*}"
            ASM_REL="${ASM_REL_ALL#*/}"
            ASM_CHIP="$(basename "$(dirname "$ASRC")")"
            ASM_BASE="$(basename "$ASRC" .s)"
            if [ "$ASM_REL" != "kernels/${ASM_CHIP}/${ASM_BASE}.s" ]; then
                echo "[kg-aot] ERROR: assembly file '${ASRC}' must live at packages/quickgroup-<group>/kernels/<chip>/<name>.s" >&2
                exit 1
            fi
            case "$ASM_CHIP" in
                gfx1151|gfx942)
                    if [ "$ASM_BE" != "hip" ]; then
                        echo "[kg-aot] ERROR: ${ASM_CHIP} assembly file '${ASRC}' must declare backend 'hip' only (got '${ASM_BE}')" >&2
                        exit 1
                    fi
                    ;;
                gfx1201)
                    if [ "$ASM_BE" != "rdna4_hsa" ]; then
                        echo "[kg-aot] ERROR: gfx1201 assembly file '${ASRC}' must declare backend 'rdna4_hsa' only (got '${ASM_BE}')" >&2
                        exit 1
                    fi
                    ;;
                *)
                    echo "[kg-aot] ERROR: unadmitted assembly chip '${ASM_CHIP}' for '${ASRC}'" >&2
                    exit 1
                    ;;
            esac

            # Look up contract strictly through single-owner `qs-kg-validate parse-contract`.
            CONTRACTS_FILE="${ROOT_DIR}/packages/quickgroup-${ASM_GROUP}/asm_contracts.tsv"
            if [ ! -r "$CONTRACTS_FILE" ]; then
                echo "[kg-aot] ERROR: missing asm_contracts.tsv for group '${ASM_GROUP}': ${CONTRACTS_FILE}" >&2
                exit 1
            fi
            PARSED_CONTRACT="$("$VALIDATOR_BIN" parse-contract "$ASM_REL" < "$CONTRACTS_FILE")"
            C_CHIP="" C_ENTRY="" C_LDS="" C_KA="" C_VGPR="" C_SGPR_COUNT="" C_WAVE="" C_FP="" C_SGPR="" C_VGPR_IN=""
            while IFS= read -r kv_line; do
                case "$kv_line" in
                    chip=*) C_CHIP="${kv_line#chip=}" ;;
                    entry=*) C_ENTRY="${kv_line#entry=}" ;;
                    lds_bytes=*) C_LDS="${kv_line#lds_bytes=}" ;;
                    kernarg_bytes=*) C_KA="${kv_line#kernarg_bytes=}" ;;
                    vgpr_count=*) C_VGPR="${kv_line#vgpr_count=}" ;;
                    sgpr_count=*) C_SGPR_COUNT="${kv_line#sgpr_count=}" ;;
                    wave_size=*) C_WAVE="${kv_line#wave_size=}" ;;
                    fp_mode=*) C_FP="${kv_line#fp_mode=}" ;;
                    sgpr_inputs=*) C_SGPR="${kv_line#sgpr_inputs=}" ;;
                    vgpr_inputs=*) C_VGPR_IN="${kv_line#vgpr_inputs=}" ;;
                    *)
                        echo "[kg-aot] ERROR: unexpected output from qs-kg-validate parse-contract: ${kv_line}" >&2
                        exit 1
                        ;;
                esac
            done <<< "$PARSED_CONTRACT"
            if [ -z "$C_CHIP" ] || [ -z "$C_ENTRY" ] || [ -z "$C_LDS" ] || [ -z "$C_KA" ] || [ -z "$C_VGPR" ] || [ -z "$C_SGPR_COUNT" ] || [ -z "$C_WAVE" ] || [ -z "$C_FP" ] || [ -z "$C_SGPR" ] || [ -z "$C_VGPR_IN" ]; then
                echo "[kg-aot] ERROR: qs-kg-validate parse-contract returned incomplete fields for '${ASM_REL}'" >&2
                exit 1
            fi
            if [ "$C_CHIP" != "$ASM_CHIP" ]; then
                echo "[kg-aot] ERROR: chip mismatch for '${ASM_REL}': dir='${ASM_CHIP}' vs contract='${C_CHIP}'" >&2
                exit 1
            fi
            SGPR_COUNT_ARGS=()
            if [ "$C_SGPR_COUNT" != "-" ]; then
                SGPR_COUNT_ARGS=(--sgpr-count "$C_SGPR_COUNT")
            fi

            ASM_OBJ="${TMP_DIR}/asm_${ASM_GROUP}_${ASM_CHIP}_${ASM_BASE}.o"
            ASM_HSACO="${TMP_DIR}/asm_${ASM_GROUP}_${ASM_CHIP}_${ASM_BASE}.hsaco"
            "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu="$C_CHIP" -mcode-object-version=6 -c -o "$ASM_OBJ" -- "$ASRC"
            test -s "$ASM_OBJ"

            # Guard: verify assembly link input is ET_REL.
            "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$ASM_OBJ" | \
                "$VALIDATOR_BIN" relobj "$C_CHIP"

            # Standalone HSACO link + full claim-table validation via pinned llvm-readobj stdin.
            "$LLD_BIN" -shared "$ASM_OBJ" -o "$ASM_HSACO"
            test -s "$ASM_HSACO"
            ASM_HSACO_JSON="${TMP_DIR}/asm_${ASM_GROUP}_${ASM_CHIP}_${ASM_BASE}.json"
            "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$ASM_HSACO" > "$ASM_HSACO_JSON"
            "$VALIDATOR_BIN" hsaco "$C_ENTRY" "$C_CHIP" "$C_LDS" "$C_KA" "$C_VGPR" "$C_WAVE" "$ASM_MM" "$C_FP" "$C_SGPR" "$C_VGPR_IN" ${SGPR_COUNT_ARGS[@]+"${SGPR_COUNT_ARGS[@]}"} < "$ASM_HSACO_JSON"

            # Compile C++ qs_smoke_kernel.qk.hpp to true ET_REL (.s -> .o) for this chip, validate via
            # Piece 1b (`cpp-relobj`), link asm + C++ into one combined HSACO, and verify via `--cpp-ref`.
            CPP_ASM="${TMP_DIR}/smoke_rel_${C_CHIP}.s"
            CPP_OBJ="${TMP_DIR}/smoke_rel_${C_CHIP}.o"
            CPP_OBJ_JSON="${TMP_DIR}/smoke_rel_${C_CHIP}.json"
            SMOKE_ENTRIES="qs_common_smoke_bf16,qs_common_smoke_identity_bf16,qs_common_smoke_sync_u32"
            if [ ! -f "$CPP_OBJ_JSON" ]; then
                "$CLANG_BIN" -x hip --offload-arch="$C_CHIP" -mcode-object-version=6 \
                    --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
                    -cuid=0000000000000000 \
                    -std=c++14 -O2 "${PORTABLE_PRECISE_FLAGS[@]}" \
                    -I"$INC_DIR" -S "${INC_DIR}/qs_smoke_kernel.qk.hpp" -o "$CPP_ASM"
                "$CLANG_C_BIN" --target=amdgcn-amd-amdhsa -mcpu="$C_CHIP" -mcode-object-version=6 -c -o "$CPP_OBJ" -- "$CPP_ASM"
                "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$CPP_OBJ" > "$CPP_OBJ_JSON"
                "$VALIDATOR_BIN" cpp-relobj "$C_CHIP" "$SMOKE_ENTRIES" < "$CPP_OBJ_JSON"
            fi

            COMB_HSACO="${TMP_DIR}/comb_${ASM_GROUP}_${ASM_CHIP}_${ASM_BASE}.hsaco"
            "$LLD_BIN" -shared "$ASM_OBJ" "$CPP_OBJ" -o "$COMB_HSACO"
            test -s "$COMB_HSACO"
            { "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$COMB_HSACO"; printf '\0'; cat "$CPP_OBJ_JSON"; } | \
                "$VALIDATOR_BIN" hsaco "$C_ENTRY" "$C_CHIP" "$C_LDS" "$C_KA" "$C_VGPR" "$C_WAVE" "$ASM_MM" "$C_FP" "$C_SGPR" "$C_VGPR_IN" ${SGPR_COUNT_ARGS[@]+"${SGPR_COUNT_ARGS[@]}"} --cpp-ref-stdin "$SMOKE_ENTRIES"

            # Negative checks: standalone HSACO rejected when co-linked C++ symbols are required, and
            # combined HSACO rejected when an unlisted/absent extra entry is required.
            ASM_ST_WITH_CPP="${TMP_DIR}/asm_st_with_cpp_${ASM_GROUP}_${ASM_CHIP}_${ASM_BASE}.bin"
            { cat "$ASM_HSACO_JSON"; printf '\0'; cat "$CPP_OBJ_JSON"; } > "$ASM_ST_WITH_CPP"
            expect_validator_error "standalone HSACO rejects missing co-linked C++ entries" "InvalidProgramHeader" "$ASM_ST_WITH_CPP" \
                "$VALIDATOR_BIN" hsaco "$C_ENTRY" "$C_CHIP" "$C_LDS" "$C_KA" "$C_VGPR" "$C_WAVE" "$ASM_MM" "$C_FP" "$C_SGPR" "$C_VGPR_IN" ${SGPR_COUNT_ARGS[@]+"${SGPR_COUNT_ARGS[@]}"} --cpp-ref-stdin "$SMOKE_ENTRIES"

            ASM_COMB_MISSING_EXTRA="${TMP_DIR}/asm_comb_missing_extra_${ASM_GROUP}_${ASM_CHIP}_${ASM_BASE}.bin"
            { "$LLVM_READOBJ_BIN" "${READOBJ_FLAGS[@]}" - < "$COMB_HSACO"; printf '\0'; cat "$CPP_OBJ_JSON"; } > "$ASM_COMB_MISSING_EXTRA"
            expect_validator_error "combined HSACO rejects absent extra kernel entry" "MissingExtraEntrySymbol" "$ASM_COMB_MISSING_EXTRA" \
                "$VALIDATOR_BIN" hsaco "$C_ENTRY" "$C_CHIP" "$C_LDS" "$C_KA" "$C_VGPR" "$C_WAVE" "$ASM_MM" "$C_FP" "$C_SGPR" "$C_VGPR_IN" ${SGPR_COUNT_ARGS[@]+"${SGPR_COUNT_ARGS[@]}"} --cpp-ref-stdin "${SMOKE_ENTRIES},qs_missing_extra"

            ASM_HSACO_SHA="$(sha256sum "$ASM_HSACO" | awk '{print $1}')"
            COMB_HSACO_SHA="$(sha256sum "$COMB_HSACO" | awk '{print $1}')"
            ASM_COUNT=$((ASM_COUNT + 1))
            echo "[kg-aot] validated target=amdgpu_asm chip=${C_CHIP} entry=${C_ENTRY} math_mode=${ASM_MM} standalone_sha256=${ASM_HSACO_SHA} combined_sha256=${COMB_HSACO_SHA} standalone+combined=ok (compile/link/claim-table-only; no GPU execution claim)"
        done
    fi

    if [ "$NVRTC_UNVERIFIED" -ne 0 ]; then
        echo "[kg-aot] status=unverified component=nvrtc reason=NVRTC_LIB_unset_or_unreadable" >&2
        echo "[kg-aot] INCOMPLETE: NVRTC verification was unverified (never treated as pass)" >&2
        exit 3
    fi
    echo "[kg-aot] AOT compile finished (${PORTABLE_QK_COUNT} portable .qk.hpp, ${PORTABLE_QKH_COUNT} portable .qkh.hpp, ${PORTABLE_FUSION_COUNT} portable fusion kernel(s), ${ASM_COUNT} native AMDGPU .s kernel(s); compile-only, no precision claim)"
fi
