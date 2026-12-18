#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Headless AOT compile checks for all .qk.hpp group kernels (compile-only; no precision or
# bit-exact claims — MLX rounding-order evidence comes from Lean IR, dispatch-plan comparison,
# GPU parity tests, and #274 build lint).
# Modes: --zig-cuda | --metal | default (Linux CI Clang + NVRTC + AMDGPU COv6 + LLVM IR).
set -euo pipefail

MODE="clang"
if [ "${1:-}" = "--zig-cuda" ] || [ "${1:-}" = "--metal" ]; then
    MODE="${1#--}"
    shift
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
INC_DIR="${ROOT_DIR}/packages/groups/common/include"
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
    done < <(find "${ROOT_DIR}/packages/groups" -type f -name '*.qk.hpp' | sort)
fi

if [ "${#KERNEL_SRCS[@]}" -eq 0 ]; then
    echo "ERROR: no .qk.hpp kernel sources found under packages/groups/" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/qs_kg_aot.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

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
    local out_ptx="${TMP_DIR}/${ktag}_nvrtc_sm86.ptx"
    python3 - "$NVRTC_LIB" "$INC_DIR/qs_kernel.h" "$ksrc" "$out_ptx" <<'PY'
import ctypes, sys
lib_path, hdr_path, src_path, out_path = sys.argv[1:5]
hdr = open(hdr_path, "r", encoding="utf-8").read()
src = open(src_path, "r", encoding="utf-8").read().replace('#include "qs_kernel.h"', hdr)
nvrtc = ctypes.CDLL(lib_path)
prog = ctypes.c_void_p()
rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"qs_kernel.cu", 0, None, None)
assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
opts = (ctypes.c_char_p * 6)(
    b"--gpu-architecture=compute_86",
    b"--fmad=false",
    b"--prec-div=true",
    b"--prec-sqrt=true",
    b"--ftz=false",
    b"-DQS_REQUIRE_PRECISE=1",
)
rc = nvrtc.nvrtcCompileProgram(prog, 6, opts)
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
    echo "[kg-aot] compiled target=nvrtc kernel=${ktag} math_mode=unknown"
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

BF16_ERR_RE="invalid operands to binary expression|no match for .operator\\*"
FAST_PRECISE_ERR_RE="QS_FAST_MATH is forbidden when QS_REQUIRE_PRECISE is set"

if [ "$MODE" = "metal" ]; then
    FETCH_PINNED="${ROOT_DIR}/scripts/ci/fetch-pinned.sh"
    VERIFY_OUT="$(bash "$FETCH_PINNED" --verify metal-toolchain)"
    IFS=$'\t' read -r METAL_BIN METALLIB_BIN _ METAL_FULL_VER _ <<< "$VERIFY_OUT"
    if [ -z "$METAL_BIN" ] || [ -z "$METALLIB_BIN" ] || [ -z "$METAL_FULL_VER" ]; then
        echo "[kg-aot] ERROR: fetch-pinned.sh --verify metal-toolchain returned incomplete output" >&2
        exit 1
    fi
    echo "[kg-aot] Metal toolchain verified: ${METAL_FULL_VER} (${METAL_BIN})"
    idx=0
    for KSRC in "${KERNEL_SRCS[@]}"; do
        idx=$((idx + 1))
        KDIR="$(dirname "$KSRC")"
        KTAG="k${idx}_$(basename "$KSRC" .qk.hpp)"
        MSL_FILE="${TMP_DIR}/${KTAG}.metal"
        AIR_FILE="${TMP_DIR}/${KTAG}.air"
        LIB_FILE="${TMP_DIR}/${KTAG}.metallib"
        cp "$KSRC" "$MSL_FILE"
        "$METAL_BIN" -std=metal3.2 -O2 -fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 \
            -I"$INC_DIR" -I"$KDIR" -c "$MSL_FILE" -o "$AIR_FILE"
        "$METALLIB_BIN" "$AIR_FILE" -o "$LIB_FILE"
        test -s "$LIB_FILE"
        echo "[kg-aot] compiled target=metal kernel=${KTAG} math_mode=unknown"
    done

    cp "$BAD_CPP" "${TMP_DIR}/bad_bf16.metal"
    expect_compile_error "Metal opaque qs_bf16" "$BF16_ERR_RE" \
        "$METAL_BIN" -std=metal3.2 -I"$INC_DIR" -c "${TMP_DIR}/bad_bf16.metal" -o "${TMP_DIR}/bad.air"

    cp "$BAD_FAST_IN_PRECISE" "${TMP_DIR}/bad_fp.metal"
    expect_compile_error "Metal QS_FAST_MATH+QS_REQUIRE_PRECISE" "$FAST_PRECISE_ERR_RE" \
        "$METAL_BIN" -std=metal3.2 -fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -I"$INC_DIR" -c "${TMP_DIR}/bad_fp.metal" -o "${TMP_DIR}/bad_fp.air"

    echo "[kg-aot] Metal AOT compile finished (${#KERNEL_SRCS[@]} kernel file(s), compile-only, no precision claim)"
    exit 0
fi

NVRTC_UNVERIFIED=0

if [ "$MODE" = "zig-cuda" ]; then
    echo "[kg-aot] Compiler: $("$ZIG_BIN" version) (zig c++ freestanding NVPTX; ${#KERNEL_SRCS[@]} kernel file(s))"
    idx=0
    for KSRC in "${KERNEL_SRCS[@]}"; do
        idx=$((idx + 1))
        KDIR="$(dirname "$KSRC")"
        KTAG="k${idx}_$(basename "$KSRC" .qk.hpp)"
        PTX_OUT="${TMP_DIR}/${KTAG}_sm86.ptx"
        LL_O2="${TMP_DIR}/${KTAG}_sm86_o2.ll"
        LL_O0="${TMP_DIR}/${KTAG}_sm86_o0.ll"

        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 \
            -std=c++14 -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
            -Wno-unused-command-line-argument -S -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$PTX_OUT"
        test -s "$PTX_OUT"
        echo "[kg-aot] compiled target=zig-nvptx kernel=${KTAG} math_mode=unknown"

        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 \
            -std=c++14 -O2 -gline-tables-only -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
            -Wno-unused-command-line-argument -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_O2"
        test -s "$LL_O2"

        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 \
            -std=c++14 -O0 -Xclang -disable-O0-optnone -gline-tables-only \
            -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 -DQS_LLVMLEAN_EXPLICIT_OPS=1 \
            -Wno-unused-command-line-argument -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_O0"
        test -s "$LL_O0"

        if [ -z "${NVRTC_LIB:-}" ] || [ ! -r "${NVRTC_LIB}" ]; then
            NVRTC_UNVERIFIED=1
        else
            run_nvrtc_check "$KSRC" "$KTAG"
        fi
    done

    expect_compile_error "NVPTX opaque qs_bf16" "$BF16_ERR_RE" \
        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 -std=c++14 -S -I"$INC_DIR" "$BAD_CPP" -o "${TMP_DIR}/bad.ptx"
    expect_compile_error "NVPTX QS_FAST_MATH+QS_REQUIRE_PRECISE" "$FAST_PRECISE_ERR_RE" \
        "$ZIG_BIN" c++ -x c++ -target nvptx64-cuda -mcpu=sm_86 -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_FAST_IN_PRECISE" -o "${TMP_DIR}/bad_fp.ptx"

    if [ "$NVRTC_UNVERIFIED" -ne 0 ]; then
        echo "[kg-aot] status=unverified component=nvrtc reason=NVRTC_LIB_unset_or_unreadable" >&2
        echo "[kg-aot] INCOMPLETE: NVRTC verification was unverified (never treated as pass)" >&2
        exit 3
    fi
    echo "[kg-aot] NVPTX + NVRTC AOT compile finished (${#KERNEL_SRCS[@]} kernel file(s), compile-only, no precision claim)"
    exit 0
fi

echo "[kg-aot] Compiler: $("$CLANG_BIN" --version | head -n 1) (${#KERNEL_SRCS[@]} kernel file(s))"

expect_compile_error "Clang CUDA opaque qs_bf16" "$BF16_ERR_RE" \
    "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc -std=c++14 -S -I"$INC_DIR" "$BAD_CPP" -o "${TMP_DIR}/bad.ptx"
expect_compile_error "Clang CUDA QS_FAST_MATH+QS_REQUIRE_PRECISE" "$FAST_PRECISE_ERR_RE" \
    "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc -std=c++14 -DQS_REQUIRE_PRECISE=1 -S -I"$INC_DIR" "$BAD_FAST_IN_PRECISE" -o "${TMP_DIR}/bad_fp.ptx"

idx=0
for KSRC in "${KERNEL_SRCS[@]}"; do
    idx=$((idx + 1))
    KDIR="$(dirname "$KSRC")"
    KTAG="k${idx}_$(basename "$KSRC" .qk.hpp)"

    PTX_OUT="${TMP_DIR}/${KTAG}_sm86.ptx"
    "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc \
        -std=c++14 -O2 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 -S \
        -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$PTX_OUT"
    test -s "$PTX_OUT"
    echo "[kg-aot] compiled target=cuda_ptx kernel=${KTAG} math_mode=unknown"

    if [ -z "${NVRTC_LIB:-}" ] || [ ! -r "${NVRTC_LIB}" ]; then
        NVRTC_UNVERIFIED=1
    else
        run_nvrtc_check "$KSRC" "$KTAG"
    fi

    for ARCH_SPEC in "gfx1201:w32:" "gfx1201:w64:-mwavefrontsize64" "gfx942:w64:"; do
        IFS=":" read -r ARCH TAG EXTRA_FLAG <<< "$ARCH_SPEC"
        EXTRA_ARGS=()
        if [ -n "$EXTRA_FLAG" ]; then EXTRA_ARGS+=("$EXTRA_FLAG"); fi

        HSACO_OUT="${TMP_DIR}/${KTAG}_${ARCH}_${TAG}.hsaco"
        "$CLANG_BIN" -x hip --offload-arch="$ARCH" -mcode-object-version=6 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
            --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
            -std=c++14 -O2 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
            -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$HSACO_OUT"
        test -s "$HSACO_OUT"
        echo "[kg-aot] compiled target=amdgpu_hsaco arch=${ARCH}_${TAG} kernel=${KTAG} math_mode=unknown"

        HSACO_FAST="${TMP_DIR}/${KTAG}_${ARCH}_${TAG}_fast.hsaco"
        "$CLANG_BIN" -x hip --offload-arch="$ARCH" -mcode-object-version=6 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
            --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
            -std=c++14 -O2 -DQS_FAST_MATH=1 \
            -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$HSACO_FAST"
        test -s "$HSACO_FAST"
    done

    LL_CUDA_O2="${TMP_DIR}/${KTAG}_sm86_o2.ll"
    "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc \
        -std=c++14 -O2 -gline-tables-only -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
        -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_CUDA_O2"
    test -s "$LL_CUDA_O2"

    LL_CUDA_O0="${TMP_DIR}/${KTAG}_sm86_o0.ll"
    "$CLANG_BIN" -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -nocudalib -nocudainc \
        -std=c++14 -O0 -Xclang -disable-O0-optnone -gline-tables-only \
        -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 -DQS_LLVMLEAN_EXPLICIT_OPS=1 \
        -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_CUDA_O0"
    test -s "$LL_CUDA_O0"

    for ARCH_SPEC in "gfx1201:w32:" "gfx1201:w64:-mwavefrontsize64" "gfx942:w64:"; do
        IFS=":" read -r ARCH TAG EXTRA_FLAG <<< "$ARCH_SPEC"
        EXTRA_ARGS=()
        if [ -n "$EXTRA_FLAG" ]; then EXTRA_ARGS+=("$EXTRA_FLAG"); fi

        LL_HIP_O2="${TMP_DIR}/${KTAG}_${ARCH}_${TAG}_o2.ll"
        "$CLANG_BIN" -x hip --offload-arch="$ARCH" -mcode-object-version=6 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
            --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
            -std=c++14 -O2 -gline-tables-only -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
            -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_HIP_O2"
        test -s "$LL_HIP_O2"

        LL_HIP_O0="${TMP_DIR}/${KTAG}_${ARCH}_${TAG}_o0.ll"
        "$CLANG_BIN" -x hip --offload-arch="$ARCH" -mcode-object-version=6 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
            --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
            -std=c++14 -O0 -Xclang -disable-O0-optnone -gline-tables-only \
            -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 -DQS_LLVMLEAN_EXPLICIT_OPS=1 \
            -S -emit-llvm -I"$INC_DIR" -I"$KDIR" "$KSRC" -o "$LL_HIP_O0"
        test -s "$LL_HIP_O0"
    done
done

if [ "$NVRTC_UNVERIFIED" -ne 0 ]; then
    echo "[kg-aot] status=unverified component=nvrtc reason=NVRTC_LIB_unset_or_unreadable" >&2
    echo "[kg-aot] INCOMPLETE: NVRTC verification was unverified (never treated as pass)" >&2
    exit 3
fi
echo "[kg-aot] AOT compile finished (${#KERNEL_SRCS[@]} kernel file(s), compile-only, no precision claim)"
