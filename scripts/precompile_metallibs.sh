#!/usr/bin/env bash
# AOT-precompile Quicksilver static Metal shaders into `.metallib` archives and generate
# a deterministic `precompiled_metallibs.zig` module embedding each `.metallib` + exact
# raw-source SHA-256 + math_mode.
#
# Usage:
#   precompile_metallibs.sh <out_dir> <metal_file_1> [metal_file_2 ...]
#
# Graceful degradation:
#   - On Linux / headless CI / macOS without the Metal toolchain, emits an empty stub
#     `precompiled_metallibs.zig` (`pub const entries: []const Entry = &.{};`) and exits 0.
#   - Metal 4.0 NAX/MPP shaders are compiled only when the local `metal` toolchain supports
#     `-std=metal4.0` + `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`.
#   - Any shader skipped or failing AOT compile falls back transparently to runtime
#     `newLibraryWithSource:` inside `qs_metal.m`.

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <out_dir> [metal_file ...]" >&2
    exit 1
fi

OUT_DIR="$1"
shift
mkdir -p "$OUT_DIR"

OUT_ZIG="${OUT_DIR}/precompiled_metallibs.zig"

write_stub() {
    cat > "${OUT_ZIG}.tmp" <<'EOF'
//! Auto-generated AOT precompiled Metal library table (stub: Metal toolchain unavailable or disabled).
pub const Entry = struct {
    name: []const u8,
    source_sha256: [32]u8,
    lang_ver: u32,
    math_mode: c_int,
    metallib: []const u8,
};

pub const entries: []const Entry = &.{};
EOF
    mv "${OUT_ZIG}.tmp" "${OUT_ZIG}"
}

if [ "$#" -eq 0 ]; then
    write_stub
    exit 0
fi

if ! command -v xcrun >/dev/null 2>&1; then
    write_stub
    exit 0
fi

METAL_BIN="$(xcrun -sdk macosx --find metal 2>/dev/null || true)"
METALLIB_BIN="$(xcrun -sdk macosx --find metallib 2>/dev/null || true)"
if [ -z "$METAL_BIN" ] || [ -z "$METALLIB_BIN" ]; then
    write_stub
    exit 0
fi

# Prevent inherited MACOSX_DEPLOYMENT_TARGET (e.g. 14.0/15.0) from blocking Metal 4.0 compilation.
unset MACOSX_DEPLOYMENT_TARGET

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/qs_precompile.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

# Probe 1: verify Metal 3.2 compilation + metallib linking actually work (Metal Toolchain installed).
cat > "${TMP_DIR}/probe32.metal" <<'EOF'
#include <metal_stdlib>
using namespace metal;
kernel void qs_probe32() {}
EOF

METAL32_STD=""
if "$METAL_BIN" -std=metal3.2 -mmacosx-version-min=15.0 -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe32.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe32.air" -o "${TMP_DIR}/probe32.metallib" >/dev/null 2>&1; then
    METAL32_STD="-std=metal3.2 -mmacosx-version-min=15.0"
elif "$METAL_BIN" -std=metal3.2 -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe32.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe32.air" -o "${TMP_DIR}/probe32.metallib" >/dev/null 2>&1; then
    METAL32_STD="-std=metal3.2"
else
    write_stub
    exit 0
fi

# Probe 2: prefer -fmetal-math-mode=safe + -fmetal-math-fp32-functions=fast (exact 0-ULP
# match to Apple MLX's MTLMathModeSafe + default MTLMathFloatingPointFunctionsFast), falling back cleanly.
if "$METAL_BIN" $METAL32_STD -O2 -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_safe.air" >/dev/null 2>&1 \
   && "$METAL_BIN" $METAL32_STD -O2 -fmetal-math-mode=fast -fmetal-math-fp32-functions=fast -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_fast.air" >/dev/null 2>&1; then
    PRECISE_FLAG="-O2 -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast"
    FAST_FLAG="-O2 -fmetal-math-mode=fast -fmetal-math-fp32-functions=fast"
elif "$METAL_BIN" $METAL32_STD -O2 -fmetal-math-mode=safe -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_safe.air" >/dev/null 2>&1 \
   && "$METAL_BIN" $METAL32_STD -O2 -fmetal-math-mode=fast -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_fast.air" >/dev/null 2>&1; then
    PRECISE_FLAG="-O2 -fmetal-math-mode=safe"
    FAST_FLAG="-O2 -fmetal-math-mode=fast"
elif "$METAL_BIN" $METAL32_STD -O2 -fmath-mode=safe -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_safe.air" >/dev/null 2>&1 \
   && "$METAL_BIN" $METAL32_STD -O2 -fmath-mode=fast -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_fast.air" >/dev/null 2>&1; then
    PRECISE_FLAG="-O2 -fmath-mode=safe"
    FAST_FLAG="-O2 -fmath-mode=fast"
else
    PRECISE_FLAG="-O2 -fno-fast-math"
    FAST_FLAG="-O2 -ffast-math"
fi

# Probe 3: independently check Metal 4.0 and Metal 4.1 + MPP (<metal_tensor> + MetalPerformancePrimitives.h)
# support. Emit BOTH 4.0 (0x00040000) and 4.1 (0x00040001) when supported so binaries match detect_metal_version()
# on both macOS 26 and macOS 27 without MPP ABI mismatch.
cat > "${TMP_DIR}/probe40.metal" <<'EOF'
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
kernel void qs_probe40() {}
EOF

HAS_METAL40=0
METAL40_STD=""
if "$METAL_BIN" -std=metal4.0 -mmacosx-version-min=26.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL40=1
    METAL40_STD="-std=metal4.0 -mmacosx-version-min=26.0"
elif "$METAL_BIN" -std=metal4.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL40=1
    METAL40_STD="-std=metal4.0"
fi

HAS_METAL41=0
METAL41_STD=""
if "$METAL_BIN" -std=metal4.1 -mmacosx-version-min=27.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe41.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe41.air" -o "${TMP_DIR}/probe41.metallib" >/dev/null 2>&1; then
    HAS_METAL41=1
    METAL41_STD="-std=metal4.1 -mmacosx-version-min=27.0"
elif "$METAL_BIN" -std=metal4.1 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe41.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe41.air" -o "${TMP_DIR}/probe41.metallib" >/dev/null 2>&1; then
    HAS_METAL41=1
    METAL41_STD="-std=metal4.1"
fi

compute_sha256_hex() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

hex_to_zig_bytes() {
    printf '%s' "$1" | sed 's/../0x&, /g; s/, $//'
}

# Build deterministic job list (bash 3.2-safe indexed arrays).
JOB_SRCS=()
JOB_NAMES=()
JOB_STEMS=()
JOB_VER_TAGS=()
JOB_MODES=()
JOB_MODE_INTS=()
JOB_STD_FLAGS=()
JOB_LANG_VERS=()

add_shader_jobs() {
    local src="$1"
    local base="$2"
    local stem="$3"
    local ver_tag="$4"
    local std_flags="$5"
    local lang_ver="$6"
    local modes="$7"
    local mode
    for mode in $modes; do
        local mode_int=1
        if [ "$mode" = "fast" ]; then
            mode_int=0
        fi
        JOB_SRCS+=("$src")
        JOB_NAMES+=("$base")
        JOB_STEMS+=("$stem")
        JOB_VER_TAGS+=("$ver_tag")
        JOB_MODES+=("$mode")
        JOB_MODE_INTS+=("$mode_int")
        JOB_STD_FLAGS+=("$std_flags")
        JOB_LANG_VERS+=("$lang_ver")
    done
}

for src in "$@"; do
    if [ ! -f "$src" ]; then
        echo "[quicksilver] warning: precompile input not found: $src" >&2
        continue
    fi
    base="$(basename "$src")"
    stem="${base%.metal}"
    std_kind="3.2"
    modes="precise"
    case "$base" in
        qs_ops.metal|qs_elem_ops.metal)
            std_kind="3.2"
            modes="fast precise"
            ;;
        qs_llm.metal)
            std_kind="3.2"
            modes="precise"
            ;;
        qs_nax_ops.metal)
            std_kind="4.0"
            modes="fast precise"
            ;;
        qs_mlx_nax_qmm.metal|qs_mlx_nax_sdpa.metal|qs_mlx_nax_gemm_thin.metal|qs_mxfp.metal)
            std_kind="4.0"
            modes="fast precise"
            ;;
        *)
            std_kind="3.2"
            modes="precise"
            ;;
    esac

    if [ "$std_kind" = "4.0" ]; then
        if [ "$HAS_METAL40" -eq 1 ]; then
            add_shader_jobs "$src" "$base" "$stem" "m40" "$METAL40_STD" "0x00040000" "$modes"
        fi
        if [ "$HAS_METAL41" -eq 1 ]; then
            add_shader_jobs "$src" "$base" "$stem" "m41" "$METAL41_STD" "0x00040001" "$modes"
        fi
    else
        add_shader_jobs "$src" "$base" "$stem" "m32" "$METAL32_STD" "0x00030002" "$modes"
    fi
done

NUM_JOBS="${#JOB_SRCS[@]}"
if [ "$NUM_JOBS" -eq 0 ]; then
    write_stub
    exit 0
fi

# Compile all (shader, version, math_mode) targets in parallel.
i=0
while [ "$i" -lt "$NUM_JOBS" ]; do
    src="${JOB_SRCS[$i]}"
    stem="${JOB_STEMS[$i]}"
    ver_tag="${JOB_VER_TAGS[$i]}"
    mode="${JOB_MODES[$i]}"
    std_flags="${JOB_STD_FLAGS[$i]}"
    if [ "$mode" = "fast" ]; then
        mflag="$FAST_FLAG"
    else
        mflag="$PRECISE_FLAG"
    fi
    inc_dir="$(dirname "$src")"
    tag="${stem}_${ver_tag}_${mode}"
    air_path="${TMP_DIR}/${tag}.air"
    lib_path="${OUT_DIR}/${tag}.metallib"
    err_path="${TMP_DIR}/${tag}.err"
    ok_path="${TMP_DIR}/${tag}.ok"
    (
        if "$METAL_BIN" $std_flags $mflag -I "$inc_dir" -c "$src" -o "$air_path" 2>"$err_path" \
           && "$METALLIB_BIN" "$air_path" -o "$lib_path" 2>>"$err_path" \
           && [ -s "$lib_path" ]; then
            touch "$ok_path"
        else
            rm -f "$lib_path"
            echo "[quicksilver] warning: AOT precompile skipped for $(basename "$src") (${ver_tag}/${mode}):" >&2
            head -n 5 "$err_path" >&2 || true
        fi
    ) &
    i=$((i + 1))
done
wait

# Emit precompiled_metallibs.zig in fixed deterministic order.
{
    cat <<'EOF'
//! Auto-generated AOT precompiled Metal library table.
//! Loaded by `quicksilver` via `newLibraryWithData:` (zero runtime MSL JIT on static shaders).
pub const Entry = struct {
    name: []const u8,
    source_sha256: [32]u8,
    lang_ver: u32,
    math_mode: c_int,
    metallib: []const u8,
};

pub const entries: []const Entry = &.{
EOF
    i=0
    while [ "$i" -lt "$NUM_JOBS" ]; do
        src="${JOB_SRCS[$i]}"
        base="${JOB_NAMES[$i]}"
        stem="${JOB_STEMS[$i]}"
        ver_tag="${JOB_VER_TAGS[$i]}"
        mode="${JOB_MODES[$i]}"
        mode_int="${JOB_MODE_INTS[$i]}"
        lang_ver="${JOB_LANG_VERS[$i]}"
        tag="${stem}_${ver_tag}_${mode}"
        ok_path="${TMP_DIR}/${tag}.ok"
        lib_file="${tag}.metallib"
        if [ -f "$ok_path" ] && [ -s "${OUT_DIR}/${lib_file}" ]; then
            sha_hex="$(compute_sha256_hex "$src")"
            sha_bytes="$(hex_to_zig_bytes "$sha_hex")"
            cat <<EOF
    .{
        .name = "${base}",
        .source_sha256 = .{ ${sha_bytes} },
        .lang_ver = ${lang_ver},
        .math_mode = ${mode_int},
        .metallib = @embedFile("${lib_file}"),
    },
EOF
        fi
        i=$((i + 1))
    done
    echo "};"
} > "${OUT_ZIG}.tmp"

mv "${OUT_ZIG}.tmp" "${OUT_ZIG}"
