#!/usr/bin/env bash
# AOT-precompile static Metal shaders into .metallib + receipt; no silent omissions.
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <out_dir> [metal_file ...]" >&2
    exit 1
fi

OUT_DIR="$1"
shift
mkdir -p "$OUT_DIR"

OUT_ZIG="${OUT_DIR}/precompiled_metallibs.zig"
OUT_RECEIPT="${OUT_DIR}/precompiled_metallibs.receipt.json"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

is_ci_or_required() {
    [ -n "${CI:-}" ] || [ "${QS_REQUIRE_METAL_AOT:-}" = "1" ]
}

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

json_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/	/\\t/g'
}

display_shader_path() {
    local p="$1"
    case "$p" in
        "$REPO_ROOT"/*) p="${p#"$REPO_ROOT"/}" ;;
    esac
    while [ "${p#./}" != "$p" ]; do
        p="${p#./}"
    done
    printf '%s' "$p"
}

shader_modes() {
    local base="$1" requires4="$2"
    case "$base" in
        qs_ops.metal|qs_elem_ops.metal|qs_nax_ops.metal|qs_mlx_nax_qmm.metal|qs_mlx_nax_sdpa.metal|qs_mlx_nax_gemm_thin.metal)
            printf '%s' "fast precise"
            ;;
        *)
            if [ "$requires4" -eq 1 ]; then
                printf '%s' "fast precise"
            else
                printf '%s' "precise"
            fi
            ;;
    esac
}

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

S_PATHS=()
S_DISPLAY=()
S_NAMES=()
S_STEMS=()
S_REQUIRES4=()
S_MODES=()
S_STATE=()
S_REASON=()

JOB_SHADER=()
JOB_SRCS=()
JOB_NAMES=()
JOB_STEMS=()
JOB_MODES=()
JOB_MODE_INTS=()
JOB_STD_FLAGS=()
JOB_LANG_VERS=()

HAS_METAL4=0
METAL4_STD=""
METAL4_LANG_VER="0"
METAL32_STD=""
PRECISE_FLAG=""
FAST_FLAG=""
NO_METAL4_REASON="Metal 4 SDK unavailable (metal_tensor / MetalPerformancePrimitives probe failed)"
TOOLCHAIN_STATE="ok"
TOOLCHAIN_REASON=""

write_receipt() {
    local verdict="proved" passed="true"
    local n_proved=0 n_unverified=0 n_failed=0 i
    i=0
    while [ "$i" -lt "${#S_PATHS[@]}" ]; do
        case "${S_STATE[$i]}" in
            proved) n_proved=$((n_proved + 1)) ;;
            unverified) n_unverified=$((n_unverified + 1)) ;;
            *) n_failed=$((n_failed + 1)) ;;
        esac
        i=$((i + 1))
    done
    if [ "$n_failed" -gt 0 ] || [ "$n_unverified" -gt 0 ]; then
        verdict="unverified"
        passed="false"
    fi
    {
        printf '{\n'
        printf '  "schema": "quicksilver/metallib-receipt/v1",\n'
        printf '  "expected_shaders": ['
        i=0
        while [ "$i" -lt "${#S_PATHS[@]}" ]; do
            if [ "$i" -gt 0 ]; then printf ', '; fi
            printf '"%s"' "$(json_escape "${S_DISPLAY[$i]}")"
            i=$((i + 1))
        done
        printf '],\n'
        printf '  "toolchain": {"metal4_sdk": %s, "metal_toolchain": "%s"%s},\n' \
            "$( [ "$HAS_METAL4" -eq 1 ] && printf 'true' || printf 'false' )" \
            "$(json_escape "$TOOLCHAIN_STATE")" \
            "$( [ -n "$TOOLCHAIN_REASON" ] && printf ', "reason": "%s"' "$(json_escape "$TOOLCHAIN_REASON")" || true )"
        printf '  "summary": {"proved": %d, "unverified": %d, "failed": %d},\n' \
            "$n_proved" "$n_unverified" "$n_failed"
        printf '  "verdict": "%s",\n' "$verdict"
        printf '  "passed": %s,\n' "$passed"
        printf '  "shaders": [\n'
        i=0
        while [ "$i" -lt "${#S_PATHS[@]}" ]; do
            printf '    {"shader": "%s", "name": "%s", "status": "%s", "modes": [' \
                "$(json_escape "${S_DISPLAY[$i]}")" "$(json_escape "${S_NAMES[$i]}")" "${S_STATE[$i]}"
            first=1
            for mode in ${S_MODES[$i]}; do
                if [ "$first" -eq 0 ]; then printf ', '; fi
                printf '"%s"' "$mode"
                first=0
            done
            printf ']'
            if [ "${S_STATE[$i]}" = "proved" ]; then
                printf ', "outputs": ['
                first=1
                j=0
                while [ "$j" -lt "${#JOB_SRCS[@]}" ]; do
                    if [ "${JOB_SHADER[$j]}" -eq "$i" ]; then
                        if [ "$first" -eq 0 ]; then printf ', '; fi
                        lib_file="${JOB_STEMS[$j]}_${JOB_MODES[$j]}.metallib"
                        sha_hex="$(compute_sha256_hex "${S_PATHS[$i]}")"
                        printf '{"mode": "%s", "metallib": "%s", "source_sha256": "%s", "lang_ver": %s}' \
                            "${JOB_MODES[$j]}" "$lib_file" "$sha_hex" "${JOB_LANG_VERS[$j]}"
                        first=0
                    fi
                    j=$((j + 1))
                done
                printf ']'
            else
                printf ', "reason": "%s"' "$(json_escape "${S_REASON[$i]}")"
            fi
            if [ "$i" -lt "$(( ${#S_PATHS[@]} - 1 ))" ]; then
                printf '},\n'
            else
                printf '}\n'
            fi
            i=$((i + 1))
        done
        printf '  ]\n'
        printf '}\n'
    } > "${OUT_RECEIPT}.tmp"
    mv "${OUT_RECEIPT}.tmp" "$OUT_RECEIPT"
}

if [ "$#" -eq 0 ]; then
    write_stub
    exit 0
fi

si=0
for src in "$@"; do
    if [ ! -f "$src" ]; then
        echo "[quicksilver] ERROR: precompile input not found: $src" >&2
        rm -f "$OUT_ZIG" "$OUT_RECEIPT"
        exit 1
    fi
    base="$(basename "$src")"
    stem="${base%.metal}"
    requires4=0
    if grep -qE '#include[[:space:]]*<(metal_tensor|MetalPerformancePrimitives/)' "$src"; then
        requires4=1
    fi
    S_PATHS+=("$src")
    S_DISPLAY+=("$(display_shader_path "$src")")
    S_NAMES+=("$base")
    S_STEMS+=("$stem")
    S_REQUIRES4+=("$requires4")
    S_MODES+=("$(shader_modes "$base" "$requires4")")
    S_STATE+=("unverified")
    S_REASON+=("")
    si=$((si + 1))
done

if ! command -v xcrun >/dev/null 2>&1; then
    TOOLCHAIN_STATE="absent"
    TOOLCHAIN_REASON="xcrun not found"
else
    METAL_BIN="$(xcrun -sdk macosx --find metal 2>/dev/null || true)"
    METALLIB_BIN="$(xcrun -sdk macosx --find metallib 2>/dev/null || true)"
    if [ -z "$METAL_BIN" ] || [ -z "$METALLIB_BIN" ]; then
        TOOLCHAIN_STATE="absent"
        TOOLCHAIN_REASON="metal or metallib not found via xcrun"
    fi
fi

if [ "$TOOLCHAIN_STATE" = "ok" ]; then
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

    PROBE32_LOG="${TMP_DIR}/probe32.log"
    if "$METAL_BIN" -std=metal3.2 -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe32.air" >"$PROBE32_LOG" 2>&1 \
       && "$METALLIB_BIN" "${TMP_DIR}/probe32.air" -o "${TMP_DIR}/probe32.metallib" >>"$PROBE32_LOG" 2>&1; then
        METAL32_STD="-std=metal3.2"
    elif "$METAL_BIN" -std=metal3.2 -mmacosx-version-min=15.0 -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe32.air" >>"$PROBE32_LOG" 2>&1 \
       && "$METALLIB_BIN" "${TMP_DIR}/probe32.air" -o "${TMP_DIR}/probe32.metallib" >>"$PROBE32_LOG" 2>&1; then
        METAL32_STD="-std=metal3.2 -mmacosx-version-min=15.0"
    else
        if [ -s "$PROBE32_LOG" ]; then
            head -n 20 "$PROBE32_LOG" >&2 || true
        fi
        TOOLCHAIN_STATE="absent"
        TOOLCHAIN_REASON="Metal 3.2 probe compile/link failed"
    fi
fi

if [ "$TOOLCHAIN_STATE" = "absent" ]; then
    echo "INCOMPLETE: Metal toolchain unavailable — AOT metallib verification unverified (${TOOLCHAIN_REASON})" >&2
    i=0
    while [ "$i" -lt "${#S_PATHS[@]}" ]; do
        S_STATE[$i]="unverified"
        S_REASON[$i]="Metal toolchain unavailable (${TOOLCHAIN_REASON})"
        echo "unverified: ${S_DISPLAY[$i]} (${S_REASON[$i]})" >&2
        i=$((i + 1))
    done
    write_receipt
    if is_ci_or_required; then
        echo "[quicksilver] ERROR: AOT metallib verification is required (CI=${CI:-unset}, QS_REQUIRE_METAL_AOT=${QS_REQUIRE_METAL_AOT:-unset}); failing closed." >&2
        rm -f "$OUT_ZIG"
        exit 1
    fi
    write_stub
    exit 0
fi

# Probe 2: prefer -fmetal-math-mode=safe / -fmetal-math-mode=fast (exact match to MTLMathModeSafe/Fast),
# falling back to -fmath-mode=safe / -fno-fast-math on older toolchains. Always pass -O2.
if "$METAL_BIN" $METAL32_STD -O2 -fmetal-math-mode=safe -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_safe.air" >/dev/null 2>&1 \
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

# Probe 3: check Metal 4.1 / 4.0 + MPP (<metal_tensor> + MetalPerformancePrimitives.h) support.
# Prefer the exact highest Metal 4.x version supported by the build host toolchain and tag each
# Metal 4 .metallib with its MTLLanguageVersion so runtime never loads a mismatched MPP ABI.
cat > "${TMP_DIR}/probe40.metal" <<'EOF'
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
kernel void qs_probe40() {}
EOF

if "$METAL_BIN" -std=metal4.1 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.1"
    METAL4_LANG_VER="0x00040001"
elif "$METAL_BIN" -std=metal4.1 -mmacosx-version-min=27.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.1 -mmacosx-version-min=27.0"
    METAL4_LANG_VER="0x00040001"
elif "$METAL_BIN" -std=metal4.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.0"
    METAL4_LANG_VER="0x00040000"
elif "$METAL_BIN" -std=metal4.0 -mmacosx-version-min=26.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.0 -mmacosx-version-min=26.0"
    METAL4_LANG_VER="0x00040000"
fi

si=0
while [ "$si" -lt "${#S_PATHS[@]}" ]; do
    src="${S_PATHS[$si]}"
    base="${S_NAMES[$si]}"
    stem="${S_STEMS[$si]}"
    requires4="${S_REQUIRES4[$si]}"
    if [ "$requires4" -eq 1 ] && [ "$HAS_METAL4" -ne 1 ]; then
        S_STATE[$si]="unverified"
        S_REASON[$si]="$NO_METAL4_REASON"
        echo "unverified: ${S_DISPLAY[$si]} (${S_REASON[$si]})" >&2
        si=$((si + 1))
        continue
    fi
    if [ "$requires4" -eq 1 ]; then
        std_flags="$METAL4_STD"
        lang_ver="$METAL4_LANG_VER"
    else
        std_flags="$METAL32_STD"
        lang_ver="0"
    fi
    for mode in ${S_MODES[$si]}; do
        mode_int=1
        if [ "$mode" = "fast" ]; then
            mode_int=0
        fi
        JOB_SHADER+=("$si")
        JOB_SRCS+=("$src")
        JOB_NAMES+=("$base")
        JOB_STEMS+=("$stem")
        JOB_MODES+=("$mode")
        JOB_MODE_INTS+=("$mode_int")
        JOB_STD_FLAGS+=("$std_flags")
        JOB_LANG_VERS+=("$lang_ver")
    done
    si=$((si + 1))
done

NUM_JOBS="${#JOB_SRCS[@]}"

j=0
while [ "$j" -lt "$NUM_JOBS" ]; do
    src="${JOB_SRCS[$j]}"
    stem="${JOB_STEMS[$j]}"
    mode="${JOB_MODES[$j]}"
    std_flags="${JOB_STD_FLAGS[$j]}"
    if [ "$mode" = "fast" ]; then
        mflag="$FAST_FLAG"
    else
        mflag="$PRECISE_FLAG"
    fi
    inc_dir="$(dirname "$src")"
    air_path="${TMP_DIR}/${stem}_${mode}.air"
    lib_path="${OUT_DIR}/${stem}_${mode}.metallib"
    err_path="${TMP_DIR}/${stem}_${mode}.err"
    ok_path="${TMP_DIR}/${stem}_${mode}.ok"
    (
        if "$METAL_BIN" $std_flags $mflag -I "$inc_dir" -c "$src" -o "$air_path" >"$err_path" 2>&1 \
           && "$METALLIB_BIN" "$air_path" -o "$lib_path" >>"$err_path" 2>&1 \
           && [ -s "$lib_path" ]; then
            touch "$ok_path"
        else
            rm -f "$lib_path"
        fi
    ) &
    j=$((j + 1))
done
wait

NUM_FAILED=0
FAILED_SHADERS=""
j=0
while [ "$j" -lt "$NUM_JOBS" ]; do
    ok_path="${TMP_DIR}/${JOB_STEMS[$j]}_${JOB_MODES[$j]}.ok"
    if [ ! -f "$ok_path" ]; then
        NUM_FAILED=$((NUM_FAILED + 1))
        sidx="${JOB_SHADER[$j]}"
        if [ -z "${S_REASON[$sidx]:-}" ]; then
            S_REASON[$sidx]="AOT compile/link failed"
        fi
        S_STATE[$sidx]="failed"
        err_path="${TMP_DIR}/${JOB_STEMS[$j]}_${JOB_MODES[$j]}.err"
        echo "[quicksilver] ERROR: AOT precompile failed for ${JOB_NAMES[$j]} (${JOB_MODES[$j]}):" >&2
        if [ -s "$err_path" ]; then
            cat "$err_path" >&2
        else
            echo "  (compiler produced no output; expected non-empty metallib)" >&2
        fi
        FAILED_SHADERS="${FAILED_SHADERS} ${JOB_NAMES[$j]}(${JOB_MODES[$j]})"
    fi
    j=$((j + 1))
done

si=0
while [ "$si" -lt "${#S_PATHS[@]}" ]; do
    if [ "${S_STATE[$si]}" != "failed" ]; then
        if [ "${S_STATE[$si]}" = "unverified" ] && [ -n "${S_REASON[$si]}" ]; then
            :
        else
            S_STATE[$si]="proved"
        fi
    fi
    si=$((si + 1))
done

if [ "$NUM_FAILED" -gt 0 ]; then
    rm -f "$OUT_ZIG"
    write_receipt
    echo "[quicksilver] ERROR: ${NUM_FAILED} AOT precompile target(s) failed (${FAILED_SHADERS# }); refusing to omit broken shaders" >&2
    exit 1
fi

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
    j=0
    while [ "$j" -lt "$NUM_JOBS" ]; do
        src="${JOB_SRCS[$j]}"
        base="${JOB_NAMES[$j]}"
        stem="${JOB_STEMS[$j]}"
        mode="${JOB_MODES[$j]}"
        mode_int="${JOB_MODE_INTS[$j]}"
        lang_ver="${JOB_LANG_VERS[$j]}"
        lib_file="${stem}_${mode}.metallib"
        if [ -s "${OUT_DIR}/${lib_file}" ]; then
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
        j=$((j + 1))
    done
    echo "};"
} > "${OUT_ZIG}.tmp"

mv "${OUT_ZIG}.tmp" "${OUT_ZIG}"
write_receipt
