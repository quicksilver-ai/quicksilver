#!/usr/bin/env bash
# AOT-precompile static Metal shaders into .metallib and an evidence receipt (content-hash + mode keyed).
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <out_dir> [--depfile <path>] [--shader <metal_file>:<mode>[,<mode>] ... | <metal_file> ...]" >&2
    exit 1
fi

OUT_DIR="$1"
shift
DEPFILE=""
if [ "$#" -ge 1 ] && [ "$1" = "--depfile" ]; then
    if [ "$#" -lt 2 ]; then
        echo "[quicksilver] ERROR: --depfile requires a path" >&2
        exit 1
    fi
    DEPFILE="$2"
    shift 2
fi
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
    QS_ESC_INPUT="$1" LC_ALL=C awk '
        BEGIN {
            for (i = 1; i < 256; i++) ord[sprintf("%c", i)] = i
            s = ENVIRON["QS_ESC_INPUT"]
            n = length(s)
            for (i = 1; i <= n; i++) {
                c = ord[substr(s, i, 1)]
                if (c == 34) printf "\\\""
                else if (c == 92) printf "\\\\"
                else if (c == 8) printf "\\b"
                else if (c == 12) printf "\\f"
                else if (c == 10) printf "\\n"
                else if (c == 13) printf "\\r"
                else if (c == 9) printf "\\t"
                else if (c < 32 || c == 127) printf "\\u%04x", c
                else printf "%c", c
            }
        }
    '
}

zig_escape() {
    QS_ESC_INPUT="$1" LC_ALL=C awk '
        BEGIN {
            for (i = 1; i < 256; i++) ord[sprintf("%c", i)] = i
            s = ENVIRON["QS_ESC_INPUT"]
            n = length(s)
            for (i = 1; i <= n; i++) {
                c = ord[substr(s, i, 1)]
                if (c == 34) printf "\\\""
                else if (c == 92) printf "\\\\"
                else if (c >= 32 && c < 127) printf "%c", c
                else printf "\\x%02x", c
            }
        }
    '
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

strip_metal_comments() {
    LC_ALL=C awk -v sq="'" '
        BEGIN { in_block = 0 }
        {
            line = $0
            out = ""
            n = length(line)
            i = 1
            in_str = 0
            quote = ""
            prev = ""
            while (i <= n) {
                c = substr(line, i, 1)
                if (in_block) {
                    if (c == "*" && substr(line, i + 1, 1) == "/") {
                        in_block = 0
                        i += 2
                    } else {
                        i++
                    }
                } else if (in_str) {
                    out = out c
                    if (c == "\\" && i + 1 <= n) {
                        out = out substr(line, i + 1, 1)
                        i += 2
                    } else {
                        if (c == quote) in_str = 0
                        i++
                    }
                } else if (c == sq && prev ~ /[0-9A-Za-z_]/) {
                    # C++14 digit separator such as 1_000 style quotes, not a char literal
                    out = out c
                    prev = c
                    i++
                } else if (c == "\"" || c == sq) {
                    in_str = 1
                    quote = c
                    out = out c
                    prev = c
                    i++
                } else if (c == "/" && substr(line, i + 1, 1) == "/") {
                    break
                } else if (c == "/" && substr(line, i + 1, 1) == "*") {
                    in_block = 1
                    out = out " "
                    prev = " "
                    i += 2
                } else {
                    out = out c
                    prev = c
                    i++
                }
            }
            print out
        }
    ' "$1"
}

parse_metal_includes() {
    strip_metal_comments "$1" | LC_ALL=C awk '
        {
            line = $0
            if (match(line, /^[[:space:]]*#[[:space:]]*include[[:space:]]*/)) {
                rest = substr(line, RLENGTH + 1)
                if (substr(rest, 1, 1) == "<" && match(rest, /^<[^>]*>/)) {
                    printf "ANGLE\t%s\n", substr(rest, 2, RLENGTH - 2)
                } else if (substr(rest, 1, 1) == "\"" && match(rest, /^"[^"]*"/)) {
                    printf "QUOTE\t%s\n", substr(rest, 2, RLENGTH - 2)
                } else {
                    printf "BAD\t%s\n", rest
                }
            }
        }
    '
}

INC_PATHS=()
INC_MISSING=""
INC_BAD=""

# The compiler gets `-I dirname(src)`, so Clang resolves angle includes and
# nested quoted includes against that root as well as against the file's dir.
collect_local_includes() {
    local file="$1" root_dir="$2" dir kind inc cand resolved i seen
    dir="$(dirname "$file")"
    while IFS="$(printf '\t')" read -r kind inc; do
        if [ "$kind" = "BAD" ]; then
            INC_BAD="${file}: #include ${inc}"
            continue
        fi
        [ -n "$inc" ] || continue
        cand=""
        if [ "$kind" = "QUOTE" ]; then
            if [ -f "${dir}/${inc}" ]; then
                cand="${dir}/${inc}"
            elif [ -f "${root_dir}/${inc}" ]; then
                cand="${root_dir}/${inc}"
            else
                INC_MISSING="${dir}/${inc}"
                continue
            fi
        elif [ "$kind" = "ANGLE" ]; then
            if [ -f "${root_dir}/${inc}" ] && [ ! -d "${root_dir}/${inc}" ]; then
                cand="${root_dir}/${inc}"
            else
                continue
            fi
        else
            continue
        fi
        resolved="$(canonical_path "$cand")"
        seen=0
        if [ "${#INC_PATHS[@]}" -gt 0 ]; then
            for i in "${INC_PATHS[@]}"; do
                if [ "$i" = "$resolved" ]; then
                    seen=1
                    break
                fi
            done
        fi
        if [ "$seen" -eq 0 ]; then
            INC_PATHS+=("$resolved")
            collect_local_includes "$resolved" "$root_dir"
        fi
    done <<EOF
$(parse_metal_includes "$file")
EOF
}

detect_requires_metal4() {
    local file kind name
    local files=("$1")
    if [ "${#INC_PATHS[@]}" -gt 0 ]; then
        files+=("${INC_PATHS[@]}")
    fi
    for file in "${files[@]}"; do
        while IFS="$(printf '\t')" read -r kind name; do
            [ "$kind" = "ANGLE" ] || continue
            case "$name" in
                metal_tensor|MetalPerformancePrimitives/*)
                    printf '1'
                    return 0
                    ;;
            esac
        done <<EOF
$(parse_metal_includes "$file")
EOF
    done
    printf '0'
}

compute_sha256_hex() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

sha256_stdin_hex() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | awk '{print $1}'
    else
        sha256sum | awk '{print $1}'
    fi
}

canonical_path() {
    local p="$1" dir base
    if command -v realpath >/dev/null 2>&1; then
        if realpath "$p" 2>/dev/null; then
            return 0
        fi
    fi
    dir="$(cd "$(dirname "$p")" && pwd -P)" || return 1
    base="$(basename "$p")"
    printf '%s/%s' "$dir" "$base"
}

hex_to_zig_bytes() {
    printf '%s' "$1" | sed 's/../0x&, /g; s/, $//'
}

valid_modes() {
    case "$1" in
        fast|precise) return 0 ;;
        *) return 1 ;;
    esac
}

S_PATHS=()
S_DISPLAY=()
S_NAMES=()
S_SHA=()
S_CANON=()
S_INCLUDES=()
S_REQUIRES4=()
S_MODE_LISTS=()

JOB_SHADER=()
JOB_NAMES=()
JOB_CONTENT_SHA=()
JOB_MODES=()
JOB_MODE_INTS=()
JOB_STD_FLAGS=()
JOB_LANG_VERS=()
JOB_FLAGS=()
JOB_STATE=()
JOB_REASON=()
JOB_ARTIFACT_SHA=()

HAS_METAL4=0
METAL4_STD=""
METAL4_LANG_VER="0"
METAL32_STD=""
PRECISE_FLAG=""
FAST_FLAG=""
NO_METAL4_REASON="Metal 4 SDK unavailable (metal_tensor / MetalPerformancePrimitives probe failed)"
TOOLCHAIN_STATE="ok"
TOOLCHAIN_REASON=""
COMPILER_VERSION="absent"

# Material: flags NUL compiler version NUL, then for each file (source first):
# path NUL content bytes NUL.
compute_job_content_sha() {
    local j="$1" sidx="$2" file="$3" p
    {
        printf '%s\0' "${JOB_FLAGS[$j]}"
        printf '%s\0' "$COMPILER_VERSION"
        printf '%s\0' "${S_DISPLAY[$sidx]}"
        cat "$file"
        printf '\0'
        if [ -n "${S_INCLUDES[$sidx]}" ]; then
            while IFS= read -r p; do
                [ -n "$p" ] || continue
                printf '%s\0' "$(display_shader_path "$p")"
                cat "$p"
                printf '\0'
            done <<EOF
${S_INCLUDES[$sidx]}
EOF
        fi
    } | sha256_stdin_hex
}

make_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/ /\\ /g' -e 's/#/\\#/g'
}

# Write a Make depfile: <OUT_ZIG>: <source> <include> ... (Make-escaped).
write_depfile() {
    [ -n "$DEPFILE" ] || return 0
    local src p k esc
    mkdir -p "$(dirname "$DEPFILE")"
    esc=""
    if [ "${#S_PATHS[@]}" -gt 0 ]; then
        for src in "${S_PATHS[@]}"; do
            esc="${esc} $(make_escape "$src")"
        done
    fi
    k=0
    while [ "$k" -lt "${#S_INCLUDES[@]}" ]; do
        if [ -n "${S_INCLUDES[$k]}" ]; then
            while IFS= read -r p; do
                [ -n "$p" ] || continue
                esc="${esc} $(make_escape "$p")"
            done <<EOF
${S_INCLUDES[$k]}
EOF
        fi
        k=$((k + 1))
    done
    printf '%s:%s\n' "$(make_escape "$OUT_ZIG")" "$esc" > "${DEPFILE}.tmp"
    mv "${DEPFILE}.tmp" "$DEPFILE"
}

write_receipt() {
    local i n_compiled=0 n_unverified=0 n_failed=0 sidx inc_path inc_sha inc_first
    i=0
    while [ "$i" -lt "${#JOB_SHADER[@]}" ]; do
        case "${JOB_STATE[$i]}" in
            compiled) n_compiled=$((n_compiled + 1)) ;;
            unverified) n_unverified=$((n_unverified + 1)) ;;
            *) n_failed=$((n_failed + 1)) ;;
        esac
        i=$((i + 1))
    done
    {
        printf '{\n'
        printf '  "schema": "quicksilver/metallib-receipt/v3",\n'
        printf '  "toolchain": {"metal4_sdk": %s, "metal_toolchain": "%s", "metal_version": "%s"%s},\n' \
            "$( [ "$HAS_METAL4" -eq 1 ] && printf 'true' || printf 'false' )" \
            "$(json_escape "$TOOLCHAIN_STATE")" \
            "$(json_escape "$COMPILER_VERSION")" \
            "$( [ -n "$TOOLCHAIN_REASON" ] && printf ', "reason": "%s"' "$(json_escape "$TOOLCHAIN_REASON")" || true )"
        printf '  "summary": {"compiled": %d, "unverified": %d, "failed": %d},\n' \
            "$n_compiled" "$n_unverified" "$n_failed"
        printf '  "evidence": [\n'
        i=0
        while [ "$i" -lt "${#JOB_SHADER[@]}" ]; do
            sidx="${JOB_SHADER[$i]}"
            printf '    {"key": "%s", "source_path": "%s", "source_sha256": "%s", "content_sha256": "%s", "mode": "%s", "status": "%s", "flags": "%s", "includes": [' \
                "$(json_escape "${JOB_CONTENT_SHA[$i]}_${JOB_MODES[$i]}")" "$(json_escape "${S_DISPLAY[$sidx]}")" \
                "$(json_escape "${S_SHA[$sidx]}")" "$(json_escape "${JOB_CONTENT_SHA[$i]}")" \
                "${JOB_MODES[$i]}" "${JOB_STATE[$i]}" "$(json_escape "${JOB_FLAGS[$i]}")"
            inc_first=1
            if [ -n "${S_INCLUDES[$sidx]}" ]; then
                while IFS= read -r inc_path; do
                    [ -n "$inc_path" ] || continue
                    inc_sha="$(compute_sha256_hex "$inc_path")"
                    if [ "$inc_first" -eq 0 ]; then
                        printf ', '
                    fi
                    printf '{"path": "%s", "sha256": "%s"}' "$(json_escape "$(display_shader_path "$inc_path")")" "$inc_sha"
                    inc_first=0
                done <<EOF
${S_INCLUDES[$sidx]}
EOF
            fi
            printf ']'
            if [ "${JOB_STATE[$i]}" = "compiled" ]; then
                printf ', "artifact_sha256": "%s"' "$(json_escape "${JOB_ARTIFACT_SHA[$i]}")"
            else
                printf ', "reason": "%s"' "$(json_escape "${JOB_REASON[$i]}")"
            fi
            if [ "$i" -lt "$(( ${#JOB_SHADER[@]} - 1 ))" ]; then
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
    write_depfile
    exit 0
fi

S_ARG_PATHS=()
S_ARG_MODES=()
if [ "$1" = "--shader" ]; then
    while [ "$#" -gt 0 ]; do
        if [ "$1" != "--shader" ]; then
            echo "[quicksilver] ERROR: precompile arguments must be --shader <path>:<modes> groups; got: $1" >&2
            rm -f "$OUT_ZIG" "$OUT_RECEIPT"
            exit 1
        fi
        if [ "$#" -lt 2 ]; then
            echo "[quicksilver] ERROR: --shader requires <path>:<modes>" >&2
            rm -f "$OUT_ZIG" "$OUT_RECEIPT"
            exit 1
        fi
        case "$2" in
            *:*) ;;
            *)
                echo "[quicksilver] ERROR: --shader spec missing :<modes>: $2" >&2
                rm -f "$OUT_ZIG" "$OUT_RECEIPT"
                exit 1
                ;;
        esac
        S_ARG_PATHS+=("${2%:*}")
        S_ARG_MODES+=("${2##*:}")
        shift 2
    done
else
    for arg in "$@"; do
        S_ARG_PATHS+=("$arg")
        S_ARG_MODES+=("precise")
    done
fi

for idx in "${!S_ARG_PATHS[@]}"; do
    src="${S_ARG_PATHS[$idx]}"
    modes_csv="${S_ARG_MODES[$idx]}"
    if [ ! -f "$src" ]; then
        echo "[quicksilver] ERROR: precompile input not found: $src" >&2
        rm -f "$OUT_ZIG" "$OUT_RECEIPT"
        exit 1
    fi
    if [ -z "$modes_csv" ]; then
        echo "[quicksilver] ERROR: empty mode list for shader: $src" >&2
        rm -f "$OUT_ZIG" "$OUT_RECEIPT"
        exit 1
    fi
    modes_norm=""
    case "$modes_csv" in
        ,*|*,|*,,*)
            echo "[quicksilver] ERROR: empty mode token in '$modes_csv' for $src" >&2
            rm -f "$OUT_ZIG" "$OUT_RECEIPT"
            exit 1
            ;;
    esac
    old_ifs="$IFS"
    IFS=','
    set -f
    for m in $modes_csv; do
        if ! valid_modes "$m"; then
            set +f
            IFS="$old_ifs"
            echo "[quicksilver] ERROR: unknown shader mode '$m' for $src (allowed: fast, precise)" >&2
            rm -f "$OUT_ZIG" "$OUT_RECEIPT"
            exit 1
        fi
        case " $modes_norm " in
            *" $m "*) ;;
            *) modes_norm="${modes_norm:+$modes_norm }$m" ;;
        esac
    done
    set +f
    IFS="$old_ifs"
    base="$(basename "$src")"
    INC_PATHS=()
    INC_MISSING=""
    INC_BAD=""
    collect_local_includes "$src" "$(dirname "$src")"
    if [ -n "$INC_BAD" ]; then
        echo "[quicksilver] ERROR: unparsable #include (not <...> or \"...\"): $INC_BAD" >&2
        rm -f "$OUT_ZIG" "$OUT_RECEIPT"
        exit 1
    fi
    if [ -n "$INC_MISSING" ]; then
        echo "[quicksilver] ERROR: local include not found for $src: $INC_MISSING" >&2
        rm -f "$OUT_ZIG" "$OUT_RECEIPT"
        exit 1
    fi
    requires4="$(detect_requires_metal4 "$src")"
    includes_nl=""
    if [ "${#INC_PATHS[@]}" -gt 0 ]; then
        for inc_p in "${INC_PATHS[@]}"; do
            includes_nl="${includes_nl}${inc_p}
"
        done
        includes_nl="${includes_nl%
}"
    fi
    S_PATHS+=("$src")
    S_DISPLAY+=("$(display_shader_path "$src")")
    S_NAMES+=("$base")
    S_SHA+=("$(compute_sha256_hex "$src")")
    S_CANON+=("$(canonical_path "$src")")
    S_INCLUDES+=("$includes_nl")
    S_REQUIRES4+=("$requires4")
    S_MODE_LISTS+=("$modes_norm")
done

s_count="${#S_PATHS[@]}"
i=0
while [ "$i" -lt "$s_count" ]; do
    j=$((i + 1))
    while [ "$j" -lt "$s_count" ]; do
        dup_kind=""
        if [ "${S_CANON[$i]}" = "${S_CANON[$j]}" ] || [ "${S_PATHS[$i]}" -ef "${S_PATHS[$j]}" ]; then
            dup_kind="canonical path"
        elif [ "${S_NAMES[$i]}" = "${S_NAMES[$j]}" ]; then
            dup_kind="basename (${S_NAMES[$i]})"
        elif [ "${S_SHA[$i]}" = "${S_SHA[$j]}" ]; then
            dup_kind="source sha256 (${S_SHA[$i]})"
        fi
        if [ -n "$dup_kind" ]; then
            echo "[quicksilver] ERROR: duplicate precompile inputs refused: ${S_DISPLAY[$i]} and ${S_DISPLAY[$j]} share a ${dup_kind}" >&2
            rm -f "$OUT_ZIG" "$OUT_RECEIPT"
            exit 1
        fi
        j=$((j + 1))
    done
    i=$((i + 1))
done

si=0
while [ "$si" -lt "$s_count" ]; do
    base="${S_NAMES[$si]}"
    for mode in ${S_MODE_LISTS[$si]}; do
        mode_int=1
        if [ "$mode" = "fast" ]; then
            mode_int=0
        fi
        JOB_SHADER+=("$si")
        JOB_NAMES+=("$base")
        JOB_CONTENT_SHA+=("")
        JOB_MODES+=("$mode")
        JOB_MODE_INTS+=("$mode_int")
        JOB_STD_FLAGS+=("")
        JOB_LANG_VERS+=("0")
        JOB_FLAGS+=("")
        JOB_STATE+=("pending")
        JOB_REASON+=("")
        JOB_ARTIFACT_SHA+=("")
    done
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

write_depfile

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

if [ "$TOOLCHAIN_STATE" = "ok" ]; then
    COMPILER_VERSION="$("$METAL_BIN" --version 2>/dev/null | head -n 1 | tr -s '[:space:]' ' ' | sed 's/ $//' || true)"
    if [ -z "$COMPILER_VERSION" ]; then
        echo "[quicksilver] ERROR: cannot determine metal compiler version (--version produced no output)" >&2
        rm -f "$OUT_ZIG" "$OUT_RECEIPT"
        exit 1
    fi
fi

if [ "$TOOLCHAIN_STATE" = "absent" ]; then
    echo "INCOMPLETE: Metal toolchain unavailable — AOT metallib verification unverified (${TOOLCHAIN_REASON})" >&2
    j=0
    while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
        sidx="${JOB_SHADER[$j]}"
        JOB_STATE[$j]="unverified"
        JOB_REASON[$j]="Metal toolchain unavailable (${TOOLCHAIN_REASON})"
        JOB_CONTENT_SHA[$j]="$(compute_job_content_sha "$j" "$sidx" "${S_PATHS[$sidx]}")"
        j=$((j + 1))
    done
    i=0
    while [ "$i" -lt "$s_count" ]; do
        echo "unverified: ${S_DISPLAY[$i]} (Metal toolchain unavailable (${TOOLCHAIN_REASON}))" >&2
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
while [ "$si" -lt "$s_count" ]; do
    if [ "${S_REQUIRES4[$si]}" -eq 1 ] && [ "$HAS_METAL4" -ne 1 ]; then
        echo "unverified: ${S_DISPLAY[$si]} (${NO_METAL4_REASON})" >&2
    fi
    si=$((si + 1))
done

j=0
while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
    sidx="${JOB_SHADER[$j]}"
    if [ "${S_REQUIRES4[$sidx]}" -eq 1 ] && [ "$HAS_METAL4" -ne 1 ]; then
        JOB_STATE[$j]="unverified"
        JOB_REASON[$j]="$NO_METAL4_REASON"
        JOB_FLAGS[$j]=""
    else
        if [ "${S_REQUIRES4[$sidx]}" -eq 1 ]; then
            JOB_STD_FLAGS[$j]="$METAL4_STD"
            JOB_LANG_VERS[$j]="$METAL4_LANG_VER"
        else
            JOB_STD_FLAGS[$j]="$METAL32_STD"
            JOB_LANG_VERS[$j]="0"
        fi
        if [ "${JOB_MODES[$j]}" = "fast" ]; then
            JOB_FLAGS[$j]="${JOB_STD_FLAGS[$j]} $FAST_FLAG"
        else
            JOB_FLAGS[$j]="${JOB_STD_FLAGS[$j]} $PRECISE_FLAG"
        fi
    fi
    JOB_CONTENT_SHA[$j]="$(compute_job_content_sha "$j" "$sidx" "${S_PATHS[$sidx]}")"
    j=$((j + 1))
done

j=0
while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
    if [ "${JOB_STATE[$j]}" = "pending" ]; then
        sidx="${JOB_SHADER[$j]}"
        src="${S_PATHS[$sidx]}"
        content_sha="${JOB_CONTENT_SHA[$j]}"
        mode="${JOB_MODES[$j]}"
        key="${content_sha}_${mode}"
        inc_dir="$(dirname "$src")"
        air_path="${TMP_DIR}/${key}.air"
        lib_file="${key}.metallib"
        lib_path="${OUT_DIR}/${lib_file}"
        err_path="${TMP_DIR}/${key}.err"
        ok_path="${TMP_DIR}/${key}.ok"
        rm -f "$air_path" "$err_path" "$ok_path" "$lib_path"
        (
            if "$METAL_BIN" ${JOB_FLAGS[$j]} -I "$inc_dir" -c "$src" -o "$air_path" >"$err_path" 2>&1 \
               && "$METALLIB_BIN" "$air_path" -o "$lib_path" >>"$err_path" 2>&1 \
               && [ -s "$lib_path" ]; then
                touch "$ok_path"
            else
                rm -f "$lib_path"
            fi
        ) &
    fi
    j=$((j + 1))
done
wait

NUM_FAILED=0
FAILED_SHADERS=""
j=0
while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
    if [ "${JOB_STATE[$j]}" = "pending" ]; then
        key="${JOB_CONTENT_SHA[$j]}_${JOB_MODES[$j]}"
        lib_path="${OUT_DIR}/${key}.metallib"
        ok_path="${TMP_DIR}/${key}.ok"
        err_path="${TMP_DIR}/${key}.err"
        if [ -f "$ok_path" ] && [ -s "$lib_path" ]; then
            JOB_STATE[$j]="compiled"
            JOB_ARTIFACT_SHA[$j]="$(compute_sha256_hex "$lib_path")"
        else
            NUM_FAILED=$((NUM_FAILED + 1))
            JOB_STATE[$j]="failed"
            JOB_REASON[$j]="AOT compile/link failed"
            echo "[quicksilver] ERROR: AOT precompile failed for ${S_DISPLAY[${JOB_SHADER[$j]}]} (${JOB_MODES[$j]}) [key ${key}]:" >&2
            if [ -s "$err_path" ]; then
                cat "$err_path" >&2
            else
                echo "  (compiler produced no output; expected non-empty metallib)" >&2
            fi
            FAILED_SHADERS="${FAILED_SHADERS} ${JOB_NAMES[$j]}(${JOB_MODES[$j]})"
        fi
    fi
    j=$((j + 1))
done

if [ "$NUM_FAILED" -gt 0 ]; then
    rm -f "$OUT_ZIG"
    write_receipt
    echo "[quicksilver] ERROR: ${NUM_FAILED} AOT precompile target(s) failed (${FAILED_SHADERS# }); refusing to omit broken shaders" >&2
    exit 1
fi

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
    while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
        if [ "${JOB_STATE[$j]}" = "compiled" ]; then
            sidx="${JOB_SHADER[$j]}"
            base="${JOB_NAMES[$j]}"
            mode_int="${JOB_MODE_INTS[$j]}"
            lang_ver="${JOB_LANG_VERS[$j]}"
            lib_file="${JOB_CONTENT_SHA[$j]}_${JOB_MODES[$j]}.metallib"
            sha_hex="${S_SHA[$sidx]}"
            sha_bytes="$(hex_to_zig_bytes "$sha_hex")"
            cat <<EOF
    .{
        .name = "$(zig_escape "$base")",
        .source_sha256 = .{ ${sha_bytes} },
        .lang_ver = ${lang_ver},
        .math_mode = ${mode_int},
        .metallib = @embedFile("$(zig_escape "$lib_file")"),
    },
EOF
        fi
        j=$((j + 1))
    done
    echo "};"
} > "${OUT_ZIG}.tmp"

mv "${OUT_ZIG}.tmp" "${OUT_ZIG}"
write_receipt
