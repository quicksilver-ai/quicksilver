#!/usr/bin/env bash
# Regression test: a header-only edit re-runs the precompile-metallibs Run step
# through the repo's shared build/metallibs.zig helper (addPrecompileStep).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PRECOMPILE="$ROOT/scripts/precompile_metallibs.sh"
HELPER="$ROOT/build/metallibs.zig"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c06-depfile.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

mock="$TMP/mock"
mkdir -p "$mock"
cat > "$mock/xcrun" <<'EOF'
#!/bin/sh
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && [ "$3" = "--find" ]; then
  case "$4" in
    metal) printf '%s\n' "$MOCK_TOOLS/metal" ;;
    metallib) printf '%s\n' "$MOCK_TOOLS/metallib" ;;
    *) exit 1 ;;
  esac
  exit 0
fi
exit 1
EOF
cat > "$mock/metal" <<'EOF'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Apple metal version 32023.1 (mock)"
  exit 0
fi
out=""; src=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -I) shift 2 ;;
    -std=metal4*) shift ;;
    *) shift ;;
  esac
done
case "$src" in
  *probe40*) exit 1 ;;
esac
if [ -n "${MOCK_LOG:-}" ]; then
  printf 'metal %s\n' "$src" >> "$MOCK_LOG"
fi
[ -n "$out" ] || exit 1
printf 'air\n' > "$out"
exit 0
EOF
cat > "$mock/metallib" <<'EOF'
#!/bin/sh
out=""; in=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -*) shift ;;
    *) in="$1"; shift ;;
  esac
done
if [ -z "$in" ] || [ ! -s "$in" ]; then
  exit 1
fi
/bin/cp "$in" "$out"
EOF
chmod 755 "$mock/xcrun" "$mock/metal" "$mock/metallib"

make_project() {
  local dir="$1" mode="$2"
  mkdir -p "$dir/src" "$dir/build" "$dir/scripts"
  cp "$PRECOMPILE" "$dir/scripts/precompile_metallibs.sh"
  chmod 755 "$dir/scripts/precompile_metallibs.sh"
  cat > "$dir/src/s.metal" <<'EOF'
#include "hdr.h"
kernel void k() {}
EOF
  printf '// header v1\n' > "$dir/src/hdr.h"
  if [ "$mode" = "real" ]; then
    cp "$HELPER" "$dir/build/metallibs.zig"
    cat > "$dir/build.zig" <<'ZIG'
const std = @import("std");
const metallibs = @import("build/metallibs.zig");
pub fn build(b: *std.Build) void {
    const shaders = [_]metallibs.PrecompiledMetalShader{
        .{ .path = "src/s.metal", .modes = "precise" },
    };
    const precompile = metallibs.addPrecompileStep(b, b.path(""), &shaders);
    const step = b.step("precompile-only", "run the real repo precompile helper");
    step.dependOn(&precompile.run.step);
}
ZIG
  else
    cat > "$dir/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const cmd = b.addSystemCommand(&.{"bash"});
    cmd.setName("precompile-metallibs");
    cmd.addFileArg(b.path("scripts/precompile_metallibs.sh"));
    _ = cmd.addOutputDirectoryArg2("precompiled_metallibs", .{});
    cmd.addArg("--shader");
    cmd.addFileArg2(b.path("src/s.metal"), .{ .suffix = ":precise" });
    const step = b.step("precompile-only", "control without --depfile");
    step.dependOn(&cmd.step);
}
ZIG
  fi
}

# The mock logs one `metal <src>` line per compile; D01/D02 build one mode (`precise`),
# so 1 compile run = 1 matching line.
count_runs() {
  local log="$1"
  if [ -f "$log" ]; then
    grep -c 's.metal' "$log" || true
  else
    echo 0
  fi
}

run_case() {
  local label="$1" mode="$2"
  local proj="$TMP/proj-$label"
  local cache="$TMP/cache-$label"
  local log="$TMP/metal-$label.log"
  make_project "$proj" "$mode"
  local rc=0
  (cd "$proj" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock:$PATH" MOCK_TOOLS="$mock" MOCK_LOG="$log" \
    zig build precompile-only --cache-dir "$cache" >"$TMP/$label-1.out" 2>&1) || rc=$?
  local n1=0
  n1="$(count_runs "$log")"
  printf '// header v2\n' > "$proj/src/hdr.h"
  local rc2=0
  (cd "$proj" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock:$PATH" MOCK_TOOLS="$mock" MOCK_LOG="$log" \
    zig build precompile-only --cache-dir "$cache" >"$TMP/$label-2.out" 2>&1) || rc2=$?
  local n2=0
  n2="$(count_runs "$log")"
  echo "$label runs after build1=$n1 after header-edit=$n2 rc=$rc/$rc2"
  if [ "$rc" -ne 0 ] || [ "$rc2" -ne 0 ]; then
    echo "--- $label build1 output ---" >&2
    cat "$TMP/$label-1.out" >&2 || true
    echo "--- $label build2 output ---" >&2
    cat "$TMP/$label-2.out" >&2 || true
  fi
}

if [ -f "$HELPER" ] && grep -Fq '@import("build/metallibs.zig")' "$ROOT/build.zig" && grep -Fq 'metallibs.addPrecompileStep(' "$ROOT/build.zig"; then
  pass "D00 build.zig delegates precompile wiring to build/metallibs.zig"
else
  fail "D00 build.zig delegates precompile wiring to build/metallibs.zig" "missing helper import or call in build.zig"
fi

rc_a=0
out_a="$(run_case real-helper real)" || rc_a=$?
echo "$out_a"
runs_after_edit="$(printf '%s' "$out_a" | sed -n 's/.*after header-edit=\([0-9]*\).*/\1/p')"
runs_before="$(printf '%s' "$out_a" | sed -n 's/.*after build1=\([0-9]*\).*/\1/p')"
if [ "$rc_a" -eq 0 ] && [ "$runs_before" = "1" ] && [ "$runs_after_edit" = "2" ]; then
  pass "D01 header-only edit re-runs real build/metallibs.zig precompile step"
else
  fail "D01 header-only edit re-runs real build/metallibs.zig precompile step" "$out_a"
fi

rc_b=0
out_b="$(run_case without-depfile control)" || rc_b=$?
echo "$out_b"
runs_before_b="$(printf '%s' "$out_b" | sed -n 's/.*after build1=\([0-9]*\).*/\1/p')"
runs_after_b="$(printf '%s' "$out_b" | sed -n 's/.*after header-edit=\([0-9]*\).*/\1/p')"
if [ "$rc_b" -eq 0 ] && [ "$runs_before_b" = "1" ] && [ "$runs_after_b" = "1" ]; then
  pass "D02 without --depfile a header-only edit is a cache hit (control)"
else
  fail "D02 without --depfile a header-only edit is a cache hit (control)" "$out_b"
fi

echo "VL-D C06 depfile checks: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
