#!/usr/bin/env bash
# Regression test: drives the repo's real build.zig precompile-metallibs graph
# with a mocked xcrun, checks the receipt against every (path, mode) pair
# declared in build.zig, and verifies header-only edits invalidate the cache.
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
  *probe*) ;;
  *)
    if [ -n "${MOCK_LOG:-}" ]; then
      printf 'metal %s\n' "$src" >> "$MOCK_LOG"
    fi
    ;;
esac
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

# Copy the repo's real build.zig, build/metallibs.zig, precompile script, and shaders into a temp tree.
real_proj="$TMP/real-proj"
mkdir -p "$real_proj/build" "$real_proj/scripts" "$real_proj/src"
cp "$ROOT/build.zig" "$real_proj/build.zig"
cp "$ROOT/build.zig.zon" "$real_proj/build.zig.zon"
cp "$HELPER" "$real_proj/build/metallibs.zig"
cp "$PRECOMPILE" "$real_proj/scripts/precompile_metallibs.sh"
chmod 755 "$real_proj/scripts/precompile_metallibs.sh"
cp -R "$ROOT/src/metal" "$real_proj/src/metal"

# Read declared (path, mode) pairs directly from build.zig (single source of truth).
cat > "$real_proj/dump_shaders.zig" <<'ZIG'
const std = @import("std");
const root_build = @import("build.zig");

pub fn main(init: std.process.Init) !void {
    var out: [64 * 1024]u8 = undefined;
    var len: usize = 0;
    for (root_build.precompiled_metal_shaders) |shader| {
        var it = std.mem.tokenizeScalar(u8, shader.modes, ',');
        while (it.next()) |mode| {
            const line = try std.fmt.bufPrint(out[len..], "{s}\t{s}\n", .{ shader.path, mode });
            len += line.len;
        }
    }
    try std.Io.File.stdout().writeStreamingAll(init.io, out[0..len]);
}
ZIG

declared_tsv="$TMP/declared.tsv"
(cd "$real_proj" && zig run dump_shaders.zig --cache-dir "$TMP/dump-cache" > "$declared_tsv")
expected_jobs="$(wc -l < "$declared_tsv" | tr -d ' ')"

count_log_lines() {
  local log="$1"
  if [ -f "$log" ]; then
    wc -l < "$log" | tr -d ' '
  else
    echo 0
  fi
}

real_cache="$TMP/real-cache"
real_out="$TMP/real-out"
real_log="$TMP/real-metal.log"
receipt="$real_out/precompile-metallibs/precompiled_metallibs.receipt.json"

run_real_build() {
  local out_file="$1"
  (cd "$real_proj" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock:$PATH" MOCK_TOOLS="$mock" MOCK_LOG="$real_log" \
    zig build precompile-metallibs -Dprecompile-metal=true -Dtarget=aarch64-macos \
      --prefix "$real_out" --cache-dir "$real_cache" >"$out_file" 2>&1)
}

# D00: real build.zig graph compiles every declared (path, mode) pair into the receipt and caches clean rebuilds.
rc0=0
run_real_build "$TMP/d00-1.out" || rc0=$?
n0_1="$(count_log_lines "$real_log")"
rc0_noop=0
run_real_build "$TMP/d00-2.out" || rc0_noop=$?
n0_2="$(count_log_lines "$real_log")"

if [ "$rc0" -eq 0 ] && [ "$rc0_noop" -eq 0 ] && [ "$n0_1" -eq "$expected_jobs" ] && [ "$n0_2" -eq "$n0_1" ] && \
   python3 - "$declared_tsv" "$receipt" <<'PY'
import json, sys

declared_path, receipt_path = sys.argv[1], sys.argv[2]
declared = []
with open(declared_path, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        p, m = line.split("\t", 1)
        declared.append((p, m))

if not declared:
    sys.stderr.write("build.zig declared 0 (path, mode) shader jobs\n")
    sys.exit(1)
if len(set(declared)) != len(declared):
    sys.stderr.write("duplicate (path, mode) pairs declared in build.zig\n")
    sys.exit(1)

with open(receipt_path, "r", encoding="utf-8") as fh:
    doc = json.load(fh)

evidence = doc.get("evidence")
if not isinstance(evidence, list) or not evidence:
    sys.stderr.write(f"receipt missing non-empty evidence list: {doc}\n")
    sys.exit(1)

got = []
for item in evidence:
    if item.get("status") != "compiled":
        sys.stderr.write(f"receipt job not compiled: {item}\n")
        sys.exit(1)
    got.append((item.get("source_path"), item.get("mode")))

if sorted(got) != sorted(declared):
    sys.stderr.write(f"receipt mismatch:\n  declared={sorted(declared)}\n  receipt ={sorted(got)}\n")
    sys.exit(1)
if doc.get("summary", {}).get("compiled") != len(declared):
    sys.stderr.write(f"receipt summary.compiled mismatch: {doc.get('summary')}\n")
    sys.exit(1)
PY
then
  pass "D00 real build.zig graph compiles all ${expected_jobs} declared (path, mode) pairs and caches no-op rebuild"
else
  cat "$TMP/d00-1.out" >&2 || true
  cat "$TMP/d00-2.out" >&2 || true
  fail "D00 real build.zig graph compiles all ${expected_jobs} declared (path, mode) pairs and caches no-op rebuild" "rc=$rc0/$rc0_noop runs=$n0_1/$n0_2 expected=$expected_jobs"
fi

# D01: header-only edit re-runs the real build.zig precompile step via its depfile.
first_shader="$(head -n 1 "$declared_tsv" | cut -f1)"
first_shader_dir="$(dirname "$first_shader")"
probe_hdr="$real_proj/$first_shader_dir/depfile_probe.h"
printf '// header v1\n' > "$probe_hdr"
{
  printf '#include "depfile_probe.h"\n'
  cat "$real_proj/$first_shader"
} > "$real_proj/$first_shader.tmp"
mv "$real_proj/$first_shader.tmp" "$real_proj/$first_shader"

rm -f "$real_log"
rc1_a=0
run_real_build "$TMP/d01-1.out" || rc1_a=$?
n1_a="$(count_log_lines "$real_log")"

printf '// header v2\n' > "$probe_hdr"
rc1_b=0
run_real_build "$TMP/d01-2.out" || rc1_b=$?
n1_b="$(count_log_lines "$real_log")"

rc1_c=0
run_real_build "$TMP/d01-3.out" || rc1_c=$?
n1_c="$(count_log_lines "$real_log")"

if [ "$rc1_a" -eq 0 ] && [ "$rc1_b" -eq 0 ] && [ "$rc1_c" -eq 0 ] && \
   [ "$n1_a" -eq "$expected_jobs" ] && [ "$n1_b" -eq "$((expected_jobs * 2))" ] && [ "$n1_c" -eq "$n1_b" ] && \
   python3 - "$receipt" "$first_shader" <<'PY'
import json, sys

receipt_path, shader_path = sys.argv[1], sys.argv[2]
with open(receipt_path, "r", encoding="utf-8") as fh:
    doc = json.load(fh)
matched = [e for e in doc.get("evidence", []) if e.get("source_path") == shader_path]
if not matched:
    sys.stderr.write(f"no receipt entry for {shader_path}\n")
    sys.exit(1)
for e in matched:
    incs = [i.get("path", "") for i in e.get("includes", [])]
    if not any(p.endswith("depfile_probe.h") for p in incs):
        sys.stderr.write(f"depfile_probe.h missing from receipt includes for {shader_path}: {incs}\n")
        sys.exit(1)
PY
then
  pass "D01 header-only edit re-runs real build.zig precompile step ($n1_a -> $n1_b, no-op=$n1_c)"
else
  cat "$TMP/d01-1.out" >&2 || true
  cat "$TMP/d01-2.out" >&2 || true
  cat "$TMP/d01-3.out" >&2 || true
  fail "D01 header-only edit re-runs real build.zig precompile step" "rc=$rc1_a/$rc1_b/$rc1_c runs=$n1_a/$n1_b/$n1_c expected=$expected_jobs"
fi

# D02: negative control — without --depfile, a header-only edit is a cache hit.
ctrl="$TMP/proj-control"
mkdir -p "$ctrl/src" "$ctrl/scripts"
cp "$PRECOMPILE" "$ctrl/scripts/precompile_metallibs.sh"
chmod 755 "$ctrl/scripts/precompile_metallibs.sh"
cat > "$ctrl/src/s.metal" <<'EOF'
#include "hdr.h"
kernel void k() {}
EOF
printf '// header v1\n' > "$ctrl/src/hdr.h"
cat > "$ctrl/build.zig" <<'ZIG'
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

ctrl_log="$TMP/ctrl-metal.log"
ctrl_cache="$TMP/ctrl-cache"
rc2_a=0
(cd "$ctrl" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock:$PATH" MOCK_TOOLS="$mock" MOCK_LOG="$ctrl_log" \
  zig build precompile-only --cache-dir "$ctrl_cache" >"$TMP/d02-1.out" 2>&1) || rc2_a=$?
# Mock logs one `metal <src>` line per compile; control builds one mode (`precise`).
n2_a="$(count_log_lines "$ctrl_log")"
printf '// header v2\n' > "$ctrl/src/hdr.h"
rc2_b=0
(cd "$ctrl" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock:$PATH" MOCK_TOOLS="$mock" MOCK_LOG="$ctrl_log" \
  zig build precompile-only --cache-dir "$ctrl_cache" >"$TMP/d02-2.out" 2>&1) || rc2_b=$?
n2_b="$(count_log_lines "$ctrl_log")"

if [ "$rc2_a" -eq 0 ] && [ "$rc2_b" -eq 0 ] && [ "$n2_a" -eq 1 ] && [ "$n2_b" -eq 1 ]; then
  pass "D02 without --depfile a header-only edit is a cache hit (control)"
else
  cat "$TMP/d02-1.out" >&2 || true
  cat "$TMP/d02-2.out" >&2 || true
  fail "D02 without --depfile a header-only edit is a cache hit (control)" "rc=$rc2_a/$rc2_b runs=$n2_a/$n2_b"
fi

echo "VL-D C06 depfile checks: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
