#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Verifies that an external Zig package consumer can depend on Quicksilver using
# ONLY the files listed in build.zig.zon (.paths) and compile against
# `dep.module("quicksilver")` (and that `createModule` has been removed),
# reaching `devmatch` (which imports `qsyaml`), `quickgroup_llm`, and `qs_metal_c`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# shellcheck source=scripts/ci/test-lib.sh
source "$REPO_ROOT/scripts/ci/test-lib.sh"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/qs-createmodule-test.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

PKG_DIR="$TMP_DIR/qs_pkg"
CONSUMER_DIR="$TMP_DIR/consumer"
mkdir -p "$PKG_DIR" "$CONSUMER_DIR/src"

# Stage ONLY the entries declared in build.zig.zon `.paths` (matching Zig's
# package-archive filter for hash-pinned consumers).
python3 - "$REPO_ROOT" "$PKG_DIR" <<'PY'
import os
import re
import shutil
import sys

repo_root, pkg_dir = sys.argv[1], sys.argv[2]
zon_path = os.path.join(repo_root, "build.zig.zon")
with open(zon_path, "r", encoding="utf-8") as f:
    text = f.read()

m = re.search(r"\.paths\s*=\s*\.\{([^}]*)\}", text, re.S)
if not m:
    sys.exit("failed to parse .paths from build.zig.zon")

entries = re.findall(r'"([^"]+)"', m.group(1))
if not entries:
    sys.exit("build.zig.zon .paths is empty")

ignore = shutil.ignore_patterns(".zig-cache", "zig-out", ".git", "__pycache__")
for rel in entries:
    src = os.path.join(repo_root, rel)
    dst = os.path.join(pkg_dir, rel)
    if not os.path.exists(src):
        sys.exit(f"build.zig.zon .paths entry does not exist: {rel}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isdir(src):
        shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
PY

cat >"$CONSUMER_DIR/build.zig.zon" <<'EOF'
.{
    .name = .qs_consumer_smoke,
    .version = "0.0.1",
    .fingerprint = 0x55d21903ea81cd1a,
    .minimum_zig_version = "0.17.1",
    .paths = .{ "build.zig", "build.zig.zon", "src" },
    .dependencies = .{
        .quicksilver = .{ .path = "../qs_pkg" },
    },
}
EOF

cat >"$CONSUMER_DIR/build.zig" <<'EOF'
const std = @import("std");
const qs_build = @import("quicksilver");

pub fn build(b: *std.Build) void {
    comptime {
        if (@hasDecl(qs_build, "createModule")) {
            @compileError("createModule must be deleted; consumers use dep.module(\"quicksilver\")");
        }
    }
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const qs_dep = b.dependency("quicksilver", .{
        .target = target,
        .optimize = optimize,
    });

    const via_export = qs_dep.module("quicksilver");
    const exe_export = b.addExecutable(.{
        .name = "consumer-export-module",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "quicksilver", .module = via_export }},
        }),
    });

    const consumer_tests = b.addTest(.{
        .name = "consumer-precompile-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "quicksilver", .module = via_export }},
        }),
    });

    const step = b.step("check", "Compile and test dep.module consumer target");
    step.dependOn(&exe_export.step);
    step.dependOn(&b.addRunArtifact(consumer_tests).step);
    b.default_step = step;
}
EOF

cat >"$CONSUMER_DIR/src/main.zig" <<'EOF'
const std = @import("std");
const qs = @import("quicksilver");

pub fn main() void {
    // Reach devmatch -> qsyaml (broken in createModule before the qsyaml import fix).
    const parse_fn = &qs.kernel_groups.devmatch.parseTargetYaml;
    std.mem.doNotOptimizeAway(parse_fn);

    // Reach quickgroup_llm -> quickgroup_common_header.
    const llm_bundle_fn = &qs.ext.llm.groupLlmCoreBundle;
    std.mem.doNotOptimizeAway(llm_bundle_fn);

    // Reach backend registry + qs_metal_c + include/quicksilver_backend.h.
    const discover_fn = &qs.backend.registry.discoverBackends;
    std.mem.doNotOptimizeAway(discover_fn);
}

test "B-T4 consumer dep.module embeds all precompiled metal_units entries on macOS" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos) return;
    const expected = qs.metal_units.expectedPrecompiledEntryCount();
    try std.testing.expect(expected >= 11);
    for (qs.metal_units.units) |u| {
        if (u.aot != .precompiled) continue;
        const bytes = qs.backend.metal.precompiledMetallibBytes(u.name) orelse return error.MissingConsumerPrecompiledMetallib;
        try std.testing.expect(std.mem.startsWith(u8, bytes, "MTLB"));
    }
}
EOF

echo "=== Building consumer against .paths-filtered Quicksilver package ==="
(
    cd "$CONSUMER_DIR"
    zig build check --cache-dir "$TMP_DIR/zig-cache"
)
echo "PASS: dep.module(\"quicksilver\") compiles from build.zig.zon .paths (createModule absent)"
