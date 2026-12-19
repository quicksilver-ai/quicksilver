// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-ops`:
//! - Every declared entry exists in its single-owner `.qk.hpp` unit and is absent from `src/metal/qs_ops.metal`.
//! - `backends.tsv` parses cleanly and fails closed on malformed/duplicate/unknown rows.

const std = @import("std");
const qs = @import("quicksilver");
const kg_ops = @import("quickgroup_ops");

test "quickgroup-ops: COPY_ENTRIES are unique, present in COPY_MSL, and removed from legacy OPS_MSL" {
    try std.testing.expectEqual(kg_ops.UnitMathMode.precise, kg_ops.COPY_MATH_MODE);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.PACKAGE_MANIFEST, "name: quickgroup-ops") != null);

    var buf: [128]u8 = undefined;
    for (kg_ops.COPY_ENTRIES, 0..) |entry, i| {
        for (kg_ops.COPY_ENTRIES[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, entry, other));
        }
        const sig = try std.fmt.bufPrint(&buf, "kernel void {s}(", .{entry});
        try std.testing.expect(std.mem.indexOf(u8, kg_ops.COPY_MSL, sig) != null);
        try std.testing.expect(std.mem.indexOf(u8, qs.ops.OPS_MSL, sig) == null);
    }
}

test "quickgroup-ops: lookupManifestMathMode fails closed on invalid manifests" {
    try std.testing.expectEqual(
        kg_ops.UnitMathMode.precise,
        try kg_ops.lookupManifestMathMode(kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_copy.qk.hpp"),
    );
    try std.testing.expectError(
        error.MissingManifestEntry,
        kg_ops.lookupManifestMathMode(kg_ops.BACKENDS_MANIFEST, "kernels/missing.qk.hpp"),
    );
    try std.testing.expectError(
        error.MalformedManifest,
        kg_ops.lookupManifestMathMode("kernels/bad.qk.hpp\tmetal\n", "kernels/bad.qk.hpp"),
    );
    try std.testing.expectError(
        error.UnknownMathMode,
        kg_ops.lookupManifestMathMode("kernels/bad.qk.hpp\tmetal\tfast\n", "kernels/bad.qk.hpp"),
    );
    try std.testing.expectError(
        error.NonMetalMlxSafe,
        kg_ops.lookupManifestMathMode("kernels/bad.qk.hpp\tmetal,cuda\tmlx_safe\n", "kernels/bad.qk.hpp"),
    );
    try std.testing.expectError(
        error.DuplicateManifestEntry,
        kg_ops.lookupManifestMathMode(
            "kernels/dup.qk.hpp\tmetal\tprecise\nkernels/dup.qk.hpp\tmetal\tprecise\n",
            "kernels/dup.qk.hpp",
        ),
    );
}
