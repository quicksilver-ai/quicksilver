// SPDX-License-Identifier: Apache-2.0
//! Final-order `#667` MU-2 live GPU dispatch coverage gate.
//!
//! Imported LAST in `src/gpu_tests.zig` so every GPU test in `quicksilver-gpu-test` runs first
//! and records every live dispatched `Pipeline.kernel_id` into `qs.encoder`'s zero-product-cost
//! test hook. Verifies that every `gpu-test` kernel listed in `src/zigcheck/kernel_gpu_coverage.tsv`
//! whose host capability requirement (`any`, `nax`, `m5`) is met by the current GPU was genuinely
//! dispatched during this run (no substring/token heuristics); kernels explicitly marked
//! `unreached:<reason>` (e.g., native-only variants no longer reachable on the `mlx_*` path) are
//! tracked and logged separately.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const common = @import("qs_test_support").gpu_common;

const COVERAGE_TSV = @embedFile("../zigcheck/kernel_gpu_coverage.tsv");
const GATE_TEST_SUFFIX = "gpu: #667 MU-2 live GPU dispatch coverage gate";

pub const HostCap = enum {
    any,
    nax,
    m5,
    unreached,

    pub fn parse(raw: []const u8) error{InvalidCapabilityTag}!HostCap {
        if (std.mem.eql(u8, raw, "any")) return .any;
        if (std.mem.eql(u8, raw, "nax")) return .nax;
        if (std.mem.eql(u8, raw, "m5")) return .m5;
        const pfx = "unreached:";
        if (std.mem.startsWith(u8, raw, pfx) and raw.len > pfx.len) return .unreached;
        return error.InvalidCapabilityTag;
    }
};

pub fn rowRequiredOnHost(cap: HostCap, has_nax: bool, is_m5: bool) bool {
    return switch (cap) {
        .any => true,
        .nax => has_nax,
        .m5 => is_m5,
        .unreached => false,
    };
}

pub const CoverageSummary = struct {
    checked: usize = 0,
    skipped_nax: usize = 0,
    skipped_m5: usize = 0,
    skipped_unreached: usize = 0,
    missing: usize = 0,
};

pub fn evaluateTsvCoverage(
    tsv: []const u8,
    has_nax: bool,
    is_m5: bool,
    wasDispatched: *const fn ([]const u8) bool,
    log_missing: bool,
) error{InvalidCapabilityTag}!CoverageSummary {
    var summary: CoverageSummary = .{};
    var lines = std.mem.splitScalar(u8, tsv, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        const kname = cols.next() orelse continue;
        const uname = cols.next() orelse continue;
        const suite = cols.next() orelse continue;
        const cap_str = cols.next() orelse return error.InvalidCapabilityTag;
        if (!std.mem.eql(u8, suite, "gpu-test")) continue;

        const cap = try HostCap.parse(cap_str);
        if (!rowRequiredOnHost(cap, has_nax, is_m5)) {
            switch (cap) {
                .nax => summary.skipped_nax += 1,
                .m5 => summary.skipped_m5 += 1,
                .unreached => summary.skipped_unreached += 1,
                .any => unreachable,
            }
            continue;
        }

        summary.checked += 1;
        if (!wasDispatched(kname)) {
            if (log_missing) {
                std.debug.print("[MU-2 MISSING GPU DISPATCH] {s}\t{s}\t{s}\t{s}\n", .{ kname, uname, suite, cap_str });
            }
            summary.missing += 1;
        }
    }
    return summary;
}

test "gpu_unit: #667 MU-2 host capability filter (Paravirtual, M4, M5)" {
    // Apple Paravirtual (nax=false, m5=false) and M1-M4 (nax=false, m5=false): only `any` required.
    try std.testing.expect(rowRequiredOnHost(.any, false, false));
    try std.testing.expect(!rowRequiredOnHost(.nax, false, false));
    try std.testing.expect(!rowRequiredOnHost(.m5, false, false));
    try std.testing.expect(!rowRequiredOnHost(.unreached, false, false));

    // Hypothetical non-M5 NAX GPU (nax=true, m5=false): `any` + `nax` required; `m5` skipped.
    try std.testing.expect(rowRequiredOnHost(.any, true, false));
    try std.testing.expect(rowRequiredOnHost(.nax, true, false));
    try std.testing.expect(!rowRequiredOnHost(.m5, true, false));
    try std.testing.expect(!rowRequiredOnHost(.unreached, true, false));

    // Apple M5 hardware (nax=true, m5=true): every reachable capability class required.
    try std.testing.expect(rowRequiredOnHost(.any, true, true));
    try std.testing.expect(rowRequiredOnHost(.nax, true, true));
    try std.testing.expect(rowRequiredOnHost(.m5, true, true));
    try std.testing.expect(!rowRequiredOnHost(.unreached, true, true));

    try std.testing.expectEqual(HostCap.any, try HostCap.parse("any"));
    try std.testing.expectEqual(HostCap.nax, try HostCap.parse("nax"));
    try std.testing.expectEqual(HostCap.m5, try HostCap.parse("m5"));
    try std.testing.expectEqual(HostCap.unreached, try HostCap.parse("unreached:#1302-native-only"));
    try std.testing.expectError(error.InvalidCapabilityTag, HostCap.parse("unreached:"));
    try std.testing.expectError(error.InvalidCapabilityTag, HostCap.parse("bogus"));

    // Prove the checked-in inventory against a synthetic non-NAX host (has_nax=false, is_m5=false):
    // every `nax`/`m5`/`unreached` row is skipped, and dispatching only `any` rows yields missing=0
    // on non-NAX while flagging missing NAX/M5 rows on M5.
    const OnlyAny = struct {
        fn wasDispatched(kname: []const u8) bool {
            var lines = std.mem.splitScalar(u8, COVERAGE_TSV, '\n');
            while (lines.next()) |raw| {
                const line = std.mem.trim(u8, raw, " \t\r");
                if (line.len == 0 or line[0] == '#') continue;
                var cols = std.mem.splitScalar(u8, line, '\t');
                const k = cols.next() orelse continue;
                _ = cols.next() orelse continue;
                const suite = cols.next() orelse continue;
                const cap = cols.next() orelse continue;
                if (std.mem.eql(u8, suite, "gpu-test") and std.mem.eql(u8, k, kname)) {
                    return std.mem.eql(u8, cap, "any");
                }
            }
            return false;
        }
    };
    const non_nax = try evaluateTsvCoverage(COVERAGE_TSV, false, false, &OnlyAny.wasDispatched, false);
    try std.testing.expect(non_nax.checked > 0);
    try std.testing.expect(non_nax.skipped_nax > 0);
    try std.testing.expect(non_nax.skipped_m5 > 0);
    try std.testing.expectEqual(@as(usize, 0), non_nax.missing);

    const on_m5 = try evaluateTsvCoverage(COVERAGE_TSV, true, true, &OnlyAny.wasDispatched, false);
    try std.testing.expectEqual(non_nax.checked + non_nax.skipped_nax + non_nax.skipped_m5, on_m5.checked);
    try std.testing.expectEqual(non_nax.skipped_nax + non_nax.skipped_m5, on_m5.missing);
}

test "gpu: #667 MU-2 live GPU dispatch coverage gate" {
    // Explicit ordering invariant: this gate MUST remain the final test in `quicksilver-gpu-test`
    // so every preceding GPU test has recorded its live dispatches before verification.
    const last_test = builtin.test_functions[builtin.test_functions.len - 1];
    if (!std.mem.endsWith(u8, last_test.name, GATE_TEST_SUFFIX)) {
        std.debug.print(
            "[MU-2 ORDER ERROR] gate test must be last in binary, found '{s}'\n",
            .{last_test.name},
        );
        return error.GateTestNotLast;
    }

    var dev = qs.Device.initBackend(.metal) catch |err| return common.handleMissingDevice(err);
    defer dev.deinit();

    const has_nax = dev.info.supportsNax();
    const is_m5 = if (dev.info.appleChipFamily()) |fam| std.mem.eql(u8, fam, "M5") else false;

    const total_dispatched = qs.encoder.dispatchedKernelCountForTest();
    try std.testing.expect(total_dispatched > 0);

    const summary = try evaluateTsvCoverage(
        COVERAGE_TSV,
        has_nax,
        is_m5,
        &qs.encoder.wasKernelDispatchedForTest,
        true,
    );

    std.debug.print(
        "[MU-2 GPU GATE] host={s} nax={} m5={} dispatched_unique={d} checked={d} skipped_by_cap={d} (nax={d}, m5={d}, unreached={d}) missing={d}\n",
        .{
            dev.info.name(),
            has_nax,
            is_m5,
            total_dispatched,
            summary.checked,
            summary.skipped_nax + summary.skipped_m5 + summary.skipped_unreached,
            summary.skipped_nax,
            summary.skipped_m5,
            summary.skipped_unreached,
            summary.missing,
        },
    );
    try std.testing.expect(summary.checked > 0);
    try std.testing.expectEqual(@as(usize, 0), summary.missing);

    // Also prove the non-NAX/non-M5 filter path directly against live recorded dispatches.
    if (has_nax or is_m5) {
        const no_nax = try evaluateTsvCoverage(
            COVERAGE_TSV,
            false,
            false,
            &qs.encoder.wasKernelDispatchedForTest,
            false,
        );
        try std.testing.expect(no_nax.checked > 0);
        try std.testing.expect(no_nax.skipped_nax > 0);
        try std.testing.expectEqual(@as(usize, 0), no_nax.missing);
    }
}
