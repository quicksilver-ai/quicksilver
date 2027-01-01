// SPDX-License-Identifier: Apache-2.0
//! Comptime reader for `math-mode-args.tsv` (byte-checked against `packages/quicksilver-core/backend/math_mode.zig`, #520 MM-3).

const std = @import("std");

pub const RAW_TSV: []const u8 = @embedFile("math-mode-args.tsv");

fn lookupFlagsStr(comptime target: []const u8, comptime mode: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(20_000);
        var lines = std.mem.splitScalar(u8, RAW_TSV, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            var cols = std.mem.splitScalar(u8, line, '\t');
            const t = cols.next() orelse continue;
            const m = cols.next() orelse continue;
            const flags = cols.next() orelse continue;
            if (std.mem.eql(u8, t, target) and std.mem.eql(u8, m, mode)) {
                return flags;
            }
        }
        @compileError("math-mode-args.tsv: missing row for " ++ target ++ "/" ++ mode);
    }
}

fn countTokens(comptime s: []const u8) usize {
    comptime {
        @setEvalBranchQuota(20_000);
        var n: usize = 0;
        var it = std.mem.tokenizeScalar(u8, s, ' ');
        while (it.next() != null) n += 1;
        return n;
    }
}

pub fn cliFlags(comptime target: []const u8, comptime mode: []const u8) []const []const u8 {
    const raw = comptime lookupFlagsStr(target, mode);
    const n = comptime countTokens(raw);
    const out = comptime blk: {
        @setEvalBranchQuota(20_000);
        var arr: [n][]const u8 = undefined;
        var it = std.mem.tokenizeScalar(u8, raw, ' ');
        var i: usize = 0;
        while (it.next()) |tok| : (i += 1) arr[i] = tok;
        break :blk arr;
    };
    return &out;
}
