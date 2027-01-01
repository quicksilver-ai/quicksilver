// SPDX-License-Identifier: Apache-2.0
//! `MU-2`: Precompiled Metal kernel GPU-test coverage gate (#667).
//!
//! Enforces 100% coverage of every Quicksilver-authored precompiled Metal kernel declared in
//! `packages/quickgroup-catalog/src/metal_units.zig` (static units with `is_stock_mlx == false`, including Quicksilver-written
//! `source = flatten` units such as `qs_mlx_compiled_act.metal` and `qs_mlx_compiled_extra.metal`,
//! plus all generated KGDAG fusion units) against `tools/zigcheck/kernel_gpu_coverage.tsv`.
//!
//! Actual GPU dispatch proof is enforced at runtime by the live GPU test binary
//! (`packages/quicksilver-core/gpu_tests/kernel_coverage_gate.zig` for `gpu-test` rows) via the
//! zero-product-cost `builtin.is_test` dispatch recorder in `packages/quicksilver-core/encoder.zig` / `packages/quicksilver-core/replay.zig`.
//!
//! Fails closed with row ID `MU-2` on:
//! 1. Any Quicksilver-authored precompiled Metal kernel missing from `kernel_gpu_coverage.tsv`
//!    (or whose recorded unit name disagrees with `metal_units.units`).
//! 2. Any stale or duplicate entry in `kernel_gpu_coverage.tsv` that no longer exists in
//!    `metal_units.units`.
//! 3. Any coverage row whose suite column is not the admitted live GPU suite (`gpu-test`).

const std = @import("std");
const metal_units = @import("metal_units");
const root = @import("root.zig");
const walk = @import("walk.zig");

pub const COVERAGE_TSV_PATH = "tools/zigcheck/kernel_gpu_coverage.tsv";
pub const METAL_UNITS_PATH = "packages/quickgroup-catalog/src/metal_units.zig";
pub const COVERAGE_TSV: []const u8 = @embedFile("kernel_gpu_coverage.tsv");

pub const UnitView = struct {
    name: []const u8,
    fn_name: ?[]const u8 = null,
    source: []const u8,
    is_generated: bool = false,
    is_stock_mlx: bool = false,
    precompiled: bool = true,
};

fn isIdentChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

fn isIdentStart(ch: u8) bool {
    return std.ascii.isAlphabetic(ch) or ch == '_';
}

fn readIdent(s: []const u8, start: usize) ?struct { text: []const u8, end: usize } {
    if (start >= s.len or !isIdentStart(s[start])) return null;
    var i = start + 1;
    while (i < s.len and isIdentChar(s[i])) : (i += 1) {}
    return .{ .text = s[start..i], .end = i };
}

fn skipWs(s: []const u8, start: usize) usize {
    var i = start;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\r')) : (i += 1) {}
    return i;
}

fn isWordBoundaryBefore(s: []const u8, idx: usize) bool {
    return idx == 0 or !isIdentChar(s[idx - 1]);
}

/// Returns true when `mbody` contains `host_name(<ws><param><ws>)` (handles multiline macro
/// continuations such as Stock MLX `defines.h`'s `[[host_name( name)]]`).
fn bodyHasHostNameParam(mbody: []const u8, param: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, mbody, pos, "host_name(")) |idx| {
        pos = idx + "host_name(".len;
        const p0 = skipWs(mbody, pos);
        const id = readIdent(mbody, p0) orelse continue;
        const after = skipWs(mbody, id.end);
        if (after < mbody.len and mbody[after] == ')' and std.mem.eql(u8, id.text, param)) {
            return true;
        }
    }
    return false;
}

/// Find `<kw> <ident>(` or `<kw1> <kw2> <ident>(` inside `line`.
fn findVoidKernelDecl(line: []const u8, prefix: []const u8) ?[]const u8 {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, line, pos, prefix)) |idx| {
        pos = idx + 1;
        if (!isWordBoundaryBefore(line, idx)) continue;
        const after_kw = idx + prefix.len;
        if (after_kw >= line.len or (line[after_kw] != ' ' and line[after_kw] != '\t')) continue;
        const name_start = skipWs(line, after_kw);
        const id = readIdent(line, name_start) orelse continue;
        const after_name = skipWs(line, id.end);
        if (after_name < line.len and line[after_name] == '(') return id.text;
    }
    return null;
}

const FusedMacroKind = enum {
    unary_float, // (opname, ...) -> v_<opname>{bfloat16bfloat16,float16float16,float32float32}
    binary_float, // (op) -> vv_<op>{bfloat16,float16,float32}
    binary_typed_arg1, // (op, tname, ...) -> vv_<op><tname>
    binary_typed_arg2, // (op, ptype, tname, ...) -> vv_<op><tname>
};

fn readNthIdentArg(s: []const u8, lp_idx: usize, target_index: usize) ?[]const u8 {
    var pos = lp_idx + 1;
    var cur_idx: usize = 0;
    while (pos < s.len) {
        pos = skipWs(s, pos);
        if (pos >= s.len or s[pos] == ')') return null;
        if (s[pos] == '"') pos += 1;
        const id = readIdent(s, pos) orelse return null;
        if (cur_idx == target_index) return id.text;
        pos = id.end;
        if (pos < s.len and s[pos] == '"') pos += 1;
        pos = skipWs(s, pos);
        if (pos >= s.len or s[pos] != ',') return null;
        pos += 1;
        cur_idx += 1;
    }
    return null;
}

/// Extract all non-template Metal kernel entry names from an assembled unit MSL source.
/// Supports:
/// - `QS_KERNEL <name>(`
/// - `kernel void <name>(` and `[[kernel...]] void <name>(` (non-template)
/// - `host_name("<name>")`
/// - File-local `#define MACRO(NAME, ...) ... kernel void NAME(` / `host_name(NAME)`
/// - File-local `#define MACRO(ARG) ... kernel void <prefix>##ARG(`
/// - Compiled-activation functor instantiation macros (`instantiate_{compiled,extra}_{u1,b2}_*`),
///   extracting each Quicksilver fused op × declared dtype primary kernel (`v_*` / `vv_*`).
pub fn extractKernelsFromSource(
    allocator: std.mem.Allocator,
    source: []const u8,
    out: *std.ArrayListUnmanaged([]u8),
) !void {
    // 1. Join backslash-continued lines into logical lines.
    var logical: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (logical.items) |l| allocator.free(l);
        logical.deinit(allocator);
    }

    var cur: std.ArrayListUnmanaged(u8) = .empty;
    defer cur.deinit(allocator);

    var raw_it = std.mem.splitScalar(u8, source, '\n');
    while (raw_it.next()) |raw_line| {
        const trimmed_r = std.mem.trimEnd(u8, raw_line, " \t\r");
        if (trimmed_r.len > 0 and trimmed_r[trimmed_r.len - 1] == '\\') {
            try cur.appendSlice(allocator, trimmed_r[0 .. trimmed_r.len - 1]);
            try cur.append(allocator, ' ');
        } else {
            if (cur.items.len > 0) {
                try cur.appendSlice(allocator, raw_line);
                const owned = try cur.toOwnedSlice(allocator);
                errdefer allocator.free(owned);
                try logical.append(allocator, owned);
            } else {
                const owned = try allocator.dupe(u8, raw_line);
                errdefer allocator.free(owned);
                try logical.append(allocator, owned);
            }
        }
    }
    if (cur.items.len > 0) {
        const owned = try cur.toOwnedSlice(allocator);
        errdefer allocator.free(owned);
        try logical.append(allocator, owned);
    }

    // 2. Discover file-local kernel-defining macros.
    var macros_first_arg: std.StringHashMapUnmanaged(void) = .empty;
    defer macros_first_arg.deinit(allocator);
    var macros_prefix_paste: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer macros_prefix_paste.deinit(allocator);
    var macros_fused: std.StringHashMapUnmanaged(FusedMacroKind) = .empty;
    defer macros_fused.deinit(allocator);

    for (logical.items) |line| {
        const st = std.mem.trim(u8, line, " \t\r");
        if (!std.mem.startsWith(u8, st, "#define ")) continue;
        const after_def = skipWs(st, "#define ".len);
        const mname = readIdent(st, after_def) orelse continue;
        if (mname.end >= st.len or st[mname.end] != '(') continue;
        const close_paren = std.mem.indexOfScalarPos(u8, st, mname.end + 1, ')') orelse continue;
        const params_slice = st[mname.end + 1 .. close_paren];
        const a0_start = skipWs(params_slice, 0);
        const a0 = readIdent(params_slice, a0_start) orelse continue;
        const mbody = st[close_paren + 1 ..];

        // Pattern A: body contains `host_name(a0)` or `kernel void a0(` or `QS_KERNEL a0(`.
        var is_first_arg = bodyHasHostNameParam(mbody, a0.text);
        if (!is_first_arg) {
            if (findVoidKernelDecl(mbody, "kernel void")) |kn| {
                if (std.mem.eql(u8, kn, a0.text)) is_first_arg = true;
            }
        }
        if (!is_first_arg) {
            if (findVoidKernelDecl(mbody, "QS_KERNEL")) |kn| {
                if (std.mem.eql(u8, kn, a0.text)) is_first_arg = true;
            }
        }
        if (is_first_arg) {
            try macros_first_arg.put(allocator, mname.text, {});
        }

        // Pattern B: body contains `kernel void <prefix>##a0(` or `QS_KERNEL <prefix>##a0(`.
        var paste_buf: [128]u8 = undefined;
        if (std.fmt.bufPrint(&paste_buf, "##{s}(", .{a0.text})) |paste_pat| {
            if (std.mem.indexOf(u8, mbody, paste_pat)) |p_idx| {
                var p_start = p_idx;
                while (p_start > 0 and isIdentChar(mbody[p_start - 1])) : (p_start -= 1) {}
                if (p_start < p_idx) {
                    const before = std.mem.trimEnd(u8, mbody[0..p_start], " \t");
                    if (std.mem.endsWith(u8, before, "kernel void") or std.mem.endsWith(u8, before, "QS_KERNEL")) {
                        try macros_prefix_paste.put(allocator, mname.text, mbody[p_start..p_idx]);
                    }
                }
            }
        } else |_| {}

        // Pattern C: compiled-activation functor instantiation macros (qs_mlx_compiled_{act,extra}.metal).
        if (std.mem.indexOf(u8, mbody, "bfloat16, bfloat16_t") != null and
            std.mem.indexOf(u8, mbody, "float16, float16_t") != null and
            std.mem.indexOf(u8, mbody, "float32, float") != null)
        {
            try macros_fused.put(allocator, mname.text, .unary_float);
        } else if (std.mem.indexOf(u8, mbody, "bfloat16, bfloat16_t") != null and
            std.mem.indexOf(u8, mbody, "float16, half") != null and
            std.mem.indexOf(u8, mbody, "float32, float") != null)
        {
            try macros_fused.put(allocator, mname.text, .binary_float);
        } else if (std.mem.indexOf(u8, mbody, "instantiate_kernel(\"vv_\"") != null) {
            if (std.mem.indexOf(u8, mbody, "binary_param_vv") != null) {
                try macros_fused.put(allocator, mname.text, .binary_typed_arg2);
            } else {
                try macros_fused.put(allocator, mname.text, .binary_typed_arg1);
            }
        }
    }

    // 3. Collect unique kernel names in declaration order.
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(allocator);

    const Helper = struct {
        fn addName(
            alloc: std.mem.Allocator,
            seen_map: *std.StringHashMapUnmanaged(void),
            dst: *std.ArrayListUnmanaged([]u8),
            name: []const u8,
        ) !void {
            if (seen_map.contains(name)) return;
            const dup = try alloc.dupe(u8, name);
            errdefer alloc.free(dup);
            try seen_map.put(alloc, dup, {});
            try dst.append(alloc, dup);
        }
    };

    for (logical.items, 0..) |line, i| {
        const st = std.mem.trim(u8, line, " \t\r");
        if (st.len == 0 or std.mem.startsWith(u8, st, "//") or st[0] == '#') continue;

        // Macro invocation: MACRO("name", ...) or MACRO(name, ...)
        if (readIdent(st, 0)) |head| {
            const lp = skipWs(st, head.end);
            if (lp < st.len and st[lp] == '(') {
                if (macros_fused.get(head.text)) |fkind| {
                    if (readNthIdentArg(st, lp, 0)) |op_name| {
                        switch (fkind) {
                            .unary_float => {
                                for ([_][]const u8{ "bfloat16bfloat16", "float16float16", "float32float32" }) |dt_sfx| {
                                    const full = try std.fmt.allocPrint(allocator, "v_{s}{s}", .{ op_name, dt_sfx });
                                    defer allocator.free(full);
                                    try Helper.addName(allocator, &seen, out, full);
                                }
                            },
                            .binary_float => {
                                for ([_][]const u8{ "bfloat16", "float16", "float32" }) |dt_sfx| {
                                    const full = try std.fmt.allocPrint(allocator, "vv_{s}{s}", .{ op_name, dt_sfx });
                                    defer allocator.free(full);
                                    try Helper.addName(allocator, &seen, out, full);
                                }
                            },
                            .binary_typed_arg1 => {
                                if (readNthIdentArg(st, lp, 1)) |tname| {
                                    const full = try std.fmt.allocPrint(allocator, "vv_{s}{s}", .{ op_name, tname });
                                    defer allocator.free(full);
                                    try Helper.addName(allocator, &seen, out, full);
                                }
                            },
                            .binary_typed_arg2 => {
                                if (readNthIdentArg(st, lp, 2)) |tname| {
                                    const full = try std.fmt.allocPrint(allocator, "vv_{s}{s}", .{ op_name, tname });
                                    defer allocator.free(full);
                                    try Helper.addName(allocator, &seen, out, full);
                                }
                            },
                        }
                        continue;
                    }
                }
                var arg_pos = skipWs(st, lp + 1);
                if (arg_pos < st.len and st[arg_pos] == '"') arg_pos += 1;
                if (readIdent(st, arg_pos)) |arg0| {
                    if (macros_first_arg.contains(head.text)) {
                        try Helper.addName(allocator, &seen, out, arg0.text);
                        continue;
                    }
                    if (macros_prefix_paste.get(head.text)) |pfx| {
                        const full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ pfx, arg0.text });
                        defer allocator.free(full);
                        try Helper.addName(allocator, &seen, out, full);
                        continue;
                    }
                }
                // Numeric token for prefix-paste macro like DEFINE_QS_MXFP8_QMV_MULTI(2)
                if (macros_prefix_paste.get(head.text)) |pfx| {
                    var num_end = arg_pos;
                    while (num_end < st.len and isIdentChar(st[num_end])) : (num_end += 1) {}
                    if (num_end > arg_pos) {
                        const full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ pfx, st[arg_pos..num_end] });
                        defer allocator.free(full);
                        try Helper.addName(allocator, &seen, out, full);
                        continue;
                    }
                }
            }
        }

        // Explicit [[host_name("...")]]
        var hn_pos: usize = 0;
        while (std.mem.indexOfPos(u8, st, hn_pos, "host_name(")) |h_idx| {
            hn_pos = h_idx + "host_name(".len;
            const q0 = skipWs(st, hn_pos);
            if (q0 >= st.len or st[q0] != '"') continue;
            const id = readIdent(st, q0 + 1) orelse continue;
            if (id.end < st.len and st[id.end] == '"') {
                try Helper.addName(allocator, &seen, out, id.text);
            }
        }

        // QS_KERNEL <name>(
        if (std.mem.startsWith(u8, st, "QS_KERNEL ")) {
            const ns = skipWs(st, "QS_KERNEL ".len);
            if (readIdent(st, ns)) |id| {
                const after = skipWs(st, id.end);
                if (after < st.len and st[after] == '(') {
                    try Helper.addName(allocator, &seen, out, id.text);
                    continue;
                }
            }
        }

        // Skip templated definitions (`template <...>` within preceding lines before `;` or `}`).
        var is_template = false;
        var back: usize = i;
        var steps: usize = 0;
        while (back > 0 and steps < 10) : (steps += 1) {
            back -= 1;
            const pt = std.mem.trim(u8, logical.items[back], " \t\r");
            if (pt.len == 0 or std.mem.startsWith(u8, pt, "//")) continue;
            if (std.mem.startsWith(u8, pt, "template") and
                (pt.len == "template".len or pt["template".len] == '<' or pt["template".len] == ' ' or pt["template".len] == '\t'))
            {
                is_template = true;
                break;
            }
            if (std.mem.endsWith(u8, pt, "}") or std.mem.endsWith(u8, pt, ";")) break;
        }
        if (is_template) continue;

        // Direct `kernel void <name>(`
        if (findVoidKernelDecl(st, "kernel void")) |kn| {
            try Helper.addName(allocator, &seen, out, kn);
            continue;
        }

        // `[[kernel...]] void <name>(` on same or previous line
        const has_kernel_attr = std.mem.startsWith(u8, st, "[[kernel") or
            (i > 0 and std.mem.startsWith(u8, std.mem.trim(u8, logical.items[i - 1], " \t\r"), "[[kernel"));
        if (has_kernel_attr) {
            if (findVoidKernelDecl(st, "void")) |kn| {
                try Helper.addName(allocator, &seen, out, kn);
            }
        }
    }
}

fn isAllowedSuite(suite: []const u8) bool {
    return std.mem.eql(u8, suite, "gpu-test");
}

fn isAllowedCap(cap: []const u8) bool {
    if (std.mem.eql(u8, cap, "any") or
        std.mem.eql(u8, cap, "nax") or
        std.mem.eql(u8, cap, "m5"))
    {
        return true;
    }
    const unreached_pfx = "unreached:";
    if (std.mem.startsWith(u8, cap, unreached_pfx) and cap.len > unreached_pfx.len) {
        for (cap[unreached_pfx.len..]) |ch| {
            if (ch <= ' ' or ch >= 0x7f) return false;
        }
        return true;
    }
    return false;
}

/// Core testable checker: verifies 1-to-1 bijection between Quicksilver-authored precompiled
/// Metal kernels in `units` and `tsv_bytes`, plus admitted GPU suite ownership (live dispatch
/// proof is enforced inside each GPU binary via `qs.encoder.wasKernelDispatchedForTest`).
pub fn checkUnitsAndTsv(
    allocator: std.mem.Allocator,
    units: []const UnitView,
    tsv_bytes: []const u8,
    report: *root.Report,
) !void {
    // 1. Collect every Quicksilver-authored precompiled Metal kernel: kernel_name -> unit_name.
    var expected: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer {
        var it = expected.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        expected.deinit(allocator);
    }

    for (units) |u| {
        if (!u.precompiled or u.is_stock_mlx) continue;
        if (u.is_generated) {
            const fname = u.fn_name orelse continue;
            if (!expected.contains(fname)) {
                const dup = try allocator.dupe(u8, fname);
                errdefer allocator.free(dup);
                try expected.put(allocator, dup, u.name);
            }
            continue;
        }
        var ks: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (ks.items) |k| allocator.free(k);
            ks.deinit(allocator);
        }
        try extractKernelsFromSource(allocator, u.source, &ks);
        for (ks.items) |k| {
            if (!expected.contains(k)) {
                const dup = try allocator.dupe(u8, k);
                errdefer allocator.free(dup);
                try expected.put(allocator, dup, u.name);
            }
        }
    }

    // 2. Parse TSV rows and verify no duplicates, no stale rows, matching unit, and admitted suite.
    var covered: std.StringHashMapUnmanaged(void) = .empty;
    defer covered.deinit(allocator);

    var line_no: u32 = 0;
    var lines = std.mem.splitScalar(u8, tsv_bytes, '\n');
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;

        var cols = std.mem.splitScalar(u8, line, '\t');
        const kname = cols.next() orelse {
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", "malformed coverage row (expected: <kernel>\\t<unit>\\tgpu-test\\t<any|nax|m5>)", "");
            continue;
        };
        const uname = cols.next() orelse {
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", "malformed coverage row (missing unit; expected: <kernel>\\t<unit>\\tgpu-test\\t<any|nax|m5>)", kname);
            continue;
        };
        const suite = cols.next() orelse {
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", "malformed coverage row (missing suite; expected: <kernel>\\t<unit>\\tgpu-test\\t<any|nax|m5>)", kname);
            continue;
        };
        const cap = cols.next() orelse {
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", "malformed coverage row (missing host capability; expected: <kernel>\\t<unit>\\tgpu-test\\t<any|nax|m5>)", kname);
            continue;
        };
        if (cols.next() != null) {
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", "malformed coverage row (extra column; expected: <kernel>\\t<unit>\\tgpu-test\\t<any|nax|m5>)", kname);
            continue;
        }

        if (covered.contains(kname)) {
            const msg = try std.fmt.allocPrint(allocator, "duplicate kernel coverage row '{s}'", .{kname});
            defer allocator.free(msg);
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", msg, kname);
            continue;
        }

        const expected_unit = expected.get(kname) orelse {
            const msg = try std.fmt.allocPrint(allocator, "stale kernel coverage row '{s}' (not in precompiled metal_units.units)", .{kname});
            defer allocator.free(msg);
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", msg, kname);
            continue;
        };
        if (!std.mem.eql(u8, expected_unit, uname)) {
            const msg = try std.fmt.allocPrint(allocator, "kernel '{s}' unit mismatch: tsv has '{s}', metal_units has '{s}'", .{ kname, uname, expected_unit });
            defer allocator.free(msg);
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", msg, kname);
        }

        if (!isAllowedSuite(suite)) {
            const msg = try std.fmt.allocPrint(allocator, "invalid GPU suite '{s}' for kernel '{s}' (expected 'gpu-test')", .{ suite, kname });
            defer allocator.free(msg);
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", msg, kname);
        }

        if (!isAllowedCap(cap)) {
            const msg = try std.fmt.allocPrint(allocator, "invalid host capability '{s}' for kernel '{s}' (expected 'any', 'nax', 'm5', or 'unreached:<reason>')", .{ cap, kname });
            defer allocator.free(msg);
            try report.addFinding(allocator, COVERAGE_TSV_PATH, line_no, 1, "MU-2", msg, kname);
        }

        try covered.put(allocator, kname, {});
    }

    // 3. Every extracted precompiled kernel MUST be covered.
    var exp_it = expected.iterator();
    while (exp_it.next()) |entry| {
        if (!covered.contains(entry.key_ptr.*)) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "precompiled Metal kernel '{s}' in unit '{s}' has no coverage row in {s} (add: {s}\\t{s}\\tgpu-test\\t<any|nax|m5>)",
                .{ entry.key_ptr.*, entry.value_ptr.*, COVERAGE_TSV_PATH, entry.key_ptr.*, entry.value_ptr.* },
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, METAL_UNITS_PATH, 1, 1, "MU-2", msg, entry.key_ptr.*);
        }
    }
}

/// Runs `MU-2` against live `metal_units.units` and `COVERAGE_TSV`. Only a run over the whole repository calls it,
/// so a tree without `METAL_UNITS_PATH` means the file moved and the path here is stale.
pub fn checkRepoFiles(
    allocator: std.mem.Allocator,
    walked: []const walk.WalkedFile,
    report: *root.Report,
) !void {
    for (walked) |f| {
        if (std.mem.eql(u8, f.rel_path, METAL_UNITS_PATH)) break;
    } else {
        try report.addFinding(allocator, METAL_UNITS_PATH, 1, 1, "MU-2", "the whole-repository run has no " ++ METAL_UNITS_PATH ++ "; if it moved, update METAL_UNITS_PATH in tools/zigcheck/kernel_coverage.zig", "");
        return;
    }

    var unit_views = try allocator.alloc(UnitView, metal_units.units.len);
    defer allocator.free(unit_views);
    for (metal_units.units, 0..) |u, i| {
        unit_views[i] = .{
            .name = u.name,
            .fn_name = if (u.fn_name) |f| f else null,
            .source = u.source,
            .is_generated = u.is_generated,
            .is_stock_mlx = u.is_stock_mlx,
            .precompiled = u.aot == .precompiled,
        };
    }

    try checkUnitsAndTsv(allocator, unit_views, COVERAGE_TSV, report);
}

test "MU-2: extracts all kernel declaration styles, multiline templates, and compiled fused macros" {
    const a = std.testing.allocator;
    const sample =
        \\#define MY_INST(name, fn, ...) template [[host_name(  name)]] [[kernel]] decltype(fn<__VA_ARGS__>) fn<__VA_ARGS__>;
        \\#define MY_MULTI(N) kernel void qs_multi_##N(device float* x [[buffer(0)]]) {}
        \\#define MY_U1_FLOAT(opname, op) \
        \\  my_u1(opname, op, bfloat16, bfloat16_t) \
        \\  my_u1(opname, op, float16, float16_t) \
        \\  my_u1(opname, op, float32, float)
        \\template <
        \\    typename T,
        \\    typename U,
        \\    typename Op,
        \\    int N = 1,
        \\    typename IdxT = int64_t>
        \\[[kernel]] void qs_multiline_template_impl(device float* x [[buffer(0)]]) {}
        \\MY_INST("qs_inst_a", qs_multiline_template_impl, 4)
        \\MY_MULTI(2)
        \\MY_U1_FLOAT(FusedDemo, FusedDemo)
        \\QS_KERNEL qs_portable_k(device float* x [[buffer(0)]]) {}
        \\kernel void qs_direct_k(device float* x [[buffer(0)]]) {}
        \\[[kernel, max_total_threads_per_threadgroup(128)]]
        \\void qs_attr_k(device float* x [[buffer(0)]]) {}
    ;
    var ks: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (ks.items) |k| a.free(k);
        ks.deinit(a);
    }
    try extractKernelsFromSource(a, sample, &ks);
    try std.testing.expectEqual(@as(usize, 8), ks.items.len);
    try std.testing.expectEqualStrings("qs_inst_a", ks.items[0]);
    try std.testing.expectEqualStrings("qs_multi_2", ks.items[1]);
    try std.testing.expectEqualStrings("v_FusedDemobfloat16bfloat16", ks.items[2]);
    try std.testing.expectEqualStrings("v_FusedDemofloat16float16", ks.items[3]);
    try std.testing.expectEqualStrings("v_FusedDemofloat32float32", ks.items[4]);
    try std.testing.expectEqualStrings("qs_portable_k", ks.items[5]);
    try std.testing.expectEqualStrings("qs_direct_k", ks.items[6]);
    try std.testing.expectEqualStrings("qs_attr_k", ks.items[7]);
}

test "MU-2: catches uncovered kernel (with row format hint), stale row, and invalid suite while ignoring stock MLX" {
    const a = std.testing.allocator;
    const units = [_]UnitView{
        .{ .name = "qs_demo.qk.hpp", .source = "kernel void qs_demo_a() {}\nkernel void qs_demo_b() {}\n" },
        .{ .name = "qs_mlx_stock_demo.metal", .source = "kernel void stock_only() {}\n", .is_stock_mlx = true },
        .{ .name = "gen_demo.metal", .fn_name = "qs_fus__gen_demo", .source = "", .is_generated = true },
    };

    // 1. Passing bijection (including `unreached:<reason>`)
    {
        const good_tsv =
            "qs_demo_a\tqs_demo.qk.hpp\tgpu-test\tany\n" ++
            "qs_demo_b\tqs_demo.qk.hpp\tgpu-test\tunreached:#1302-native-only\n" ++
            "qs_fus__gen_demo\tgen_demo.metal\tgpu-test\tm5\n";
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkUnitsAndTsv(a, &units, good_tsv, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 2. Missing kernel (`qs_demo_b` omitted) -> fails MU-2 and prints row format hint
    {
        const missing_tsv =
            "qs_demo_a\tqs_demo.qk.hpp\tgpu-test\tany\n" ++
            "qs_fus__gen_demo\tgen_demo.metal\tgpu-test\tnax\n";
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkUnitsAndTsv(a, &units, missing_tsv, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MU-2", rep.findings.items[0].row_id);
        try std.testing.expectEqualStrings("qs_demo_b", rep.findings.items[0].decl);
        try std.testing.expect(std.mem.indexOf(u8, rep.findings.items[0].message, "gpu-test\\t<any|nax|m5>") != null);
    }

    // 3. Stale row (`qs_deleted_k`) + invalid suites (`token::fake` and retired `qwen4-fus-parity`) + bare `unreached:` -> fails MU-2
    {
        const bad_tsv =
            "qs_demo_a\tqs_demo.qk.hpp\tsrc/gpu_tests/demo.zig::fake_token\tany\n" ++
            "qs_demo_b\tqs_demo.qk.hpp\tgpu-test\tunreached:\n" ++
            "qs_fus__gen_demo\tgen_demo.metal\tqwen4-fus-parity\tnax\n" ++
            "qs_deleted_k\tqs_demo.qk.hpp\tgpu-test\tany\n";
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkUnitsAndTsv(a, &units, bad_tsv, &rep);
        try std.testing.expectEqual(@as(usize, 4), rep.findings.items.len);
    }
}

test "MU-2: a whole-repository run without metal_units.zig is a finding, not a skip" {
    const a = std.testing.allocator;
    const moved = [_]walk.WalkedFile{
        .{ .rel_path = @constCast("packages/quickgroup-catalog/metal_units.zig"), .bytes = @constCast("") },
    };
    var rep: root.Report = .{};
    defer rep.deinit(a);
    try checkRepoFiles(a, &moved, &rep);
    try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
    try std.testing.expectEqualStrings("MU-2", rep.findings.items[0].row_id);
    try std.testing.expectEqualStrings(METAL_UNITS_PATH, rep.findings.items[0].path);
}

test "error-path: extractKernelsFromSource, checkUnitsAndTsv, checkRepoFiles" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runChecks(a: std.mem.Allocator) !void {
            const sample =
                \\#define EP_INST(name, fn) template [[host_name(name)]] [[kernel]] decltype(fn<1>) fn<1>;
                \\EP_INST("qs_ep_a", fn_impl)
                \\kernel void qs_ep_b() {}
            ;
            var ks: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (ks.items) |k| a.free(k);
                ks.deinit(a);
            }
            try extractKernelsFromSource(a, sample, &ks);

            const units = [_]UnitView{
                .{ .name = "qs_ep.qk.hpp", .source = sample },
            };
            const tsv =
                "qs_ep_a\tqs_ep.qk.hpp\tgpu-test\tany\n" ++
                "qs_ep_b\tqs_ep.qk.hpp\tgpu-test\tnax\n";
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try checkUnitsAndTsv(a, &units, tsv, &rep);

            const non_repo = [_]walk.WalkedFile{
                .{ .rel_path = @constCast("src/other.zig"), .bytes = @constCast("") },
            };
            try checkRepoFiles(a, &non_repo, &rep);
        }
    }.runChecks, .{});
    try std.testing.expect(runs >= 5);
}
