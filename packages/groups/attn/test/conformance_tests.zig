// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-attn`:
//!   - Manifest (`quickpack.yaml`, `backends.tsv`, `NOTICE`) and upstream attribution checks.
//!   - Macro-expanding MSL parser verifying exact 1-to-1 entry bijection, per-kernel static
//!     `threadgroup` SRAM `<= 16 KiB` (`#488`), and `[[buffer(N)]]` `< 31` directly from
//!     embedded MSL source (plus inline mutant tests proving over-budget kernels are rejected).
//!   - Parameter layout invariants, launch-geometry math, and exhaustive negative-shape/dtype/
//!     scratch validation across `validateDenseNaxMeta`, `validateLaneMeta`, and
//!     `validateQkvPackedMeta`.

const std = @import("std");
const kg_common = @import("quickgroup_common");
const attn = @import("quickgroup_attn");
const bf16 = attn.bf16;
const shared = attn.shared;

const ParseError = error{
    MalformedMacro,
    MalformedKernel,
    MalformedBufferAttr,
    DuplicateBufferSlot,
    BufferSlotLimitExceeded,
    MalformedThreadgroupArray,
    UnknownThreadgroupType,
    MalformedExpr,
    TgpSramBudgetExceeded,
    OutOfMemory,
};

const MacroDef = struct {
    name: []const u8,
    params: [][]const u8,
    body: []const u8,
};

const KernelAudit = struct {
    name: []const u8,
    tgp_bytes: usize,
    buffer_count: usize,
    max_buffer_idx: ?usize,
};

fn isIdentStart(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_';
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn trimWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

/// Strip `// ...` and `/* ... */` comments so comment text can never spoof declarations.
fn stripComments(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < src.len) {
        if (i + 1 < src.len and src[i] == '/' and src[i + 1] == '/') {
            i += 2;
            while (i < src.len and src[i] != '\n') : (i += 1) {}
        } else if (i + 1 < src.len and src[i] == '/' and src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.len and !(src[i] == '*' and src[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < src.len) i += 2;
        } else {
            try out.append(allocator, src[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

/// Expand function-like `#define QS_ATTN_DEFINE_*(...)` macros so every macro-generated
/// `kernel void` is audited from its expanded source text.
fn expandKernelMacros(allocator: std.mem.Allocator, raw_src: []const u8) ![]u8 {
    const clean = try stripComments(allocator, raw_src);
    defer allocator.free(clean);

    var macros: std.ArrayList(MacroDef) = .empty;
    defer {
        for (macros.items) |m| {
            allocator.free(m.name);
            for (m.params) |p| allocator.free(p);
            allocator.free(m.params);
            allocator.free(m.body);
        }
        macros.deinit(allocator);
    }

    var stripped_defs: std.ArrayList(u8) = .empty;
    defer stripped_defs.deinit(allocator);

    var i: usize = 0;
    while (i < clean.len) {
        const line_start = i;
        while (i < clean.len and clean[i] != '\n') : (i += 1) {}
        var line_end = i;
        if (i < clean.len and clean[i] == '\n') i += 1;

        const first_line = trimWs(clean[line_start..line_end]);
        if (std.mem.startsWith(u8, first_line, "#define ")) {
            // Collect backslash-continued logical directive.
            var full_def: std.ArrayList(u8) = .empty;
            defer full_def.deinit(allocator);
            var cur = clean[line_start..line_end];
            while (true) {
                const t = std.mem.trimEnd(u8, cur, " \t\r");
                if (t.len > 0 and t[t.len - 1] == '\\') {
                    try full_def.appendSlice(allocator, t[0 .. t.len - 1]);
                    try full_def.append(allocator, '\n');
                    if (i >= clean.len) break;
                    const ns = i;
                    while (i < clean.len and clean[i] != '\n') : (i += 1) {}
                    line_end = i;
                    if (i < clean.len and clean[i] == '\n') i += 1;
                    cur = clean[ns..line_end];
                } else {
                    try full_def.appendSlice(allocator, cur);
                    break;
                }
            }

            const def_s = trimWs(full_def.items)["#define ".len..];
            const def_t = trimWs(def_s);
            var name_end: usize = 0;
            while (name_end < def_t.len and isIdentChar(def_t[name_end])) : (name_end += 1) {}
            const mname = def_t[0..name_end];
            if (std.mem.startsWith(u8, mname, "QS_ATTN_DEFINE_") and
                name_end < def_t.len and def_t[name_end] == '(')
            {
                const close_p = std.mem.indexOfScalarPos(u8, def_t, name_end + 1, ')') orelse return error.MalformedMacro;
                try macros.ensureUnusedCapacity(allocator, 1);
                var params: std.ArrayList([]const u8) = .empty;
                errdefer {
                    for (params.items) |p| allocator.free(p);
                    params.deinit(allocator);
                }
                var pit = std.mem.splitScalar(u8, def_t[name_end + 1 .. close_p], ',');
                while (pit.next()) |p| {
                    const pt = trimWs(p);
                    if (pt.len > 0) {
                        try params.ensureUnusedCapacity(allocator, 1);
                        params.appendAssumeCapacity(try allocator.dupe(u8, pt));
                    }
                }
                const body = try allocator.dupe(u8, trimWs(def_t[close_p + 1 ..]));
                errdefer allocator.free(body);
                const mname_owned = try allocator.dupe(u8, mname);
                errdefer allocator.free(mname_owned);
                const params_owned = try params.toOwnedSlice(allocator);
                macros.appendAssumeCapacity(.{
                    .name = mname_owned,
                    .params = params_owned,
                    .body = body,
                });
                continue;
            }
            try stripped_defs.appendSlice(allocator, full_def.items);
            try stripped_defs.append(allocator, '\n');
        } else {
            try stripped_defs.appendSlice(allocator, clean[line_start..line_end]);
            try stripped_defs.append(allocator, '\n');
        }
    }

    // Expand every invocation `MNAME(a1, a2, ...)` in stripped_defs.
    var expanded: std.ArrayList(u8) = .empty;
    errdefer expanded.deinit(allocator);

    const text = stripped_defs.items;
    var pos: usize = 0;
    while (pos < text.len) {
        if (isIdentStart(text[pos])) {
            const start = pos;
            while (pos < text.len and isIdentChar(text[pos])) : (pos += 1) {}
            const ident = text[start..pos];
            var matched: ?MacroDef = null;
            for (macros.items) |m| {
                if (std.mem.eql(u8, m.name, ident)) {
                    matched = m;
                    break;
                }
            }
            if (matched) |m| {
                var q = pos;
                while (q < text.len and (text[q] == ' ' or text[q] == '\t')) : (q += 1) {}
                if (q < text.len and text[q] == '(') {
                    q += 1;
                    var args: std.ArrayList([]const u8) = .empty;
                    defer args.deinit(allocator);
                    var depth: usize = 1;
                    var arg_start = q;
                    while (q < text.len and depth > 0) : (q += 1) {
                        if (text[q] == '(') {
                            depth += 1;
                        } else if (text[q] == ')') {
                            depth -= 1;
                            if (depth == 0) {
                                try args.append(allocator, trimWs(text[arg_start..q]));
                            }
                        } else if (text[q] == ',' and depth == 1) {
                            try args.append(allocator, trimWs(text[arg_start..q]));
                            arg_start = q + 1;
                        }
                    }
                    if (depth != 0 or args.items.len != m.params.len) return error.MalformedMacro;
                    // Token-substitute macro body.
                    var bi: usize = 0;
                    while (bi < m.body.len) {
                        if (isIdentStart(m.body[bi])) {
                            const bs = bi;
                            while (bi < m.body.len and isIdentChar(m.body[bi])) : (bi += 1) {}
                            const tok = m.body[bs..bi];
                            var replaced = false;
                            for (m.params, 0..) |p, pi| {
                                if (std.mem.eql(u8, tok, p)) {
                                    try expanded.appendSlice(allocator, args.items[pi]);
                                    replaced = true;
                                    break;
                                }
                            }
                            if (!replaced) try expanded.appendSlice(allocator, tok);
                        } else {
                            try expanded.append(allocator, m.body[bi]);
                            bi += 1;
                        }
                    }
                    pos = q;
                    continue;
                }
            }
            try expanded.appendSlice(allocator, ident);
        } else {
            try expanded.append(allocator, text[pos]);
            pos += 1;
        }
    }

    return expanded.toOwnedSlice(allocator);
}

const ExprParser = struct {
    s: []const u8,
    pos: usize = 0,

    fn skipWs(self: *ExprParser) void {
        while (self.pos < self.s.len and std.ascii.isWhitespace(self.s[self.pos])) : (self.pos += 1) {}
    }

    fn parse(self: *ExprParser) ParseError!i64 {
        const v = try self.parseTernary();
        self.skipWs();
        if (self.pos != self.s.len) return error.MalformedExpr;
        return v;
    }

    fn parseTernary(self: *ExprParser) ParseError!i64 {
        const cond = try self.parseEq();
        self.skipWs();
        if (self.pos < self.s.len and self.s[self.pos] == '?') {
            self.pos += 1;
            const then_v = try self.parseTernary();
            self.skipWs();
            if (self.pos >= self.s.len or self.s[self.pos] != ':') return error.MalformedExpr;
            self.pos += 1;
            const else_v = try self.parseTernary();
            return if (cond != 0) then_v else else_v;
        }
        return cond;
    }

    fn parseEq(self: *ExprParser) ParseError!i64 {
        var lhs = try self.parseAdd();
        while (true) {
            self.skipWs();
            if (self.pos + 1 < self.s.len and self.s[self.pos] == '=' and self.s[self.pos + 1] == '=') {
                self.pos += 2;
                const rhs = try self.parseAdd();
                lhs = if (lhs == rhs) 1 else 0;
            } else if (self.pos + 1 < self.s.len and self.s[self.pos] == '!' and self.s[self.pos + 1] == '=') {
                self.pos += 2;
                const rhs = try self.parseAdd();
                lhs = if (lhs != rhs) 1 else 0;
            } else break;
        }
        return lhs;
    }

    fn parseAdd(self: *ExprParser) ParseError!i64 {
        var lhs = try self.parseMul();
        while (true) {
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == '+') {
                self.pos += 1;
                lhs += try self.parseMul();
            } else if (self.pos < self.s.len and self.s[self.pos] == '-') {
                self.pos += 1;
                lhs -= try self.parseMul();
            } else break;
        }
        return lhs;
    }

    fn parseMul(self: *ExprParser) ParseError!i64 {
        var lhs = try self.parseAtom();
        while (true) {
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == '*') {
                self.pos += 1;
                lhs *= try self.parseAtom();
            } else if (self.pos < self.s.len and self.s[self.pos] == '/') {
                self.pos += 1;
                const rhs = try self.parseAtom();
                if (rhs == 0) return error.MalformedExpr;
                lhs = @divTrunc(lhs, rhs);
            } else break;
        }
        return lhs;
    }

    fn parseAtom(self: *ExprParser) ParseError!i64 {
        self.skipWs();
        if (self.pos >= self.s.len) return error.MalformedExpr;
        if (self.s[self.pos] == '(') {
            self.pos += 1;
            const v = try self.parseTernary();
            self.skipWs();
            if (self.pos >= self.s.len or self.s[self.pos] != ')') return error.MalformedExpr;
            self.pos += 1;
            return v;
        }
        const start = self.pos;
        while (self.pos < self.s.len and std.ascii.isDigit(self.s[self.pos])) : (self.pos += 1) {}
        if (self.pos == start) return error.MalformedExpr;
        const num = std.fmt.parseInt(i64, self.s[start..self.pos], 10) catch return error.MalformedExpr;
        // Skip optional integer suffix (u/U/l/L).
        while (self.pos < self.s.len and (self.s[self.pos] == 'u' or self.s[self.pos] == 'U' or self.s[self.pos] == 'l' or self.s[self.pos] == 'L')) : (self.pos += 1) {}
        return num;
    }
};

fn metalScalarSize(ty: []const u8) ParseError!usize {
    if (std.mem.eql(u8, ty, "bfloat") or std.mem.eql(u8, ty, "half") or
        std.mem.eql(u8, ty, "short") or std.mem.eql(u8, ty, "ushort") or
        std.mem.eql(u8, ty, "int16_t") or std.mem.eql(u8, ty, "uint16_t"))
        return 2;
    if (std.mem.eql(u8, ty, "float") or std.mem.eql(u8, ty, "int") or
        std.mem.eql(u8, ty, "uint") or std.mem.eql(u8, ty, "int32_t") or
        std.mem.eql(u8, ty, "uint32_t"))
        return 4;
    if (std.mem.eql(u8, ty, "double") or std.mem.eql(u8, ty, "int64_t") or
        std.mem.eql(u8, ty, "uint64_t"))
        return 8;
    if (std.mem.eql(u8, ty, "char") or std.mem.eql(u8, ty, "uchar") or
        std.mem.eql(u8, ty, "int8_t") or std.mem.eql(u8, ty, "uint8_t") or
        std.mem.eql(u8, ty, "bool"))
        return 1;
    return error.UnknownThreadgroupType;
}

/// Audit every `kernel void <name>(<params>) { <body> }` in an MSL translation unit,
/// computing static `threadgroup` SRAM bytes and `[[buffer(N)]]` slot count directly from source.
fn auditMslUnit(allocator: std.mem.Allocator, raw_src: []const u8) ParseError![]KernelAudit {
    const src = try expandKernelMacros(allocator, raw_src);
    defer allocator.free(src);

    var audits: std.ArrayList(KernelAudit) = .empty;
    errdefer {
        for (audits.items) |a| allocator.free(a.name);
        audits.deinit(allocator);
    }

    var search_pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, search_pos, "kernel void ")) |kpos| {
        if (kpos > 0 and isIdentChar(src[kpos - 1])) {
            search_pos = kpos + 1;
            continue;
        }
        var p = kpos + "kernel void ".len;
        while (p < src.len and std.ascii.isWhitespace(src[p])) : (p += 1) {}
        const name_start = p;
        while (p < src.len and isIdentChar(src[p])) : (p += 1) {}
        if (p == name_start) return error.MalformedKernel;
        const kname = src[name_start..p];

        while (p < src.len and std.ascii.isWhitespace(src[p])) : (p += 1) {}
        if (p >= src.len or src[p] != '(') return error.MalformedKernel;
        const params_start = p + 1;
        var pdepth: usize = 1;
        p += 1;
        while (p < src.len and pdepth > 0) : (p += 1) {
            if (src[p] == '(') pdepth += 1 else if (src[p] == ')') pdepth -= 1;
        }
        if (pdepth != 0) return error.MalformedKernel;
        const params_slice = src[params_start .. p - 1];

        while (p < src.len and std.ascii.isWhitespace(src[p])) : (p += 1) {}
        if (p >= src.len or src[p] != '{') return error.MalformedKernel;
        const body_start = p + 1;
        var bdepth: usize = 1;
        p += 1;
        while (p < src.len and bdepth > 0) : (p += 1) {
            if (src[p] == '{') bdepth += 1 else if (src[p] == '}') bdepth -= 1;
        }
        if (bdepth != 0) return error.MalformedKernel;
        const body_slice = src[body_start .. p - 1];
        search_pos = p;

        // 1. Parse every `[[buffer(N)]]` in `params_slice`.
        var seen_slots: [64]bool = @splat(false);
        var max_slot: ?usize = null;
        var buf_count: usize = 0;
        var bpos: usize = 0;
        while (std.mem.indexOfPos(u8, params_slice, bpos, "[[buffer(")) |hit| {
            const ns = hit + "[[buffer(".len;
            const ne = std.mem.indexOfPos(u8, params_slice, ns, ")]]") orelse return error.MalformedBufferAttr;
            const slot = std.fmt.parseInt(usize, trimWs(params_slice[ns..ne]), 10) catch return error.MalformedBufferAttr;
            if (slot >= shared.MAX_METAL_BUFFERS) return error.BufferSlotLimitExceeded;
            if (slot < seen_slots.len) {
                if (seen_slots[slot]) return error.DuplicateBufferSlot;
                seen_slots[slot] = true;
            }
            max_slot = if (max_slot) |m| @max(m, slot) else slot;
            buf_count += 1;
            bpos = ne + 3;
        }

        // 2. Parse every `threadgroup <type> <name>[<expr>];` declaration in `body_slice`.
        var tgp_bytes: usize = 0;
        var tpos: usize = 0;
        while (std.mem.indexOfPos(u8, body_slice, tpos, "threadgroup ")) |thit| {
            // Skip if part of an identifier, a template argument `tensor<threadgroup ...>`, or a cast `(threadgroup ...)`.
            if (thit > 0 and (isIdentChar(body_slice[thit - 1]) or body_slice[thit - 1] == '<' or body_slice[thit - 1] == '(')) {
                tpos = thit + 1;
                continue;
            }
            var q = thit + "threadgroup ".len;
            while (q < body_slice.len and std.ascii.isWhitespace(body_slice[q])) : (q += 1) {}
            const ty_start = q;
            while (q < body_slice.len and isIdentChar(body_slice[q])) : (q += 1) {}
            const ty = body_slice[ty_start..q];
            while (q < body_slice.len and std.ascii.isWhitespace(body_slice[q])) : (q += 1) {}
            // Pointer variable (`threadgroup float* p = ...`), not a static array allocation.
            if (q < body_slice.len and body_slice[q] == '*') {
                tpos = q + 1;
                continue;
            }
            const var_start = q;
            while (q < body_slice.len and isIdentChar(body_slice[q])) : (q += 1) {}
            if (q == var_start) return error.MalformedThreadgroupArray;
            while (q < body_slice.len and std.ascii.isWhitespace(body_slice[q])) : (q += 1) {}
            if (q >= body_slice.len or body_slice[q] != '[') return error.MalformedThreadgroupArray;
            const expr_start = q + 1;
            const expr_end = std.mem.indexOfScalarPos(u8, body_slice, expr_start, ']') orelse return error.MalformedThreadgroupArray;
            var ep: ExprParser = .{ .s = body_slice[expr_start..expr_end] };
            const count_i64 = try ep.parse();
            if (count_i64 < 0) return error.MalformedThreadgroupArray;
            const elem_size = try metalScalarSize(ty);
            tgp_bytes += @as(usize, @intCast(count_i64)) * elem_size;
            tpos = expr_end + 1;
        }

        if (tgp_bytes > shared.TGP_SRAM_LIMIT_BYTES) return error.TgpSramBudgetExceeded;

        try audits.ensureUnusedCapacity(allocator, 1);
        audits.appendAssumeCapacity(.{
            .name = try allocator.dupe(u8, kname),
            .tgp_bytes = tgp_bytes,
            .buffer_count = buf_count,
            .max_buffer_idx = max_slot,
        });
    }

    return audits.toOwnedSlice(allocator);
}

fn freeAudits(allocator: std.mem.Allocator, audits: []KernelAudit) void {
    for (audits) |a| allocator.free(a.name);
    allocator.free(audits);
}

fn findAudit(audits: []const KernelAudit, name: []const u8) ?KernelAudit {
    for (audits) |a| {
        if (std.mem.eql(u8, a.name, name)) return a;
    }
    return null;
}

test "quickgroup-attn: manifests, NOTICE attributions, and exact entry bijection" {
    const allocator = std.testing.allocator;
    try std.testing.expect(std.mem.indexOf(u8, attn.PACKAGE_MANIFEST, "name: quickgroup-attn") != null);
    try std.testing.expect(std.mem.indexOf(u8, attn.NOTICE_TEXT, "Apple Inc.") != null);
    try std.testing.expect(std.mem.indexOf(u8, attn.NOTICE_TEXT, "TensorFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, attn.NOTICE_TEXT, "oMLX") != null);
    try std.testing.expect(std.mem.indexOf(u8, attn.NOTICE_TEXT, "Inco Splash") != null);
    try std.testing.expect(std.mem.indexOf(u8, attn.NOTICE_TEXT, "mlx-serve") != null);

    // Every backends.tsv row must be listed in KERNEL_REL_PATHS (exact bijection),
    // parsed via the single-owner `quickgroup_common.backends_tsv` parser.
    var tsv_count: usize = 0;
    var rows = kg_common.backends_tsv.Iterator.init(attn.BACKENDS_MANIFEST);
    while (try rows.next()) |row| {
        tsv_count += 1;
        var found = false;
        for (attn.KERNEL_REL_PATHS) |rel| {
            if (std.mem.eql(u8, row.rel_path, rel)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }
    try std.testing.expectEqual(attn.KERNEL_REL_PATHS.len, tsv_count);

    // Parse every embedded unit and verify exact 1-to-1 bijection with host entry tables.
    const dense_audits = try auditMslUnit(allocator, bf16.DENSE_NAX_UNIT_MSL);
    defer freeAudits(allocator, dense_audits);
    try std.testing.expectEqual(bf16.DENSE_NAX_ENTRIES.len, dense_audits.len);
    for (bf16.DENSE_NAX_ENTRIES) |name| try std.testing.expect(findAudit(dense_audits, name) != null);

    const lane_audits = try auditMslUnit(allocator, bf16.LANE_UNIT_MSL);
    defer freeAudits(allocator, lane_audits);
    try std.testing.expectEqual(bf16.LANE_ENTRIES.len, lane_audits.len);
    for (bf16.LANE_ENTRIES) |name| try std.testing.expect(findAudit(lane_audits, name) != null);

    const merge_audits = try auditMslUnit(allocator, bf16.MERGE_UNIT_MSL);
    defer freeAudits(allocator, merge_audits);
    try std.testing.expectEqual(bf16.MERGE_ENTRIES.len, merge_audits.len);
    for (bf16.MERGE_ENTRIES) |name| try std.testing.expect(findAudit(merge_audits, name) != null);

    const qkv_audits = try auditMslUnit(allocator, bf16.QKV_PACKED_UNIT_MSL);
    defer freeAudits(allocator, qkv_audits);
    try std.testing.expectEqual(bf16.QKV_PACKED_ENTRIES.len, qkv_audits.len);
    for (bf16.QKV_PACKED_ENTRIES) |name| try std.testing.expect(findAudit(qkv_audits, name) != null);
}

test "quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31" {
    const allocator = std.testing.allocator;

    const dense_audits = try auditMslUnit(allocator, bf16.DENSE_NAX_UNIT_MSL);
    defer freeAudits(allocator, dense_audits);
    try std.testing.expectEqual(@as(usize, 4), findAudit(dense_audits, "qs_attn_dense_nax_bf16_dk128_dv128_wn1").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 8192), findAudit(dense_audits, "qs_attn_dense_nax_bf16_dk128_dv128_wn2").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 4), findAudit(dense_audits, "qs_attn_dense_nax_bf16_dk192_dv128_wn1").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 8192), findAudit(dense_audits, "qs_attn_dense_nax_bf16_dk192_dv128_wn2").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 8192), findAudit(dense_audits, "qs_attn_dense_nax_bf16_dk256_dv256_wn2").?.tgp_bytes);
    for (dense_audits) |a| {
        try std.testing.expectEqual(@as(usize, 8), a.buffer_count);
        try std.testing.expectEqual(@as(?usize, 7), a.max_buffer_idx);
    }

    const lane_audits = try auditMslUnit(allocator, bf16.LANE_UNIT_MSL);
    defer freeAudits(allocator, lane_audits);
    const lp = findAudit(lane_audits, "qs_attn_lane_partial_d256_bf16").?;
    try std.testing.expectEqual(@as(usize, 0), lp.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 7), lp.buffer_count);
    try std.testing.expectEqual(@as(?usize, 6), lp.max_buffer_idx);

    const lt = findAudit(lane_audits, "qs_attn_lane_tail_d256_bf16").?;
    try std.testing.expectEqual(@as(usize, 10240), lt.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 12), lt.buffer_count);
    try std.testing.expectEqual(@as(?usize, 11), lt.max_buffer_idx);

    const merge_audits = try auditMslUnit(allocator, bf16.MERGE_UNIT_MSL);
    defer freeAudits(allocator, merge_audits);
    try std.testing.expectEqual(@as(usize, 0), findAudit(merge_audits, "qs_attn_lane_merge_d256_bf16").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 8), findAudit(merge_audits, "qs_attn_lane_merge_d256_bf16").?.buffer_count);
    try std.testing.expectEqual(@as(usize, 0), findAudit(merge_audits, "qs_attn_split_merge_d128_bf16").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 5), findAudit(merge_audits, "qs_attn_split_merge_d128_bf16").?.buffer_count);
    try std.testing.expectEqual(@as(usize, 0), findAudit(merge_audits, "qs_attn_split_merge_d256_bf16").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 5), findAudit(merge_audits, "qs_attn_split_merge_d256_bf16").?.buffer_count);

    const qkv_audits = try auditMslUnit(allocator, bf16.QKV_PACKED_UNIT_MSL);
    defer freeAudits(allocator, qkv_audits);
    try std.testing.expectEqual(@as(usize, 12480), findAudit(qkv_audits, "qs_attn_qkv_packed_d128_b4_g64_bf16").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 12480), findAudit(qkv_audits, "qs_attn_qkv_packed_d128_b8_g64_bf16").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 10432), findAudit(qkv_audits, "qs_attn_qkv_packed_d256_b4_g64_bf16").?.tgp_bytes);
    try std.testing.expectEqual(@as(usize, 10432), findAudit(qkv_audits, "qs_attn_qkv_packed_d256_b8_g64_bf16").?.tgp_bytes);
    for (qkv_audits) |a| {
        try std.testing.expectEqual(@as(usize, 11), a.buffer_count);
        try std.testing.expectEqual(@as(?usize, 10), a.max_buffer_idx);
    }

    // Mutant self-checks: over-budget threadgroup SRAM (18 KiB lane KV, 18.4 KiB qkv probs)
    // and out-of-range buffer slot ([[buffer(31)]]) must be rejected by the same parser.
    const mutant_lane =
        \\kernel void mutant_lane_tail(const device bfloat* q [[buffer(0)]]) {
        \\  threadgroup half myP[16 * 64];
        \\  threadgroup bfloat KV[16 * 512];
        \\}
    ;
    try std.testing.expectError(error.TgpSramBudgetExceeded, auditMslUnit(allocator, mutant_lane));

    const mutant_qkv =
        \\#define QS_ATTN_DEFINE_MUT(NAME, MPAD, PAGE_N, DK) \
        \\  kernel void NAME(const device bfloat* q [[buffer(0)]]) { \
        \\    threadgroup bfloat tile[(PAGE_N) * (DK)]; \
        \\    threadgroup float scores[(MPAD) * (PAGE_N)]; \
        \\    threadgroup float probs[4 * (MPAD) * (PAGE_N)]; \
        \\  }
        \\QS_ATTN_DEFINE_MUT(mutant_qkv_d128, 16, 32, 128)
    ;
    try std.testing.expectError(error.TgpSramBudgetExceeded, auditMslUnit(allocator, mutant_qkv));

    const mutant_buf =
        \\kernel void mutant_buf31(const device bfloat* q [[buffer(31)]]) {}
    ;
    try std.testing.expectError(error.BufferSlotLimitExceeded, auditMslUnit(allocator, mutant_buf));
}

test "quickgroup-attn: launch geometry and multi-pass edge partitioning" {
    var edges_buf: [shared.DENSE_MAX_PASSES + 1]u32 = undefined;
    const e1 = shared.passEdges(&edges_buf, 128, 256, 0);
    try std.testing.expectEqual(@as(usize, 2), e1.len);
    try std.testing.expectEqual(@as(u32, 0), e1[0]);
    try std.testing.expectEqual(@as(u32, 256), e1[1]);

    const e2 = shared.passEdges(&edges_buf, 1024, 512, 0);
    try std.testing.expectEqual(@as(usize, 3), e2.len);
    try std.testing.expectEqual(@as(u32, 0), e2[0]);
    try std.testing.expectEqual(@as(u32, 256), e2[1]);
    try std.testing.expectEqual(@as(u32, 512), e2[2]);

    const g1 = try bf16.computeLaneGeometry(8, 2, 16, 512, 15);
    try std.testing.expectEqual(@as(u32, 4), g1.gqa);
    try std.testing.expectEqual(@as(u32, 512), g1.pt);
    try std.testing.expectEqual(@as(u32, 1), g1.ca);
    try std.testing.expectEqual(@as(u32, 1), g1.ncb);
    try std.testing.expectEqual(@as(u32, 4), g1.sga);

    const g2 = try bf16.computeLaneGeometry(8, 2, 1, 500, 15);
    try std.testing.expectEqual(@as(u32, 448), g2.pt);
    try std.testing.expectEqual(@as(u32, 1), g2.ca);
    try std.testing.expectEqual(@as(u32, 2), g2.ncb);

    try std.testing.expectError(error.InvalidShape, bf16.computeLaneGeometry(33, 1, 1, 64, 0));
    try std.testing.expectError(error.InvalidShape, bf16.computeLaneGeometry(7, 2, 1, 64, 0));
}

test "quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)" {
    const TM = bf16.TensorMeta;

    // 1. Dense NAX: non-causal with kL < qL must succeed cleanly with negative signed qL_off.
    {
        const q = TM.contiguous(.bfloat16, &.{ 1, 4, 64, 128 });
        const k = TM.contiguous(.bfloat16, &.{ 1, 2, 32, 128 });
        const v = TM.contiguous(.bfloat16, &.{ 1, 2, 32, 128 });
        const o = TM.contiguous(.bfloat16, &.{ 1, 4, 64, 128 });
        const plan = try bf16.validateDenseNaxMeta(q, k, v, o, null, null, null, 0.088, false, 0, null, 0, null, true, true);
        try std.testing.expectEqual(@as(i32, -32), plan.params.qL_off);
        // Causal with kL < qL must be rejected.
        try std.testing.expectError(error.InvalidShape, bf16.validateDenseNaxMeta(q, k, v, o, null, null, null, 0.088, true, 0, null, 0, null, true, true));
        // Non-causal with window > 0 must be rejected.
        try std.testing.expectError(error.InvalidShape, bf16.validateDenseNaxMeta(q, k, v, o, null, null, null, 0.088, false, 16, null, 0, null, true, true));
        // Undersized state_out when !last_pass must be rejected.
        const small_state = TM.contiguous(.float32, &.{16});
        try std.testing.expectError(error.InvalidShape, bf16.validateDenseNaxMeta(q, k, v, o, null, null, small_state, 0.088, false, 0, null, 0, null, true, false));
    }

    // 2. Lane D=256: valid baseline + every Finding 3 failure case.
    {
        const committed: u32 = 512;
        const max_depth: u32 = 7;
        const hkv: usize = 2;
        const h: usize = 8;
        const w: usize = 4;
        const geo = try bf16.computeLaneGeometry(h, hkv, w, committed, max_depth);
        const a_rows: usize = @as(usize, geo.hkv) * @max(@as(usize, geo.ca), 1) * geo.rpa;
        const b_rows: usize = @as(usize, geo.hkv) * geo.ncb * geo.w * 16;

        const q = TM.contiguous(.bfloat16, &.{ 1, h, w, 256 });
        const k = TM.contiguous(.bfloat16, &.{ 1, hkv, committed + max_depth + 1, 256 });
        const v = TM.contiguous(.bfloat16, &.{ 1, hkv, committed + max_depth + 1, 256 });
        const paths = TM.contiguous(.int32, &.{ w, max_depth + 1 });
        const depths = TM.contiguous(.int32, &.{w});
        const out = TM.contiguous(.bfloat16, &.{ 1, h, w, 256 });
        const scratch: bf16.LaneScratchMeta = .{
            .poa = TM.contiguous(.float32, &.{a_rows * 256}),
            .pma = TM.contiguous(.float32, &.{a_rows}),
            .pla = TM.contiguous(.float32, &.{a_rows}),
            .pob = TM.contiguous(.float32, &.{b_rows * 256}),
            .pmb = TM.contiguous(.float32, &.{b_rows}),
            .plb = TM.contiguous(.float32, &.{b_rows}),
        };
        _ = try bf16.validateLaneMeta(q, k, v, paths, depths, out, scratch, committed, max_depth);

        // k.shape[2] < committed + max_depth + 1
        const k_short = TM.contiguous(.bfloat16, &.{ 1, hkv, committed + max_depth, 256 });
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k_short, k_short, paths, depths, out, scratch, committed, max_depth));
        // v shape mismatch with k
        const v_bad_h = TM.contiguous(.bfloat16, &.{ 1, hkv + 1, committed + max_depth + 1, 256 });
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v_bad_h, paths, depths, out, scratch, committed, max_depth));
        // out shape mismatch with q
        const out_bad = TM.contiguous(.bfloat16, &.{ 1, h, w + 1, 256 });
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v, paths, depths, out_bad, scratch, committed, max_depth));
        // paths too narrow, too wide (kernel indexes with stride p.maxd == max_depth + 1), or wrong ndim
        const paths_narrow = TM.contiguous(.int32, &.{ w, max_depth });
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v, paths_narrow, depths, out, scratch, committed, max_depth));
        const paths_wide = TM.contiguous(.int32, &.{ w, max_depth + 2 });
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v, paths_wide, depths, out, scratch, committed, max_depth));
        const paths_1d = TM.contiguous(.int32, &.{w * (max_depth + 1)});
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v, paths_1d, depths, out, scratch, committed, max_depth));
        // depths wrong length
        const depths_short = TM.contiguous(.int32, &.{w - 1});
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v, paths, depths_short, out, scratch, committed, max_depth));
        // undersized scratch and wrong scratch dtype
        var s_small = scratch;
        s_small.poa = TM.contiguous(.float32, &.{a_rows * 256 - 1});
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v, paths, depths, out, s_small, committed, max_depth));
        var s_small_b = scratch;
        s_small_b.plb = TM.contiguous(.float32, &.{b_rows - 1});
        try std.testing.expectError(error.InvalidShape, bf16.validateLaneMeta(q, k, v, paths, depths, out, s_small_b, committed, max_depth));
        var s_bad_dt = scratch;
        s_bad_dt.pma = TM.contiguous(.bfloat16, &.{a_rows});
        try std.testing.expectError(error.InvalidDType, bf16.validateLaneMeta(q, k, v, paths, depths, out, s_bad_dt, committed, max_depth));
    }

    // 3. QKV Packed: valid baseline + every Finding 3 failure case.
    {
        const hkv: usize = 2;
        const gqa: u32 = 4;
        const tq: u32 = 2;
        const tk: usize = 96;
        const dk: usize = 128;
        const bits: u32 = 4;
        const nsplit: u32 = 4;
        const split_rows: usize = hkv * nsplit * 16;

        const qp = TM.contiguous(.bfloat16, &.{ hkv, 16, dk });
        const kq = TM.contiguous(.uint32, &.{ hkv, tk, dk * bits / 32 });
        const vq = TM.contiguous(.uint32, &.{ hkv, tk, dk * bits / 32 });
        const ksc = TM.contiguous(.bfloat16, &.{ hkv, tk, dk / 64 });
        const kbi = TM.contiguous(.bfloat16, &.{ hkv, tk, dk / 64 });
        const vsc = TM.contiguous(.bfloat16, &.{ hkv, tk, dk / 64 });
        const vbi = TM.contiguous(.bfloat16, &.{ hkv, tk, dk / 64 });
        const po = TM.contiguous(.float32, &.{split_rows * dk});
        const pm = TM.contiguous(.float32, &.{split_rows});
        const pl = TM.contiguous(.float32, &.{split_rows});
        const out = TM.contiguous(.bfloat16, &.{ hkv * gqa, tq, dk });
        _ = try bf16.validateQkvPackedMeta(qp, kq, ksc, kbi, vq, vsc, vbi, po, pm, pl, out, gqa, tq, bits, nsplit);

        // kq wrong packed word count
        const kq_bad = TM.contiguous(.uint32, &.{ hkv, tk, dk * 8 / 32 });
        try std.testing.expectError(error.InvalidShape, bf16.validateQkvPackedMeta(qp, kq_bad, ksc, kbi, vq, vsc, vbi, po, pm, pl, out, gqa, tq, bits, nsplit));
        // kbi wrong ndim (2D instead of 3D)
        const kbi_2d = TM.contiguous(.bfloat16, &.{ hkv, tk * (dk / 64) });
        try std.testing.expectError(error.InvalidShape, bf16.validateQkvPackedMeta(qp, kq, ksc, kbi_2d, vq, vsc, vbi, po, pm, pl, out, gqa, tq, bits, nsplit));
        // vbi wrong group dim
        const vbi_bad = TM.contiguous(.bfloat16, &.{ hkv, tk, dk / 64 + 1 });
        try std.testing.expectError(error.InvalidShape, bf16.validateQkvPackedMeta(qp, kq, ksc, kbi, vq, vsc, vbi_bad, po, pm, pl, out, gqa, tq, bits, nsplit));
        // undersized po / pm / pl
        const po_small = TM.contiguous(.float32, &.{split_rows * dk - 1});
        try std.testing.expectError(error.InvalidShape, bf16.validateQkvPackedMeta(qp, kq, ksc, kbi, vq, vsc, vbi, po_small, pm, pl, out, gqa, tq, bits, nsplit));
        const pm_small = TM.contiguous(.float32, &.{split_rows - 1});
        try std.testing.expectError(error.InvalidShape, bf16.validateQkvPackedMeta(qp, kq, ksc, kbi, vq, vsc, vbi, po, pm_small, pl, out, gqa, tq, bits, nsplit));
        // wrong out shape / non-contiguous out
        const out_bad = TM.contiguous(.bfloat16, &.{ hkv * gqa, tq + 1, dk });
        try std.testing.expectError(error.InvalidShape, bf16.validateQkvPackedMeta(qp, kq, ksc, kbi, vq, vsc, vbi, po, pm, pl, out_bad, gqa, tq, bits, nsplit));
        var out_strided = out;
        out_strided.strides[1] += 8;
        try std.testing.expectError(error.InvalidShape, bf16.validateQkvPackedMeta(qp, kq, ksc, kbi, vq, vsc, vbi, po, pm, pl, out_strided, gqa, tq, bits, nsplit));
    }
}

test "quickgroup-attn (#962): malformed later macro does not leak earlier parsed macros" {
    const a = std.testing.allocator;
    const bad_msl =
        \\#define QS_ATTN_DEFINE_OK(A, B) kernel void k_##A(device float* p [[buffer(0)]]) { threadgroup float s[B]; }
        \\#define QS_ATTN_DEFINE_BAD(X
        \\
    ;
    try std.testing.expectError(error.MalformedMacro, auditMslUnit(a, bad_msl));
}

test "quickgroup-attn (#962): auditMslUnit checkAllAllocationFailures has no leak" {
    const a = std.testing.allocator;
    const msl =
        \\#define QS_ATTN_DEFINE_M(NAME, SZ) kernel void NAME(device float* p [[buffer(0)]]) { threadgroup float s[SZ]; }
        \\QS_ATTN_DEFINE_M(k_zero, 16)
        \\QS_ATTN_DEFINE_M(k_one, 32)
        \\
    ;
    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, src: []const u8) !void {
            const audits = try auditMslUnit(alloc, src);
            defer freeAudits(alloc, audits);
        }
    };
    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{msl});
}

test "quickgroup-attn (#922 PR 1a): attn getPso forwards each unit's declared math mode" {
    const b_merge = bf16.attnBundleForTest(.kg_attn_merge, "qs_attn_test_fn");
    const b_dense = bf16.attnBundleForTest(.kg_attn_dense_nax_bf16, "qs_attn_test_fn");
    const b_lane = bf16.attnBundleForTest(.kg_attn_lane_bf16, "qs_attn_test_fn");
    const b_qkv = bf16.attnBundleForTest(.kg_attn_qkv_packed_bf16, "qs_attn_test_fn");
    try std.testing.expect(b_merge.math_mode == .mlx_safe);
    try std.testing.expect(b_dense.math_mode == .precise);
    try std.testing.expect(b_lane.math_mode == .mlx_safe);
    try std.testing.expect(b_qkv.math_mode == .mlx_safe);
}

test "quickgroup-attn (#519 D1): launch ABI structs and qs_attn_abi.h are single-owner Zig-generated" {
    const msl = attn.msl;
    try std.testing.expectEqualStrings(msl.attn_abi.PORTABLE_HEADER, msl.ATTN_ABI_HEADER_DISK);
    try std.testing.expect(std.mem.indexOf(u8, msl.ATTN_MERGE_SOURCE, "struct QsAttnLaneMergeParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl.ATTN_MERGE_SOURCE, "struct QsAttnSplitMergeParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl.ATTN_DENSE_NAX_BF16_SOURCE, "struct QsAttnDenseNaxParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl.ATTN_LANE_BF16_SOURCE, "struct QsAttnLanePartialParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl.ATTN_LANE_BF16_SOURCE, "struct QsAttnLaneTailParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl.ATTN_QKV_PACKED_BF16_SOURCE, "struct QsAttnQkvPackedParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl.MERGE_UNIT_MSL, msl.attn_abi.PORTABLE_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, msl.DENSE_NAX_UNIT_MSL, msl.attn_abi.DENSE_NAX_MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, msl.LANE_UNIT_MSL, msl.attn_abi.LANE_MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, msl.QKV_PACKED_UNIT_MSL, msl.attn_abi.QKV_PACKED_MSL_HEADER) != null);
}
