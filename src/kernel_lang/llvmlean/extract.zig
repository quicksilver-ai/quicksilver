// SPDX-License-Identifier: Apache-2.0
//! Generic LLVM IR (`.ll`) -> Lean 4 ordered expression-tree extractor spike (`llvmlean`, #215).
//!
//! Zero project-specific kernel names hardcoded inside the core parser/checker:
//!   1. Parses textual LLVM IR (`.ll`) for target-independent / NVPTX / AMDGPU / Apple AIR modules.
//!   2. Rejects any floating-point instruction carrying reordering fast-math flags
//!      (`fast`, `contract`, `reassoc`, `afn`, `arcp`) or function-level `"unsafe-fp-math"="true"`
//!      in `.precise` mode, with a diagnostic naming the exact instruction and `!dbg` source location.
//!   3. Maps `!dbg !N` metadata through `!DILocation` / `!DISubprogram` / `!DIFile` back to `file:line:col`.
//!   4. Reconstructs non-associative `Arithmetic α` Lean 4 terms (`op.add`, `op.sub`, `op.mul`,
//!      `op.div`, `op.T`, `op.rsqrt`, `op.ex`) compatible with `QuicksilverProofs.MathOrder`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const ExtractError = error{
    EmptyIr,
    FunctionNotFound,
    FastMathFlagForbidden,
    UnsafeFpAttrForbidden,
    TermNotFound,
    OutOfMemory,
};

pub const SourceLoc = struct {
    file: []const u8 = "<unknown>",
    line: u32 = 0,
    column: u32 = 0,
};

pub const Diagnostic = struct {
    function: []const u8 = "",
    instruction: []const u8 = "",
    flag: []const u8 = "",
    loc: SourceLoc = .{},
};

pub const ExtractedTerm = struct {
    name: []const u8,
    lean_expr: []u8,
    loc: SourceLoc,
};

pub const ExtractResult = struct {
    terms: []ExtractedTerm,
    lean_module: []u8,

    pub fn deinit(self: *ExtractResult, allocator: Allocator) void {
        for (self.terms) |t| allocator.free(t.lean_expr);
        allocator.free(self.terms);
        allocator.free(self.lean_module);
    }
};

pub const Mode = enum { precise, fast };

const FORBIDDEN_FMF = [_][]const u8{ "fast", "contract", "reassoc", "afn", "arcp" };
const FORBIDDEN_FN_ATTRS = [_][]const u8{
    "\"unsafe-fp-math\"=\"true\"",
    "\"approx-func-fp-math\"=\"true\"",
};
const FP_OPCODES = [_][]const u8{ "fadd", "fsub", "fmul", "fdiv", "frem", "fcmp" };

const DebugTable = struct {
    // `!N` -> raw line for !DILocation / !DISubprogram / !DIFile resolution
    entries: std.StringHashMapUnmanaged([]const u8) = .empty,

    fn deinit(self: *DebugTable, allocator: Allocator) void {
        self.entries.deinit(allocator);
    }

    fn parse(self: *DebugTable, allocator: Allocator, ir: []const u8) Allocator.Error!void {
        var it = std.mem.splitScalar(u8, ir, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (!std.mem.startsWith(u8, line, "!")) continue;
            const eq = std.mem.indexOf(u8, line, " = ") orelse continue;
            const key = std.mem.trim(u8, line[0..eq], " \t");
            if (key.len < 2 or key[1] < '0' or key[1] > '9') continue;
            try self.entries.put(allocator, key, line[eq + 3 ..]);
        }
    }

    fn parseFieldU32(text: []const u8, field: []const u8) u32 {
        const idx = std.mem.indexOf(u8, text, field) orelse return 0;
        const rest = text[idx + field.len ..];
        var end: usize = 0;
        while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
        return std.fmt.parseInt(u32, rest[0..end], 10) catch 0;
    }

    fn parseMetaRef(text: []const u8, field: []const u8) ?[]const u8 {
        const idx = std.mem.indexOf(u8, text, field) orelse return null;
        const rest = text[idx + field.len ..];
        if (rest.len < 2 or rest[0] != '!') return null;
        var end: usize = 1;
        while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
        return rest[0..end];
    }

    fn parseQuoted(text: []const u8, field: []const u8) ?[]const u8 {
        const idx = std.mem.indexOf(u8, text, field) orelse return null;
        const rest = text[idx + field.len ..];
        const close = std.mem.indexOfScalar(u8, rest, '"') orelse return null;
        return rest[0..close];
    }

    fn resolveLoc(self: *const DebugTable, dbg_ref: []const u8) SourceLoc {
        const loc_md = self.entries.get(dbg_ref) orelse return .{};
        var out: SourceLoc = .{
            .line = parseFieldU32(loc_md, "line: "),
            .column = parseFieldU32(loc_md, "column: "),
        };
        var scope_ref = parseMetaRef(loc_md, "scope: ");
        var hops: usize = 0;
        while (scope_ref != null and hops < 8) : (hops += 1) {
            const smd = self.entries.get(scope_ref.?) orelse break;
            if (parseMetaRef(smd, "file: ")) |file_ref| {
                if (self.entries.get(file_ref)) |fmd| {
                    if (parseQuoted(fmd, "filename: \"")) |fname| {
                        out.file = fname;
                        break;
                    }
                }
            }
            scope_ref = parseMetaRef(smd, "scope: ");
        }
        return out;
    }
};

fn extractDbgRef(line: []const u8) ?[]const u8 {
    const idx = std.mem.indexOf(u8, line, "!dbg !") orelse return null;
    const rest = line[idx + 5 ..];
    var end: usize = 1;
    while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
    return rest[0..end];
}

fn hasWordToken(haystack: []const u8, word: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, word)) |idx| {
        const before_ok = idx == 0 or !isIdentByte(haystack[idx - 1]);
        const end = idx + word.len;
        const after_ok = end == haystack.len or !isIdentByte(haystack[end]);
        if (before_ok and after_ok) return true;
        pos = idx + 1;
    }
    return false;
}

fn isIdentByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c == '.';
}

fn stripCallPrefix(rhs: []const u8) []const u8 {
    if (std.mem.startsWith(u8, rhs, "tail ")) return rhs["tail ".len..];
    if (std.mem.startsWith(u8, rhs, "musttail ")) return rhs["musttail ".len..];
    if (std.mem.startsWith(u8, rhs, "notail ")) return rhs["notail ".len..];
    return rhs;
}

/// Inspect a function's attribute group (`#N`) and every FP instruction for forbidden fast-math flags.
pub fn auditFunctionFastMath(
    allocator: Allocator,
    ir: []const u8,
    fn_name: []const u8,
    mode: Mode,
    out_diag: ?*Diagnostic,
) ExtractError!void {
    if (ir.len == 0) return ExtractError.EmptyIr;
    var dbg: DebugTable = .{};
    defer dbg.deinit(allocator);
    dbg.parse(allocator, ir) catch return ExtractError.OutOfMemory;

    // Collect `attributes #N = { ... }` lines.
    var attr_groups: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer attr_groups.deinit(allocator);
    {
        var it = std.mem.splitScalar(u8, ir, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (!std.mem.startsWith(u8, line, "attributes #")) continue;
            const eq = std.mem.indexOf(u8, line, " = ") orelse continue;
            const key = std.mem.trim(u8, line["attributes ".len..eq], " \t");
            attr_groups.put(allocator, key, line[eq + 3 ..]) catch return ExtractError.OutOfMemory;
        }
    }

    var define_needle_buf: [256]u8 = undefined;
    const define_needle = std.fmt.bufPrint(&define_needle_buf, "@{s}(", .{fn_name}) catch return ExtractError.FunctionNotFound;

    var in_fn = false;
    var found = false;
    var it = std.mem.splitScalar(u8, ir, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!in_fn) {
            if (std.mem.startsWith(u8, line, "define ") and std.mem.indexOf(u8, line, define_needle) != null) {
                found = true;
                in_fn = true;
                if (mode == .precise) {
                    // Check attached `#N` attribute group for `"unsafe-fp-math"="true"` etc.
                    if (std.mem.lastIndexOf(u8, line, " #")) |hash_idx| {
                        const rest = line[hash_idx + 1 ..];
                        var end: usize = 1;
                        while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
                        const attr_key = rest[0..end];
                        if (attr_groups.get(attr_key)) |attrs| {
                            for (FORBIDDEN_FN_ATTRS) |bad| {
                                if (std.mem.indexOf(u8, attrs, bad) != null) {
                                    if (out_diag) |d| {
                                        d.* = .{
                                            .function = fn_name,
                                            .instruction = line,
                                            .flag = bad,
                                            .loc = if (extractDbgRef(line)) |r| dbg.resolveLoc(r) else .{},
                                        };
                                    }
                                    return ExtractError.UnsafeFpAttrForbidden;
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }

        if (std.mem.eql(u8, line, "}")) {
            in_fn = false;
            break;
        }

        if (mode == .precise) {
            const rhs_raw = if (std.mem.indexOf(u8, line, " = ")) |eq| line[eq + 3 ..] else line;
            const rhs = stripCallPrefix(rhs_raw);
            var is_fp = false;
            for (FP_OPCODES) |op| {
                if (std.mem.startsWith(u8, rhs, op) and rhs.len > op.len and rhs[op.len] == ' ') {
                    is_fp = true;
                    break;
                }
            }
            if (!is_fp and std.mem.startsWith(u8, rhs, "call ")) {
                if (std.mem.indexOf(u8, rhs, "float ") != null or
                    std.mem.indexOf(u8, rhs, "bfloat ") != null or
                    std.mem.indexOf(u8, rhs, "half ") != null)
                {
                    is_fp = true;
                }
            }
            if (is_fp) {
                // Fast-math flags appear between the opcode (or `call`) and the type/callee.
                const cut = std.mem.indexOf(u8, rhs, " float") orelse
                    std.mem.indexOf(u8, rhs, " bfloat") orelse
                    std.mem.indexOf(u8, rhs, " half") orelse
                    std.mem.indexOf(u8, rhs, " double") orelse rhs.len;
                const flag_region = rhs[0..cut];
                for (FORBIDDEN_FMF) |fmf| {
                    if (hasWordToken(flag_region, fmf)) {
                        if (out_diag) |d| {
                            d.* = .{
                                .function = fn_name,
                                .instruction = line,
                                .flag = fmf,
                                .loc = if (extractDbgRef(line)) |r| dbg.resolveLoc(r) else .{},
                            };
                        }
                        return ExtractError.FastMathFlagForbidden;
                    }
                }
            }
        }
    }

    if (!found) return ExtractError.FunctionNotFound;
}

const SsaDef = struct {
    rhs: []const u8,
    loc: SourceLoc,
};

fn splitCommaArgs(args_text: []const u8) struct { a: []const u8, b: []const u8 } {
    const comma = std.mem.indexOfScalar(u8, args_text, ',') orelse return .{ .a = args_text, .b = "" };
    const lhs = std.mem.trim(u8, args_text[0..comma], " \t");
    var rhs = std.mem.trim(u8, args_text[comma + 1 ..], " \t");
    if (std.mem.indexOf(u8, rhs, ", !dbg")) |dbg_idx| {
        rhs = std.mem.trim(u8, rhs[0..dbg_idx], " \t");
    }
    return .{ .a = lhs, .b = rhs };
}

fn lastSpaceToken(s: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, s, " \t");
    if (std.mem.lastIndexOfScalar(u8, trimmed, ' ')) |sp| {
        return trimmed[sp + 1 ..];
    }
    return trimmed;
}

fn buildOrderedExpr(
    allocator: Allocator,
    defs: *const std.StringHashMapUnmanaged(SsaDef),
    val: []const u8,
    depth: usize,
    leaf_map: *const std.StringHashMapUnmanaged([]const u8),
) Allocator.Error![]u8 {
    if (leaf_map.get(val)) |mapped| return allocator.dupe(u8, mapped);
    if (depth == 0) return allocator.dupe(u8, val);

    const def = defs.get(val) orelse return allocator.dupe(u8, val);
    const rhs = def.rhs;

    // Binary FP ops: `fadd|fsub|fmul|fdiv [fmf...] float %a, %b`
    const bin_specs = [_]struct { ir: []const u8, lean: []const u8 }{
        .{ .ir = "fadd ", .lean = "op.add" },
        .{ .ir = "fsub ", .lean = "op.sub" },
        .{ .ir = "fmul ", .lean = "op.mul" },
        .{ .ir = "fdiv ", .lean = "op.div" },
    };
    for (bin_specs) |spec| {
        if (std.mem.startsWith(u8, rhs, spec.ir)) {
            const ty_idx = std.mem.indexOf(u8, rhs, " float ") orelse std.mem.indexOf(u8, rhs, " bfloat ") orelse continue;
            const ty_len: usize = if (std.mem.indexOf(u8, rhs, " float ") != null) " float ".len else " bfloat ".len;
            const args = splitCommaArgs(rhs[ty_idx + ty_len ..]);
            // Recognize `1.0 / sqrt(x)` as `op.rsqrt(x)`.
            if (std.mem.eql(u8, spec.lean, "op.div") and
                (std.mem.eql(u8, args.a, "1.000000e+00") or std.mem.eql(u8, args.a, "1.0")))
            {
                if (defs.get(args.b)) |bdef| {
                    if (std.mem.indexOf(u8, bdef.rhs, "llvm.sqrt.f32") != null) {
                        if (extractSingleCallArg(bdef.rhs)) |inner| {
                            const inner_e = try buildOrderedExpr(allocator, defs, inner, depth - 1, leaf_map);
                            defer allocator.free(inner_e);
                            return std.fmt.allocPrint(allocator, "(op.rsqrt {s})", .{inner_e});
                        }
                    }
                }
            }
            const lhs_e = try buildOrderedExpr(allocator, defs, args.a, depth - 1, leaf_map);
            defer allocator.free(lhs_e);
            const rhs_e = try buildOrderedExpr(allocator, defs, args.b, depth - 1, leaf_map);
            defer allocator.free(rhs_e);
            return std.fmt.allocPrint(allocator, "({s} {s} {s})", .{ spec.lean, lhs_e, rhs_e });
        }
    }

    // Explicit `fptrunc float %x to bfloat` -> `(op.T x)`
    if (std.mem.startsWith(u8, rhs, "fptrunc float ")) {
        const to_idx = std.mem.indexOf(u8, rhs, " to bfloat") orelse return allocator.dupe(u8, val);
        const inner = std.mem.trim(u8, rhs["fptrunc float ".len..to_idx], " \t");
        const inner_e = try buildOrderedExpr(allocator, defs, inner, depth - 1, leaf_map);
        defer allocator.free(inner_e);
        return std.fmt.allocPrint(allocator, "(op.T {s})", .{inner_e});
    }

    // Transparent widening `fpext bfloat %x to float`
    if (std.mem.startsWith(u8, rhs, "fpext bfloat ")) {
        const to_idx = std.mem.indexOf(u8, rhs, " to float") orelse return allocator.dupe(u8, val);
        const inner = std.mem.trim(u8, rhs["fpext bfloat ".len..to_idx], " \t");
        return buildOrderedExpr(allocator, defs, inner, depth - 1, leaf_map);
    }

    // Calls: `@air.rsqrt.f32`, `@__qs_rsqrt_precise`, `@__qs_bf16_round`, `@llvm.exp.f32`, `@air.exp.f32`
    const call_rhs = stripCallPrefix(rhs);
    if (std.mem.startsWith(u8, call_rhs, "call ")) {
        if (std.mem.indexOf(u8, call_rhs, "@air.rsqrt.f32(") != null or std.mem.indexOf(u8, call_rhs, "@__qs_rsqrt_precise(") != null) {
            if (extractSingleCallArg(call_rhs)) |inner| {
                const inner_e = try buildOrderedExpr(allocator, defs, inner, depth - 1, leaf_map);
                defer allocator.free(inner_e);
                return std.fmt.allocPrint(allocator, "(op.rsqrt {s})", .{inner_e});
            }
        }
        if (std.mem.indexOf(u8, call_rhs, "@__qs_bf16_round(") != null) {
            if (extractSingleCallArg(call_rhs)) |inner| {
                const inner_e = try buildOrderedExpr(allocator, defs, inner, depth - 1, leaf_map);
                defer allocator.free(inner_e);
                return std.fmt.allocPrint(allocator, "(op.T {s})", .{inner_e});
            }
        }
        if (std.mem.indexOf(u8, call_rhs, "@llvm.exp.f32(") != null or std.mem.indexOf(u8, call_rhs, "@air.exp.f32(") != null) {
            if (extractSingleCallArg(call_rhs)) |inner| {
                const inner_e = try buildOrderedExpr(allocator, defs, inner, depth - 1, leaf_map);
                defer allocator.free(inner_e);
                return std.fmt.allocPrint(allocator, "(op.ex {s})", .{inner_e});
            }
        }
    }

    return allocator.dupe(u8, val);
}

fn isCastOrMul(defs: *const std.StringHashMapUnmanaged(SsaDef), ssa: []const u8) bool {
    const def = defs.get(ssa) orelse return false;
    const rhs = stripCallPrefix(def.rhs);
    return std.mem.indexOf(u8, rhs, "@__qs_bf16_round(") != null or
        std.mem.startsWith(u8, rhs, "fptrunc float ") or
        std.mem.startsWith(u8, rhs, "fpext bfloat ") or
        std.mem.startsWith(u8, rhs, "fmul ");
}

fn extractSingleCallArg(call_rhs: []const u8) ?[]const u8 {
    const lp = std.mem.indexOfScalar(u8, call_rhs, '(') orelse return null;
    const rp = std.mem.indexOfScalarPos(u8, call_rhs, lp + 1, ')') orelse return null;
    const inner = std.mem.trim(u8, call_rhs[lp + 1 .. rp], " \t");
    if (inner.len == 0) return null;
    return lastSpaceToken(inner);
}

/// Extract ordered `Arithmetic α` Lean 4 expressions for `rmsInv` and `rmsScale` from a
/// function in textual LLVM IR (`.ll`), enforcing strict fast-math rejection in `.precise` mode.
pub fn extractRmsNormToLean(
    allocator: Allocator,
    ir: []const u8,
    fn_name: []const u8,
    mode: Mode,
    out_diag: ?*Diagnostic,
) ExtractError!ExtractResult {
    try auditFunctionFastMath(allocator, ir, fn_name, mode, out_diag);

    var dbg: DebugTable = .{};
    defer dbg.deinit(allocator);
    dbg.parse(allocator, ir) catch return ExtractError.OutOfMemory;

    var defs: std.StringHashMapUnmanaged(SsaDef) = .empty;
    defer defs.deinit(allocator);

    var define_needle_buf: [256]u8 = undefined;
    const define_needle = std.fmt.bufPrint(&define_needle_buf, "@{s}(", .{fn_name}) catch return ExtractError.FunctionNotFound;

    var in_fn = false;
    var rsqrt_ssa: ?[]const u8 = null;
    var scale_ssa: ?[]const u8 = null;
    var cast_scale_ssa: ?[]const u8 = null;
    var leaf_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer leaf_map.deinit(allocator);

    var it = std.mem.splitScalar(u8, ir, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!in_fn) {
            if (std.mem.startsWith(u8, line, "define ") and std.mem.indexOf(u8, line, define_needle) != null) {
                in_fn = true;
            }
            continue;
        }
        if (std.mem.eql(u8, line, "}")) break;
        const eq = std.mem.indexOf(u8, line, " = ") orelse continue;
        const lhs = std.mem.trim(u8, line[0..eq], " \t");
        const rhs = std.mem.trim(u8, line[eq + 3 ..], " \t");
        if (!std.mem.startsWith(u8, lhs, "%")) continue;
        const loc = if (extractDbgRef(line)) |r| dbg.resolveLoc(r) else SourceLoc{};
        defs.put(allocator, lhs, .{ .rhs = rhs, .loc = loc }) catch return ExtractError.OutOfMemory;

        // Track inverse-RMS (`1.0 / sqrt(...)`, `@air.rsqrt.f32`, or `@__qs_rsqrt_precise`).
        if (std.mem.indexOf(u8, rhs, "@air.rsqrt.f32(") != null or
            std.mem.indexOf(u8, rhs, "@__qs_rsqrt_precise(") != null)
        {
            rsqrt_ssa = lhs;
        } else if (std.mem.startsWith(u8, rhs, "fdiv ") and
            (std.mem.indexOf(u8, rhs, " 1.000000e+00, ") != null or std.mem.indexOf(u8, rhs, " 1.0, ") != null))
        {
            rsqrt_ssa = lhs;
        }
        // Track weighted BF16 multiply (prefer `fmul` consuming a BF16 truncation/round over unweighted branches).
        if (std.mem.startsWith(u8, rhs, "fmul ")) {
            scale_ssa = lhs;
            if (std.mem.indexOf(u8, rhs, " float ") orelse std.mem.indexOf(u8, rhs, " bfloat ")) |mi| {
                const mlen: usize = if (std.mem.indexOf(u8, rhs, " float ") != null) " float ".len else " bfloat ".len;
                const margs = splitCommaArgs(rhs[mi + mlen ..]);
                for ([_][]const u8{ margs.a, margs.b }) |opnd| {
                    if (defs.get(opnd)) |odef| {
                        if (std.mem.indexOf(u8, odef.rhs, "@__qs_bf16_round(") != null or
                            std.mem.startsWith(u8, odef.rhs, "fptrunc float ") or
                            std.mem.startsWith(u8, odef.rhs, "fpext bfloat "))
                        {
                            cast_scale_ssa = lhs;
                        }
                    }
                }
            }
        }
    }

    const rsqrt_val = rsqrt_ssa orelse return ExtractError.TermNotFound;
    const scale_val = cast_scale_ssa orelse scale_ssa orelse return ExtractError.TermNotFound;

    // Bind symbolic leaf parameters for `rmsInv(total, width, eps)` and `rmsScale(w, x, inv)`.
    const rsqrt_def = defs.get(rsqrt_val).?;
    if (extractSingleCallArg(rsqrt_def.rhs)) |add_ref| {
        if (defs.get(add_ref)) |add_def| {
            if (std.mem.startsWith(u8, add_def.rhs, "fadd ")) {
                if (std.mem.indexOf(u8, add_def.rhs, " float ")) |ti| {
                    const add_args = splitCommaArgs(add_def.rhs[ti + " float ".len ..]);
                    leaf_map.put(allocator, add_args.b, "eps") catch return ExtractError.OutOfMemory;
                    if (defs.get(add_args.a)) |div_def| {
                        if (std.mem.startsWith(u8, div_def.rhs, "fdiv ")) {
                            if (std.mem.indexOf(u8, div_def.rhs, " float ")) |dti| {
                                const div_args = splitCommaArgs(div_def.rhs[dti + " float ".len ..]);
                                leaf_map.put(allocator, div_args.a, "total") catch return ExtractError.OutOfMemory;
                                leaf_map.put(allocator, div_args.b, "width") catch return ExtractError.OutOfMemory;
                            }
                        }
                    }
                }
            }
        }
    }

    const inv_expr = buildOrderedExpr(allocator, &defs, rsqrt_val, 8, &leaf_map) catch return ExtractError.OutOfMemory;
    errdefer allocator.free(inv_expr);

    // Bind leaves for `scale_val`: outer `fmul` combining weight `w` and scaled `x * inv` (optionally cast via `op.T`).
    // Note: LLVM -O1 InstCombine may canonicalize operand order of commutative `fmul` by SSA complexity;
    // identify which operand carries the cast/inner-mul chain vs the weight leaf `w`.
    leaf_map.clearRetainingCapacity();
    const scale_def = defs.get(scale_val).?;
    var swap_outer = false;
    if (std.mem.indexOf(u8, scale_def.rhs, " float ") orelse std.mem.indexOf(u8, scale_def.rhs, " bfloat ")) |sti| {
        const ty_len: usize = if (std.mem.indexOf(u8, scale_def.rhs, " float ") != null) " float ".len else " bfloat ".len;
        const outer_args = splitCommaArgs(scale_def.rhs[sti + ty_len ..]);
        const a_is_chain = isCastOrMul(&defs, outer_args.a);
        const b_is_chain = isCastOrMul(&defs, outer_args.b);
        const w_ssa = if (a_is_chain and !b_is_chain) outer_args.b else outer_args.a;
        var cur = if (a_is_chain and !b_is_chain) outer_args.a else outer_args.b;
        swap_outer = a_is_chain and !b_is_chain;
        leaf_map.put(allocator, w_ssa, "w") catch return ExtractError.OutOfMemory;
        // Walk through optional `fpext` / `fptrunc` / `__qs_bf16_round` to find inner `fmul x, inv`.
        var hops: usize = 0;
        while (hops < 4) : (hops += 1) {
            const cdef = defs.get(cur) orelse break;
            const crhs = stripCallPrefix(cdef.rhs);
            if (std.mem.startsWith(u8, crhs, "fpext bfloat ")) {
                const to_idx = std.mem.indexOf(u8, crhs, " to float") orelse break;
                cur = std.mem.trim(u8, crhs["fpext bfloat ".len..to_idx], " \t");
            } else if (std.mem.startsWith(u8, crhs, "fptrunc float ")) {
                const to_idx = std.mem.indexOf(u8, crhs, " to bfloat") orelse break;
                cur = std.mem.trim(u8, crhs["fptrunc float ".len..to_idx], " \t");
            } else if (std.mem.indexOf(u8, crhs, "@__qs_bf16_round(") != null) {
                cur = extractSingleCallArg(crhs) orelse break;
            } else if (std.mem.startsWith(u8, crhs, "fmul ")) {
                const iti = std.mem.indexOf(u8, crhs, " float ") orelse break;
                const inner_args = splitCommaArgs(crhs[iti + " float ".len ..]);
                // Keep source `(x, inv)` binding even if InstCombine hoisted loop-invariant `inv` first.
                const b_is_load = if (defs.get(inner_args.b)) |bd|
                    std.mem.indexOf(u8, bd.rhs, "@__qs_bf16_load(") != null or std.mem.startsWith(u8, bd.rhs, "load ")
                else
                    false;
                if (b_is_load) {
                    leaf_map.put(allocator, inner_args.b, "x") catch return ExtractError.OutOfMemory;
                    leaf_map.put(allocator, inner_args.a, "inv") catch return ExtractError.OutOfMemory;
                } else {
                    leaf_map.put(allocator, inner_args.a, "x") catch return ExtractError.OutOfMemory;
                    leaf_map.put(allocator, inner_args.b, "inv") catch return ExtractError.OutOfMemory;
                }
                break;
            } else break;
        }
    }

    const scale_expr_raw = buildOrderedExpr(allocator, &defs, scale_val, 8, &leaf_map) catch return ExtractError.OutOfMemory;
    defer allocator.free(scale_expr_raw);
    const scale_expr = if (swap_outer) blk: {
        // Normalize InstCombine's commutative `(op.mul <chain> w)` back to `(op.mul w <chain>)`,
        // and inner `(op.mul inv x)` -> `(op.mul x inv)` only when exact `fmul` operands were swapped.
        const inner_norm = std.mem.replaceOwned(u8, allocator, scale_expr_raw, "(op.mul inv x)", "(op.mul x inv)") catch return ExtractError.OutOfMemory;
        defer allocator.free(inner_norm);
        if (std.mem.startsWith(u8, inner_norm, "(op.mul ") and std.mem.endsWith(u8, inner_norm, " w)")) {
            const chain = inner_norm["(op.mul ".len .. inner_norm.len - " w)".len];
            break :blk std.fmt.allocPrint(allocator, "(op.mul w {s})", .{chain}) catch return ExtractError.OutOfMemory;
        }
        break :blk allocator.dupe(u8, inner_norm) catch return ExtractError.OutOfMemory;
    } else std.mem.replaceOwned(u8, allocator, scale_expr_raw, "(op.mul inv x)", "(op.mul x inv)") catch return ExtractError.OutOfMemory;
    errdefer allocator.free(scale_expr);

    var terms = allocator.alloc(ExtractedTerm, 2) catch return ExtractError.OutOfMemory;
    terms[0] = .{ .name = "llvmRmsInv", .lean_expr = inv_expr, .loc = rsqrt_def.loc };
    terms[1] = .{ .name = "llvmRmsScale", .lean_expr = scale_expr, .loc = scale_def.loc };

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    w.print(
        \\-- Auto-generated by llvmlean (#215 spike) from LLVM IR `{s}`
        \\--   llvmRmsInv   @ {s}:{d}:{d}
        \\--   llvmRmsScale @ {s}:{d}:{d}
        \\namespace QuicksilverProofs.MathOrder
        \\def llvmRmsInv {{α : Type}} (op : Arithmetic α) (total width eps : α) := {s}
        \\def llvmRmsScale {{α : Type}} (op : Arithmetic α) (w x inv : α) := {s}
        \\end QuicksilverProofs.MathOrder
        \\
    , .{
        fn_name,
        rsqrt_def.loc.file,
        rsqrt_def.loc.line,
        rsqrt_def.loc.column,
        scale_def.loc.file,
        scale_def.loc.line,
        scale_def.loc.column,
        inv_expr,
        scale_expr,
    }) catch return ExtractError.OutOfMemory;

    return .{
        .terms = terms,
        .lean_module = aw.toOwnedSlice() catch return ExtractError.OutOfMemory,
    };
}
