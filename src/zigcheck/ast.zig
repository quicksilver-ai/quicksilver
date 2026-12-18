// SPDX-License-Identifier: Apache-2.0
//! Single AST child enumerator (`children`) and complete declaration-name extractor
//! (`collectNameTokens`) for `src/zigcheck/`.
//!
//! Design invariants:
//! - `children` is the ONLY exhaustive `switch (tree.nodeTag(node))` in `src/zigcheck/`,
//!   with no `else` arm: a new `Ast.Node.Tag` in a Zig upgrade fails to compile until handled.
//! - `collectNameTokens` is complete by construction: it yields every `.identifier` token
//!   (decoded, including `@"..."`) plus string literals naming declarations in `@field`,
//!   `@import`, `@hasDecl`, `@hasField`, `@export` (`.name`), and `@extern` (`.name`).

const std = @import("std");
const Ast = std.zig.Ast;

pub const NameToken = struct {
    name: []u8,
    tok: Ast.TokenIndex,
};

/// Decodes a Zig identifier token (unquoting `@"..."` via `string_literal.parseAlloc`).
pub fn decodeIdent(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    if (raw.len >= 3 and raw[0] == '@' and raw[1] == '"') {
        return std.zig.string_literal.parseAlloc(allocator, raw[1..]);
    }
    return allocator.dupe(u8, raw);
}

/// Decodes a `.string_literal` or `.multiline_string_literal` AST node.
/// Returns `null` if `node` is not a string literal node.
pub fn decodeStringNode(allocator: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]u8 {
    return switch (tree.nodeTag(node)) {
        .string_literal => try std.zig.string_literal.parseAlloc(allocator, tree.tokenSlice(tree.nodeMainToken(node))),
        .multiline_string_literal => blk: {
            const pair = tree.nodeData(node).token_and_token;
            const first_tok = pair[0];
            const last_tok = pair[1];
            var out: std.ArrayListUnmanaged(u8) = .empty;
            errdefer out.deinit(allocator);
            var ti = first_tok;
            while (ti <= last_tok) : (ti += 1) {
                if (ti > first_tok) try out.append(allocator, '\n');
                const slice = tree.tokenSlice(ti);
                const stripped = if (std.mem.startsWith(u8, slice, "\\\\")) slice[2..] else slice;
                try out.appendSlice(allocator, stripped);
            }
            break :blk try out.toOwnedSlice(allocator);
        },
        else => null,
    };
}

pub fn unwrapParens(tree: *const Ast, node: Ast.Node.Index) Ast.Node.Index {
    var cur = node;
    while (tree.nodeTag(cur) == .grouped_expression) {
        cur = tree.nodeData(cur).node_and_token[0];
    }
    return cur;
}

/// Unwraps grouping, `comptime`, and `nosuspend` wrappers when extracting string-literal
/// declaration names from builtins (`@field`, `@import`, `@hasDecl`, `@hasField`, `@export`, `@extern`).
pub fn unwrapNameExpr(tree: *const Ast, node: Ast.Node.Index) Ast.Node.Index {
    var cur = node;
    while (true) {
        switch (tree.nodeTag(cur)) {
            .grouped_expression => cur = tree.nodeData(cur).node_and_token[0],
            .@"comptime", .@"nosuspend" => cur = tree.nodeData(cur).node,
            else => return cur,
        }
    }
}

/// Returns the header argument node (`arg`) of a container/tagged-union declaration, or `null`.
/// Used by `Walker` so container member scoping never bypasses `ast.children`.
pub fn containerArg(tree: *const Ast, node: Ast.Node.Index) ?Ast.Node.Index {
    var cbuf: [2]Ast.Node.Index = undefined;
    const cd = tree.fullContainerDecl(&cbuf, node) orelse return null;
    return cd.ast.arg.unwrap();
}

pub const WalkFrame = struct {
    node: Ast.Node.Index,
    exiting: bool,
};

/// Single iterative pre/post-order AST walker over `children`, shared by `Walker`,
/// `collectNameTokens`, and `checkReachability`. Uses an explicit heap stack so deeply nested
/// ASTs never overflow the call stack.
///
/// `Hooks` must define `enter(ctx, node) !bool` (return `true` to descend into `children`,
/// `false` to skip the subtree and its `exit` hook) and may optionally define `exit(ctx, node) !void`.
pub fn walk(
    allocator: std.mem.Allocator,
    tree: *const Ast,
    ctx: anytype,
    comptime Hooks: type,
) !void {
    const has_exit = @hasDecl(Hooks, "exit");
    var stack: std.ArrayListUnmanaged(WalkFrame) = .empty;
    defer stack.deinit(allocator);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(allocator);

    try stack.append(allocator, .{ .node = .root, .exiting = false });
    while (stack.pop()) |frame| {
        if (frame.exiting) {
            if (comptime has_exit) {
                try Hooks.exit(ctx, frame.node);
            }
            continue;
        }
        const descend = try Hooks.enter(ctx, frame.node);
        if (!descend) continue;
        if (comptime has_exit) {
            try stack.append(allocator, .{ .node = frame.node, .exiting = true });
        }
        const kids = try children(tree, frame.node, &child_buf, allocator);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try stack.append(allocator, .{ .node = kids[i], .exiting = false });
        }
    }
}

fn appendOpt(out: *std.ArrayListUnmanaged(Ast.Node.Index), allocator: std.mem.Allocator, opt: Ast.Node.OptionalIndex) !void {
    if (opt.unwrap()) |n| try out.append(allocator, n);
}

/// Single exhaustive child enumerator over `std.zig.Ast`.
/// Clears `out` and appends every direct child `Ast.Node.Index` of `node` in source order.
/// Has NO `else` arm so new AST node tags in future Zig versions fail to compile until handled.
pub fn children(
    tree: *const Ast,
    node: Ast.Node.Index,
    out: *std.ArrayListUnmanaged(Ast.Node.Index),
    allocator: std.mem.Allocator,
) ![]const Ast.Node.Index {
    out.clearRetainingCapacity();
    switch (tree.nodeTag(node)) {
        .root => {
            try out.appendSlice(allocator, tree.rootDecls());
        },
        .test_decl => {
            try out.append(allocator, tree.nodeData(node).opt_token_and_node[1]);
        },
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
            const vd = tree.fullVarDecl(node).?;
            try appendOpt(out, allocator, vd.ast.type_node);
            try appendOpt(out, allocator, vd.ast.align_node);
            try appendOpt(out, allocator, vd.ast.addrspace_node);
            try appendOpt(out, allocator, vd.ast.section_node);
            try appendOpt(out, allocator, vd.ast.init_node);
        },
        .fn_decl => {
            const pair = tree.nodeData(node).node_and_node;
            try out.append(allocator, pair[0]);
            try out.append(allocator, pair[1]);
        },
        .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
            var pbuf: [1]Ast.Node.Index = undefined;
            const fp = tree.fullFnProto(&pbuf, node).?;
            try out.appendSlice(allocator, fp.ast.params);
            try appendOpt(out, allocator, fp.ast.align_expr);
            try appendOpt(out, allocator, fp.ast.addrspace_expr);
            try appendOpt(out, allocator, fp.ast.section_expr);
            try appendOpt(out, allocator, fp.ast.callconv_expr);
            try appendOpt(out, allocator, fp.ast.return_type);
        },
        .container_decl,
        .container_decl_trailing,
        .container_decl_two,
        .container_decl_two_trailing,
        .container_decl_arg,
        .container_decl_arg_trailing,
        .tagged_union,
        .tagged_union_trailing,
        .tagged_union_two,
        .tagged_union_two_trailing,
        .tagged_union_enum_tag,
        .tagged_union_enum_tag_trailing,
        => {
            var cbuf: [2]Ast.Node.Index = undefined;
            const cd = tree.fullContainerDecl(&cbuf, node).?;
            try appendOpt(out, allocator, cd.ast.arg);
            try out.appendSlice(allocator, cd.ast.members);
        },
        .container_field_init, .container_field_align, .container_field => {
            const cf = tree.fullContainerField(node).?;
            try appendOpt(out, allocator, cf.ast.type_expr);
            try appendOpt(out, allocator, cf.ast.align_expr);
            try appendOpt(out, allocator, cf.ast.value_expr);
        },
        .block_two, .block_two_semicolon, .block, .block_semicolon => {
            var bbuf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&bbuf, node) orelse &.{};
            try out.appendSlice(allocator, stmts);
        },
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            var pbuf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&pbuf, node) orelse &.{};
            try out.appendSlice(allocator, params);
        },
        .field_access => {
            try out.append(allocator, tree.nodeData(node).node_and_token[0]);
        },
        .call_one, .call_one_comma, .call, .call_comma => {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, node).?;
            try out.append(allocator, call.ast.fn_expr);
            try out.appendSlice(allocator, call.ast.params);
        },
        .array_access, .@"catch" => {
            const pair = tree.nodeData(node).node_and_node;
            try out.append(allocator, pair[0]);
            try out.append(allocator, pair[1]);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(node).?;
            try out.append(allocator, full_if.ast.cond_expr);
            try out.append(allocator, full_if.ast.then_expr);
            try appendOpt(out, allocator, full_if.ast.else_expr);
        },
        .while_simple, .while_cont, .@"while" => {
            const w = tree.fullWhile(node).?;
            try out.append(allocator, w.ast.cond_expr);
            try appendOpt(out, allocator, w.ast.cont_expr);
            try out.append(allocator, w.ast.then_expr);
            try appendOpt(out, allocator, w.ast.else_expr);
        },
        .for_simple, .@"for" => {
            const f = tree.fullFor(node).?;
            try out.appendSlice(allocator, f.ast.inputs);
            try out.append(allocator, f.ast.then_expr);
            try appendOpt(out, allocator, f.ast.else_expr);
        },
        .for_range => {
            const pair = tree.nodeData(node).node_and_opt_node;
            try out.append(allocator, pair[0]);
            try appendOpt(out, allocator, pair[1]);
        },
        .@"switch", .switch_comma => {
            const sw = tree.fullSwitch(node).?;
            try out.append(allocator, sw.ast.condition);
            try out.appendSlice(allocator, sw.ast.cases);
        },
        .switch_case_one, .switch_case_inline_one, .switch_case, .switch_case_inline => {
            const sc = tree.fullSwitchCase(node).?;
            try out.appendSlice(allocator, sc.ast.values);
            try out.append(allocator, sc.ast.target_expr);
        },
        .struct_init_one,
        .struct_init_one_comma,
        .struct_init_dot_two,
        .struct_init_dot_two_comma,
        .struct_init_dot,
        .struct_init_dot_comma,
        .struct_init,
        .struct_init_comma,
        => {
            var sbuf: [2]Ast.Node.Index = undefined;
            const si = tree.fullStructInit(&sbuf, node).?;
            try appendOpt(out, allocator, si.ast.type_expr);
            try out.appendSlice(allocator, si.ast.fields);
        },
        .array_init_one,
        .array_init_one_comma,
        .array_init_dot_two,
        .array_init_dot_two_comma,
        .array_init_dot,
        .array_init_dot_comma,
        .array_init,
        .array_init_comma,
        => {
            var abuf: [2]Ast.Node.Index = undefined;
            const ai = tree.fullArrayInit(&abuf, node).?;
            try appendOpt(out, allocator, ai.ast.type_expr);
            try out.appendSlice(allocator, ai.ast.elements);
        },
        .slice_open, .slice, .slice_sentinel => {
            const sl = tree.fullSlice(node).?;
            try out.append(allocator, sl.ast.sliced);
            try out.append(allocator, sl.ast.start);
            try appendOpt(out, allocator, sl.ast.end);
            try appendOpt(out, allocator, sl.ast.sentinel);
        },
        .array_type, .array_type_sentinel => {
            const at = tree.fullArrayType(node).?;
            try out.append(allocator, at.ast.elem_count);
            try appendOpt(out, allocator, at.ast.sentinel);
            try out.append(allocator, at.ast.elem_type);
        },
        .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
            const pt = tree.fullPtrType(node).?;
            try appendOpt(out, allocator, pt.ast.align_node);
            try appendOpt(out, allocator, pt.ast.addrspace_node);
            try appendOpt(out, allocator, pt.ast.sentinel);
            try appendOpt(out, allocator, pt.ast.bit_range_start);
            try appendOpt(out, allocator, pt.ast.bit_range_end);
            try out.append(allocator, pt.ast.child_type);
        },
        .assign_destructure => {
            const ad = tree.assignDestructure(node);
            try out.appendSlice(allocator, ad.ast.variables);
            try out.append(allocator, ad.ast.value_expr);
        },
        .asm_simple, .@"asm" => {
            const a = tree.fullAsm(node).?;
            try out.append(allocator, a.ast.template);
            try out.appendSlice(allocator, a.ast.items);
            try appendOpt(out, allocator, a.ast.clobbers);
        },
        .asm_output => {
            try appendOpt(out, allocator, tree.nodeData(node).opt_node_and_token[0]);
        },
        .asm_input => {
            try out.append(allocator, tree.nodeData(node).node_and_token[0]);
        },
        .@"errdefer",
        .@"defer",
        .bool_not,
        .negation,
        .bit_not,
        .negation_wrap,
        .address_of,
        .@"try",
        .optional_type,
        .deref,
        .@"suspend",
        .@"resume",
        .@"comptime",
        .@"nosuspend",
        => {
            try out.append(allocator, tree.nodeData(node).node);
        },
        .@"return" => {
            try appendOpt(out, allocator, tree.nodeData(node).opt_node);
        },
        .@"break", .@"continue" => {
            try appendOpt(out, allocator, tree.nodeData(node).opt_token_and_opt_node[1]);
        },
        .grouped_expression, .unwrap_optional => {
            try out.append(allocator, tree.nodeData(node).node_and_token[0]);
        },
        .anyframe_type => {
            try out.append(allocator, tree.nodeData(node).token_and_node[1]);
        },
        .equal_equal,
        .bang_equal,
        .less_than,
        .greater_than,
        .less_or_equal,
        .greater_or_equal,
        .assign_mul,
        .assign_div,
        .assign_mod,
        .assign_add,
        .assign_sub,
        .assign_shl,
        .assign_shl_sat,
        .assign_shr,
        .assign_bit_and,
        .assign_bit_xor,
        .assign_bit_or,
        .assign_mul_wrap,
        .assign_add_wrap,
        .assign_sub_wrap,
        .assign_mul_sat,
        .assign_add_sat,
        .assign_sub_sat,
        .assign,
        .merge_error_sets,
        .mul,
        .div,
        .mod,
        .mul_wrap,
        .mul_sat,
        .add,
        .sub,
        .array_cat,
        .add_wrap,
        .sub_wrap,
        .add_sat,
        .sub_sat,
        .shl,
        .shl_sat,
        .shr,
        .bit_and,
        .bit_xor,
        .bit_or,
        .@"orelse",
        .bool_and,
        .bool_or,
        .switch_range,
        .error_union,
        => {
            const pair = tree.nodeData(node).node_and_node;
            try out.append(allocator, pair[0]);
            try out.append(allocator, pair[1]);
        },
        .identifier,
        .error_value,
        .enum_literal,
        .anyframe_literal,
        .char_literal,
        .number_literal,
        .unreachable_literal,
        .string_literal,
        .multiline_string_literal,
        .error_set_decl,
        => {},
    }
    return out.items;
}

fn collectExportExternName(
    allocator: std.mem.Allocator,
    tree: *const Ast,
    opts_node: Ast.Node.Index,
    out: *std.ArrayListUnmanaged(NameToken),
) !void {
    const unwrapped = unwrapNameExpr(tree, opts_node);
    var sbuf: [2]Ast.Node.Index = undefined;
    const si = tree.fullStructInit(&sbuf, unwrapped) orelse return;
    for (si.ast.fields) |val_node| {
        const val_first = tree.firstToken(val_node);
        if (val_first < 2) continue;
        if (tree.tokenTag(val_first - 1) != .equal) continue;
        const field_tok = val_first - 2;
        if (tree.tokenTag(field_tok) != .identifier) continue;
        const field_name = try decodeIdent(allocator, tree.tokenSlice(field_tok));
        defer allocator.free(field_name);
        if (!std.mem.eql(u8, field_name, "name")) continue;
        const inner_val = unwrapNameExpr(tree, val_node);
        if (try decodeStringNode(allocator, tree, inner_val)) |decoded| {
            try out.append(allocator, .{ .name = decoded, .tok = tree.nodeMainToken(inner_val) });
        }
    }
}

/// Complete declaration-name extractor:
/// 1. Every `.identifier` token in `0..tree.tokens.len` (decoded, including `@"..."`).
/// 2. Every string literal naming a declaration in `@field`, `@import`, `@hasDecl`,
///    `@hasField`, `@export` (`.name`), and `@extern` (`.name`), discovered via `children`.
pub fn collectNameTokens(allocator: std.mem.Allocator, tree: *const Ast) !std.ArrayListUnmanaged(NameToken) {
    var out: std.ArrayListUnmanaged(NameToken) = .empty;
    errdefer {
        for (out.items) |nt| allocator.free(nt.name);
        out.deinit(allocator);
    }

    // 1. Complete token scan for all `.identifier` tokens.
    for (0..tree.tokens.len) |ti_usize| {
        const ti: Ast.TokenIndex = @intCast(ti_usize);
        if (tree.tokenTag(ti) == .identifier) {
            const decoded = try decodeIdent(allocator, tree.tokenSlice(ti));
            try out.append(allocator, .{ .name = decoded, .tok = ti });
        }
    }

    // 2. Iterative AST walk via `walk` for string-named declaration builtins.
    const CollectCtx = struct {
        allocator: std.mem.Allocator,
        tree: *const Ast,
        out: *std.ArrayListUnmanaged(NameToken),
    };
    const CollectHooks = struct {
        fn enter(ctx: *CollectCtx, node: Ast.Node.Index) !bool {
            switch (ctx.tree.nodeTag(node)) {
                .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                    const bname = ctx.tree.tokenSlice(ctx.tree.nodeMainToken(node));
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = ctx.tree.builtinCallParams(&pbuf, node) orelse &.{};
                    if ((std.mem.eql(u8, bname, "@field") or
                        std.mem.eql(u8, bname, "@hasDecl") or
                        std.mem.eql(u8, bname, "@hasField")) and params.len == 2)
                    {
                        const arg = unwrapNameExpr(ctx.tree, params[1]);
                        if (try decodeStringNode(ctx.allocator, ctx.tree, arg)) |decoded| {
                            try ctx.out.append(ctx.allocator, .{ .name = decoded, .tok = ctx.tree.nodeMainToken(arg) });
                        }
                    } else if (std.mem.eql(u8, bname, "@import") and params.len == 1) {
                        const arg = unwrapNameExpr(ctx.tree, params[0]);
                        if (try decodeStringNode(ctx.allocator, ctx.tree, arg)) |decoded| {
                            try ctx.out.append(ctx.allocator, .{ .name = decoded, .tok = ctx.tree.nodeMainToken(arg) });
                        }
                    } else if ((std.mem.eql(u8, bname, "@export") or std.mem.eql(u8, bname, "@extern")) and params.len == 2) {
                        try collectExportExternName(ctx.allocator, ctx.tree, params[1], ctx.out);
                    }
                },
                else => {},
            }
            return true;
        }
    };
    var cctx: CollectCtx = .{ .allocator = allocator, .tree = tree, .out = &out };
    try walk(allocator, tree, &cctx, CollectHooks);

    std.mem.sort(NameToken, out.items, {}, struct {
        fn lessThan(_: void, a: NameToken, b: NameToken) bool {
            return a.tok < b.tok;
        }
    }.lessThan);

    return out;
}

pub const ReachabilityResult = struct {
    total_nodes: usize = 0,
    reached_nodes: usize = 0,
    zombie_nodes: usize = 0,
    duplicate_node: ?Ast.Node.Index = null,
    unreached_node: ?Ast.Node.Index = null,
};

/// Returns true only for parser zombie nodes (retagged `.unreachable_literal` whose `main_token`
/// is NOT `.keyword_unreachable`). A real `unreachable` expression in source has `main_token`
/// tagged `.keyword_unreachable` and must be reached by `children`.
pub fn isParserZombieNode(tree: *const Ast, node: Ast.Node.Index) bool {
    if (tree.nodeTag(node) != .unreachable_literal) return false;
    const tok = tree.nodeMainToken(node);
    if (@as(usize, @intCast(tok)) >= tree.tokens.len) return true;
    return tree.tokenTag(tok) != .keyword_unreachable;
}

/// Verifies that walking `tree` from `.root` via `walk` / `children` visits every AST node
/// in `0..tree.nodes.len` exactly once (excluding parser zombie nodes).
pub fn checkReachability(allocator: std.mem.Allocator, tree: *const Ast) !ReachabilityResult {
    const n = tree.nodes.len;
    var res: ReachabilityResult = .{ .total_nodes = n };
    if (n == 0) return res;

    const counts = try allocator.alloc(u32, n);
    defer allocator.free(counts);
    @memset(counts, 0);

    const ReachCtx = struct {
        counts: []u32,
        res: *ReachabilityResult,
    };
    const ReachHooks = struct {
        fn enter(ctx: *ReachCtx, node: Ast.Node.Index) !bool {
            const idx = @backingInt(node);
            if (idx >= ctx.counts.len) return false;
            ctx.counts[idx] += 1;
            if (ctx.counts[idx] > 1) {
                if (ctx.res.duplicate_node == null) ctx.res.duplicate_node = node;
                return false;
            }
            return true;
        }
    };
    var rctx: ReachCtx = .{ .counts = counts, .res = &res };
    try walk(allocator, tree, &rctx, ReachHooks);

    for (counts, 0..) |c, idx| {
        if (c == 1) {
            res.reached_nodes += 1;
        } else if (c == 0) {
            const node: Ast.Node.Index = @fromBackingInt(@intCast(idx));
            if (isParserZombieNode(tree, node)) {
                res.zombie_nodes += 1;
            } else if (res.unreached_node == null) {
                res.unreached_node = node;
            }
        }
    }
    return res;
}
