// SPDX-License-Identifier: Apache-2.0
//! Single AST child enumerator (`children`), parent-role classifier (`position`), and complete
//! declaration-name extractor (`collectNameTokens`) for `tools/zigcheck/`.
//!
//! Design invariants:
//! - `children` and `position` are exhaustive `switch (tree.nodeTag(...))` owners with no `else`
//!   arm: a new `Ast.Node.Tag` in a Zig upgrade fails to compile until handled.
//! - `position` strips ONLY `.grouped_expression` and classifies every parent role from a
//!   per-file `ParentMap` built exclusively through `walk` / `children`.
//! - `collectNameTokens` is deny-by-default on builtins: it yields every `.identifier` token
//!   (decoded, including `@"..."`) plus every string-literal argument (direct, struct-init field,
//!   or tuple/array element) of ANY builtin call except `NON_NAME_BUILTIN_ARGS`.
//! - `builtinNamePosition` is exhaustive over `std.zig.BuiltinFn.Tag` (no `else` arm) so any
//!   non-literal argument in a builtin name position (or `@errorFromInt` / `@enumFromInt`) fails
//!   closed with `ZC-COMPUTED`.

const std = @import("std");
const Ast = std.zig.Ast;
const BuiltinFn = std.zig.BuiltinFn;

pub const NameToken = struct {
    name: []u8,
    tok: Ast.TokenIndex,
};

/// Builtin argument positions proven to take a non-name string (file path, diagnostic message,
/// or runtime/value operand) rather than a Zig identifier/declaration/field/symbol name.
/// Every entry has a unit test proving the argument is not a Zig name.
pub const NonNameBuiltinArg = struct {
    builtin: []const u8,
    /// `null` means every argument position of this builtin is non-name.
    arg_index: ?usize,
};

pub const NON_NAME_BUILTIN_ARGS = [_]NonNameBuiltinArg{
    .{ .builtin = "@embedFile", .arg_index = 0 },
    .{ .builtin = "@compileError", .arg_index = 0 },
    .{ .builtin = "@compileLog", .arg_index = null },
    .{ .builtin = "@panic", .arg_index = 0 },
    .{ .builtin = "@as", .arg_index = 1 },
    .{ .builtin = "@TypeOf", .arg_index = null },
    .{ .builtin = "@memcpy", .arg_index = 1 },
    .{ .builtin = "@call", .arg_index = 2 },
};

pub fn isNonNameBuiltinArg(bname: []const u8, arg_index: usize) bool {
    for (NON_NAME_BUILTIN_ARGS) |ex| {
        if (!std.mem.eql(u8, ex.builtin, bname)) continue;
        if (ex.arg_index == null or ex.arg_index.? == arg_index) return true;
    }
    return false;
}

pub const ComputedNamePos = union(enum) {
    none,
    arg: usize,
    options_name: usize,
    name_slice_arg: usize,
    always,
};

/// Exhaustive classification over `std.zig.BuiltinFn.Tag` (no `else` arm) identifying which
/// builtin arguments are Zig name positions where a non-literal expression must trigger `ZC-COMPUTED`.
pub fn builtinNamePosition(bname: []const u8) ComputedNamePos {
    const bfn = BuiltinFn.list.get(bname) orelse return .none;
    return switch (bfn.tag) {
        .import, .field_parent_ptr => .{ .arg = 0 },
        .field, .has_decl, .has_field, .offset_of, .bit_offset_of, .FieldType, .union_init => .{ .arg = 1 },
        .@"export", .@"extern" => .{ .options_name = 1 },
        .Struct, .Union, .Enum => .{ .name_slice_arg = 2 },
        // Both synthesize a tag from a runtime integer without naming the tag in source.
        .error_from_int, .enum_from_int => .always,
        .add_with_overflow,
        .addrspace_cast,
        .align_cast,
        .align_of,
        .as,
        .atomic_load,
        .atomic_rmw,
        .atomic_store,
        .bit_cast,
        .int_from_bool,
        .bit_size_of,
        .branch_hint,
        .breakpoint,
        .disable_instrumentation,
        .disable_intrinsics,
        .mul_add,
        .byte_swap,
        .bit_reverse,
        .call,
        .clz,
        .cmpxchg_strong,
        .cmpxchg_weak,
        .compile_error,
        .compile_log,
        .const_cast,
        .ctz,
        .c_va_arg,
        .c_va_copy,
        .c_va_end,
        .c_va_start,
        .div_ceil,
        .div_exact,
        .div_floor,
        .div_trunc,
        .embed_file,
        .int_from_enum,
        .error_name,
        .error_return_trace,
        .int_from_error,
        .error_cast,
        .float_cast,
        .int_from_float,
        .frame,
        .Frame,
        .frame_address,
        .in_comptime,
        .int_cast,
        .backing_int,
        .from_backing_int,
        .float_from_int,
        .ptr_from_int,
        .max,
        .memcpy,
        .memset,
        .memmove,
        .min,
        .wasm_memory_size,
        .wasm_memory_grow,
        .mod,
        .mul_with_overflow,
        .panic,
        .pop_count,
        .prefetch,
        .ptr_cast,
        .int_from_ptr,
        .rem,
        .return_address,
        .select,
        .set_eval_branch_quota,
        .set_float_mode,
        .set_runtime_safety,
        .shl_exact,
        .shl_with_overflow,
        .shr_exact,
        .shuffle,
        .size_of,
        .splat,
        .reduce,
        .src,
        .sqrt,
        .sin,
        .cos,
        .tan,
        .exp,
        .exp2,
        .log,
        .log2,
        .log10,
        .abs,
        .floor,
        .ceil,
        .trunc,
        .round,
        .sub_with_overflow,
        .tag_name,
        .This,
        .trap,
        .truncate,
        .EnumLiteral,
        .Int,
        .Tuple,
        .Pointer,
        .Fn,
        .SpirvType,
        .type_info,
        .type_name,
        .TypeOf,
        .Vector,
        .volatile_cast,
        .work_item_id,
        .work_group_size,
        .work_group_id,
        => .none,
    };
}

/// Checks whether a struct-init options argument (e.g. `@export` / `@extern`) supplies a literal
/// string for its `.name` field. Returns `false` if `opts_node` is not a struct init or its
/// `.name` field is present with a non-literal expression (triggering `ZC-COMPUTED`).
pub fn optionsNameIsLiteral(allocator: std.mem.Allocator, tree: *const Ast, opts_node: Ast.Node.Index) !bool {
    const unwrapped = unwrapNameExpr(tree, opts_node);
    var sbuf: [2]Ast.Node.Index = undefined;
    const si = tree.fullStructInit(&sbuf, unwrapped) orelse return false;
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
            allocator.free(decoded);
            return true;
        }
        return false;
    }
    return true;
}

/// Checks whether a name-slice argument (e.g. arg 2 of `@Struct` / `@Union` / `@Enum`) is a
/// literal tuple or array whose elements are ALL string literals (including untyped empty `&.{}`).
/// Returns `false` if the slice itself or any element is computed (triggering `ZC-COMPUTED`;
/// typed empty slices such as `&[_][]const u8{}` also fail closed here).
pub fn nameSliceIsAllLiteral(allocator: std.mem.Allocator, tree: *const Ast, slice_node: Ast.Node.Index) !bool {
    const unwrapped = unwrapNameSlice(tree, slice_node);
    var abuf: [2]Ast.Node.Index = undefined;
    if (tree.fullArrayInit(&abuf, unwrapped)) |ai| {
        for (ai.ast.elements) |elem| {
            const inner = unwrapNameExpr(tree, elem);
            if (try decodeStringNode(allocator, tree, inner)) |decoded| {
                allocator.free(decoded);
            } else {
                return false;
            }
        }
        return true;
    }
    var sbuf: [2]Ast.Node.Index = undefined;
    if (tree.fullStructInit(&sbuf, unwrapped)) |si| {
        return si.ast.type_expr == .none and si.ast.fields.len == 0;
    }
    return false;
}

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
/// declaration names from builtin arguments.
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

/// Unwraps grouping, `comptime`, `nosuspend`, and unary `&` (e.g. `&.{ "a", "b" }`) when
/// inspecting tuple/array literals passed to builtin arguments.
pub fn unwrapNameSlice(tree: *const Ast, node: Ast.Node.Index) Ast.Node.Index {
    var cur = node;
    while (true) {
        switch (tree.nodeTag(cur)) {
            .grouped_expression => cur = tree.nodeData(cur).node_and_token[0],
            .@"comptime", .@"nosuspend", .address_of => cur = tree.nodeData(cur).node,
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

fn collectAggregateStrings(
    allocator: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
    out: *std.ArrayListUnmanaged(NameToken),
) !void {
    const unwrapped = unwrapNameSlice(tree, node);
    var sbuf: [2]Ast.Node.Index = undefined;
    if (tree.fullStructInit(&sbuf, unwrapped)) |si| {
        for (si.ast.fields) |val_node| {
            const inner_val = unwrapNameExpr(tree, val_node);
            if (try decodeStringNode(allocator, tree, inner_val)) |decoded| {
                out.append(allocator, .{ .name = decoded, .tok = tree.nodeMainToken(inner_val) }) catch |e| {
                    allocator.free(decoded);
                    return e;
                };
            }
        }
        return;
    }
    var abuf: [2]Ast.Node.Index = undefined;
    if (tree.fullArrayInit(&abuf, unwrapped)) |ai| {
        for (ai.ast.elements) |elem| {
            const inner_elem = unwrapNameExpr(tree, elem);
            if (try decodeStringNode(allocator, tree, inner_elem)) |decoded| {
                out.append(allocator, .{ .name = decoded, .tok = tree.nodeMainToken(inner_elem) }) catch |e| {
                    allocator.free(decoded);
                    return e;
                };
            }
        }
    }
}

/// Complete declaration-name extractor (deny by default on builtins):
/// 1. Every `.identifier` token in `0..tree.tokens.len` (decoded, including `@"..."`).
/// 2. Every string-literal argument (direct, struct-init field, or tuple/array element) of ANY
///    builtin call not listed in `NON_NAME_BUILTIN_ARGS`, discovered via `walk` / `children`.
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
            out.append(allocator, .{ .name = decoded, .tok = ti }) catch |e| {
                allocator.free(decoded);
                return e;
            };
        }
    }

    // 2. Iterative AST walk via `walk`: every string-literal argument (direct or aggregate) of ANY non-exempt builtin.
    const CollectCtx = struct {
        allocator: std.mem.Allocator,
        tree: *const Ast,
        out: *std.ArrayListUnmanaged(NameToken),
    };
    const CollectHooks = struct {
        pub fn enter(ctx: *CollectCtx, node: Ast.Node.Index) !bool {
            switch (ctx.tree.nodeTag(node)) {
                .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                    const bname = ctx.tree.tokenSlice(ctx.tree.nodeMainToken(node));
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = ctx.tree.builtinCallParams(&pbuf, node) orelse &.{};
                    for (params, 0..) |param, arg_i| {
                        if (isNonNameBuiltinArg(bname, arg_i)) continue;
                        const unwrapped = unwrapNameExpr(ctx.tree, param);
                        if (try decodeStringNode(ctx.allocator, ctx.tree, unwrapped)) |decoded| {
                            ctx.out.append(ctx.allocator, .{ .name = decoded, .tok = ctx.tree.nodeMainToken(unwrapped) }) catch |e| {
                                ctx.allocator.free(decoded);
                                return e;
                            };
                        } else {
                            try collectAggregateStrings(ctx.allocator, ctx.tree, unwrapped, ctx.out);
                        }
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

/// Direct syntactic parent role of a node or name token, after stripping ONLY `.grouped_expression`.
/// Inverted rules (such as `no_binop_on_field` and `no_index_by_field`) treat every position not
/// on their passing list as a hit (fail-closed by construction).
pub const Position = enum {
    root,
    container_field_decl,
    container_field_type,
    container_field_align,
    container_field_default,
    struct_init_field_name,
    struct_init_field_value,
    struct_init_type,
    array_init_elem,
    array_init_type,
    var_init,
    var_type_or_attr,
    assign_lhs,
    assign_rhs,
    assign_compound_lhs,
    assign_compound_rhs,
    call_callee,
    call_arg,
    builtin_arg,
    field_access_base,
    index_base,
    index_key,
    slice_base,
    slice_bound,
    compare,
    binop_arith,
    binop_bitwise,
    binop_bool,
    binop_other,
    unary_address_of,
    unary_deref,
    unary_try,
    unary_other,
    catch_lhs,
    catch_rhs,
    return_val,
    break_or_continue_val,
    defer_or_errdefer,
    if_cond,
    if_branch,
    while_part,
    for_part,
    switch_cond,
    switch_case,
    block_stmt,
    type_expr,
    destructure,
    asm_part,
    decl_other,
};

/// Per-file parent array and token-to-node resolution map built exclusively via `walk` / `children`.
pub const ParentMap = struct {
    parents: []Ast.Node.OptionalIndex,
    tok_node: []Ast.Node.OptionalIndex,
    tok_special: []?Position,

    pub fn deinit(self: *ParentMap, allocator: std.mem.Allocator) void {
        allocator.free(self.parents);
        allocator.free(self.tok_node);
        allocator.free(self.tok_special);
    }
};

/// Builds a `ParentMap` for `tree` using `walk` and `children`.
pub fn buildParents(allocator: std.mem.Allocator, tree: *const Ast) !ParentMap {
    const parents = try allocator.alloc(Ast.Node.OptionalIndex, tree.nodes.len);
    errdefer allocator.free(parents);
    @memset(parents, .none);

    const tok_node = try allocator.alloc(Ast.Node.OptionalIndex, tree.tokens.len);
    errdefer allocator.free(tok_node);
    @memset(tok_node, .none);

    const tok_special = try allocator.alloc(?Position, tree.tokens.len);
    errdefer allocator.free(tok_special);
    @memset(tok_special, null);

    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(allocator);

    const Ctx = struct {
        allocator: std.mem.Allocator,
        tree: *const Ast,
        parents: []Ast.Node.OptionalIndex,
        tok_node: []Ast.Node.OptionalIndex,
        tok_special: []?Position,
        child_buf: *std.ArrayListUnmanaged(Ast.Node.Index),
    };
    const Hooks = struct {
        pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
            const kids = try children(ctx.tree, node, ctx.child_buf, ctx.allocator);
            for (kids) |kid| {
                const kidx = @backingInt(kid);
                if (kidx < ctx.parents.len) {
                    ctx.parents[kidx] = node.toOptional();
                }
            }

            switch (ctx.tree.nodeTag(node)) {
                .identifier => {
                    const tok: usize = @intCast(ctx.tree.nodeMainToken(node));
                    if (tok < ctx.tok_node.len) ctx.tok_node[tok] = node.toOptional();
                },
                .field_access => {
                    const tok: usize = @intCast(ctx.tree.nodeData(node).node_and_token[1]);
                    if (tok < ctx.tok_node.len) ctx.tok_node[tok] = node.toOptional();
                },
                .container_field, .container_field_init, .container_field_align => {
                    const cf = ctx.tree.fullContainerField(node).?;
                    if (!cf.ast.tuple_like and cf.ast.type_expr != .none and ctx.tree.tokenTag(cf.ast.main_token) == .identifier) {
                        const tok: usize = @intCast(cf.ast.main_token);
                        if (tok < ctx.tok_special.len) ctx.tok_special[tok] = .container_field_decl;
                    }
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
                    const si = ctx.tree.fullStructInit(&sbuf, node).?;
                    for (si.ast.fields) |val_node| {
                        const val_first = ctx.tree.firstToken(val_node);
                        if (val_first >= 3 and
                            ctx.tree.tokenTag(val_first - 1) == .equal and
                            ctx.tree.tokenTag(val_first - 2) == .identifier and
                            ctx.tree.tokenTag(val_first - 3) == .period)
                        {
                            const tok: usize = @intCast(val_first - 2);
                            if (tok < ctx.tok_special.len) ctx.tok_special[tok] = .struct_init_field_name;
                        }
                    }
                },
                .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                    const bname = ctx.tree.tokenSlice(ctx.tree.nodeMainToken(node));
                    if (std.mem.eql(u8, bname, "@field")) {
                        var pbuf: [2]Ast.Node.Index = undefined;
                        const params = ctx.tree.builtinCallParams(&pbuf, node) orelse &.{};
                        if (params.len >= 2) {
                            const name_node = unwrapNameExpr(ctx.tree, params[1]);
                            const ntag = ctx.tree.nodeTag(name_node);
                            if (ntag == .string_literal or ntag == .multiline_string_literal) {
                                const tok: usize = @intCast(ctx.tree.nodeMainToken(name_node));
                                if (tok < ctx.tok_node.len) ctx.tok_node[tok] = node.toOptional();
                            }
                        }
                    }
                },
                else => {},
            }
            return true;
        }
    };

    var ctx: Ctx = .{
        .allocator = allocator,
        .tree = tree,
        .parents = parents,
        .tok_node = tok_node,
        .tok_special = tok_special,
        .child_buf = &child_buf,
    };
    try walk(allocator, tree, &ctx, Hooks);

    return .{
        .parents = parents,
        .tok_node = tok_node,
        .tok_special = tok_special,
    };
}

/// Returns the direct syntactic parent role of `node`, after stripping ONLY `.grouped_expression`.
/// Exhaustive over every `Ast.Node.Tag` (no `else` arm).
pub fn position(tree: *const Ast, pm: *const ParentMap, node: Ast.Node.Index) Position {
    var child = node;
    var parent = pm.parents[@backingInt(child)].unwrap() orelse return .root;
    while (tree.nodeTag(parent) == .grouped_expression) {
        child = parent;
        parent = pm.parents[@backingInt(child)].unwrap() orelse return .root;
    }

    return switch (tree.nodeTag(parent)) {
        .root => .root,
        .test_decl,
        .fn_decl,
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
        => .decl_other,
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => blk: {
            const vd = tree.fullVarDecl(parent).?;
            break :blk if (vd.ast.init_node.unwrap() == child) .var_init else .var_type_or_attr;
        },
        .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => .type_expr,
        .container_field_init, .container_field_align, .container_field => blk: {
            const cf = tree.fullContainerField(parent).?;
            if (cf.ast.value_expr.unwrap() == child) break :blk .container_field_default;
            if (cf.ast.align_expr.unwrap() == child) break :blk .container_field_align;
            break :blk .container_field_type;
        },
        .block_two, .block_two_semicolon, .block, .block_semicolon => .block_stmt,
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => .builtin_arg,
        .field_access => .field_access_base,
        .call_one, .call_one_comma, .call, .call_comma => blk: {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, parent).?;
            break :blk if (call.ast.fn_expr == child) .call_callee else .call_arg;
        },
        .array_access => blk: {
            const pair = tree.nodeData(parent).node_and_node;
            break :blk if (pair[0] == child) .index_base else .index_key;
        },
        .@"catch" => blk: {
            const pair = tree.nodeData(parent).node_and_node;
            break :blk if (pair[0] == child) .catch_lhs else .catch_rhs;
        },
        .if_simple, .@"if" => blk: {
            const full_if = tree.fullIf(parent).?;
            break :blk if (full_if.ast.cond_expr == child) .if_cond else .if_branch;
        },
        .while_simple, .while_cont, .@"while" => .while_part,
        .for_simple, .@"for", .for_range => .for_part,
        .@"switch", .switch_comma => blk: {
            const sw = tree.fullSwitch(parent).?;
            break :blk if (sw.ast.condition == child) .switch_cond else .switch_case;
        },
        .switch_case_one, .switch_case_inline_one, .switch_case, .switch_case_inline => .switch_case,
        .struct_init_one,
        .struct_init_one_comma,
        .struct_init_dot_two,
        .struct_init_dot_two_comma,
        .struct_init_dot,
        .struct_init_dot_comma,
        .struct_init,
        .struct_init_comma,
        => blk: {
            var sbuf: [2]Ast.Node.Index = undefined;
            const si = tree.fullStructInit(&sbuf, parent).?;
            break :blk if (si.ast.type_expr.unwrap() == child) .struct_init_type else .struct_init_field_value;
        },
        .array_init_one,
        .array_init_one_comma,
        .array_init_dot_two,
        .array_init_dot_two_comma,
        .array_init_dot,
        .array_init_dot_comma,
        .array_init,
        .array_init_comma,
        => blk: {
            var abuf: [2]Ast.Node.Index = undefined;
            const ai = tree.fullArrayInit(&abuf, parent).?;
            break :blk if (ai.ast.type_expr.unwrap() == child) .array_init_type else .array_init_elem;
        },
        .slice_open, .slice, .slice_sentinel => blk: {
            const sl = tree.fullSlice(parent).?;
            break :blk if (sl.ast.sliced == child) .slice_base else .slice_bound;
        },
        .array_type,
        .array_type_sentinel,
        .ptr_type_aligned,
        .ptr_type_sentinel,
        .ptr_type,
        .ptr_type_bit_range,
        .anyframe_type,
        => .type_expr,
        .assign_destructure => .destructure,
        .asm_simple, .@"asm", .asm_output, .asm_input => .asm_part,
        .@"defer", .@"errdefer" => .defer_or_errdefer,
        .address_of => .unary_address_of,
        .deref => .unary_deref,
        .@"try" => .unary_try,
        .bool_not,
        .negation,
        .bit_not,
        .negation_wrap,
        .optional_type,
        .@"suspend",
        .@"resume",
        .@"comptime",
        .@"nosuspend",
        .unwrap_optional,
        => .unary_other,
        .@"return" => .return_val,
        .@"break", .@"continue" => .break_or_continue_val,
        .grouped_expression => unreachable,
        .equal_equal,
        .bang_equal,
        .less_than,
        .greater_than,
        .less_or_equal,
        .greater_or_equal,
        => .compare,
        .assign => blk: {
            const pair = tree.nodeData(parent).node_and_node;
            break :blk if (pair[0] == child) .assign_lhs else .assign_rhs;
        },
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
        => blk: {
            const pair = tree.nodeData(parent).node_and_node;
            break :blk if (pair[0] == child) .assign_compound_lhs else .assign_compound_rhs;
        },
        .mul,
        .div,
        .mod,
        .mul_wrap,
        .mul_sat,
        .add,
        .sub,
        .add_wrap,
        .sub_wrap,
        .add_sat,
        .sub_sat,
        => .binop_arith,
        .shl,
        .shl_sat,
        .shr,
        .bit_and,
        .bit_xor,
        .bit_or,
        => .binop_bitwise,
        .bool_and, .bool_or => .binop_bool,
        .array_cat,
        .merge_error_sets,
        .@"orelse",
        .switch_range,
        .error_union,
        => .binop_other,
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
        => .decl_other,
    };
}

/// Classifies the syntactic `Position` of a `NameToken` yielded by `collectNameTokens`:
/// - container-field declaration names -> `.container_field_decl`
/// - struct-init `.field = val` names -> `.struct_init_field_name`
/// - `.field_access`, bare `.identifier`, and `@field(obj, "lit")` -> `position(tree, pm, expr_node)`
/// - all other tokens (decl names, params, captures, enum/error literals, other builtins) -> `.decl_other`.
pub fn tokenPosition(tree: *const Ast, pm: *const ParentMap, tok: Ast.TokenIndex) Position {
    const idx: usize = @intCast(tok);
    if (idx < pm.tok_special.len) {
        if (pm.tok_special[idx]) |sp| return sp;
    }
    if (idx < pm.tok_node.len) {
        if (pm.tok_node[idx].unwrap()) |node| {
            return position(tree, pm, node);
        }
    }
    return .decl_other;
}
