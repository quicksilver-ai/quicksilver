// SPDX-License-Identifier: Apache-2.0
//! Host-independent Objective-C `@autoreleasepool` guard for `src/c/qs_metal.m` (#906).
//!
//! `src/c/qs_metal.m` requires every `QS_HIDDEN` entry point to drain its own
//! `@autoreleasepool` so non-Cocoa Zig/C worker threads never leak autoreleased Metal objects
//! (including `NS_RETURNS_INNER_POINTER` receivers such as `-[MTLBuffer contents]` under ARC).
//!
//! What this check enforces (fail-closed):
//! 1. No file-scope Objective-C object globals (`id`, `id<...>`, `NS* *`, `MTL* *`) that
//!    could hide unpooled dot-syntax sends inside functions without a local `__bridge`.
//! 2. Brace-level `@autoreleasepool { ... }` tracking across every `QS_HIDDEN` and `static`
//!    function in `src/c/qs_metal.m` (nesting past 16 levels fails closed rather than
//!    silently dropping tracking).
//! 3. Exhaustive unpooled operation collection (NOT first-hit-only): every Objective-C message
//!    send (`msg:<selector>`, including after `)` such as `(void)[x foo]` and `if (c) [x foo]`),
//!    dot-syntax property access on ObjC variables (`prop:<name>`), `@selector(...)` (`sel:<name>`),
//!    bridge cast (`bridge`/`bridge_retained`/`bridge_transfer`), `CFBridgingRetain`/
//!    `CFBridgingRelease`, `id<...>` use (`id`), `objc_msgSend`, boxed/string literal
//!    (`objc_literal`), and call to any unpooled `static` helper (`helper:<name>`) outside an
//!    enclosing `@autoreleasepool` is recorded.
//! 4. Per-function operation pinning: an allow-list entry NEVER waives a whole function. Each
//!    entry in `ALLOW_UNPOOLED_ENTRY_POINTS` (and `ALLOW_UNPOOLED_STATIC_HELPERS`) pins the
//!    exact set of unpooled operations permitted in that function plus a non-empty rationale.
//!    Any unlisted unpooled op (e.g., adding `[b contents]` or `d.name` to an allowed function)
//!    fails immediately; stale allow-list rows and stale pinned ops also fail closed.

const std = @import("std");
const fsopen = @import("fsopen");

const QS_METAL_PATH = "src/c/qs_metal.m";
const MIN_EXPECTED_QS_HIDDEN_FNS: usize = 40;
const MAX_POOL_NESTING: usize = 16;

pub const AllowEntry = struct {
    name: []const u8,
    allowed_ops: []const []const u8,
    reason: []const u8,
};

/// Single named allow-list for `static` helpers in `src/c/qs_metal.m` that intentionally
/// execute pinned non-autoreleasing Objective-C operations outside `@autoreleasepool`
/// when invoked from an allow-listed `QS_HIDDEN` entry point.
pub const ALLOW_UNPOOLED_STATIC_HELPERS = [_]AllowEntry{
    .{
        .name = "qs_residency_commit_if_dirty",
        .allowed_ops = &.{ "bridge", "id", "msg:commit", "msg:requestResidency" },
        .reason = "QS_EAGER_V2 fast path calls void -[MTLResidencySet commit] and -[MTLResidencySet requestResidency] (default path pools)",
    },
    .{
        .name = "qs_resolve_enc_imps",
        .allowed_ops = &.{
            "bridge",
            "sel:memoryBarrierWithScope:",
            "sel:setComputePipelineState:",
            "sel:setThreadgroupMemoryLength:atIndex:",
            "sel:setBuffer:offset:atIndex:",
            "sel:setBuffers:offsets:withRange:",
            "sel:setBytes:length:atIndex:",
            "sel:dispatchThreadgroups:threadsPerThreadgroup:",
            "sel:dispatchThreads:threadsPerThreadgroup:",
        },
        .reason = "caches raw encoder IMP pointers via C runtime class_getInstanceMethod/method_getImplementation (zero ObjC sends, zero autoreleases)",
    },
    .{
        .name = "qs_resolve_eager_enc_imps",
        .allowed_ops = &.{"helper:qs_resolve_enc_imps"},
        .reason = "thin counter wrapper around qs_resolve_enc_imps (zero ObjC sends, zero autoreleases)",
    },
};

/// Single named allow-list for `QS_HIDDEN` entry points in `src/c/qs_metal.m` that
/// intentionally execute pinned non-autoreleasing Objective-C operations outside
/// `@autoreleasepool`. Every op must be listed explicitly; adding an unlisted send
/// (such as `[b contents]` or `d.name`) to any listed function fails the check.
pub const ALLOW_UNPOOLED_ENTRY_POINTS = [_]AllowEntry{
    // Residency fast paths (skip @autoreleasepool only under QS_EAGER_V2=1; default path pools).
    .{
        .name = "qs_queue_make_resident",
        .allowed_ops = &.{ "bridge", "id", "msg:addAllocation:" },
        .reason = "QS_EAGER_V2 fast path calls void -[MTLResidencySet addAllocation:] with borrowed handles (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_queue_evict_resident",
        .allowed_ops = &.{ "bridge", "id", "msg:removeAllocation:" },
        .reason = "QS_EAGER_V2 fast path calls void -[MTLResidencySet removeAllocation:] with borrowed handles (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_queue_commit_residency",
        .allowed_ops = &.{"helper:qs_residency_commit_if_dirty"},
        .reason = "delegates to qs_residency_commit_if_dirty whose pinned ops are void commit/requestResidency (default path pools)",
    },
    // Buffer / pipeline / shared-event scalar & retain-count operations.
    .{
        .name = "qs_buffer_retain",
        .allowed_ops = &.{ "bridge", "id", "CFBridgingRetain" },
        .reason = "QS_EAGER_V2 fast path calls CFBridgingRetain on a borrowed MTLBuffer pointer (direct retain, no autoreleasing call; default path pools)",
    },
    .{
        .name = "qs_buffer_purge",
        .allowed_ops = &.{ "bridge", "id", "msg:setPurgeableState:" },
        .reason = "QS_EAGER_V2 fast path calls -[MTLBuffer setPurgeableState:] returning scalar MTLPurgeableState (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_buffer_release",
        .allowed_ops = &.{ "id", "CFBridgingRelease" },
        .reason = "QS_EAGER_V2 fast path calls CFBridgingRelease to drop one retain count (no autoreleasing call; default path pools)",
    },
    .{
        .name = "qs_buffer_length",
        .allowed_ops = &.{ "bridge", "id", "msg:length" },
        .reason = "calls -[MTLBuffer length] returning scalar NSUInteger (not NS_RETURNS_INNER_POINTER, no autoreleased return)",
    },
    .{
        .name = "qs_pipeline_static_tg_memory_length",
        .allowed_ops = &.{ "bridge", "id", "prop:staticThreadgroupMemoryLength" },
        .reason = "reads scalar NSUInteger property MTLComputePipelineState.staticThreadgroupMemoryLength (no autoreleased return)",
    },
    .{
        .name = "qs_shared_event_value",
        .allowed_ops = &.{ "bridge", "id", "prop:signaledValue" },
        .reason = "reads scalar uint64_t property MTLSharedEvent.signaledValue (no autoreleased return)",
    },
    .{
        .name = "qs_shared_event_signal_cpu",
        .allowed_ops = &.{ "bridge", "id", "prop:signaledValue" },
        .reason = "writes scalar uint64_t property MTLSharedEvent.signaledValue (void setter, no autoreleased return)",
    },
    // Command-buffer event & commit hot paths (skip @autoreleasepool only under QS_EAGER_V2=1; default path pools).
    .{
        .name = "qs_cmdbuf_wait_shared_event",
        .allowed_ops = &.{ "bridge", "id", "msg:encodeWaitForEvent:value:" },
        .reason = "QS_EAGER_V2 fast path calls void -[MTLCommandBuffer encodeWaitForEvent:value:] (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_cmdbuf_signal_shared_event",
        .allowed_ops = &.{ "bridge", "id", "msg:encodeSignalEvent:value:" },
        .reason = "QS_EAGER_V2 fast path calls void -[MTLCommandBuffer encodeSignalEvent:value:] (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_cmdbuf_commit",
        .allowed_ops = &.{ "bridge", "id", "msg:commit", "helper:qs_residency_commit_if_dirty" },
        .reason = "calls qs_residency_commit_if_dirty and QS_EAGER_V2 fast path calls void -[MTLCommandBuffer commit] (no autoreleased return; default path pools)",
    },
    // Hot compute-encoder setters, barriers, dispatches, and replay loop (void / cached-IMP calls only).
    .{
        .name = "qs_encoder_set_pso",
        .allowed_ops = &.{ "bridge", "id", "sel:setComputePipelineState:", "msg:setComputePipelineState:", "helper:qs_resolve_eager_enc_imps" },
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setComputePipelineState:] / cached IMP with borrowed handles (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_buffer",
        .allowed_ops = &.{ "bridge", "id", "sel:setBuffer:offset:atIndex:", "msg:setBuffer:offset:atIndex:", "helper:qs_resolve_eager_enc_imps" },
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setBuffer:offset:atIndex:] / cached IMP with borrowed handles (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_buffers",
        .allowed_ops = &.{ "bridge", "id", "sel:setBuffers:offsets:withRange:", "msg:setBuffers:offsets:withRange:", "helper:qs_resolve_eager_enc_imps" },
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setBuffers:offsets:withRange:] / cached IMP with __unsafe_unretained stack array (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_replay_batch",
        .allowed_ops = &.{
            "bridge",
            "id",
            "sel:memoryBarrierWithScope:",
            "sel:setComputePipelineState:",
            "sel:setThreadgroupMemoryLength:atIndex:",
            "sel:setBuffer:offset:atIndex:",
            "sel:setBuffers:offsets:withRange:",
            "sel:setBytes:length:atIndex:",
            "sel:dispatchThreadgroups:threadsPerThreadgroup:",
            "sel:dispatchThreads:threadsPerThreadgroup:",
            "helper:qs_resolve_enc_imps",
        },
        .reason = "hot encoder replay loop: void cached-IMP dispatches with __unsafe_unretained handles (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_bytes",
        .allowed_ops = &.{ "bridge", "id", "sel:setBytes:length:atIndex:", "msg:setBytes:length:atIndex:", "helper:qs_resolve_eager_enc_imps" },
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setBytes:length:atIndex:] / cached IMP with raw C bytes (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_tgmem",
        .allowed_ops = &.{ "bridge", "id", "sel:setThreadgroupMemoryLength:atIndex:", "msg:setThreadgroupMemoryLength:atIndex:", "helper:qs_resolve_eager_enc_imps" },
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setThreadgroupMemoryLength:atIndex:] / cached IMP with scalar args (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_barrier_buffers",
        .allowed_ops = &.{ "bridge", "id", "sel:memoryBarrierWithScope:", "msg:memoryBarrierWithScope:", "helper:qs_resolve_eager_enc_imps" },
        .reason = "hot encoder barrier: void -[MTLComputeCommandEncoder memoryBarrierWithScope:] / cached IMP with scalar scope (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_dispatch_threadgroups",
        .allowed_ops = &.{ "bridge", "id", "sel:dispatchThreadgroups:threadsPerThreadgroup:", "msg:dispatchThreadgroups:threadsPerThreadgroup:", "helper:qs_resolve_eager_enc_imps" },
        .reason = "hot encoder dispatch: void -[MTLComputeCommandEncoder dispatchThreadgroups:threadsPerThreadgroup:] / cached IMP with MTLSize value args (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_dispatch_threads",
        .allowed_ops = &.{
            "bridge",
            "id",
            "sel:dispatchThreadgroups:threadsPerThreadgroup:",
            "sel:dispatchThreads:threadsPerThreadgroup:",
            "msg:dispatchThreadgroups:threadsPerThreadgroup:",
            "msg:dispatchThreads:threadsPerThreadgroup:",
            "helper:qs_resolve_eager_enc_imps",
        },
        .reason = "hot encoder dispatch: void -[MTLComputeCommandEncoder dispatchThreads:threadsPerThreadgroup:] / dispatchThreadgroups: cached IMP with MTLSize value args (no autoreleased return)",
    },
};

fn validateAllowTable(comptime entries: []const AllowEntry) void {
    @setEvalBranchQuota(20_000);
    for (entries, 0..) |entry, i| {
        if (entry.name.len == 0) @compileError("allow entry has empty name");
        if (entry.reason.len == 0) @compileError("allow entry has empty reason");
        if (entry.allowed_ops.len == 0) @compileError("allow entry must pin at least one allowed op");
        for (entries[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, entry.name)) {
                @compileError("duplicate allow-list function entry");
            }
        }
        for (entry.allowed_ops, 0..) |op, j| {
            if (op.len == 0) @compileError("allow entry has empty op");
            for (entry.allowed_ops[0..j]) |prev_op| {
                if (std.mem.eql(u8, prev_op, op)) {
                    @compileError("duplicate op in allow entry");
                }
            }
        }
    }
}

comptime {
    validateAllowTable(&ALLOW_UNPOOLED_ENTRY_POINTS);
    validateAllowTable(&ALLOW_UNPOOLED_STATIC_HELPERS);
}

pub const FindingKind = enum {
    unpooled_entry_point,
    unlisted_unpooled_op,
    file_scope_objc_global,
    pool_nesting_overflow,
    stale_allow_entry,
    stale_allow_op,
};

pub const Finding = struct {
    kind: FindingKind,
    fn_name: []const u8,
    line: usize,
    op: []const u8,
    detail: []const u8,
};

pub const ScanResult = struct {
    qs_hidden_count: usize = 0,
    static_count: usize = 0,
    findings: std.ArrayListUnmanaged(Finding) = .empty,
    owned_strings: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *ScanResult, allocator: std.mem.Allocator) void {
        for (self.owned_strings.items) |s| allocator.free(s);
        self.owned_strings.deinit(allocator);
        self.findings.deinit(allocator);
    }

    fn dupeStr(self: *ScanResult, allocator: std.mem.Allocator, s: []const u8) ![]const u8 {
        const d = try allocator.dupe(u8, s);
        errdefer allocator.free(d);
        try self.owned_strings.append(allocator, d);
        return d;
    }
};

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentChar(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

/// Replaces comments, string/char literal bodies, and preprocessor directives with spaces
/// while preserving every `\n` so 1-based line numbers match the original source exactly.
fn stripCommentsStringsAndPreproc(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out = try allocator.alloc(u8, src.len);
    var i: usize = 0;
    var at_line_start = true;
    while (i < src.len) {
        const c = src[i];
        if (at_line_start and c == '#') {
            while (i < src.len) {
                if (src[i] == '\\' and i + 1 < src.len and src[i + 1] == '\n') {
                    out[i] = ' ';
                    out[i + 1] = '\n';
                    i += 2;
                    continue;
                }
                if (src[i] == '\n') {
                    out[i] = '\n';
                    i += 1;
                    break;
                }
                out[i] = ' ';
                i += 1;
            }
            at_line_start = true;
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            while (i < src.len and src[i] != '\n') : (i += 1) {
                out[i] = ' ';
            }
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            while (i < src.len) {
                if (src[i] == '*' and i + 1 < src.len and src[i + 1] == '/') {
                    out[i] = ' ';
                    out[i + 1] = ' ';
                    i += 2;
                    break;
                }
                out[i] = if (src[i] == '\n') '\n' else ' ';
                i += 1;
            }
            at_line_start = false;
            continue;
        }
        if (c == '"') {
            out[i] = '"';
            i += 1;
            while (i < src.len) {
                if (src[i] == '\\' and i + 1 < src.len) {
                    out[i] = ' ';
                    out[i + 1] = if (src[i + 1] == '\n') '\n' else ' ';
                    i += 2;
                    continue;
                }
                if (src[i] == '"') {
                    out[i] = '"';
                    i += 1;
                    break;
                }
                out[i] = if (src[i] == '\n') '\n' else ' ';
                i += 1;
            }
            at_line_start = false;
            continue;
        }
        if (c == '\'') {
            out[i] = '\'';
            i += 1;
            while (i < src.len) {
                if (src[i] == '\\' and i + 1 < src.len) {
                    out[i] = ' ';
                    out[i + 1] = if (src[i + 1] == '\n') '\n' else ' ';
                    i += 2;
                    continue;
                }
                if (src[i] == '\'') {
                    out[i] = '\'';
                    i += 1;
                    break;
                }
                out[i] = if (src[i] == '\n') '\n' else ' ';
                i += 1;
            }
            at_line_start = false;
            continue;
        }

        out[i] = c;
        if (c == '\n') {
            at_line_start = true;
        } else if (c != ' ' and c != '\t' and c != '\r') {
            at_line_start = false;
        }
        i += 1;
    }
    return out;
}

fn matchWordAt(text: []const u8, pos: usize, word: []const u8) bool {
    if (pos + word.len > text.len) return false;
    if (!std.mem.eql(u8, text[pos .. pos + word.len], word)) return false;
    if (pos > 0 and isIdentChar(text[pos - 1])) return false;
    if (pos + word.len < text.len and isIdentChar(text[pos + word.len])) return false;
    return true;
}

fn lineAt(text: []const u8, pos: usize) usize {
    var line: usize = 1;
    const end = @min(pos, text.len);
    for (text[0..end]) |c| {
        if (c == '\n') line += 1;
    }
    return line;
}

/// Extracts the byte range `[start, end)` of the function name inside a top-level signature
/// slice ending at `{`. Returned offsets index both `clean` and the original `src`.
fn extractFnNameRange(sig: []const u8) ?[2]usize {
    var i = sig.len;
    while (i > 0 and isSpace(sig[i - 1])) : (i -= 1) {}
    if (i == 0 or sig[i - 1] != ')') return null;
    var pdepth: usize = 0;
    var open_paren: usize = 0;
    var found = false;
    while (i > 0) {
        i -= 1;
        if (sig[i] == ')') {
            pdepth += 1;
        } else if (sig[i] == '(') {
            pdepth -= 1;
            if (pdepth == 0) {
                open_paren = i;
                found = true;
                break;
            }
        }
    }
    if (!found) return null;
    var end = open_paren;
    while (end > 0 and isSpace(sig[end - 1])) : (end -= 1) {}
    var start = end;
    while (start > 0 and isIdentChar(sig[start - 1])) : (start -= 1) {}
    if (start == end or !isIdentStart(sig[start])) return null;
    return .{ start, end };
}

fn isObjcTypeWord(word: []const u8) bool {
    if (std.mem.eql(u8, word, "id")) return true;
    if (word.len >= 3 and std.mem.startsWith(u8, word, "NS") and word[2] >= 'A' and word[2] <= 'Z') {
        // Exclude pure C value types (`NSUInteger`, `NSInteger`, `NSRange`, `NSTimeInterval`).
        if (std.mem.eql(u8, word, "NSUInteger") or
            std.mem.eql(u8, word, "NSInteger") or
            std.mem.eql(u8, word, "NSRange") or
            std.mem.eql(u8, word, "NSTimeInterval"))
        {
            return false;
        }
        return true;
    }
    if (word.len >= 4 and std.mem.startsWith(u8, word, "MTL") and word[3] >= 'A' and word[3] <= 'Z') {
        // Exclude pure C value structs/enums (`MTLSize`, `MTLOrigin`, `MTLRegion`, etc.).
        if (std.mem.eql(u8, word, "MTLSize") or
            std.mem.eql(u8, word, "MTLOrigin") or
            std.mem.eql(u8, word, "MTLRegion") or
            std.mem.eql(u8, word, "MTLPurgeableState") or
            std.mem.eql(u8, word, "MTLResourceOptions") or
            std.mem.eql(u8, word, "MTLBarrierScope") or
            std.mem.eql(u8, word, "MTLCommandBufferStatus") or
            std.mem.eql(u8, word, "MTLDataType") or
            std.mem.eql(u8, word, "MTLLanguageVersion") or
            std.mem.eql(u8, word, "MTLMathMode") or
            std.mem.eql(u8, word, "MTLMathFloatingPointFunctions") or
            std.mem.eql(u8, word, "MTLDispatchType") or
            std.mem.eql(u8, word, "MTLGPUFamily"))
        {
            return false;
        }
        return true;
    }
    return false;
}

fn isObjcQualifier(word: []const u8) bool {
    return std.mem.eql(u8, word, "__unsafe_unretained") or
        std.mem.eql(u8, word, "__strong") or
        std.mem.eql(u8, word, "__weak") or
        std.mem.eql(u8, word, "__autoreleasing") or
        std.mem.eql(u8, word, "const") or
        std.mem.eql(u8, word, "volatile") or
        std.mem.eql(u8, word, "_Nullable") or
        std.mem.eql(u8, word, "_Nonnull");
}

/// Checks whether a file-scope statement ending in `;` (not a `typedef` and not a function
/// prototype) declares a file-scope Objective-C object global (`id`, `id<...>`, `NS* *`, `MTL* *`).
fn checkFileScopeObjcGlobal(stmt: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < stmt.len and isSpace(stmt[i])) : (i += 1) {}
    if (i >= stmt.len) return null;
    if (matchWordAt(stmt, i, "typedef")) return null;
    // Skip function prototypes: if `(` appears before `=` at the top level, it's a prototype.
    for (stmt[i..]) |ch| {
        if (ch == '=') break;
        if (ch == '(') return null;
    }

    var j = i;
    while (j < stmt.len) {
        if (isIdentStart(stmt[j]) and (j == 0 or !isIdentChar(stmt[j - 1]))) {
            const wstart = j;
            while (j < stmt.len and isIdentChar(stmt[j])) : (j += 1) {}
            const word = stmt[wstart..j];
            if (std.mem.eql(u8, word, "id")) {
                var k = j;
                while (k < stmt.len and isSpace(stmt[k])) : (k += 1) {}
                // Either `id<Proto> name` or `id name` (with optional qualifiers).
                if (k < stmt.len and (stmt[k] == '<' or isIdentStart(stmt[k]) or stmt[k] == '*')) {
                    return "file-scope Objective-C `id` global";
                }
            } else if (isObjcTypeWord(word)) {
                var k = j;
                while (k < stmt.len and isSpace(stmt[k])) : (k += 1) {}
                if (k < stmt.len and stmt[k] == '*') {
                    return "file-scope Objective-C object pointer global";
                }
            }
            continue;
        }
        j += 1;
    }
    return null;
}

/// Collects local/parameter identifier names declared with Objective-C object types
/// (`id`, `id<...>`, `NS* *`, `MTL* *`) inside `text` so dot-syntax accesses (`v.prop`)
/// on those variables are recognized as Objective-C property message sends.
fn collectObjcVarNames(
    allocator: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayListUnmanaged([]const u8),
) !void {
    var i: usize = 0;
    while (i < text.len) {
        if (isIdentStart(text[i]) and (i == 0 or !isIdentChar(text[i - 1]))) {
            const wstart = i;
            while (i < text.len and isIdentChar(text[i])) : (i += 1) {}
            const word = text[wstart..i];
            if (!isObjcTypeWord(word)) continue;

            // Skip if preceded by `.` or `->` (member access, not a type).
            if (wstart > 0 and (text[wstart - 1] == '.' or text[wstart - 1] == '>')) continue;

            var j = i;
            while (j < text.len and isSpace(text[j])) : (j += 1) {}
            if (std.mem.eql(u8, word, "id")) {
                if (j < text.len and text[j] == '<') {
                    // Skip balanced `<...>`.
                    var adepth: usize = 0;
                    while (j < text.len) : (j += 1) {
                        if (text[j] == '<') adepth += 1 else if (text[j] == '>') {
                            adepth -= 1;
                            if (adepth == 0) {
                                j += 1;
                                break;
                            }
                        }
                    }
                }
            } else {
                // Non-`id` ObjC class type must have `*` (`NSString* s`, `MTLCompileOptions* opts`).
                if (j >= text.len or text[j] != '*') continue;
                j += 1;
            }

            // Skip optional qualifiers (`__unsafe_unretained`, `const`, `*`, etc.).
            while (j < text.len) {
                while (j < text.len and isSpace(text[j])) : (j += 1) {}
                if (j < text.len and text[j] == '*') {
                    j += 1;
                    continue;
                }
                if (j < text.len and isIdentStart(text[j])) {
                    const qstart = j;
                    while (j < text.len and isIdentChar(text[j])) : (j += 1) {}
                    const qword = text[qstart..j];
                    if (isObjcQualifier(qword)) continue;
                    // `qword` is the variable name if followed by `=`, `;`, `,`, `)`, or `[`.
                    var k = j;
                    while (k < text.len and isSpace(text[k])) : (k += 1) {}
                    if (k < text.len and (text[k] == '=' or text[k] == ';' or text[k] == ',' or text[k] == ')' or text[k] == '[')) {
                        var dup = false;
                        for (out.items) |prev| {
                            if (std.mem.eql(u8, prev, qword)) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try out.append(allocator, qword);
                    }
                    break;
                }
                break;
            }
            continue;
        }
        i += 1;
    }
}

/// Attempts to parse an Objective-C message send `[receiver selector...]` starting at `[`
/// at `pos` inside `text` — regardless of whether `)` precedes `[` (so `(void)[x foo]`,
/// `if (c) [x foo];`, and `while (c) [x bar];` are all detected).
/// On success, writes `"msg:<fullSelector>"` into `buf` and returns the formatted slice.
fn parseObjcMessageSendAt(text: []const u8, pos: usize, buf: []u8) ?[]const u8 {
    // Reject only unmistakable C array subscripting immediately after a non-keyword identifier
    // (`arr[i]`, `arr[(size_t) i]`) or after `]` (`a[i][j]`). NEVER reject after `)`, so
    // `(void)[x foo]`, `if (c) [x foo];`, and `while (...) [x bar];` are always inspected!
    var prev = pos;
    while (prev > 0 and isSpace(text[prev - 1])) : (prev -= 1) {}
    if (prev > 0) {
        const pc = text[prev - 1];
        if (pc == ']') return null;
        if (isIdentChar(pc)) {
            var wstart = prev;
            while (wstart > 0 and isIdentChar(text[wstart - 1])) : (wstart -= 1) {}
            const word = text[wstart..prev];
            const is_expr_kw = std.mem.eql(u8, word, "return") or
                std.mem.eql(u8, word, "else") or
                std.mem.eql(u8, word, "do") or
                std.mem.eql(u8, word, "case");
            if (!is_expr_kw) return null;
        }
    }

    // Find matching closing `]` for this `[`.
    var close_pos: usize = 0;
    {
        var bdepth: usize = 0;
        var scan = pos;
        while (scan < text.len) : (scan += 1) {
            if (text[scan] == '[') {
                bdepth += 1;
            } else if (text[scan] == ']') {
                bdepth -= 1;
                if (bdepth == 0) {
                    close_pos = scan;
                    break;
                }
            }
        }
        if (close_pos == 0) return null;
    }

    // Parse receiver inside `[ ... ]`.
    var i = pos + 1;
    while (i < close_pos and isSpace(text[i])) : (i += 1) {}
    if (i >= close_pos) return null;

    // Optional leading C cast(s) on the receiver, e.g. `[(id<MTLBuffer>)buf contents]`
    // or parenthesized expression `[(a ? b : c) foo]`.
    var parsed_receiver = false;
    while (i < close_pos and text[i] == '(') {
        var pdepth: usize = 0;
        while (i < close_pos) : (i += 1) {
            if (text[i] == '(') {
                pdepth += 1;
            } else if (text[i] == ')') {
                pdepth -= 1;
                if (pdepth == 0) {
                    i += 1;
                    parsed_receiver = true;
                    break;
                }
            }
        }
        // Check if a cast target immediately follows without whitespace or with identifier + whitespace + selector.
        var after_paren = i;
        while (after_paren < close_pos and isSpace(text[after_paren])) : (after_paren += 1) {}
        if (after_paren == i and after_paren < close_pos and (isIdentStart(text[after_paren]) or text[after_paren] == '[' or text[after_paren] == '(')) {
            // Directly attached cast like `(id)buf` -> continue parsing the receiver target!
            continue;
        }
        break;
    }

    if (i < close_pos and text[i] == '[') {
        var bdepth: usize = 0;
        while (i < close_pos) : (i += 1) {
            if (text[i] == '[') {
                bdepth += 1;
            } else if (text[i] == ']') {
                bdepth -= 1;
                if (bdepth == 0) {
                    i += 1;
                    parsed_receiver = true;
                    break;
                }
            }
        }
    } else if (i < close_pos and isIdentStart(text[i])) {
        while (i < close_pos and (isIdentChar(text[i]) or text[i] == '.' or
            (text[i] == '-' and i + 1 < close_pos and text[i + 1] == '>')))
        {
            if (text[i] == '-') i += 2 else i += 1;
        }
        parsed_receiver = true;
    }
    if (!parsed_receiver) return null;

    // Require whitespace between receiver and first selector identifier.
    const ws_start = i;
    while (i < close_pos and isSpace(text[i])) : (i += 1) {}
    if (i == ws_start or i >= close_pos or !isIdentStart(text[i])) return null;

    // Extract the full Objective-C selector (first piece, plus any subsequent `keyword:` at
    // bracket/paren depth 0 within `[ ... ]`).
    var out_len: usize = 0;
    const prefix = "msg:";
    if (buf.len < prefix.len + 1) return null;
    @memcpy(buf[0..prefix.len], prefix);
    out_len = prefix.len;

    const first_start = i;
    while (i < close_pos and isIdentChar(text[i])) : (i += 1) {}
    const first_word = text[first_start..i];
    if (out_len + first_word.len >= buf.len) return null;
    @memcpy(buf[out_len .. out_len + first_word.len], first_word);
    out_len += first_word.len;

    var scan_ws = i;
    while (scan_ws < close_pos and isSpace(text[scan_ws])) : (scan_ws += 1) {}
    if (scan_ws >= close_pos) {
        // Unary selector `[receiver sel]`!
        return buf[0..out_len];
    }
    if (text[scan_ws] != ':') {
        // Not a unary selector (nothing else allowed before `]`) and not a keyword selector (`:`).
        return null;
    }
    if (out_len + 1 >= buf.len) return null;
    buf[out_len] = ':';
    out_len += 1;
    i = scan_ws + 1;

    // Scan remaining top-level tokens inside `[ ... ]` for additional `keyword:` selector parts.
    var bdepth: usize = 0;
    var pdepth: usize = 0;
    var cdepth: usize = 0;
    while (i < close_pos) {
        const ch = text[i];
        if (ch == '[') {
            bdepth += 1;
            i += 1;
        } else if (ch == ']' and bdepth > 0) {
            bdepth -= 1;
            i += 1;
        } else if (ch == '(') {
            pdepth += 1;
            i += 1;
        } else if (ch == ')' and pdepth > 0) {
            pdepth -= 1;
            i += 1;
        } else if (ch == '{') {
            cdepth += 1;
            i += 1;
        } else if (ch == '}' and cdepth > 0) {
            cdepth -= 1;
            i += 1;
        } else if (bdepth == 0 and pdepth == 0 and cdepth == 0 and isIdentStart(ch) and
            (i == 0 or !isIdentChar(text[i - 1])))
        {
            const kstart = i;
            while (i < close_pos and isIdentChar(text[i])) : (i += 1) {}
            const kw = text[kstart..i];
            var after_kw = i;
            while (after_kw < close_pos and isSpace(text[after_kw])) : (after_kw += 1) {}
            if (after_kw < close_pos and text[after_kw] == ':') {
                // Ensure this isn't the ternary `? a : b` colon by checking that whitespace
                // preceded `kw` and it's not immediately after `?`.
                var before_kw = kstart;
                while (before_kw > pos and isSpace(text[before_kw - 1])) : (before_kw -= 1) {}
                if (before_kw > pos and text[before_kw - 1] != '?') {
                    if (out_len + kw.len + 1 < buf.len) {
                        @memcpy(buf[out_len .. out_len + kw.len], kw);
                        out_len += kw.len;
                        buf[out_len] = ':';
                        out_len += 1;
                    }
                    i = after_kw + 1;
                    continue;
                }
            }
        } else {
            i += 1;
        }
    }
    return buf[0..out_len];
}

/// Parses `@selector(foo:bar:)` starting at `@` and formats `"sel:foo:bar:"` into `buf`.
fn parseAtSelectorAt(text: []const u8, pos: usize, buf: []u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, text[pos..], "@selector")) return null;
    var i = pos + "@selector".len;
    while (i < text.len and isSpace(text[i])) : (i += 1) {}
    if (i >= text.len or text[i] != '(') return null;
    i += 1;
    var out_len: usize = 0;
    const prefix = "sel:";
    if (buf.len < prefix.len + 1) return null;
    @memcpy(buf[0..prefix.len], prefix);
    out_len = prefix.len;
    while (i < text.len and text[i] != ')') : (i += 1) {
        if (!isSpace(text[i])) {
            if (out_len + 1 >= buf.len) return null;
            buf[out_len] = text[i];
            out_len += 1;
        }
    }
    if (i >= text.len or text[i] != ')' or out_len == prefix.len) return null;
    return buf[0..out_len];
}

const OpHit = struct {
    op: []const u8,
    line: usize,
};

const ParsedFn = struct {
    name: []const u8,
    is_qs_hidden: bool,
    def_line: usize,
    body_start_line: usize,
    unpooled_body: []u8,
    pool_overflow: bool = false,
    pool_overflow_line: usize = 0,
    hits: std.ArrayListUnmanaged(OpHit) = .empty,

    fn deinit(self: *ParsedFn, allocator: std.mem.Allocator) void {
        allocator.free(self.unpooled_body);
        self.hits.deinit(allocator);
    }

    fn recordHit(self: *ParsedFn, result: *ScanResult, allocator: std.mem.Allocator, op: []const u8, line: usize) !void {
        for (self.hits.items) |h| {
            if (std.mem.eql(u8, h.op, op)) return;
        }
        const owned = try result.dupeStr(allocator, op);
        try self.hits.append(allocator, .{ .op = owned, .line = line });
    }
};

/// Collects EVERY distinct unpooled direct Objective-C operation inside `fn_entry.unpooled_body`.
fn collectAllDirectUnpooledOps(
    allocator: std.mem.Allocator,
    result: *ScanResult,
    fn_entry: *ParsedFn,
    objc_vars: []const []const u8,
) !void {
    const body = fn_entry.unpooled_body;
    const keywords = [_]struct { tok: []const u8, op: []const u8 }{
        .{ .tok = "__bridge_retained", .op = "bridge_retained" },
        .{ .tok = "__bridge_transfer", .op = "bridge_transfer" },
        .{ .tok = "__bridge", .op = "bridge" },
        .{ .tok = "CFBridgingRetain", .op = "CFBridgingRetain" },
        .{ .tok = "CFBridgingRelease", .op = "CFBridgingRelease" },
        .{ .tok = "objc_msgSend", .op = "objc_msgSend" },
    };

    var op_buf: [256]u8 = undefined;
    var i: usize = 0;
    while (i < body.len) : (i += 1) {
        const c = body[i];
        const cur_line = fn_entry.body_start_line + lineAt(body, i) - 1;

        if (c == '[') {
            if (parseObjcMessageSendAt(body, i, &op_buf)) |msg_op| {
                try fn_entry.recordHit(result, allocator, msg_op, cur_line);
            }
            continue;
        }
        if (c == '@') {
            if (i + 1 < body.len and (body[i + 1] == '"' or body[i + 1] == '[' or body[i + 1] == '(')) {
                try fn_entry.recordHit(result, allocator, "objc_literal", cur_line);
                continue;
            }
            if (parseAtSelectorAt(body, i, &op_buf)) |sel_op| {
                try fn_entry.recordHit(result, allocator, sel_op, cur_line);
                continue;
            }
        }
        if (isIdentStart(c) and (i == 0 or !isIdentChar(body[i - 1]))) {
            for (keywords) |kw| {
                if (matchWordAt(body, i, kw.tok)) {
                    try fn_entry.recordHit(result, allocator, kw.op, cur_line);
                    break;
                }
            }
            if (matchWordAt(body, i, "id")) {
                var j = i + 2;
                while (j < body.len and isSpace(body[j])) : (j += 1) {}
                if (j < body.len and body[j] == '<') {
                    try fn_entry.recordHit(result, allocator, "id", cur_line);
                }
            }
            // Dot-syntax sends on known local/parameter ObjC variables (`d.name`, `d.name.UTF8String`).
            if (i == 0 or (body[i - 1] != '.' and body[i - 1] != '>')) {
                var wend = i;
                while (wend < body.len and isIdentChar(body[wend])) : (wend += 1) {}
                const ident = body[i..wend];
                var is_objc_var = false;
                for (objc_vars) |ov| {
                    if (std.mem.eql(u8, ov, ident)) {
                        is_objc_var = true;
                        break;
                    }
                }
                if (is_objc_var) {
                    var chain_pos = wend;
                    while (true) {
                        var dot_pos = chain_pos;
                        while (dot_pos < body.len and isSpace(body[dot_pos])) : (dot_pos += 1) {}
                        if (dot_pos >= body.len or body[dot_pos] != '.') break;
                        var pstart = dot_pos + 1;
                        while (pstart < body.len and isSpace(body[pstart])) : (pstart += 1) {}
                        if (pstart >= body.len or !isIdentStart(body[pstart])) break;
                        var pend = pstart;
                        while (pend < body.len and isIdentChar(body[pend])) : (pend += 1) {}
                        const prop_name = body[pstart..pend];
                        const prop_op = std.fmt.bufPrint(&op_buf, "prop:{s}", .{prop_name}) catch "prop:<long>";
                        const prop_line = fn_entry.body_start_line + lineAt(body, pstart) - 1;
                        try fn_entry.recordHit(result, allocator, prop_op, prop_line);
                        chain_pos = pend;
                    }
                }
            }
        }
    }
}

/// Returns the byte offset inside `unpooled_body` where `callee_name(` is called, or `null`.
fn findCallOffset(unpooled_body: []const u8, callee_name: []const u8) ?usize {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, unpooled_body, pos, callee_name)) |idx| {
        const before_ok = idx == 0 or (!isIdentChar(unpooled_body[idx - 1]) and unpooled_body[idx - 1] != '.' and unpooled_body[idx - 1] != '>');
        const after = idx + callee_name.len;
        const after_ok = after == unpooled_body.len or !isIdentChar(unpooled_body[after]);
        if (before_ok and after_ok) {
            var j = after;
            while (j < unpooled_body.len and isSpace(unpooled_body[j])) : (j += 1) {}
            if (j < unpooled_body.len and unpooled_body[j] == '(') {
                return idx;
            }
        }
        pos = idx + callee_name.len;
    }
    return null;
}

fn checkFunctionAgainstAllowList(
    allocator: std.mem.Allocator,
    result: *ScanResult,
    f: *const ParsedFn,
    allow_list: []const AllowEntry,
    entry_used: []bool,
    op_used: [][]bool,
) !void {
    if (f.hits.items.len == 0) return;

    var allow_idx: ?usize = null;
    for (allow_list, 0..) |entry, idx| {
        if (std.mem.eql(u8, entry.name, f.name)) {
            allow_idx = idx;
            break;
        }
    }

    if (allow_idx) |idx| {
        entry_used[idx] = true;
        const entry = allow_list[idx];
        for (f.hits.items) |hit| {
            var op_ok = false;
            for (entry.allowed_ops, 0..) |aop, j| {
                if (std.mem.eql(u8, aop, hit.op)) {
                    op_used[idx][j] = true;
                    op_ok = true;
                    break;
                }
            }
            if (!op_ok) {
                try result.findings.append(allocator, .{
                    .kind = .unlisted_unpooled_op,
                    .fn_name = f.name,
                    .line = hit.line,
                    .op = hit.op,
                    .detail = "allow-listed function performs an unpooled Objective-C op not pinned in its allow row",
                });
            }
        }
    } else {
        for (f.hits.items) |hit| {
            try result.findings.append(allocator, .{
                .kind = .unpooled_entry_point,
                .fn_name = f.name,
                .line = hit.line,
                .op = hit.op,
                .detail = "unpooled Objective-C operation in QS_HIDDEN entry point not on allow-list",
            });
        }
    }
}

/// Scans an Objective-C `.m` source buffer against the `@autoreleasepool` invariant.
/// When `require_all_allow_used` is true, unused allow-list rows and unused pinned ops fail closed.
pub fn scanAutoreleasePools(
    allocator: std.mem.Allocator,
    src: []const u8,
    entry_allow_list: []const AllowEntry,
    static_allow_list: []const AllowEntry,
    require_all_allow_used: bool,
) !ScanResult {
    var result: ScanResult = .{};
    errdefer result.deinit(allocator);

    const clean = try stripCommentsStringsAndPreproc(allocator, src);
    defer allocator.free(clean);

    var fns: std.ArrayListUnmanaged(ParsedFn) = .empty;
    defer {
        for (fns.items) |*f| f.deinit(allocator);
        fns.deinit(allocator);
    }

    // Walk top-level statements & function definitions at brace depth 0.
    var i: usize = 0;
    var brace_depth: usize = 0;
    var stmt_start: usize = 0;
    while (i < clean.len) {
        if (brace_depth == 0 and (matchWordAt(clean, i, "QS_HIDDEN") or matchWordAt(clean, i, "static"))) {
            const is_qs_hidden = matchWordAt(clean, i, "QS_HIDDEN");
            const start = i;
            var j = i;
            var pdepth: usize = 0;
            var body_open: ?usize = null;
            var stmt_end: ?usize = null;
            while (j < clean.len) : (j += 1) {
                const ch = clean[j];
                if (ch == '(') {
                    pdepth += 1;
                } else if (ch == ')' and pdepth > 0) {
                    pdepth -= 1;
                } else if (pdepth == 0 and ch == ';') {
                    stmt_end = j + 1;
                    break;
                } else if (pdepth == 0 and ch == '{') {
                    body_open = j;
                    break;
                }
            }
            if (body_open) |open_pos| {
                const fn_name_opt: ?[]const u8 = if (extractFnNameRange(clean[start..open_pos])) |r|
                    src[start + r[0] .. start + r[1]]
                else
                    null;

                // Find matching closing `}` of function body.
                var scan_pos = open_pos;
                var scan_depth: usize = 0;
                while (scan_pos < clean.len) : (scan_pos += 1) {
                    if (clean[scan_pos] == '{') {
                        scan_depth += 1;
                    } else if (clean[scan_pos] == '}') {
                        scan_depth -= 1;
                        if (scan_depth == 0) {
                            scan_pos += 1;
                            break;
                        }
                    }
                }
                const body_end = scan_pos;

                if (fn_name_opt) |fn_name| {
                    var unpooled = try allocator.alloc(u8, body_end - open_pos);
                    @memset(unpooled, ' ');
                    var pos = open_pos;
                    var depth: usize = 0;
                    var pool_depths: [MAX_POOL_NESTING]usize = undefined;
                    var pool_len: usize = 0;
                    var overflowed = false;
                    var overflow_line: usize = 0;

                    while (pos < body_end) {
                        if (clean[pos] == '@' and std.mem.startsWith(u8, clean[pos..body_end], "@autoreleasepool")) {
                            const kw_end = pos + "@autoreleasepool".len;
                            if (kw_end == body_end or !isIdentChar(clean[kw_end])) {
                                var p2 = kw_end;
                                while (p2 < body_end and isSpace(clean[p2])) : (p2 += 1) {
                                    if (clean[p2] == '\n') unpooled[p2 - open_pos] = '\n';
                                }
                                if (p2 < body_end and clean[p2] == '{') {
                                    if (pool_len < pool_depths.len) {
                                        pool_depths[pool_len] = depth + 1;
                                        pool_len += 1;
                                    } else if (!overflowed) {
                                        overflowed = true;
                                        overflow_line = lineAt(clean, pos);
                                    }
                                    depth += 1;
                                    pos = p2 + 1;
                                    continue;
                                }
                            }
                        }
                        const ch = clean[pos];
                        if (ch == '{') {
                            depth += 1;
                            if (pool_len == 0) unpooled[pos - open_pos] = ch;
                        } else if (ch == '}') {
                            if (pool_len > 0 and pool_depths[pool_len - 1] == depth) {
                                pool_len -= 1;
                            } else if (pool_len == 0) {
                                unpooled[pos - open_pos] = ch;
                            }
                            depth -= 1;
                        } else if (ch == '\n') {
                            unpooled[pos - open_pos] = '\n';
                        } else if (pool_len == 0) {
                            unpooled[pos - open_pos] = ch;
                        }
                        pos += 1;
                    }

                    // Collect Objective-C variable names from signature + entire function body
                    // so dot-syntax sends (`d.name`, `e.signaledValue`) are detected reliably.
                    var objc_vars: std.ArrayListUnmanaged([]const u8) = .empty;
                    defer objc_vars.deinit(allocator);
                    try collectObjcVarNames(allocator, clean[start..body_end], &objc_vars);

                    var parsed: ParsedFn = .{
                        .name = fn_name,
                        .is_qs_hidden = is_qs_hidden,
                        .def_line = lineAt(clean, start),
                        .body_start_line = lineAt(clean, open_pos),
                        .unpooled_body = unpooled,
                        .pool_overflow = overflowed,
                        .pool_overflow_line = overflow_line,
                    };
                    errdefer parsed.deinit(allocator);
                    try collectAllDirectUnpooledOps(allocator, &result, &parsed, objc_vars.items);
                    try fns.append(allocator, parsed);
                    if (is_qs_hidden) result.qs_hidden_count += 1 else result.static_count += 1;
                }
                i = body_end;
                stmt_start = i;
                continue;
            }
            if (stmt_end) |end_pos| {
                if (checkFileScopeObjcGlobal(clean[start..end_pos])) |reason| {
                    try result.findings.append(allocator, .{
                        .kind = .file_scope_objc_global,
                        .fn_name = "<file-scope>",
                        .line = lineAt(clean, start),
                        .op = "objc_global",
                        .detail = reason,
                    });
                }
                i = end_pos;
                stmt_start = i;
                continue;
            }
            i = j;
            stmt_start = i;
            continue;
        }

        if (clean[i] == '{') {
            brace_depth += 1;
        } else if (clean[i] == '}' and brace_depth > 0) {
            brace_depth -= 1;
            if (brace_depth == 0) stmt_start = i + 1;
        } else if (brace_depth == 0 and clean[i] == ';') {
            if (checkFileScopeObjcGlobal(clean[stmt_start .. i + 1])) |reason| {
                try result.findings.append(allocator, .{
                    .kind = .file_scope_objc_global,
                    .fn_name = "<file-scope>",
                    .line = lineAt(clean, stmt_start),
                    .op = "objc_global",
                    .detail = reason,
                });
            }
            stmt_start = i + 1;
        }
        i += 1;
    }

    // Report any `@autoreleasepool` nesting overflow (fail closed, never silent drop).
    for (fns.items) |f| {
        if (f.pool_overflow) {
            try result.findings.append(allocator, .{
                .kind = .pool_nesting_overflow,
                .fn_name = f.name,
                .line = f.pool_overflow_line,
                .op = "pool_nesting_overflow",
                .detail = "@autoreleasepool nesting exceeded MAX_POOL_NESTING (16)",
            });
        }
    }

    // Intra-file fixed-point propagation: if a `static` helper has ANY unpooled op, any
    // function that calls it OUTSIDE `@autoreleasepool` records `"helper:<callee>"`.
    var helper_buf: [256]u8 = undefined;
    var changed = true;
    while (changed) {
        changed = false;
        for (fns.items) |*caller| {
            for (fns.items) |callee| {
                if (callee.is_qs_hidden or callee.hits.items.len == 0) continue;
                if (std.mem.eql(u8, caller.name, callee.name)) continue;
                if (findCallOffset(caller.unpooled_body, callee.name)) |call_off| {
                    const helper_op = std.fmt.bufPrint(&helper_buf, "helper:{s}", .{callee.name}) catch "helper:<long>";
                    const before = caller.hits.items.len;
                    const call_line = caller.body_start_line + lineAt(caller.unpooled_body, call_off) - 1;
                    try caller.recordHit(&result, allocator, helper_op, call_line);
                    if (caller.hits.items.len != before) changed = true;
                }
            }
        }
    }

    // Track allow-list usage (both entries and individual pinned ops) for QS_HIDDEN and static helpers.
    const entry_used = try allocator.alloc(bool, entry_allow_list.len);
    defer allocator.free(entry_used);
    @memset(entry_used, false);
    const entry_op_used = try allocator.alloc([]bool, entry_allow_list.len);
    defer {
        for (entry_op_used) |sl| allocator.free(sl);
        allocator.free(entry_op_used);
    }
    for (entry_allow_list, 0..) |e, idx| {
        entry_op_used[idx] = try allocator.alloc(bool, e.allowed_ops.len);
        @memset(entry_op_used[idx], false);
    }

    const static_used = try allocator.alloc(bool, static_allow_list.len);
    defer allocator.free(static_used);
    @memset(static_used, false);
    const static_op_used = try allocator.alloc([]bool, static_allow_list.len);
    defer {
        for (static_op_used) |sl| allocator.free(sl);
        allocator.free(static_op_used);
    }
    for (static_allow_list, 0..) |e, idx| {
        static_op_used[idx] = try allocator.alloc(bool, e.allowed_ops.len);
        @memset(static_op_used[idx], false);
    }

    // Validate all QS_HIDDEN entry points against `entry_allow_list`.
    for (fns.items) |*f| {
        if (!f.is_qs_hidden) continue;
        try checkFunctionAgainstAllowList(allocator, &result, f, entry_allow_list, entry_used, entry_op_used);
    }

    // Validate all allow-listed static helpers against `static_allow_list` (so adding an
    // unlisted send inside e.g. `qs_residency_commit_if_dirty` fails immediately!).
    for (fns.items) |*f| {
        if (f.is_qs_hidden) continue;
        for (static_allow_list, 0..) |se, idx| {
            if (std.mem.eql(u8, se.name, f.name)) {
                try checkFunctionAgainstAllowList(allocator, &result, f, static_allow_list, static_used, static_op_used);
                _ = idx;
                break;
            }
        }
    }

    if (require_all_allow_used) {
        for (entry_allow_list, 0..) |entry, idx| {
            if (!entry_used[idx]) {
                try result.findings.append(allocator, .{
                    .kind = .stale_allow_entry,
                    .fn_name = entry.name,
                    .line = 1,
                    .op = "<entry>",
                    .detail = "entry allow-list row no longer matches an unpooled QS_HIDDEN function",
                });
            } else {
                for (entry.allowed_ops, 0..) |aop, j| {
                    if (!entry_op_used[idx][j]) {
                        try result.findings.append(allocator, .{
                            .kind = .stale_allow_op,
                            .fn_name = entry.name,
                            .line = 1,
                            .op = aop,
                            .detail = "pinned allowed_ops item no longer occurs outside @autoreleasepool",
                        });
                    }
                }
            }
        }
        for (static_allow_list, 0..) |entry, idx| {
            if (!static_used[idx]) {
                try result.findings.append(allocator, .{
                    .kind = .stale_allow_entry,
                    .fn_name = entry.name,
                    .line = 1,
                    .op = "<static-entry>",
                    .detail = "static allow-list row no longer matches an unpooled static helper",
                });
            } else {
                for (entry.allowed_ops, 0..) |aop, j| {
                    if (!static_op_used[idx][j]) {
                        try result.findings.append(allocator, .{
                            .kind = .stale_allow_op,
                            .fn_name = entry.name,
                            .line = 1,
                            .op = aop,
                            .detail = "pinned static-helper allowed_ops item no longer occurs outside @autoreleasepool",
                        });
                    }
                }
            }
        }
    }

    return result;
}

test "objc-autoreleasepool-check (#906): fixtures catch pre-#901 leak, unlisted ops in allowed fns, sends after ), dot-syntax, file globals, and pool overflow" {
    const a = std.testing.allocator;

    // 1. Pre-#901 qs_buffer_contents regression fixture: MUST fail and name `msg:contents`.
    {
        const pre_901 =
            \\QS_HIDDEN void* qs_buffer_contents(void* buf) {
            \\    if (buf == NULL) return NULL;
            \\    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
            \\    return [b contents];
            \\}
        ;
        var res = try scanAutoreleasePools(a, pre_901, &.{}, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.qs_hidden_count);
        var saw_contents = false;
        for (res.findings.items) |f| {
            try std.testing.expectEqualStrings("qs_buffer_contents", f.fn_name);
            if (std.mem.eql(u8, f.op, "msg:contents")) saw_contents = true;
        }
        try std.testing.expect(saw_contents);
    }

    // 2. Post-#901 qs_buffer_contents wrapped in @autoreleasepool: MUST pass.
    {
        const post_901 =
            \\QS_HIDDEN void* qs_buffer_contents(void* buf) {
            \\    if (buf == NULL) return NULL;
            \\    @autoreleasepool {
            \\        __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
            \\        return [b contents];
            \\    }
            \\}
        ;
        var res = try scanAutoreleasePools(a, post_901, &.{}, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), res.findings.items.len);
    }

    // 3. Item 1: an allow-listed function that gains a second, unlisted unpooled send MUST fail!
    {
        const extra_send =
            \\QS_HIDDEN size_t qs_buffer_length(void* buf) {
            \\    if (buf == NULL) return 0;
            \\    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
            \\    (void)[b contents];
            \\    return (size_t)[b length];
            \\}
        ;
        const allow = [_]AllowEntry{.{
            .name = "qs_buffer_length",
            .allowed_ops = &.{ "bridge", "id", "msg:length" },
            .reason = "only length is allowed",
        }};
        var res = try scanAutoreleasePools(a, extra_send, &allow, &.{}, true);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqual(FindingKind.unlisted_unpooled_op, res.findings.items[0].kind);
        try std.testing.expectEqualStrings("qs_buffer_length", res.findings.items[0].fn_name);
        try std.testing.expectEqualStrings("msg:contents", res.findings.items[0].op);
    }

    // 4. Item 2: sends immediately after `)` — `(void)[x foo]`, brace-less `if (c) [x foo];`,
    //    and `while (c) [x bar];` — MUST all fail!
    {
        const cast_send =
            \\QS_HIDDEN void qs_cast_send(void* x) {
            \\    (void)[x foo];
            \\}
        ;
        var res = try scanAutoreleasePools(a, cast_send, &.{}, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqualStrings("msg:foo", res.findings.items[0].op);
    }
    {
        const braceless_if =
            \\QS_HIDDEN void qs_if_send(void* x, int c) {
            \\    if (c) [x foo];
            \\}
        ;
        var res = try scanAutoreleasePools(a, braceless_if, &.{}, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqualStrings("msg:foo", res.findings.items[0].op);
    }
    {
        const braceless_while =
            \\QS_HIDDEN void qs_while_send(void* x, int c) {
            \\    while (c) [x bar:c];
            \\}
        ;
        var res = try scanAutoreleasePools(a, braceless_while, &.{}, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqualStrings("msg:bar:", res.findings.items[0].op);
    }

    // 5. Item 3: dot-syntax sends (`d.name`, `d.name.UTF8String`) on ObjC vars AND file-scope
    //    ObjC object globals (`static id<MTLDevice> g_dev;`) MUST fail!
    {
        const dot_syntax =
            \\QS_HIDDEN const char* qs_dev_name(id<MTLDevice> d) {
            \\    return d.name.UTF8String;
            \\}
        ;
        var res = try scanAutoreleasePools(a, dot_syntax, &.{}, &.{}, false);
        defer res.deinit(a);
        var saw_name = false;
        var saw_utf8 = false;
        for (res.findings.items) |f| {
            if (std.mem.eql(u8, f.op, "prop:name")) saw_name = true;
            if (std.mem.eql(u8, f.op, "prop:UTF8String")) saw_utf8 = true;
        }
        try std.testing.expect(saw_name);
        try std.testing.expect(saw_utf8);
    }
    {
        const file_global =
            \\static id<MTLDevice> g_dev = nil;
            \\QS_HIDDEN const char* qs_read_global(void) {
            \\    return g_dev.name.UTF8String;
            \\}
        ;
        var res = try scanAutoreleasePools(a, file_global, &.{}, &.{}, false);
        defer res.deinit(a);
        var saw_global = false;
        for (res.findings.items) |f| {
            if (f.kind == .file_scope_objc_global) saw_global = true;
        }
        try std.testing.expect(saw_global);
    }

    // 6. Static helper propagation + unlisted op inside an allowed static helper MUST fail!
    {
        const helper_src =
            \\static void helper_res(void* r) {
            \\    id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)r;
            \\    [rs commit];
            \\    (void)[rs label];
            \\}
            \\QS_HIDDEN void qs_pooled_caller(void* r) {
            \\    @autoreleasepool { helper_res(r); }
            \\}
            \\QS_HIDDEN void qs_unpooled_caller(void* r) {
            \\    helper_res(r);
            \\}
        ;
        const entry_allow = [_]AllowEntry{.{
            .name = "qs_unpooled_caller",
            .allowed_ops = &.{"helper:helper_res"},
            .reason = "delegates to helper_res",
        }};
        const static_allow = [_]AllowEntry{.{
            .name = "helper_res",
            .allowed_ops = &.{ "bridge", "id", "msg:commit" },
            .reason = "only commit is allowed",
        }};
        var res = try scanAutoreleasePools(a, helper_src, &entry_allow, &static_allow, true);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqual(FindingKind.unlisted_unpooled_op, res.findings.items[0].kind);
        try std.testing.expectEqualStrings("helper_res", res.findings.items[0].fn_name);
        try std.testing.expectEqualStrings("msg:label", res.findings.items[0].op);
    }

    // 7. Item 4: 17th nested `@autoreleasepool` MUST fail closed (`pool_nesting_overflow`).
    {
        const deep_pools =
            \\QS_HIDDEN void qs_deep(void) {
            \\    @autoreleasepool { @autoreleasepool { @autoreleasepool { @autoreleasepool {
            \\    @autoreleasepool { @autoreleasepool { @autoreleasepool { @autoreleasepool {
            \\    @autoreleasepool { @autoreleasepool { @autoreleasepool { @autoreleasepool {
            \\    @autoreleasepool { @autoreleasepool { @autoreleasepool { @autoreleasepool {
            \\    @autoreleasepool {
            \\    } } } } } } } } } } } } } } } } }
            \\}
        ;
        var res = try scanAutoreleasePools(a, deep_pools, &.{}, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqual(FindingKind.pool_nesting_overflow, res.findings.items[0].kind);
    }

    // 8. Pure C array indexing (including after `)` like `get_arr()[i * s]` and `arr[n - 1]`)
    //    and comments/strings mentioning ObjC syntax do NOT false-positive.
    {
        const pure_c =
            \\QS_HIDDEN int qs_pure_c(const int* arr, int n, int s) {
            \\    // [not a send] __bridge
            \\    const char* msg = "[not a send] @autoreleasepool";
            \\    (void)msg;
            \\    return arr[n - 1] + get_arr()[n * s];
            \\}
        ;
        var res = try scanAutoreleasePools(a, pure_c, &.{}, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), res.findings.items.len);
    }

    // 9. Stale allow-list entry and stale pinned op fail closed.
    {
        const pooled_only =
            \\QS_HIDDEN void qs_ok(void* x) {
            \\    @autoreleasepool { [x ping]; }
            \\}
        ;
        const stale = [_]AllowEntry{.{
            .name = "qs_ok",
            .allowed_ops = &.{"msg:ping"},
            .reason = "no longer unpooled",
        }};
        var res = try scanAutoreleasePools(a, pooled_only, &stale, &.{}, true);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqual(FindingKind.stale_allow_entry, res.findings.items[0].kind);
    }
    {
        const one_send =
            \\QS_HIDDEN size_t qs_len(void* buf) {
            \\    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
            \\    return [b length];
            \\}
        ;
        const stale_op = [_]AllowEntry{.{
            .name = "qs_len",
            .allowed_ops = &.{ "bridge", "id", "msg:length", "msg:unusedSelector" },
            .reason = "stale op test",
        }};
        var res = try scanAutoreleasePools(a, one_send, &stale_op, &.{}, true);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqual(FindingKind.stale_allow_op, res.findings.items[0].kind);
        try std.testing.expectEqualStrings("msg:unusedSelector", res.findings.items[0].op);
    }
}

test "objc-autoreleasepool-check (#906): every QS_HIDDEN entry point in src/c/qs_metal.m drains @autoreleasepool or matches pinned allow-list ops" {
    const a = std.testing.allocator;
    const bytes = try fsopen.readAlloc(a, fsopen.CWD, QS_METAL_PATH, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    });
    defer a.free(bytes);

    var res = try scanAutoreleasePools(
        a,
        bytes,
        &ALLOW_UNPOOLED_ENTRY_POINTS,
        &ALLOW_UNPOOLED_STATIC_HELPERS,
        true,
    );
    defer res.deinit(a);

    // Fail closed if the parser failed to see the expected QS_HIDDEN surface.
    try std.testing.expect(res.qs_hidden_count >= MIN_EXPECTED_QS_HIDDEN_FNS);

    if (res.findings.items.len != 0) {
        for (res.findings.items) |f| {
            std.debug.print(
                "[objc-autoreleasepool-check] FAIL {s}:{d} ({s}): {s} op={s} ({s})\n",
                .{ QS_METAL_PATH, f.line, @tagName(f.kind), f.fn_name, f.op, f.detail },
            );
        }
        return error.UnpooledObjcEntryPoint;
    }
}
