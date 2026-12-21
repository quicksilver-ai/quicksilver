// SPDX-License-Identifier: Apache-2.0
//! Host-independent Objective-C `@autoreleasepool` guard for `src/c/qs_metal.m` (#906).
//!
//! `src/c/qs_metal.m` requires every `QS_HIDDEN` entry point to drain its own
//! `@autoreleasepool` so non-Cocoa Zig/C worker threads never leak autoreleased Metal objects
//! (including `NS_RETURNS_INNER_POINTER` receivers such as `-[MTLBuffer contents]` under ARC).
//!
//! This check parses every top-level `QS_HIDDEN` and `static` function in `src/c/qs_metal.m`
//! with brace-level `@autoreleasepool { ... }` tracking and intra-file static-helper
//! propagation:
//! - Any `QS_HIDDEN` entry point that performs an Objective-C message send, bridge cast,
//!   protocol-typed `id<...>` access, `@selector(...)`, `CFBridgingRetain`/`CFBridgingRelease`,
//!   or calls an unpooled `static` helper OUTSIDE an enclosing `@autoreleasepool { ... }` block
//!   MUST be listed in `ALLOW_UNPOOLED_ENTRY_POINTS` with a non-empty rationale.
//! - Every entry in `ALLOW_UNPOOLED_ENTRY_POINTS` MUST match an unpooled `QS_HIDDEN` function
//!   in `src/c/qs_metal.m` (fail-closed against stale entries).

const std = @import("std");
const fsopen = @import("fsopen");

const QS_METAL_PATH = "src/c/qs_metal.m";
const MIN_EXPECTED_QS_HIDDEN_FNS: usize = 40;

pub const AllowEntry = struct {
    name: []const u8,
    reason: []const u8,
};

/// Single named allow-list for `QS_HIDDEN` entry points in `src/c/qs_metal.m` that
/// intentionally execute Objective-C calls outside an `@autoreleasepool`.
/// Each entry documents why it makes no autoreleasing call; adding a new unpooled
/// entry point requires an explicit allow-list row visible in review.
pub const ALLOW_UNPOOLED_ENTRY_POINTS = [_]AllowEntry{
    // Residency fast paths (skip @autoreleasepool only under QS_EAGER_V2=1; default path uses @autoreleasepool).
    .{
        .name = "qs_queue_make_resident",
        .reason = "QS_EAGER_V2 fast path calls void -[MTLResidencySet addAllocation:] with borrowed handles (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_queue_evict_resident",
        .reason = "QS_EAGER_V2 fast path calls void -[MTLResidencySet removeAllocation:] with borrowed handles (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_queue_commit_residency",
        .reason = "delegates to qs_residency_commit_if_dirty whose QS_EAGER_V2 fast path calls void -[MTLResidencySet commit] and -[MTLResidencySet requestResidency] (no autoreleased return; default path pools)",
    },
    // Buffer / pipeline / shared-event scalar & retain-count operations.
    .{
        .name = "qs_buffer_retain",
        .reason = "QS_EAGER_V2 fast path calls CFBridgingRetain on a borrowed MTLBuffer pointer (direct retain, no autoreleasing call; default path pools)",
    },
    .{
        .name = "qs_buffer_purge",
        .reason = "QS_EAGER_V2 fast path calls -[MTLBuffer setPurgeableState:] returning scalar MTLPurgeableState (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_buffer_release",
        .reason = "QS_EAGER_V2 fast path calls CFBridgingRelease to drop one retain count (no autoreleasing call; default path pools)",
    },
    .{
        .name = "qs_buffer_length",
        .reason = "calls -[MTLBuffer length] returning scalar NSUInteger (not NS_RETURNS_INNER_POINTER, no autoreleased return)",
    },
    .{
        .name = "qs_pipeline_static_tg_memory_length",
        .reason = "reads scalar NSUInteger property MTLComputePipelineState.staticThreadgroupMemoryLength (no autoreleased return)",
    },
    .{
        .name = "qs_shared_event_value",
        .reason = "reads scalar uint64_t property MTLSharedEvent.signaledValue (no autoreleased return)",
    },
    .{
        .name = "qs_shared_event_signal_cpu",
        .reason = "writes scalar uint64_t property MTLSharedEvent.signaledValue (void setter, no autoreleased return)",
    },
    // Command-buffer event & commit hot paths (skip @autoreleasepool only under QS_EAGER_V2=1; default path uses @autoreleasepool).
    .{
        .name = "qs_cmdbuf_wait_shared_event",
        .reason = "QS_EAGER_V2 fast path calls void -[MTLCommandBuffer encodeWaitForEvent:value:] (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_cmdbuf_signal_shared_event",
        .reason = "QS_EAGER_V2 fast path calls void -[MTLCommandBuffer encodeSignalEvent:value:] (no autoreleased return; default path pools)",
    },
    .{
        .name = "qs_cmdbuf_commit",
        .reason = "calls qs_residency_commit_if_dirty and QS_EAGER_V2 fast path calls void -[MTLCommandBuffer commit] (no autoreleased return; default path pools)",
    },
    // Hot compute-encoder setters, barriers, dispatches, and replay loop (void / cached-IMP calls only).
    .{
        .name = "qs_encoder_set_pso",
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setComputePipelineState:] / cached IMP with borrowed handles (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_buffer",
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setBuffer:offset:atIndex:] / cached IMP with borrowed handles (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_buffers",
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setBuffers:offsets:withRange:] / cached IMP with __unsafe_unretained stack array (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_replay_batch",
        .reason = "hot encoder replay loop: void cached-IMP dispatches with __unsafe_unretained handles (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_bytes",
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setBytes:length:atIndex:] / cached IMP with raw C bytes (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_set_tgmem",
        .reason = "hot encoder setter: void -[MTLComputeCommandEncoder setThreadgroupMemoryLength:atIndex:] / cached IMP with scalar args (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_barrier_buffers",
        .reason = "hot encoder barrier: void -[MTLComputeCommandEncoder memoryBarrierWithScope:] / cached IMP with scalar scope (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_dispatch_threadgroups",
        .reason = "hot encoder dispatch: void -[MTLComputeCommandEncoder dispatchThreadgroups:threadsPerThreadgroup:] / cached IMP with MTLSize value args (no autoreleased return)",
    },
    .{
        .name = "qs_encoder_dispatch_threads",
        .reason = "hot encoder dispatch: void -[MTLComputeCommandEncoder dispatchThreads:threadsPerThreadgroup:] / cached IMP with MTLSize value args (no autoreleased return)",
    },
};

comptime {
    for (ALLOW_UNPOOLED_ENTRY_POINTS, 0..) |entry, i| {
        if (entry.name.len == 0) @compileError("ALLOW_UNPOOLED_ENTRY_POINTS entry has empty name");
        if (entry.reason.len == 0) @compileError("ALLOW_UNPOOLED_ENTRY_POINTS entry has empty reason");
        for (ALLOW_UNPOOLED_ENTRY_POINTS[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, entry.name)) {
                @compileError("duplicate ALLOW_UNPOOLED_ENTRY_POINTS entry");
            }
        }
    }
}

pub const FindingKind = enum {
    unpooled_entry_point,
    stale_allow_entry,
};

pub const Finding = struct {
    kind: FindingKind,
    fn_name: []const u8,
    line: usize,
    detail: []const u8,
};

pub const ScanResult = struct {
    qs_hidden_count: usize = 0,
    static_count: usize = 0,
    findings: std.ArrayListUnmanaged(Finding) = .empty,

    pub fn deinit(self: *ScanResult, allocator: std.mem.Allocator) void {
        self.findings.deinit(allocator);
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
        // Preprocessor line (outside comments/strings), handling backslash line continuations.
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
        // Line comment `//...`
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            while (i < src.len and src[i] != '\n') : (i += 1) {
                out[i] = ' ';
            }
            continue;
        }
        // Block comment `/*...*/`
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
        // String literal `"..."` (keep opening/closing quotes so `@"..."` stays recognizable as `@""`).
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
        // Char literal `'...'`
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

const ParsedFn = struct {
    name: []const u8,
    is_qs_hidden: bool,
    def_line: usize,
    /// Text of the function body with everything inside `@autoreleasepool { ... }` blanked
    /// to spaces (preserving `\n` so line numbers are exact).
    unpooled_body: []u8,
    unpooled_objc: bool = false,
    unpooled_line: usize = 0,
    unpooled_detail: []const u8 = "",
};

/// Extracts the byte range `[start, end)` of the function name inside a top-level signature
/// slice ending at `{` (e.g. `"QS_HIDDEN void* qs_buffer_contents(void* buf) "` -> range of
/// `"qs_buffer_contents"`). Returned offsets index both `clean` and the original `src`.
fn extractFnNameRange(sig: []const u8) ?[2]usize {
    // Walk backwards from the end of `sig` to find the closing `)` of the parameter list,
    // then match its opening `(`, then read the identifier immediately before `(`.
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

/// Checks whether a `[` at `pos` starts an Objective-C message send `[receiver selector...]`
/// rather than a C array subscript `arr[i]` or Objective-C array literal `@[...]`.
fn isObjcMessageSendAt(text: []const u8, pos: usize) bool {
    // Look backwards past whitespace for the preceding token.
    var prev = pos;
    while (prev > 0 and isSpace(text[prev - 1])) : (prev -= 1) {}
    if (prev > 0) {
        const pc = text[prev - 1];
        // After `)` or `]`, `[` is C subscripting (`fn()[i]`, `a[i][j]`), not a message send.
        if (pc == ')' or pc == ']') return false;
        // After an identifier, `[` is C array subscripting UNLESS that identifier is a C keyword
        // that can precede an expression (`return [b contents]`, `else [b foo]`, `case`, `sizeof`).
        if (isIdentChar(pc)) {
            var wstart = prev;
            while (wstart > 0 and isIdentChar(text[wstart - 1])) : (wstart -= 1) {}
            const word = text[wstart..prev];
            const is_expr_kw = std.mem.eql(u8, word, "return") or
                std.mem.eql(u8, word, "else") or
                std.mem.eql(u8, word, "do");
            if (!is_expr_kw) return false;
        }
    }

    // Inside `[ ... ]`, an ObjC message send has `<receiver> <whitespace> <selector-ident>`
    // (as opposed to an empty `[]` or single-token subscript).
    var i = pos + 1;
    while (i < text.len and isSpace(text[i])) : (i += 1) {}
    if (i >= text.len) return false;
    // Skip receiver expression: either nested `[...]`, parenthesized `(...)`, or `ident(.ident|->ident)*`.
    if (text[i] == '[' or text[i] == '(') {
        const open_c = text[i];
        const close_c: u8 = if (open_c == '[') ']' else ')';
        var depth: usize = 0;
        while (i < text.len) : (i += 1) {
            if (text[i] == open_c) {
                depth += 1;
            } else if (text[i] == close_c) {
                depth -= 1;
                if (depth == 0) {
                    i += 1;
                    break;
                }
            }
        }
    } else if (isIdentStart(text[i])) {
        while (i < text.len and (isIdentChar(text[i]) or text[i] == '.' or
            (text[i] == '-' and i + 1 < text.len and text[i + 1] == '>')))
        {
            if (text[i] == '-') i += 2 else i += 1;
        }
    } else {
        return false;
    }

    // Must have at least one whitespace separating receiver and selector identifier.
    const ws_start = i;
    while (i < text.len and isSpace(text[i])) : (i += 1) {}
    if (i == ws_start or i >= text.len) return false;
    return isIdentStart(text[i]);
}

const ObjcHit = struct {
    offset: usize,
    detail: []const u8,
};

/// Scans a function's unpooled body slice (where `@autoreleasepool { ... }` contents have
/// been replaced by spaces) for any direct Objective-C send, bridge, or runtime call.
fn findDirectUnpooledObjc(unpooled_body: []const u8) ?ObjcHit {
    const keywords = [_]struct { tok: []const u8, detail: []const u8 }{
        .{ .tok = "__bridge_retained", .detail = "unpooled __bridge_retained" },
        .{ .tok = "__bridge_transfer", .detail = "unpooled __bridge_transfer" },
        .{ .tok = "__bridge", .detail = "unpooled __bridge" },
        .{ .tok = "CFBridgingRetain", .detail = "unpooled CFBridgingRetain" },
        .{ .tok = "CFBridgingRelease", .detail = "unpooled CFBridgingRelease" },
        .{ .tok = "objc_msgSend", .detail = "unpooled objc_msgSend" },
    };

    var i: usize = 0;
    while (i < unpooled_body.len) : (i += 1) {
        const c = unpooled_body[i];
        if (c == '[' and isObjcMessageSendAt(unpooled_body, i)) {
            return .{ .offset = i, .detail = "unpooled Objective-C message send" };
        }
        if (c == '@') {
            if (i + 1 < unpooled_body.len and (unpooled_body[i + 1] == '"' or unpooled_body[i + 1] == '[' or unpooled_body[i + 1] == '(')) {
                return .{ .offset = i, .detail = "unpooled Objective-C boxed/string literal" };
            }
            if (std.mem.startsWith(u8, unpooled_body[i..], "@selector")) {
                return .{ .offset = i, .detail = "unpooled @selector expression" };
            }
        }
        if (isIdentStart(c) and (i == 0 or !isIdentChar(unpooled_body[i - 1]))) {
            for (keywords) |kw| {
                if (matchWordAt(unpooled_body, i, kw.tok)) {
                    return .{ .offset = i, .detail = kw.detail };
                }
            }
            if (matchWordAt(unpooled_body, i, "id")) {
                var j = i + 2;
                while (j < unpooled_body.len and isSpace(unpooled_body[j])) : (j += 1) {}
                if (j < unpooled_body.len and unpooled_body[j] == '<') {
                    return .{ .offset = i, .detail = "unpooled Objective-C id<...> object use" };
                }
            }
        }
    }
    return null;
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

/// Scans an Objective-C `.m` source buffer against the `@autoreleasepool` invariant using the
/// provided `allow_list`. When `require_all_allow_used` is true, unused allow-list entries are
/// reported as `stale_allow_entry` findings.
pub fn scanAutoreleasePools(
    allocator: std.mem.Allocator,
    src: []const u8,
    allow_list: []const AllowEntry,
    require_all_allow_used: bool,
) !ScanResult {
    var result: ScanResult = .{};
    errdefer result.deinit(allocator);

    const clean = try stripCommentsStringsAndPreproc(allocator, src);
    defer allocator.free(clean);

    var fns: std.ArrayListUnmanaged(ParsedFn) = .empty;
    defer {
        for (fns.items) |f| allocator.free(f.unpooled_body);
        fns.deinit(allocator);
    }

    // Parse all top-level `QS_HIDDEN` and `static` function definitions at brace depth 0.
    var i: usize = 0;
    var brace_depth: usize = 0;
    while (i < clean.len) {
        if (brace_depth == 0 and (matchWordAt(clean, i, "QS_HIDDEN") or matchWordAt(clean, i, "static"))) {
            const is_qs_hidden = matchWordAt(clean, i, "QS_HIDDEN");
            const start = i;
            // Scan forward to first `{` or `;` at paren depth 0.
            var j = i;
            var pdepth: usize = 0;
            var body_open: ?usize = null;
            while (j < clean.len) : (j += 1) {
                const ch = clean[j];
                if (ch == '(') {
                    pdepth += 1;
                } else if (ch == ')' and pdepth > 0) {
                    pdepth -= 1;
                } else if (pdepth == 0 and ch == ';') {
                    j += 1;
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
                // Walk function body, blanking out everything inside `@autoreleasepool { ... }`.
                var pos = open_pos;
                var depth: usize = 0;
                var pool_depths: [16]usize = undefined;
                var pool_len: usize = 0;

                // First find matching closing `}` to know body length.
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

                    const body_start_line = lineAt(clean, open_pos);
                    var parsed: ParsedFn = .{
                        .name = fn_name,
                        .is_qs_hidden = is_qs_hidden,
                        .def_line = lineAt(clean, start),
                        .unpooled_body = unpooled,
                    };
                    if (findDirectUnpooledObjc(unpooled)) |hit| {
                        parsed.unpooled_objc = true;
                        parsed.unpooled_line = body_start_line + lineAt(unpooled, hit.offset) - 1;
                        parsed.unpooled_detail = hit.detail;
                    }
                    try fns.append(allocator, parsed);
                    if (is_qs_hidden) result.qs_hidden_count += 1 else result.static_count += 1;
                }
                i = body_end;
                continue;
            }
            i = j;
            continue;
        }

        if (clean[i] == '{') {
            brace_depth += 1;
        } else if (clean[i] == '}' and brace_depth > 0) {
            brace_depth -= 1;
        }
        i += 1;
    }

    // Intra-file fixed-point propagation: if a `static` helper performs unpooled ObjC, any
    // function that calls it OUTSIDE an `@autoreleasepool` also performs unpooled ObjC.
    var changed = true;
    while (changed) {
        changed = false;
        for (fns.items) |*caller| {
            if (caller.unpooled_objc) continue;
            for (fns.items) |callee| {
                if (callee.is_qs_hidden or !callee.unpooled_objc) continue;
                if (std.mem.eql(u8, caller.name, callee.name)) continue;
                if (findCallOffset(caller.unpooled_body, callee.name)) |call_off| {
                    caller.unpooled_objc = true;
                    caller.unpooled_line = caller.def_line + lineAt(caller.unpooled_body, call_off) - 1;
                    caller.unpooled_detail = "unpooled call to static helper with unpooled Objective-C";
                    changed = true;
                    break;
                }
            }
        }
    }

    // Match every unpooled `QS_HIDDEN` entry point against `allow_list`.
    const used = try allocator.alloc(bool, allow_list.len);
    defer allocator.free(used);
    @memset(used, false);

    for (fns.items) |f| {
        if (!f.is_qs_hidden or !f.unpooled_objc) continue;
        var allowed = false;
        for (allow_list, 0..) |entry, idx| {
            if (std.mem.eql(u8, entry.name, f.name)) {
                used[idx] = true;
                allowed = true;
                break;
            }
        }
        if (!allowed) {
            try result.findings.append(allocator, .{
                .kind = .unpooled_entry_point,
                .fn_name = f.name,
                .line = f.unpooled_line,
                .detail = f.unpooled_detail,
            });
        }
    }

    if (require_all_allow_used) {
        for (allow_list, 0..) |entry, idx| {
            if (!used[idx]) {
                try result.findings.append(allocator, .{
                    .kind = .stale_allow_entry,
                    .fn_name = entry.name,
                    .line = 1,
                    .detail = "allow-list entry no longer matches an unpooled QS_HIDDEN function in src/c/qs_metal.m",
                });
            }
        }
    }

    return result;
}

test "objc-autoreleasepool-check (#906): fixtures catch unpooled ObjC sends, partial pools, helper bypasses, and stale allow entries" {
    const a = std.testing.allocator;

    // 1. Pre-#901 qs_buffer_contents regression fixture: MUST fail.
    {
        const pre_901 =
            \\QS_HIDDEN void* qs_buffer_contents(void* buf) {
            \\    if (buf == NULL) return NULL;
            \\    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
            \\    return [b contents];
            \\}
        ;
        var res = try scanAutoreleasePools(a, pre_901, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.qs_hidden_count);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqual(FindingKind.unpooled_entry_point, res.findings.items[0].kind);
        try std.testing.expectEqualStrings("qs_buffer_contents", res.findings.items[0].fn_name);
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
        var res = try scanAutoreleasePools(a, post_901, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.qs_hidden_count);
        try std.testing.expectEqual(@as(usize, 0), res.findings.items.len);
    }

    // 3. Bare ObjC message send (no __bridge / id<>) without @autoreleasepool: MUST fail.
    {
        const bare_msg =
            \\QS_HIDDEN void* qs_bad_msg(void* x) {
            \\    return [x contents];
            \\}
        ;
        var res = try scanAutoreleasePools(a, bare_msg, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqualStrings("qs_bad_msg", res.findings.items[0].fn_name);
    }

    // 4. Partial pool (one branch pooled, sibling branch unpooled): MUST fail.
    {
        const partial_pool =
            \\QS_HIDDEN void qs_partial(void* obj, int fast) {
            \\    if (fast) {
            \\        [obj doWork];
            \\        return;
            \\    }
            \\    @autoreleasepool {
            \\        [obj doWork];
            \\    }
            \\}
        ;
        var res = try scanAutoreleasePools(a, partial_pool, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqualStrings("qs_partial", res.findings.items[0].fn_name);
        try std.testing.expectEqual(@as(usize, 3), res.findings.items[0].line);
    }

    // 5. Static-helper bypass: calling unpooled helper outside @autoreleasepool fails,
    //    while calling the same helper inside @autoreleasepool passes.
    {
        const helper_src =
            \\static void* helper_contents(void* buf) {
            \\    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
            \\    return [b contents];
            \\}
            \\QS_HIDDEN void* qs_pooled_caller(void* buf) {
            \\    @autoreleasepool {
            \\        return helper_contents(buf);
            \\    }
            \\}
            \\QS_HIDDEN void* qs_unpooled_caller(void* buf) {
            \\    return helper_contents(buf);
            \\}
        ;
        var res = try scanAutoreleasePools(a, helper_src, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), res.qs_hidden_count);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqualStrings("qs_unpooled_caller", res.findings.items[0].fn_name);
    }

    // 6. Pure C array indexing + comments mentioning `[obj foo]` do NOT false-positive.
    {
        const pure_c =
            \\QS_HIDDEN int qs_pure_c(const int* arr, int n) {
            \\    // [not a real objc send] __bridge
            \\    const char* s = "[not a send] @autoreleasepool";
            \\    (void)s;
            \\    return arr[n - 1];
            \\}
        ;
        var res = try scanAutoreleasePools(a, pure_c, &.{}, false);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.qs_hidden_count);
        try std.testing.expectEqual(@as(usize, 0), res.findings.items.len);
    }

    // 7. Stale allow-list entry fails closed when require_all_allow_used=true.
    {
        const pooled_only =
            \\QS_HIDDEN void qs_ok(void* x) {
            \\    @autoreleasepool { [x ping]; }
            \\}
        ;
        const stale = [_]AllowEntry{.{ .name = "qs_ok", .reason = "no longer unpooled" }};
        var res = try scanAutoreleasePools(a, pooled_only, &stale, true);
        defer res.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), res.findings.items.len);
        try std.testing.expectEqual(FindingKind.stale_allow_entry, res.findings.items[0].kind);
    }
}

test "objc-autoreleasepool-check (#906): every QS_HIDDEN entry point in src/c/qs_metal.m drains @autoreleasepool or is allow-listed" {
    const a = std.testing.allocator;
    const bytes = try fsopen.readAlloc(a, fsopen.CWD, QS_METAL_PATH, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    });
    defer a.free(bytes);

    var res = try scanAutoreleasePools(a, bytes, &ALLOW_UNPOOLED_ENTRY_POINTS, true);
    defer res.deinit(a);

    // Fail closed if the parser failed to see the expected QS_HIDDEN surface.
    try std.testing.expect(res.qs_hidden_count >= MIN_EXPECTED_QS_HIDDEN_FNS);

    if (res.findings.items.len != 0) {
        for (res.findings.items) |f| {
            std.debug.print(
                "[objc-autoreleasepool-check] FAIL {s}:{d} ({s}): {s} ({s})\n",
                .{ QS_METAL_PATH, f.line, @tagName(f.kind), f.fn_name, f.detail },
            );
        }
        return error.UnpooledObjcEntryPoint;
    }
}
