// SPDX-License-Identifier: Apache-2.0

//! The regular expressions of the shared harness's VALID_REQUIRE / VALID_FORBID log-line rule (Python `re.search`, one
//! pattern a line), for `qsrv bench`. The subset the harness's arm files use, and nothing more:
//!   literals; `.`; classes `[...]` / `[^...]` with ranges; `\d \D \w \W \s \S` and escaped punctuation;
//!   groups `(...)` and `(?:...)`; alternation `|`; `* + ? {m} {m,} {m,n}` and their lazy forms; `^` and `$`;
//!   lookahead `(?=...)` and `(?!...)`.
//! Any other syntax (backreferences, named groups, lookbehind, flags, `\b`, non-ASCII bytes) is refused when the
//! pattern is compiled, with the offset and a plain reason, so no rule is silently read another way.
//! Matching runs on bytes; a line is matched as Python's `re.search` matches one line (`^` its start, `$` its end).

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const MAX_REPEAT: u32 = 100;
/// Backtracking steps per line before a pattern is refused as too slow for the line.
pub const STEP_BUDGET: u64 = 5_000_000;

pub const CompileError = error{ UnsupportedPattern, InvalidPattern } || Allocator.Error;
pub const MatchError = error{TooSlow} || Allocator.Error;

pub const Diagnostic = struct {
    offset: usize = 0,
    reason: []const u8 = "",
};

const Class = struct {
    bits: [256]bool,
};

const Inst = union(enum) {
    byte: u8,
    any,
    class: u32,
    split: struct { first: u32, second: u32 },
    jmp: u32,
    bol,
    eol,
    /// Lookahead: the body runs from the next instruction to its `look_end`; then the match goes on at `next`.
    look: struct { negative: bool, next: u32 },
    look_end,
    match,
};

pub const Regex = struct {
    prog: []Inst,
    classes: []Class,

    pub fn deinit(self: *Regex, gpa: Allocator) void {
        gpa.free(self.prog);
        gpa.free(self.classes);
    }

    /// Python `re.search(pattern, line) is not None`.
    pub fn search(self: *const Regex, gpa: Allocator, line: []const u8) MatchError!bool {
        var steps: u64 = 0;
        var start: usize = 0;
        while (start <= line.len) : (start += 1) {
            if (try self.run(gpa, 0, line, start, &steps)) return true;
        }
        return false;
    }

    const Thread = struct { pc: u32, sp: usize };

    fn run(self: *const Regex, gpa: Allocator, pc0: u32, s: []const u8, sp0: usize, steps: *u64) MatchError!bool {
        var stack: std.ArrayList(Thread) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, .{ .pc = pc0, .sp = sp0 });
        while (stack.pop()) |t0| {
            var pc = t0.pc;
            var sp = t0.sp;
            while (true) {
                steps.* += 1;
                if (steps.* > STEP_BUDGET) return error.TooSlow;
                switch (self.prog[pc]) {
                    .byte => |b| {
                        if (sp < s.len and s[sp] == b) {
                            sp += 1;
                            pc += 1;
                        } else break;
                    },
                    .any => {
                        if (sp < s.len and s[sp] != '\n') {
                            sp += 1;
                            pc += 1;
                        } else break;
                    },
                    .class => |ci| {
                        if (sp < s.len and self.classes[ci].bits[s[sp]]) {
                            sp += 1;
                            pc += 1;
                        } else break;
                    },
                    .split => |sp2| {
                        try stack.append(gpa, .{ .pc = sp2.second, .sp = sp });
                        pc = sp2.first;
                    },
                    .jmp => |to| pc = to,
                    .bol => {
                        if (sp == 0) pc += 1 else break;
                    },
                    .eol => {
                        if (sp == s.len or (sp + 1 == s.len and s[sp] == '\n')) pc += 1 else break;
                    },
                    .look => |lk| {
                        const hit = try self.run(gpa, pc + 1, s, sp, steps);
                        if (hit != lk.negative) pc = lk.next else break;
                    },
                    .look_end, .match => return true,
                }
            }
        }
        return false;
    }
};

pub fn compile(gpa: Allocator, pattern: []const u8, diag: *Diagnostic) CompileError!Regex {
    for (pattern, 0..) |b, i| {
        if (b >= 0x80) return refuse(diag, i, "a non-ASCII byte (only ASCII patterns are read)");
    }
    var c: Compiler = .{ .gpa = gpa, .pat = pattern, .diag = diag };
    errdefer c.prog.deinit(gpa);
    errdefer c.classes.deinit(gpa);
    try c.alternation(0);
    if (c.pos != pattern.len) return refuse(diag, c.pos, "an unbalanced ')'");
    try c.emit(.match);
    return .{ .prog = try c.prog.toOwnedSlice(gpa), .classes = try c.classes.toOwnedSlice(gpa) };
}

fn refuse(diag: *Diagnostic, at: usize, reason: []const u8) error{UnsupportedPattern} {
    diag.* = .{ .offset = at, .reason = reason };
    return error.UnsupportedPattern;
}

const Compiler = struct {
    gpa: Allocator,
    pat: []const u8,
    diag: *Diagnostic,
    pos: usize = 0,
    depth: u32 = 0,
    prog: std.ArrayList(Inst) = .empty,
    classes: std.ArrayList(Class) = .empty,

    fn emit(self: *Compiler, inst: Inst) Allocator.Error!void {
        try self.prog.append(self.gpa, inst);
    }

    fn here(self: *const Compiler) u32 {
        return @intCast(self.prog.items.len);
    }

    fn peek(self: *const Compiler) ?u8 {
        return if (self.pos < self.pat.len) self.pat[self.pos] else null;
    }

    /// alternation := sequence ('|' sequence)*
    fn alternation(self: *Compiler, depth: u32) CompileError!void {
        if (depth > 32) return refuse(self.diag, self.pos, "groups nested deeper than 32");
        const start = self.here();
        try self.sequence(depth);
        var jumps: std.ArrayList(u32) = .empty;
        defer jumps.deinit(self.gpa);
        while (self.peek() == '|') {
            self.pos += 1;
            // Wrap what is compiled so far: split(start_of_left, right); left; jmp end; right.
            shiftTargets(self.prog.items, start, 1);
            try self.prog.insert(self.gpa, start, .{ .split = .{ .first = start + 1, .second = 0 } });
            for (jumps.items) |*j| j.* += 1;
            try jumps.append(self.gpa, self.here());
            try self.emit(.{ .jmp = 0 });
            self.prog.items[start].split.second = self.here();
            try self.sequence(depth);
        }
        const end = self.here();
        for (jumps.items) |j| self.prog.items[j].jmp = end;
    }

    /// sequence := (atom quantifier?)*
    fn sequence(self: *Compiler, depth: u32) CompileError!void {
        while (self.peek()) |ch| {
            if (ch == '|' or ch == ')') return;
            const atom_start = self.here();
            const atom_pos = self.pos;
            const quantifiable = try self.atom(depth);
            try self.quantifier(atom_start, atom_pos, quantifiable);
        }
    }

    fn atom(self: *Compiler, depth: u32) CompileError!bool {
        const ch = self.pat[self.pos];
        switch (ch) {
            '^' => {
                self.pos += 1;
                try self.emit(.bol);
                return false;
            },
            '$' => {
                self.pos += 1;
                try self.emit(.eol);
                return false;
            },
            '.' => {
                self.pos += 1;
                try self.emit(.any);
                return true;
            },
            '[' => {
                try self.class();
                return true;
            },
            '(' => {
                self.pos += 1;
                if (self.peek() == '?') {
                    const kind = if (self.pos + 1 < self.pat.len) self.pat[self.pos + 1] else 0;
                    switch (kind) {
                        ':' => self.pos += 2,
                        '=', '!' => {
                            self.pos += 2;
                            const at = self.here();
                            try self.emit(.{ .look = .{ .negative = kind == '!', .next = 0 } });
                            try self.alternation(depth + 1);
                            if (self.peek() != ')') return refuse(self.diag, self.pos, "a '(' without its ')'");
                            self.pos += 1;
                            try self.emit(.look_end);
                            self.prog.items[at].look.next = self.here();
                            return false;
                        },
                        else => return refuse(self.diag, self.pos, "a '(?' form other than (?:, (?= and (?!"),
                    }
                }
                try self.alternation(depth + 1);
                if (self.peek() != ')') return refuse(self.diag, self.pos, "a '(' without its ')'");
                self.pos += 1;
                return true;
            },
            '*', '+', '?', '{' => return refuse(self.diag, self.pos, "a quantifier with nothing to repeat"),
            '\\' => {
                const cls = try self.escape();
                switch (cls) {
                    .byte => |b| try self.emit(.{ .byte = b }),
                    .class => |c| {
                        try self.classes.append(self.gpa, c);
                        try self.emit(.{ .class = @intCast(self.classes.items.len - 1) });
                    },
                }
                return true;
            },
            else => {
                self.pos += 1;
                try self.emit(.{ .byte = ch });
                return true;
            },
        }
    }

    const Escaped = union(enum) { byte: u8, class: Class };

    fn escape(self: *Compiler) CompileError!Escaped {
        self.pos += 1;
        const e = self.peek() orelse return refuse(self.diag, self.pos - 1, "a trailing backslash");
        self.pos += 1;
        return switch (e) {
            'd', 'D', 'w', 'W', 's', 'S' => .{ .class = shorthand(e) },
            't' => .{ .byte = '\t' },
            'n' => .{ .byte = '\n' },
            'r' => .{ .byte = '\r' },
            '.', '\\', '[', ']', '(', ')', '{', '}', '*', '+', '?', '|', '^', '$', '/', '-', ' ', '=', ':', '"', '\'', '#', ',', '<', '>', '@', '%', '&', '!', '_', '~' => .{ .byte = e },
            else => refuse(self.diag, self.pos - 2, "an escape that is not \\d \\D \\w \\W \\s \\S \\t \\n \\r or escaped punctuation"),
        };
    }

    fn class(self: *Compiler) CompileError!void {
        const open = self.pos;
        self.pos += 1;
        var c: Class = .{ .bits = @splat(false) };
        var negated = false;
        if (self.peek() == '^') {
            negated = true;
            self.pos += 1;
        }
        var first = true;
        while (true) {
            const ch = self.peek() orelse return refuse(self.diag, open, "a '[' without its ']'");
            if (ch == ']' and !first) {
                self.pos += 1;
                break;
            }
            first = false;
            var lo: u8 = ch;
            if (ch == '\\') {
                switch (try self.escape()) {
                    .class => |sc| {
                        for (sc.bits, 0..) |on, i| c.bits[i] = c.bits[i] or on;
                        continue;
                    },
                    .byte => |b| lo = b,
                }
            } else {
                if (ch == '[' and self.pos + 1 < self.pat.len and self.pat[self.pos + 1] == ':')
                    return refuse(self.diag, self.pos, "a POSIX class [: :] (Python has none)");
                self.pos += 1;
            }
            var hi: u8 = lo;
            if (self.peek() == '-' and self.pos + 1 < self.pat.len and self.pat[self.pos + 1] != ']') {
                self.pos += 1;
                const h = self.peek().?;
                if (h == '\\') {
                    switch (try self.escape()) {
                        .class => return refuse(self.diag, self.pos, "a range that ends in a class"),
                        .byte => |b| hi = b,
                    }
                } else {
                    self.pos += 1;
                    hi = h;
                }
                if (hi < lo) return refuse(self.diag, self.pos, "a range whose end is below its start");
            }
            var b: usize = lo;
            while (b <= hi) : (b += 1) c.bits[b] = true;
        }
        if (negated) {
            for (&c.bits) |*on| on.* = !on.*;
        }
        try self.classes.append(self.gpa, c);
        try self.emit(.{ .class = @intCast(self.classes.items.len - 1) });
    }

    fn quantifier(self: *Compiler, atom_start: u32, atom_pos: usize, quantifiable: bool) CompileError!void {
        const q = self.peek() orelse return;
        var min: u32 = 0;
        var max: ?u32 = null;
        switch (q) {
            '*' => self.pos += 1,
            '+' => {
                self.pos += 1;
                min = 1;
            },
            '?' => {
                self.pos += 1;
                max = 1;
            },
            '{' => {
                const close = std.mem.indexOfScalarPos(u8, self.pat, self.pos, '}') orelse
                    return refuse(self.diag, self.pos, "a '{' without its '}' (write \\{ for the character)");
                const body = self.pat[self.pos + 1 .. close];
                const comma = std.mem.indexOfScalar(u8, body, ',');
                const lo_txt = if (comma) |k| body[0..k] else body;
                min = std.fmt.parseInt(u32, lo_txt, 10) catch return refuse(self.diag, self.pos, "a '{m,n}' that is not numbers");
                if (comma) |k| {
                    const hi_txt = body[k + 1 ..];
                    max = if (hi_txt.len == 0) null else std.fmt.parseInt(u32, hi_txt, 10) catch
                        return refuse(self.diag, self.pos, "a '{m,n}' that is not numbers");
                } else max = min;
                if (min > MAX_REPEAT or (max orelse 0) > MAX_REPEAT) return refuse(self.diag, self.pos, "a repeat count above 100");
                if (max) |m| if (m < min) return refuse(self.diag, self.pos, "a '{m,n}' with n below m");
                self.pos = close + 1;
            },
            else => return,
        }
        if (!quantifiable) return refuse(self.diag, atom_pos, "a quantifier on an anchor or a lookahead");
        var lazy = false;
        if (self.peek() == '?') {
            lazy = true;
            self.pos += 1;
        }
        if (self.peek()) |n| if (n == '*' or n == '+' or n == '{' or (n == '?' and !lazy))
            return refuse(self.diag, self.pos, "a second quantifier on one atom");

        // Lift the atom out and re-emit it: `min` copies, then (max - min) optional copies or one loop.
        const body = try self.gpa.dupe(Inst, self.prog.items[atom_start..]);
        defer self.gpa.free(body);
        self.prog.shrinkRetainingCapacity(atom_start);
        var k: u32 = 0;
        while (k < min) : (k += 1) try self.copyAtom(body, atom_start);
        if (max) |m| {
            var j: u32 = min;
            while (j < m) : (j += 1) {
                const split_at = self.here();
                try self.emit(.{ .split = .{ .first = 0, .second = 0 } });
                try self.copyAtom(body, atom_start);
                const after = self.here();
                self.prog.items[split_at].split = if (lazy) .{ .first = after, .second = split_at + 1 } else .{ .first = split_at + 1, .second = after };
            }
        } else {
            const loop_at = self.here();
            try self.emit(.{ .split = .{ .first = 0, .second = 0 } });
            try self.copyAtom(body, atom_start);
            try self.emit(.{ .jmp = loop_at });
            const after = self.here();
            self.prog.items[loop_at].split = if (lazy) .{ .first = after, .second = loop_at + 1 } else .{ .first = loop_at + 1, .second = after };
        }
    }

    /// Appends a copy of `body` (compiled at `old_base`), moving its internal jump targets to the new place.
    fn copyAtom(self: *Compiler, body: []const Inst, old_base: u32) Allocator.Error!void {
        const new_base = self.here();
        for (body) |inst| try self.emit(inst);
        const copied = self.prog.items[new_base..];
        for (copied) |*inst| relocate(inst, old_base, new_base);
    }
};

fn relocate(inst: *Inst, old_base: u32, new_base: u32) void {
    const move = struct {
        fn f(t: *u32, ob: u32, nb: u32) void {
            t.* = t.* - ob + nb;
        }
    }.f;
    switch (inst.*) {
        .split => |*s| {
            move(&s.first, old_base, new_base);
            move(&s.second, old_base, new_base);
        },
        .jmp => |*t| move(t, old_base, new_base),
        .look => |*l| move(&l.next, old_base, new_base),
        else => {},
    }
}

/// After inserting `n` instructions at `from`, every target at or past `from` moves by `n`.
fn shiftTargets(prog: []Inst, from: u32, n: u32) void {
    for (prog) |*inst| {
        switch (inst.*) {
            .split => |*s| {
                if (s.first >= from) s.first += n;
                if (s.second >= from) s.second += n;
            },
            .jmp => |*t| if (t.* >= from) {
                t.* += n;
            },
            .look => |*l| if (l.next >= from) {
                l.next += n;
            },
            else => {},
        }
    }
}

fn shorthand(e: u8) Class {
    var c: Class = .{ .bits = @splat(false) };
    const lower = std.ascii.toLower(e);
    for (0..128) |i| {
        const b: u8 = @intCast(i);
        c.bits[i] = switch (lower) {
            'd' => std.ascii.isDigit(b),
            'w' => std.ascii.isAlphanumeric(b) or b == '_',
            's' => b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == 0x0b or b == 0x0c,
            else => unreachable,
        };
    }
    if (std.ascii.isUpper(e)) {
        for (&c.bits) |*on| on.* = !on.*;
    }
    return c;
}
