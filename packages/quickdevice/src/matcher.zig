//! `quickdevice` recipe matcher facade over the pure-Zig `devmatch` module (design rev 3).
//!
//! Exact match on detected values plus an explicit `fallback` chain. There are no globs,
//! ranges, scores or priority numbers: `specificity_score` stays in `MatchResult` only as a
//! deprecated field that is always 0. Whole-set validation is `devmatch.seal`, selection is
//! `devmatch.select`, and the matching root-to-winner ordering is `devmatch.chain`.

const std = @import("std");
pub const profile = @import("profile.zig");
pub const yaml = @import("yaml.zig");
pub const devmatch = @import("devmatch.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = profile.DeviceProfile;

pub const TargetSpec = devmatch.Target;
pub const Entry = devmatch.Entry;
pub const SealedSet = devmatch.SealedSet;
pub const SealConflict = devmatch.SealConflict;
pub const SealError = devmatch.SealError;
pub const ParseError = devmatch.ParseError;
pub const ParsedTarget = devmatch.ParsedTarget;
pub const MatchProfile = devmatch.MatchProfile;
pub const MatchOutcome = devmatch.MatchOutcome;

pub const MatchResult = struct {
    matched: bool,
    /// Deprecated: always 0. Ordering is the fallback chain (`seal` -> `chain`/`select`).
    specificity_score: u32 = 0,
    mismatch_predicate: ?[:0]const u8 = null,
    mismatch_reason: ?[:0]const u8 = null,
    mismatch_detail: ?[]const u8 = null,
    mismatch_origin: ?profile.Origin = null,

    pub fn formatDetail(self: *const MatchResult, buf: []u8) ?[]const u8 {
        const det = self.mismatch_detail orelse return null;
        if (self.mismatch_origin) |orig| {
            return std.fmt.bufPrint(buf, "{s} ({s})", .{ det, @tagName(orig) }) catch det;
        }
        return det;
    }
};

fn toResult(outcome: MatchOutcome) MatchResult {
    return .{
        .matched = outcome.matched,
        .specificity_score = 0,
        .mismatch_predicate = outcome.mismatch_predicate,
        .mismatch_reason = outcome.mismatch_reason,
        .mismatch_detail = outcome.mismatch_detail,
        .mismatch_origin = outcome.mismatch_origin,
    };
}

/// Evaluates `target` against a borrowed `MatchProfile` (single active endpoint rule).
pub fn matchView(view: *const MatchProfile, target: *const TargetSpec) MatchResult {
    return toResult(devmatch.accepts(view, target));
}

/// Evaluates `target` against a `DeviceProfile` projected to a `MatchProfile`.
pub fn match(device: *const DeviceProfile, target: *const TargetSpec) MatchResult {
    const view = MatchProfile.fromDeviceProfile(device);
    return matchView(&view, target);
}

/// Parses a recipe or standalone target document with `devmatch.parseTargetYaml`.
pub fn parseTargetSpecFromYaml(allocator: Allocator, yaml_text: []const u8) ParseError!ParsedTarget {
    return devmatch.parseTargetYaml(allocator, yaml_text);
}

pub fn seal(entries: []const Entry, conflict_out: ?*SealConflict) SealError!SealedSet {
    return devmatch.seal(entries, conflict_out);
}

pub fn select(sealed: SealedSet, view: *const MatchProfile) ?usize {
    return devmatch.select(sealed, view);
}

pub fn selectWithEndpoint(sealed: SealedSet, view: *const MatchProfile, explicit_endpoint: ?[]const u8) ?usize {
    return devmatch.selectWithEndpoint(sealed, view, explicit_endpoint);
}

pub fn chain(allocator: Allocator, sealed: SealedSet, view: *const MatchProfile) Allocator.Error![]usize {
    return devmatch.chain(allocator, sealed, view);
}

pub fn chainWithEndpoint(allocator: Allocator, sealed: SealedSet, view: *const MatchProfile, explicit_endpoint: ?[]const u8) Allocator.Error![]usize {
    return devmatch.chainWithEndpoint(allocator, sealed, view, explicit_endpoint);
}
