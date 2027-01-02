// SPDX-License-Identifier: Apache-2.0
//! Single publish-time and on-demand license compliance gate (`license-gate` rev 3, D1-D6).
//!
//! Invariant 4: `publishLicenseGate` is the ONLY function that decides whether a license
//! blocks. ONLY `qpk publish`, `qpk publish --check`, and `qpk licenses` call it.
//! - Step 1: Walk + `coverEntry` on the checked project tree (`validate_dir` from ODB HEAD
//!   for publish; live project root for `qpk licenses`), applying root policy waivers.
//! - Step 2 (D6(b')): For every locked dependency (all kinds including `weights` and `assets`,
//!   per D3(a)), verify the worktree's installed store `.quickpack/.qpk-lock` matches
//!   `quickpack.lock` (`sha256` + `kind`) BEFORE scanning, then walk + `coverEntry` each slot
//!   while ignoring (and recording) any dependency-local `waive:` entries (W1).
//! - Step 3 (D4(a)): In `.publish` mode, when locked dependencies exist, generate
//!   `THIRD_PARTY_NOTICES.md` via `generateNotices` (using `declaredLicense`) and verify
//!   byte-for-byte parity with `THIRD_PARTY_NOTICES.md` committed at HEAD.
//! - Step 4: `.publish` blocks on any denied finding, refusal, or notices drift; `.report`
//!   (`qpk licenses`) prints the same report and exits 2 on the same condition.

const std = @import("std");
const fsopen = @import("fsopen");
const address = @import("address.zig");
const process_scope = @import("process_scope.zig");
const cli_args = @import("cli_args.zig");
const fetcher = @import("fetcher.zig");
const receipt_mod = @import("receipt.zig");
const license = @import("license.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const semver = @import("semver.zig");
const store = @import("store.zig");
const trust = @import("trust.zig");

const Allocator = std.mem.Allocator;

pub const Mode = enum {
    publish,
    report,
};

pub const GateOptions = struct {
    project_name: []const u8,
    project_version: ?[]const u8,
    project_dir: *const store.Dir,
    store_opt: ?*const store.Store,
    entries: []const manifest.LockEntry,
    /// Optional Lock v4 section key when `entries` comes from a sectioned lockfile.
    section_key: ?[]const u8 = null,
    policy: ?*const license.LicensePolicy,
    /// Optional root manifest for dependency-level citation/bibtex overrides in `CITATIONS.md`.
    manifest_opt: ?*const manifest.Manifest = null,
    mode: Mode,
    /// When true in `.report` mode (e.g. `qpk licenses -g`), skips auditing the synthetic
    /// global container root itself (which has no project `LICENSE`) while still auditing
    /// every locked dependency strictly. Ignored in `.publish` mode.
    skip_project_root: bool = false,
    /// The folder of the package, if it is one of an official repository. Then its files, its
    /// `package.license` and its NOTICE must agree (`license.checkOwnPackage`). Its path lies in `project_dir`.
    own_dir: ?*const store.Dir = null,
};

pub const DepResult = struct {
    name: []u8,
    kind: manifest.DepKind,
    transitive: bool,
    missing: bool = false,
    report: ?license.LicenseReport = null,

    pub fn deinit(self: *DepResult, a: Allocator) void {
        a.free(self.name);
        if (self.report) |*r| r.deinit();
    }
};

pub const GateReport = struct {
    allocator: Allocator,
    project_name: []u8,
    skipped_project_root: bool = false,
    project_report: license.LicenseReport,
    own_report: ?license.OwnReport = null,
    deps: std.ArrayListUnmanaged(DepResult) = .empty,
    store_mismatch: bool = false,
    store_mismatch_reason: ?[]u8 = null,
    notices_checked: bool = false,
    notices_mismatch: bool = false,
    notices_reason: ?[]u8 = null,
    citations_checked: bool = false,
    citations_mismatch: bool = false,
    citations_reason: ?[]u8 = null,
    blocked_count: usize = 0,
    missing_count: usize = 0,

    pub fn deinit(self: *GateReport) void {
        self.allocator.free(self.project_name);
        self.project_report.deinit();
        if (self.own_report) |*r| r.deinit();
        for (self.deps.items) |*d| d.deinit(self.allocator);
        self.deps.deinit(self.allocator);
        if (self.store_mismatch_reason) |r| self.allocator.free(r);
        if (self.notices_reason) |r| self.allocator.free(r);
        if (self.citations_reason) |r| self.allocator.free(r);
    }

    pub fn isBlocked(self: *const GateReport) bool {
        return self.blocked_count > 0 or self.missing_count > 0 or self.store_mismatch or self.notices_mismatch or self.citations_mismatch;
    }

    pub fn print(self: *const GateReport, mode: Mode) void {
        switch (mode) {
            .report => self.printReportMode(),
            .publish => self.printPublishMode(),
        }
    }

    fn printReportMode(self: *const GateReport) void {
        std.debug.print("License Compliance & Attribution Audit ({d} locked package(s)):\n", .{self.deps.items.len});

        // Root project summary
        if (self.skipped_project_root) {
            std.debug.print("  [global] {s}: container (auditing locked packages only)\n", .{self.project_name});
        } else {
            const proj_spdx = self.project_report.primary_license orelse "MISSING";
            const proj_origin: []const u8 = if (self.project_report.primary_from_readme) " (from README.md)" else "";
            const proj_status = if (self.project_report.blocked) "BLOCKED" else "OK";
            std.debug.print("  [project] {s}: spdx={s}{s}, category={s}, license_file={s}, notice={s}, scanned={d}, exempt={d}, refused={d} -> {s}\n", .{
                self.project_name,
                proj_spdx,
                proj_origin,
                self.project_report.primary_category.asString(),
                if (self.project_report.has_license_file) "yes" else "no",
                if (self.project_report.has_notice_file) "yes" else "no",
                self.project_report.scanned,
                self.project_report.exempt.items.len,
                self.project_report.refused.items.len,
                proj_status,
            });
            for (self.project_report.applied_waivers.items) |w| {
                std.debug.print("    waived ({s}:{s} sha256={s}): {s}\n", .{ w.package, w.path, w.sha256[0..@min(w.sha256.len, 12)], w.reason });
            }
            for (self.project_report.exempt.items) |ex| {
                std.debug.print("    exempt ({s}): {s} ({s})\n", .{ ex.path, ex.rule_id, ex.reason });
            }
            if (self.project_report.blocked) {
                std.debug.print("    reason ({s}): detected '{s}' — {s}\n", .{
                    self.project_report.block_path orelse self.project_name,
                    self.project_report.block_spdx orelse "UNKNOWN",
                    self.project_report.block_reason orelse "disallowed by licenses policy",
                });
            }
        }

        // Locked dependencies
        for (self.deps.items) |*d| {
            if (d.missing) {
                std.debug.print("  [{s}] {s} ({s}): NOT INSTALLED\n", .{
                    d.kind.sectionPrefix(),
                    d.name,
                    if (d.transitive) "transitive" else "direct",
                });
                continue;
            }
            const rep = &d.report.?;
            const spdx = rep.primary_license orelse "MISSING";
            const origin: []const u8 = if (rep.primary_from_readme) " (from README.md)" else "";
            const status = if (rep.blocked) "BLOCKED" else "OK";
            std.debug.print("  [{s}] {s} ({s}): spdx={s}{s}, category={s}, license_file={s}, notice={s} -> {s}\n", .{
                d.kind.sectionPrefix(),
                d.name,
                if (d.transitive) "transitive" else "direct",
                spdx,
                origin,
                rep.primary_category.asString(),
                if (rep.has_license_file) "yes" else "no",
                if (rep.has_notice_file) "yes" else "no",
                status,
            });
            for (rep.ignored_waivers.items) |iw| {
                std.debug.print("    ignored dependency waiver ({s}:{s}): {s}\n", .{ iw.package, iw.path, iw.reason });
            }
            for (rep.applied_waivers.items) |w| {
                std.debug.print("    waived ({s}:{s} sha256={s}): {s}\n", .{ w.package, w.path, w.sha256[0..@min(w.sha256.len, 12)], w.reason });
            }
            for (rep.exempt.items) |ex| {
                std.debug.print("    exempt ({s}): {s} ({s})\n", .{ ex.path, ex.rule_id, ex.reason });
            }
            if (rep.blocked) {
                std.debug.print("    reason ({s}): detected '{s}' — {s}\n", .{
                    rep.block_path orelse d.name,
                    rep.block_spdx orelse "UNKNOWN",
                    rep.block_reason orelse "disallowed by licenses policy",
                });
            }
        }
        if (self.store_mismatch) {
            if (self.store_mismatch_reason) |why| {
                std.debug.print("  [store] MISMATCH: {s}\n", .{why});
            } else {
                std.debug.print("  [store] MISMATCH: installed store does not match quickpack.lock — run {f}\n", .{process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }})});
            }
        }
    }

    fn printPublishMode(self: *const GateReport) void {
        for (self.project_report.warnings.items) |wmsg| {
            std.debug.print("qpk: [LICENSE WARN] {s}: {s}\n", .{ self.project_name, wmsg });
        }
        for (self.project_report.applied_waivers.items) |w| {
            std.debug.print("qpk: [LICENSE WAIVED] {s}:{s} (sha256={s}): {s}\n", .{
                w.package,
                w.path,
                w.sha256[0..@min(w.sha256.len, 12)],
                w.reason,
            });
        }
        if (self.project_report.blocked) {
            std.debug.print("qpk: [LICENSE BLOCKED] '{s}' ({s}): detected '{s}' — {s}\n", .{
                self.project_name,
                self.project_report.block_path orelse self.project_name,
                self.project_report.block_spdx orelse "UNKNOWN",
                self.project_report.block_reason orelse "disallowed license",
            });
        }
        if (self.own_report) |*own| for (own.problems.items) |problem| {
            std.debug.print("qpk: [LICENSE BLOCKED] '{s}': {s}\n", .{ self.project_name, problem });
        };
        for (self.deps.items) |*d| {
            if (d.report) |*rep| {
                for (rep.ignored_waivers.items) |iw| {
                    std.debug.print("qpk: [LICENSE WARN] ignored dependency waiver in '{s}' ({s}): {s}\n", .{
                        iw.package,
                        iw.path,
                        iw.reason,
                    });
                }
                for (rep.applied_waivers.items) |w| {
                    std.debug.print("qpk: [LICENSE WAIVED] {s}:{s} (sha256={s}): {s}\n", .{
                        w.package,
                        w.path,
                        w.sha256[0..@min(w.sha256.len, 12)],
                        w.reason,
                    });
                }
                if (rep.blocked) {
                    std.debug.print("qpk: [LICENSE BLOCKED] '{s}' ({s}): detected '{s}' — {s}\n", .{
                        d.name,
                        rep.block_path orelse d.name,
                        rep.block_spdx orelse "UNKNOWN",
                        rep.block_reason orelse "disallowed license",
                    });
                }
            }
        }
        if (self.notices_mismatch) {
            if (self.notices_reason) |why| {
                std.debug.print("qpk publish: {s}\n", .{why});
            } else {
                std.debug.print("qpk publish: THIRD_PARTY_NOTICES.md is out of date — run {f} and commit\n", .{process_scope.here(&.{.{ .id = .notices, .args = &.{"--write"} }})});
            }
        }
        if (self.citations_mismatch) {
            if (self.citations_reason) |why| {
                std.debug.print("qpk publish: {s}\n", .{why});
            } else {
                std.debug.print("qpk publish: CITATIONS.md is out of date — run {f} and commit\n", .{process_scope.here(&.{.{ .id = .citations, .args = &.{"--write"} }})});
            }
        }
    }
};

/// Why a generated file at HEAD is refused, and the command that writes it again.
fn staleFileReason(allocator: Allocator, why: []const u8, id: cli_args.CommandId) error{OutOfMemory}![]u8 {
    return std.fmt.allocPrint(allocator, "{s} {f} and commit", .{ why, process_scope.here(&.{.{ .id = id, .args = &.{"--write"} }}) });
}

/// The same for a file that is there and differs. A line with a login comes first: writing the file again
/// does not take it out of the history of the repository.
fn differentFileReason(allocator: Allocator, file: []const u8, committed: []const u8, why: []const u8, id: cli_args.CommandId) error{OutOfMemory}![]u8 {
    var lines = std.mem.splitScalar(u8, committed, '\n');
    var number: usize = 1;
    while (lines.next()) |line| : (number += 1) {
        if (!address.holdsLogin(line)) continue;
        return std.fmt.allocPrint(allocator, "{s} at HEAD, line {d}, has an address with a login — make a new password or token, run {f} and commit", .{
            file, number, process_scope.here(&.{.{ .id = id, .args = &.{"--write"} }}),
        });
    }
    return staleFileReason(allocator, why, id);
}

const LoadedStoreLock = struct {
    read: lock_reader.Read,
    section: ?*const manifest.LockSection,

    fn deinit(self: *LoadedStoreLock, allocator: Allocator) void {
        self.read.deinit(allocator);
    }
};

fn loadStoreLock(
    allocator: Allocator,
    st: *const store.Store,
    section_key: ?[]const u8,
    mode: Mode,
    out_reason: *?[]u8,
) error{ OutOfMemory, StoreMismatch }!LoadedStoreLock {
    const prefix = if (mode == .publish) "qpk publish" else "qpk licenses";
    var store_lock = lock_reader.read(allocator, st.fd, ".qpk-lock", store.STORE_LOCK_DISPLAY_PATH, .{
        .command = "",
        .invocation = process_scope.invocation(),
        .missing = .refuse,
        .legacy_v1 = if (mode == .report) .allow else .refuse,
        .v4 = if (mode == .report) .allow else .refuse,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            const msg = try std.fmt.allocPrint(allocator, "installed store lock '.quickpack/.qpk-lock' is missing or unreadable — run {f}", .{process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }})});
            if (mode == .publish) {
                defer allocator.free(msg);
                std.debug.print("{s}: {s}\n", .{ prefix, msg });
            } else {
                out_reason.* = msg;
            }
            return error.StoreMismatch;
        },
    };
    errdefer store_lock.deinit(allocator);

    const store_sec: ?*const manifest.LockSection = if (store_lock.lock.isLegacy()) null else blk: {
        const sk = section_key orelse {
            // Read-only `qpk licenses` allows inspecting legacy unsectioned lockfiles (`section_key == null`)
            // against a v4 store; entry verification matches `kind` + `sha256` and re-hashes bytes on disk.
            if (mode == .report) break :blk null;
            std.debug.print("{s}: installed store lock '.quickpack/.qpk-lock' is v4 but no target section was selected — run {f}\n", .{ prefix, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
            return error.StoreMismatch;
        };
        for (store_lock.lock.sections.items) |*sec| {
            if (std.mem.eql(u8, sec.key, sk)) break :blk sec;
        }
        const msg = try std.fmt.allocPrint(allocator, "installed store lock '.quickpack/.qpk-lock' is missing section '{s}' — run {f}", .{ sk, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
        if (mode == .publish) {
            defer allocator.free(msg);
            std.debug.print("{s}: {s}\n", .{ prefix, msg });
        } else {
            out_reason.* = msg;
        }
        return error.StoreMismatch;
    };

    return .{ .read = store_lock, .section = store_sec };
}

fn verifyEntryMatchesStoreLock(
    allocator: Allocator,
    loaded: *const LoadedStoreLock,
    e: *const manifest.LockEntry,
    section_key: ?[]const u8,
    mode: Mode,
    out_reason: *?[]u8,
) error{ OutOfMemory, StoreMismatch }!void {
    const prefix = if (mode == .publish) "qpk publish" else "qpk licenses";
    const se_opt: ?*const manifest.LockEntry = if (loaded.section) |sec|
        sec.findEntry(e.name)
    else if (loaded.read.lock.isLegacy()) blk_leg: {
        for (loaded.read.lock.defaultEntries()) |*cand| {
            if (std.mem.eql(u8, cand.name, e.name)) break :blk_leg cand;
        }
        break :blk_leg null;
    } else blk_v4_leg: {
        // Only reachable in `.report` mode when `quickpack.lock` is legacy unsectioned (`section_key == null`)
        // and `.quickpack/.qpk-lock` is Lock v4: prefer a section whose entry matches `name`, `kind`, and `sha256`.
        var name_fallback: ?*const manifest.LockEntry = null;
        for (loaded.read.lock.sections.items) |*sec| {
            if (sec.findEntry(e.name)) |cand| {
                if (cand.kind == e.kind and std.mem.eql(u8, cand.sha256, e.sha256)) break :blk_v4_leg cand;
                if (name_fallback == null) name_fallback = cand;
            }
        }
        break :blk_v4_leg name_fallback;
    };
    const se = se_opt orelse {
        const msg = try std.fmt.allocPrint(allocator, "installed store is missing entry for '{s}' — run {f}", .{ e.name, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
        if (mode == .publish) {
            defer allocator.free(msg);
            std.debug.print("{s}: {s}\n", .{ prefix, msg });
        } else {
            out_reason.* = msg;
        }
        return error.StoreMismatch;
    };
    if (se.kind != e.kind or !std.mem.eql(u8, se.sha256, e.sha256)) {
        const msg = if (section_key) |sk|
            try std.fmt.allocPrint(allocator, "installed store for '{s}' does not match quickpack.lock (HashMismatch for section {s}) — run {f}", .{ e.name, sk, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) })
        else
            try std.fmt.allocPrint(allocator, "installed store for '{s}' does not match quickpack.lock (HashMismatch) — run {f}", .{ e.name, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
        if (mode == .publish) {
            defer allocator.free(msg);
            std.debug.print("{s}: {s}\n", .{ prefix, msg });
        } else {
            out_reason.* = msg;
        }
        return error.StoreMismatch;
    }
}

fn verifyEntryAgainstStoreLock(
    allocator: Allocator,
    st: *const store.Store,
    loaded_opt: *?LoadedStoreLock,
    e: *const manifest.LockEntry,
    section_key: ?[]const u8,
    mode: Mode,
    out_reason: *?[]u8,
) error{ OutOfMemory, StoreMismatch }!void {
    if (loaded_opt.* == null) {
        loaded_opt.* = try loadStoreLock(allocator, st, section_key, mode, out_reason);
    }
    try verifyEntryMatchesStoreLock(allocator, &loaded_opt.*.?, e, section_key, mode, out_reason);
}

/// Runs the single license gate over the checked project tree, every locked dependency in
/// the worktree store (verified against `.quickpack/.qpk-lock` in both `.publish` and `.report`
/// modes), and (in `.publish` mode) verifies committed `THIRD_PARTY_NOTICES.md` parity.
pub fn publishLicenseGate(
    allocator: Allocator,
    io: std.Io,
    opts: GateOptions,
) !GateReport {
    // Step 1: Check published / project tree with root policy waivers (skipped ONLY for
    // the synthetic global container in `.report` mode; NEVER skipped in `.publish` mode).
    const skip_root = opts.skip_project_root and opts.mode == .report;
    const proj_name_dup = try allocator.dupe(u8, opts.project_name);
    var gate: GateReport = .{
        .allocator = allocator,
        .project_name = proj_name_dup,
        .skipped_project_root = skip_root,
        .project_report = if (skip_root)
            license.LicenseReport.init(allocator)
        else
            license.checkPackageTree(allocator, opts.project_dir, opts.policy, .{
                .package_name = opts.project_name,
                .is_dependency = false,
                .exempt_root_store_dirs = (opts.mode == .report),
            }) catch |err| {
                allocator.free(proj_name_dup);
                return err;
            },
    };
    errdefer gate.deinit();

    if (gate.project_report.blocked) {
        gate.blocked_count += 1;
    }
    if (opts.own_dir) |dir| {
        gate.own_report = try license.checkOwnPackage(allocator, dir, opts.project_name, &gate.project_report);
        if (gate.own_report.?.problems.items.len > 0) gate.blocked_count += 1;
    }

    // Step 2: Check every locked dependency (all kinds: libs, kernels, backends, plugins, weights, assets).
    if (opts.entries.len > 0) {
        if (opts.store_opt == null) {
            if (opts.mode == .publish) {
                std.debug.print("qpk publish: package store not installed — run {f}\n", .{process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }})});
                return error.NotInstalled;
            }
            for (opts.entries) |*e| {
                const name_copy = try allocator.dupe(u8, e.name);
                errdefer allocator.free(name_copy);
                try gate.deps.append(allocator, .{
                    .name = name_copy,
                    .kind = e.kind,
                    .transitive = e.isTransitive(),
                    .missing = true,
                    .report = null,
                });
                gate.missing_count += 1;
            }
        } else {
            const st = opts.store_opt.?;

            // Pre-verify every locked slot exists (and is not a symlink) and matches
            // `.quickpack/.qpk-lock` BEFORE scanning any bytes (D6(b')), so missing-slot,
            // symlink, and per-section digest mismatch errors are reported in entry order.
            var loaded_lock_opt: ?LoadedStoreLock = null;
            defer if (loaded_lock_opt) |*ll| ll.deinit(allocator);

            for (opts.entries) |*e| {
                var opened_pkg = try st.openPackage(e.kind, e.name);
                defer opened_pkg.deinit(allocator);
                switch (opened_pkg) {
                    .ok => {},
                    .missing => {
                        if (opts.mode == .publish) {
                            std.debug.print("qpk publish: package '{s}' not installed — run {f}\n", .{ e.name, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
                            return error.NotInstalled;
                        }
                        const name_copy = try allocator.dupe(u8, e.name);
                        errdefer allocator.free(name_copy);
                        try gate.deps.append(allocator, .{
                            .name = name_copy,
                            .kind = e.kind,
                            .transitive = e.isTransitive(),
                            .missing = true,
                            .report = null,
                        });
                        gate.missing_count += 1;
                        continue;
                    },
                    .wrong_type => |issue| {
                        if (opts.mode == .publish) {
                            std.debug.print("qpk publish: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        } else {
                            std.debug.print("qpk licenses: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        }
                        return error.PathEscape;
                    },
                    .unreadable => |issue| {
                        if (opts.mode == .publish) {
                            std.debug.print("qpk publish: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        } else {
                            std.debug.print("qpk licenses: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        }
                        return error.IoFailed;
                    },
                }

                if (!gate.store_mismatch) {
                    verifyEntryAgainstStoreLock(allocator, st, &loaded_lock_opt, e, opts.section_key, opts.mode, &gate.store_mismatch_reason) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.StoreMismatch => {
                            if (opts.mode == .publish) return error.StoreMismatch;
                            gate.store_mismatch = true;
                        },
                    };
                }
            }

            if (gate.store_mismatch) return gate;

            if (gate.missing_count == 0) {
                var rec = receipt_mod.Receipt.readOptionalFromStoreFd(allocator, st.fd) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.PathEscape => return error.PathEscape,
                    else => return error.HashMismatch,
                };
                defer rec.deinit();
                for (opts.entries) |*e| {
                    var opened_pkg = try st.openPackage(e.kind, e.name);
                    defer opened_pkg.deinit(allocator);
                    const pkg = switch (opened_pkg) {
                        .ok => |*d| d,
                        .missing => {
                            if (opts.mode == .publish) {
                                std.debug.print("qpk publish: package '{s}' not installed — run {f}\n", .{ e.name, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
                            } else {
                                std.debug.print("qpk licenses: package '{s}' not installed — run {f}\n", .{ e.name, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
                            }
                            return error.NotInstalled;
                        },
                        .wrong_type => |issue| {
                            if (opts.mode == .publish) {
                                std.debug.print("qpk publish: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                            } else {
                                std.debug.print("qpk licenses: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                            }
                            return error.PathEscape;
                        },
                        .unreadable => |issue| {
                            if (opts.mode == .publish) {
                                std.debug.print("qpk publish: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                            } else {
                                std.debug.print("qpk licenses: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                            }
                            return error.IoFailed;
                        },
                    };

                    const dep_blocked = blk: {
                        try gate.deps.ensureUnusedCapacity(allocator, 1);
                        const dep_name_dup = try allocator.dupe(u8, e.name);
                        errdefer allocator.free(dep_name_dup);

                        const dep_rep = try license.checkPackageTree(allocator, pkg, opts.policy, .{
                            .package_name = e.name,
                            .is_dependency = true,
                            .exempt_root_store_dirs = false,
                        });

                        if (dep_rep.blocked) {
                            gate.blocked_count += 1;
                        }
                        const blocked = dep_rep.blocked;
                        gate.deps.appendAssumeCapacity(.{
                            .name = dep_name_dup,
                            .kind = e.kind,
                            .transitive = e.isTransitive(),
                            .missing = false,
                            .report = dep_rep,
                        });
                        break :blk blocked;
                    };

                    // Preserve per-slot byte digest verification (#1026 / #1101) so hand-editing
                    // an installed dependency while keeping `.quickpack/.qpk-lock` untouched fails
                    // closed in both `qpk publish` and `qpk licenses`.
                    if (!dep_blocked) {
                        _ = try lock_reader.requirePin(e, process_scope.invocation());
                        var digest_out = try fetcher.verifyLockedDigest(allocator, pkg, e, opts.section_key, &rec);
                        defer digest_out.deinit(allocator);
                        switch (digest_out) {
                            .match => {},
                            .not_built => if (opts.mode == .publish) {
                                std.debug.print("qpk publish: {s} is not built; run {f}\n", .{ e.name, process_scope.here(&.{.{ .id = .install }}) });
                                return error.NotBuilt;
                            },
                            .mismatch => {
                                const msg = if (opts.section_key) |sk|
                                    try std.fmt.allocPrint(allocator, "installed store for '{s}' does not match quickpack.lock (HashMismatch for section {s}) — run {f}", .{ e.name, sk, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) })
                                else
                                    try std.fmt.allocPrint(allocator, "installed store for '{s}' does not match quickpack.lock (HashMismatch) — run {f}", .{ e.name, process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }}) });
                                if (opts.mode == .publish) {
                                    defer allocator.free(msg);
                                    std.debug.print("qpk publish: {s}\n", .{msg});
                                    return error.HashMismatch;
                                }
                                if (!gate.store_mismatch) {
                                    gate.store_mismatch = true;
                                    gate.store_mismatch_reason = msg;
                                } else {
                                    allocator.free(msg);
                                }
                            },
                            .wrong_type => |issue| {
                                if (opts.mode == .publish) {
                                    std.debug.print("qpk publish: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                                } else {
                                    std.debug.print("qpk licenses: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                                }
                                return error.PathEscape;
                            },
                            .unreadable => |issue| {
                                if (opts.mode == .publish) {
                                    std.debug.print("qpk publish: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                                } else {
                                    std.debug.print("qpk licenses: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                                }
                                return error.IoFailed;
                            },
                        }
                    }
                }
            }
        }
    }

    // Step 3 (D4(a) + N6 + #2035): In `.publish` mode, verify committed `THIRD_PARTY_NOTICES.md`
    // and `CITATIONS.md` parity.
    // When locked dependencies exist, both files must exist and match generated output.
    // When 0 locked dependencies exist, absent files pass, while any committed leftover
    // file must match its canonical empty output (stale attribution files refused).
    if (opts.mode == .publish and gate.blocked_count == 0 and !gate.store_mismatch) {
        gate.notices_checked = true;
        if (fsopen.readOptional(allocator, opts.project_dir.fd, license.NOTICES_FILE, .{
            .source = .project,
            .max_bytes = license.ATTRIBUTION_FILE_MAX_BYTES,
        })) |committed_opt| {
            defer if (committed_opt) |c| allocator.free(c);

            if (opts.entries.len == 0) {
                if (committed_opt) |committed| {
                    const expected_empty = try license.generateNoticesEmpty(
                        allocator,
                        opts.project_name,
                        opts.project_version,
                    );
                    defer allocator.free(expected_empty);
                    if (!std.mem.eql(u8, committed, expected_empty)) {
                        gate.notices_mismatch = true;
                        gate.notices_reason = try differentFileReason(allocator, license.NOTICES_FILE, committed, "THIRD_PARTY_NOTICES.md at HEAD is out of date for 0 locked dependencies — remove it or run", .notices);
                    }
                }
            } else {
                const expected_notices = try manifest.generateNoticesForEntries(
                    allocator,
                    io,
                    opts.store_opt.?,
                    opts.project_name,
                    opts.project_version,
                    opts.entries,
                );
                defer allocator.free(expected_notices);

                if (committed_opt) |committed| {
                    if (!std.mem.eql(u8, committed, expected_notices)) {
                        gate.notices_mismatch = true;
                        gate.notices_reason = try differentFileReason(allocator, license.NOTICES_FILE, committed, "THIRD_PARTY_NOTICES.md at HEAD does not match locked dependencies — run", .notices);
                    }
                } else {
                    gate.notices_mismatch = true;
                    gate.notices_reason = try staleFileReason(allocator, "THIRD_PARTY_NOTICES.md is missing at HEAD — run", .notices);
                }
            }
        } else |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                gate.notices_mismatch = true;
                gate.notices_reason = try staleFileReason(allocator, "THIRD_PARTY_NOTICES.md is unreadable or not a regular file — run", .notices);
            },
        }

        gate.citations_checked = true;
        if (fsopen.readOptional(allocator, opts.project_dir.fd, license.CITATIONS_FILE, .{
            .source = .project,
            .max_bytes = license.ATTRIBUTION_FILE_MAX_BYTES,
        })) |committed_cit_opt| {
            defer if (committed_cit_opt) |c| allocator.free(c);

            if (opts.entries.len == 0) {
                if (committed_cit_opt) |committed| {
                    const expected_empty = try license.generateCitationsEmpty(
                        allocator,
                        opts.project_name,
                        opts.project_version,
                    );
                    defer allocator.free(expected_empty);
                    if (!std.mem.eql(u8, committed, expected_empty)) {
                        gate.citations_mismatch = true;
                        gate.citations_reason = try differentFileReason(allocator, license.CITATIONS_FILE, committed, "CITATIONS.md at HEAD is out of date for 0 locked dependencies — remove it or run", .citations);
                    }
                }
            } else {
                const expected_citations = try manifest.generateCitationsForEntries(
                    allocator,
                    io,
                    opts.store_opt.?,
                    opts.project_name,
                    opts.project_version,
                    opts.manifest_opt,
                    opts.entries,
                );
                defer allocator.free(expected_citations);

                if (committed_cit_opt) |committed| {
                    if (!std.mem.eql(u8, committed, expected_citations)) {
                        gate.citations_mismatch = true;
                        gate.citations_reason = try differentFileReason(allocator, license.CITATIONS_FILE, committed, "CITATIONS.md at HEAD does not match locked dependencies — run", .citations);
                    }
                } else {
                    gate.citations_mismatch = true;
                    gate.citations_reason = try staleFileReason(allocator, "CITATIONS.md is missing at HEAD — run", .citations);
                }
            }
        } else |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                gate.citations_mismatch = true;
                gate.citations_reason = try staleFileReason(allocator, "CITATIONS.md is unreadable or not a regular file — run", .citations);
            },
        }
    }

    return gate;
}

const MAX_ZIG_BUILD_FILE_BYTES: usize = 2 * 1024 * 1024;

fn hasParentEscapeSegment(path: []const u8) bool {
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return true;
    }
    return false;
}

fn isAbsolutePath(path: []const u8) bool {
    if (path.len >= 1 and (path[0] == '/' or path[0] == '\\')) return true;
    if (path.len >= 3 and std.ascii.isAlphabetic(path[0]) and path[1] == ':' and (path[2] == '/' or path[2] == '\\')) {
        return true;
    }
    return false;
}

pub fn manifestInvokesZigBuild(m: *const manifest.Manifest) bool {
    const runsZigBuild = manifest.BuildCommandView.runsZigBuild;
    var ep_it = m.entrypoints.iterator();
    while (ep_it.next()) |entry| {
        if (entry.value_ptr.build) |*spec| if (spec.any(runsZigBuild)) return true;
    }
    if (m.build_script) |*spec| if (spec.any(runsZigBuild)) return true;
    for (m.scripts.items) |*script| {
        if (runsZigBuild(script.command())) return true;
    }
    return false;
}

/// Where a package lies in its repository, and what it takes from there.
pub const Neighbours = struct {
    /// `owner/repo` of the repository that is published, or null if it is not on GitHub.
    repo: ?[]const u8,
    /// Folder of the package in the repository.
    pkg_rel: []const u8,
    /// `package.kind` and `package.name`. They decide the folder of the package in a project.
    kind: manifest.DepKind = .lib,
    name: []const u8,
    deps: []const manifest.DepSpec,

    fn isOwn(self: *const Neighbours, dep: *const manifest.DepSpec) bool {
        const repo = self.repo orelse return false;
        return dep.source == .github and std.ascii.eqlIgnoreCase(dep.repo orelse return false, repo);
    }

    /// The folder in this repository that `dep` takes as it is, or null.
    pub fn folderOf(self: *const Neighbours, dep: *const manifest.DepSpec) ?[]const u8 {
        if (!self.isOwn(dep)) return null;
        if (dep.files.items.len > 0 or dep.patches.items.len > 0 or dep.effectiveAdapter() != .none) return null;
        return manifest.normalizeRelativeSubdir(dep.subdir orelse return null);
    }

    /// The folder of a dependency that is checked in the published commit, not through a lock, or null.
    fn byCommit(self: *const Neighbours, dep: *const manifest.DepSpec) ?[]const u8 {
        if (dep.version == null or dep.rev != null or dep.sha256 != null) return null;
        return self.folderOf(dep);
    }

    /// True if `entries` holds a dependency that could be checked in the commit. `qpk lock` writes such
    /// a lock once the dependency has a release. The lock then counts for all of them.
    pub fn inLock(self: *const Neighbours, entries: []const manifest.LockEntry) bool {
        for (self.deps) |*dep| {
            if (self.byCommit(dep) == null) continue;
            for (entries) |*e| if (std.mem.eql(u8, e.name, dep.name)) return true;
        }
        return false;
    }

    /// Takes the dependencies out of `m` that are checked in the commit. The others need a lock.
    pub fn keepLocked(self: *const Neighbours, m: *manifest.Manifest) void {
        var kept: usize = 0;
        for (m.deps.items) |*dep| {
            if (self.byCommit(dep) != null) {
                dep.deinit(m.allocator);
                continue;
            }
            m.deps.items[kept] = dep.*;
            kept += 1;
        }
        m.deps.items.len = kept;
    }

    /// True if `literal`, in a file in folder `dir_rel` of the package, is the folder of a dependency in a
    /// project, which is also where every build of qpk has it. For a package of this repository it must be
    /// right here too, and only build.zig.zon may name it. Every other one may have no build.zig, so build.zig
    /// may name it. For those, the place at the top of the repository is allowed as well: qpk 0.7.4 and 0.7.5
    /// put them there.
    fn holds(self: *const Neighbours, allocator: Allocator, dir_rel: []const u8, literal: []const u8, in_zon: bool) Allocator.Error!bool {
        const here = try resolveFrom(allocator, self.pkg_rel, dir_rel, literal);
        defer if (here) |path| allocator.free(path);
        const in_project = try self.resolveInProject(allocator, dir_rel, literal);
        defer if (in_project) |path| allocator.free(path);
        for (self.deps) |*dep| {
            const installed = try store.lockInstallPath(allocator, dep.kind, dep.name);
            defer allocator.free(installed);
            const right_in_project = eqlOptional(in_project, installed);
            if (!self.isOwn(dep)) {
                if (right_in_project or eqlOptional(here, installed)) return true;
            } else if (in_zon and right_in_project and (self.isAtTop() or eqlOptional(here, self.folderOf(dep) orelse continue))) return true;
        }
        return false;
    }

    /// `literal` passed `holds`. Refuses it if it is only the old place of a dependency from another repository
    /// and the same file, `src`, does not name the place in a project too: no newer qpk builds the package then.
    fn requireNewPlace(self: *const Neighbours, allocator: Allocator, pkg_name: []const u8, dir_rel: []const u8, literal: []const u8, src: [:0]const u8) error{ OutOfMemory, NotStandalone }!void {
        if (try self.resolveInProject(allocator, dir_rel, literal)) |path| {
            defer allocator.free(path);
            for (self.deps) |*dep| if (try self.isPlaceOf(allocator, dep, path)) return;
        }
        // A build of a package at the top of its repository has them there in every qpk.
        if (self.isAtTop()) return;
        const here = (try resolveFrom(allocator, self.pkg_rel, dir_rel, literal)) orelse return;
        defer allocator.free(here);
        for (self.deps) |*dep| {
            if (self.isOwn(dep) or !try self.isPlaceOf(allocator, dep, here)) continue;
            var tok = std.zig.Tokenizer.init(src);
            while (true) {
                const t = tok.next();
                if (t.tag == .eof) break;
                if (t.tag != .string_literal) continue;
                const other = std.zig.string_literal.parseAlloc(allocator, src[t.loc.start..t.loc.end]) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        std.debug.print("qpk publish: {s}: a build file has an invalid string literal\n", .{pkg_name});
                        return error.NotStandalone;
                    },
                };
                defer allocator.free(other);
                const path = (try self.resolveInProject(allocator, dir_rel, other)) orelse continue;
                defer allocator.free(path);
                if (try self.isPlaceOf(allocator, dep, path)) return;
            }
            std.debug.print(
                "qpk publish: {s}: only qpk 0.7.4 and 0.7.5 have '{s}' at '{s}'. Every project and every newer qpk has it beside the package: look at ../{s} first\n",
                .{ pkg_name, dep.name, literal, dep.name },
            );
            return error.NotStandalone;
        }
    }

    /// The package is at the top of its repository. Its own build has the others below it, in `.quickpack/`. In a
    /// project they lie beside it, so its build.zig.zon may name both places and build.zig takes the one that is there.
    fn isAtTop(self: *const Neighbours) bool {
        return self.pkg_rel.len == 0 or std.mem.eql(u8, self.pkg_rel, ".");
    }

    fn isPlaceOf(_: *const Neighbours, allocator: Allocator, dep: *const manifest.DepSpec, path: []const u8) Allocator.Error!bool {
        const installed = try store.lockInstallPath(allocator, dep.kind, dep.name);
        defer allocator.free(installed);
        return std.mem.eql(u8, installed, path);
    }

    fn resolveInProject(self: *const Neighbours, allocator: Allocator, dir_rel: []const u8, literal: []const u8) Allocator.Error!?[]u8 {
        const place = try store.lockInstallPath(allocator, self.kind, self.name);
        defer allocator.free(place);
        return resolveFrom(allocator, place, dir_rel, literal);
    }

    fn resolveFrom(allocator: Allocator, top: []const u8, dir_rel: []const u8, literal: []const u8) Allocator.Error!?[]u8 {
        const dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ top, dir_rel });
        defer allocator.free(dir);
        return resolveRelativeInsideArchiveAlloc(allocator, dir, literal);
    }

    fn eqlOptional(path: ?[]const u8, want: []const u8) bool {
        return std.mem.eql(u8, path orelse return false, want);
    }

    /// If `literal` leads to a dependency in this repository and nowhere in a project, says what is right in both.
    fn explain(self: *const Neighbours, allocator: Allocator, pkg_name: []const u8, dir_rel: []const u8, literal: []const u8) Allocator.Error!void {
        const here = (try resolveFrom(allocator, self.pkg_rel, dir_rel, literal)) orelse return;
        defer allocator.free(here);
        for (self.deps) |*dep| {
            if (!self.isOwn(dep) or !eqlOptional(here, self.folderOf(dep) orelse continue)) continue;
            const installed = try store.lockInstallPath(allocator, dep.kind, dep.name);
            defer allocator.free(installed);
            const in_project = try self.resolveInProject(allocator, dir_rel, literal);
            defer if (in_project) |path| allocator.free(path);
            // The path is right, but not in build.zig.
            if (eqlOptional(in_project, installed)) return;
            std.debug.print(
                "qpk publish: {s}: a user's project has '{s}' in another place, so this path works only in your repository. Put both packages side by side, each in a folder with its name in quickpack.yaml and with the same kind:, and write ../{s} in build.zig.zon\n",
                .{ pkg_name, dep.name, dep.name },
            );
            return;
        }
    }
};

/// A package that the published one takes from the same commit.
pub const CommitDep = struct {
    name: []const u8,
    version: []const u8,
    tag: []const u8,
    folder: []const u8,
    /// Where a project, and every build of qpk, has it.
    place: []const u8,
    /// It names a package that is not taken from the commit, so its own lock counts too.
    needs_lock: bool = false,
    /// False with `publish: false`. It then has no release, so `version` and `tag` are empty.
    published: bool = true,
};

/// Everything that a package takes from its own commit, over all levels.
pub const CommitDeps = struct {
    arena: std.heap.ArenaAllocator,
    items: []const CommitDep,
    /// Those of `items` that must have a release.
    released: []const CommitDep,

    pub fn deinit(self: *CommitDeps) void {
        self.arena.deinit();
    }
};

/// Every user of a release gets the packages that it needs from the publishers that its author meant.
pub fn requireNamedKeys(name: []const u8, own_repo: []const u8, deps: []const manifest.DepSpec) error{PublisherKeyMissing}!void {
    for (deps) |*dep| {
        if (!trust.needsNamedKey(dep, own_repo)) continue;
        std.debug.print(
            "qpk publish: {s}: '{s}' is from another publisher, and a version chooses it, so {s} must say which key signs it: add `publisher_key: ssh-ed25519 AAAA...` to its entry and `schema: 2` at the top of the file. Get the key from the publisher, not only from the release. If you trust it already, {f} writes both\n",
            .{ name, dep.name, manifest.MANIFEST_FILE, process_scope.here(&.{.{ .id = .add }}) },
        );
        return error.PublisherKeyMissing;
    }
}

test "error-path: requireNamedKeys" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            var m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  child:\n    source: github\n    repo: bob/child\n    version: ^1.0.0\n");
            defer m.deinit();
            try requireNamedKeys("app", "bob/app", m.deps.items);
            try std.testing.expectError(error.PublisherKeyMissing, requireNamedKeys("app", "alice/app", m.deps.items));
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

/// Reads what `name` takes from its own commit, whose files are in `commit_fd`. Each package must be one
/// that an install accepts later: it may be published, and its version fits every range that names it.
/// With `ready_built`, the release has archives that need no build. A `source_only` dependency may then
/// have `publish: false`, because a user of such an archive does not install it.
pub fn readCommitDeps(
    allocator: Allocator,
    commit_fd: fsopen.Fd,
    name: []const u8,
    neighbours: *const Neighbours,
    ready_built: bool,
) !CommitDeps {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    var items: std.ArrayListUnmanaged(CommitDep) = .empty;
    var deps_of: std.ArrayListUnmanaged([]const manifest.DepSpec) = .empty;

    var user = name;
    var from = neighbours.*;
    var at: usize = 0;
    while (true) {
        for (from.deps) |*dep| {
            const folder = from.byCommit(dep) orelse {
                if (at > 0) items.items[at - 1].needs_lock = true;
                continue;
            };
            if (std.mem.eql(u8, folder, neighbours.pkg_rel)) continue;
            const known: ?CommitDep = for (items.items) |item| {
                if (std.mem.eql(u8, item.folder, folder)) break item;
            } else null;
            const found = known orelse blk: {
                const place = try store.lockInstallPath(a, dep.kind, dep.name);
                const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ folder, manifest.MANIFEST_FILE });
                const text = (try fsopen.readOptional(a, commit_fd, path, .{
                    .source = .project,
                    .max_bytes = 4 * 1024 * 1024,
                })) orelse {
                    std.debug.print("qpk publish: {s}: '{s}' needs '{s}', but this commit has no '{s}'\n", .{ name, user, dep.name, path });
                    return error.DependencyNotReady;
                };
                const m = try a.create(manifest.Manifest);
                m.* = try manifest.Manifest.parseFromYaml(a, text);
                if (!m.publishable) {
                    const internal: CommitDep = .{ .name = m.name, .version = "", .tag = "", .folder = try a.dupe(u8, folder), .place = place, .published = false };
                    try items.append(a, internal);
                    try deps_of.append(a, m.deps.items);
                    break :blk internal;
                }
                const text_of_version = if (m.has_explicit_version) m.version orelse "" else "";
                const parsed = semver.Version.parse(text_of_version) catch {
                    std.debug.print("qpk publish: {s}: '{s}' needs '{s}', but '{s}' has no valid version\n", .{ name, user, dep.name, path });
                    return error.InvalidVersion;
                };
                const version = try parsed.formatAlloc(a);
                const tag = try semver.formatPublishTagAlloc(a, m.name, m.tag_prefix, version, true);
                const added: CommitDep = .{ .name = m.name, .version = version, .tag = tag, .folder = try a.dupe(u8, folder), .place = place };
                try items.append(a, added);
                try deps_of.append(a, m.deps.items);
                break :blk added;
            };
            if (!found.published) {
                if (ready_built and dep.source_only) continue;
                std.debug.print("qpk publish: {s}: '{s}' needs '{s}', but '{s}/{s}' has publish: false, so nobody can install it; publish it too, or, if only the build needs it, mark it with `source_only: true` and add a ready-built archive with --asset\n", .{ name, user, dep.name, folder, manifest.MANIFEST_FILE });
                return error.DependencyNotReady;
            }
            if (!try semver.satisfies(a, found.version, dep.version.?)) {
                std.debug.print("qpk publish: {s}: '{s}' needs '{s}' {s}, but this commit has {s}\n", .{ name, user, dep.name, dep.version.?, found.version });
                return error.DependencyNotReady;
            }
        }
        if (at == items.items.len) break;
        user = items.items[at].name;
        from = .{ .repo = neighbours.repo, .pkg_rel = items.items[at].folder, .name = user, .deps = deps_of.items[at] };
        at += 1;
    }
    var released: std.ArrayListUnmanaged(CommitDep) = .empty;
    for (items.items) |item| if (item.published) try released.append(a, item);
    return .{ .arena = arena, .items = items.items, .released = released.items };
}

test "error-path: readCommitDeps" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const lib =
        \\  {s}:
        \\    source: github
        \\    repo: acme/mono
        \\    subdir: packages/{s}
        \\    version: "{s}"
        \\
    ;
    const outside = "  far:\n    source: github\n    repo: other/far\n    version: \"^1.0.0\"\n";
    const source_only = "    source_only: true\n";
    const own_base = "  base:\n    source: github\n    repo: acme/mono\n    subdir: packages/base\n    version: \"^9.9.9\"\n" ++ source_only;
    const internal_base = "package:\n  name: base\n  version: 0.1.4\n  publish: false\n";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    var dir = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    const Case = struct {
        /// The range that pkg names for near, and near for base.
        near: []const u8 = "^0.2.0",
        base: []const u8 = "^0.1.0",
        base_package: []const u8 = "package:\n  name: base\n  version: 0.1.4\n  tag_prefix: b\n",
        near_more: []const u8 = "",
        pkg_more: []const u8 = "",
        ready_built: bool = false,
        err: ?anyerror = null,
    };
    for ([_]Case{
        .{},
        .{ .near = "^0.3.0", .err = error.DependencyNotReady },
        .{ .base = "^0.2.0", .err = error.DependencyNotReady },
        .{ .base_package = internal_base, .err = error.DependencyNotReady },
        // publish: false needs both: only the build takes it, and there is an archive without a build.
        .{ .base_package = internal_base, .ready_built = true, .err = error.DependencyNotReady },
        .{ .base_package = internal_base, .near_more = source_only, .err = error.DependencyNotReady },
        .{ .base_package = internal_base, .near_more = source_only, .ready_built = true },
        // Each package that names it must say so. A range means nothing without a release.
        .{ .base_package = internal_base, .pkg_more = own_base, .ready_built = true, .err = error.DependencyNotReady },
        .{ .base = "^0.2.0", .near_more = source_only, .ready_built = true, .err = error.DependencyNotReady },
        .{ .base_package = "package:\n  name: base\n", .err = error.InvalidVersion },
        // From another repository: the lock of the package that names it counts.
        .{ .near_more = outside },
        .{ .pkg_more = outside },
    }, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        try tmp.dir.createDirPath(io, "packages/near");
        try tmp.dir.createDirPath(io, "packages/base");
        const base_lib = try std.fmt.allocPrint(gpa, lib, .{ "base", "base", case.base });
        defer gpa.free(base_lib);
        const near = try std.mem.concat(gpa, u8, &.{ "package:\n  name: near\n  version: 0.2.0\nlibs:\n", base_lib, case.near_more });
        defer gpa.free(near);
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/near/quickpack.yaml", .data = near });
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/base/quickpack.yaml", .data = case.base_package });
        const near_lib = try std.fmt.allocPrint(gpa, lib, .{ "near", "near", case.near });
        defer gpa.free(near_lib);
        const own = try std.mem.concat(gpa, u8, &.{ "package:\n  name: pkg\n  version: 1.0.0\nlibs:\n", near_lib, case.pkg_more });
        defer gpa.free(own);
        var m = try manifest.Manifest.parseFromYaml(gpa, own);
        defer m.deinit();
        const neighbours: Neighbours = .{ .repo = "acme/mono", .pkg_rel = "packages/pkg", .name = "pkg", .deps = m.deps.items };
        if (case.err) |want| {
            try std.testing.expectError(want, readCommitDeps(gpa, dir.fd, "pkg", &neighbours, case.ready_built));
            continue;
        }
        var deps = try readCommitDeps(gpa, dir.fd, "pkg", &neighbours, case.ready_built);
        defer deps.deinit();
        try std.testing.expectEqual(@as(usize, 2), deps.items.len);
        try std.testing.expectEqualStrings("near-v0.2.0", deps.items[0].tag);
        // Without a release, the build still gets the files.
        const internal = std.mem.eql(u8, case.base_package, internal_base);
        try std.testing.expectEqualStrings(if (internal) "" else "b-v0.1.4", deps.items[1].tag);
        try std.testing.expectEqualStrings("packages/base", deps.items[1].folder);
        try std.testing.expectEqual(@as(usize, if (internal) 1 else 2), deps.released.len);
        try std.testing.expectEqualStrings("near", deps.released[0].name);
        try std.testing.expectEqual(std.mem.eql(u8, case.near_more, outside), deps.items[0].needs_lock);
        try std.testing.expect(!deps.items[1].needs_lock);

        // Only the dependency from elsewhere is left for the lock.
        try std.testing.expect(!neighbours.inLock(&.{}));
        var locked = try manifest.Manifest.parseFromYaml(gpa, own);
        defer locked.deinit();
        neighbours.keepLocked(&locked);
        try std.testing.expectEqual(@as(usize, if (case.pkg_more.len > 0) 1 else 0), locked.deps.items.len);
    }

    // The files of the last case are still there.
    const near_lib = try std.fmt.allocPrint(gpa, lib, .{ "near", "near", "^0.2.0" });
    defer gpa.free(near_lib);
    const own = try std.mem.concat(gpa, u8, &.{ "package:\n  name: pkg\n  version: 1.0.0\nlibs:\n", near_lib });
    defer gpa.free(own);
    var m = try manifest.Manifest.parseFromYaml(gpa, own);
    defer m.deinit();
    const neighbours: Neighbours = .{ .repo = "acme/mono", .pkg_rel = "packages/pkg", .name = "pkg", .deps = m.deps.items };
    const runs = try qsgate.run(struct {
        fn body(al: Allocator, fd: fsopen.Fd, n: *const Neighbours) !void {
            var got = try readCommitDeps(al, fd, "pkg", n, false);
            got.deinit();
        }
    }.body, .{ dir.fd, &neighbours });
    try std.testing.expect(runs >= 2);
}

fn checkZigFileForEscapingPaths(
    allocator: Allocator,
    pkg_name: []const u8,
    file_name: []const u8,
    bytes: []const u8,
    is_zon: bool,
    neighbours: ?*const Neighbours,
) !void {
    if (std.mem.indexOfScalar(u8, bytes, 0) != null) {
        std.debug.print("qpk publish: {s}: {s} contains NUL byte\n", .{ pkg_name, file_name });
        return error.NotStandalone;
    }
    const src_z = try allocator.dupeSentinel(u8, bytes, 0);
    defer allocator.free(src_z);

    var tok = std.zig.Tokenizer.init(src_z);
    while (true) {
        const t = tok.next();
        switch (t.tag) {
            .eof => break,
            .invalid => {
                std.debug.print("qpk publish: {s}: {s} has invalid Zig token\n", .{ pkg_name, file_name });
                return error.NotStandalone;
            },
            .string_literal => {
                const raw = src_z[t.loc.start..t.loc.end];
                const decoded = std.zig.string_literal.parseAlloc(allocator, raw) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        std.debug.print("qpk publish: {s}: {s} has invalid string literal\n", .{ pkg_name, file_name });
                        return error.NotStandalone;
                    },
                };
                defer allocator.free(decoded);
                if (neighbours) |n| if (hasParentEscapeSegment(decoded) and try n.holds(allocator, "", decoded, is_zon)) {
                    try n.requireNewPlace(allocator, pkg_name, "", decoded, src_z);
                    continue;
                };
                if (hasParentEscapeSegment(decoded) or (is_zon and isAbsolutePath(decoded))) {
                    std.debug.print("qpk publish: {s}: {s} contains path escaping package directory ('{s}')\n", .{ pkg_name, file_name, decoded });
                    if (neighbours) |n| try n.explain(allocator, pkg_name, "", decoded);
                    return error.NotStandalone;
                }
            },
            .multiline_string_literal_line => {
                const raw = src_z[t.loc.start..t.loc.end];
                const line = if (std.mem.startsWith(u8, raw, "\\\\")) raw[2..] else raw;
                if (hasParentEscapeSegment(line) or (is_zon and isAbsolutePath(line))) {
                    std.debug.print("qpk publish: {s}: {s} contains path escaping package directory ('{s}')\n", .{ pkg_name, file_name, line });
                    return error.NotStandalone;
                }
            },
            else => {},
        }
    }
}

/// Static standalone check for `qpk publish`: refuses packages whose folder cannot build alone
/// when extracted outside the monorepo:
/// - `build.zig.zon` with an absolute path literal, with a `..` parent-escape to anything but the
///   folder of a dependency (`Neighbours`), or without `build.zig`;
/// - `build.zig` with a `..` parent-escape to anything but the folder of a dependency from elsewhere;
/// - manifest `entrypoints.*.build` or `scripts.*` invoking `zig build` without a `build.zig`
///   inside the package folder.
/// Returns `true` when the package folder contains a `build.zig` (so the caller can run an
/// isolated `zig build` check outside the monorepo tree).
pub fn validateStandalonePackage(
    allocator: Allocator,
    pkg_dir_fd: fsopen.Fd,
    m: *const manifest.Manifest,
    neighbours: *const Neighbours,
) !bool {
    const zon_opt = try fsopen.readOptional(allocator, pkg_dir_fd, "build.zig.zon", .{
        .source = .project,
        .max_bytes = MAX_ZIG_BUILD_FILE_BYTES,
    });
    defer if (zon_opt) |b| allocator.free(b);

    const build_zig_opt = try fsopen.readOptional(allocator, pkg_dir_fd, "build.zig", .{
        .source = .project,
        .max_bytes = MAX_ZIG_BUILD_FILE_BYTES,
    });
    defer if (build_zig_opt) |b| allocator.free(b);

    if (zon_opt) |zon_bytes| {
        if (build_zig_opt == null) {
            std.debug.print("qpk publish: {s}: build.zig.zon present without build.zig in package folder\n", .{m.name});
            return error.NotStandalone;
        }
        try checkZigFileForEscapingPaths(allocator, m.name, "build.zig.zon", zon_bytes, true, neighbours);
    }

    if (build_zig_opt) |bz_bytes| {
        try checkZigFileForEscapingPaths(allocator, m.name, "build.zig", bz_bytes, false, neighbours);
        return true;
    }

    if (manifestInvokesZigBuild(m)) {
        std.debug.print("qpk publish: {s}: manifest runs 'zig build' without a build.zig in the package folder\n", .{m.name});
        return error.NotStandalone;
    }

    return false;
}

/// Resolves `raw_rel` (a relative path containing `..` segments) relative to `base_dir`
/// inside an archive root. Returns `null` if the path escapes above the archive root or
/// is absolute; otherwise returns the normalized archive-relative path (owned by `allocator`).
fn resolveRelativeInsideArchiveAlloc(
    allocator: Allocator,
    base_dir: []const u8,
    raw_rel: []const u8,
) Allocator.Error!?[]u8 {
    if (isAbsolutePath(raw_rel)) return null;
    var segs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer segs.deinit(allocator);

    if (base_dir.len > 0 and !std.mem.eql(u8, base_dir, ".")) {
        var bit = std.mem.splitScalar(u8, base_dir, '/');
        while (bit.next()) |s| {
            if (s.len == 0 or std.mem.eql(u8, s, ".")) continue;
            try segs.append(allocator, s);
        }
    }
    var rit = std.mem.splitScalar(u8, raw_rel, '/');
    while (rit.next()) |s| {
        if (s.len == 0 or std.mem.eql(u8, s, ".")) continue;
        if (std.mem.eql(u8, s, "..")) {
            if (segs.items.len == 0) return null;
            _ = segs.pop();
        } else {
            try segs.append(allocator, s);
        }
    }
    if (segs.items.len == 0) return null;
    return try std.mem.join(allocator, "/", segs.items);
}

fn appendUniquePath(
    allocator: Allocator,
    list: *std.ArrayListUnmanaged([]u8),
    rel: []const u8,
) Allocator.Error!void {
    for (list.items) |prev| {
        if (std.mem.eql(u8, prev, rel)) return;
    }
    const duped = try allocator.dupe(u8, rel);
    errdefer allocator.free(duped);
    try list.append(allocator, duped);
}

fn checkArchiveRelativeLiteral(
    allocator: Allocator,
    archive_root_fd: fsopen.Fd,
    pkg_name: []const u8,
    file_rel: []const u8,
    file_dir_rel: []const u8,
    literal: []const u8,
    is_zon: bool,
    referenced_paths: ?*std.ArrayListUnmanaged([]u8),
    neighbours: ?*const Neighbours,
    src: [:0]const u8,
) !void {
    if (is_zon and isAbsolutePath(literal)) {
        std.debug.print("qpk publish: {s}: {s} contains absolute path ('{s}')\n", .{ pkg_name, file_rel, literal });
        return error.NotStandalone;
    }
    if (!hasParentEscapeSegment(literal)) return;
    if (neighbours) |n| if (try n.holds(allocator, file_dir_rel, literal, is_zon)) return n.requireNewPlace(allocator, pkg_name, file_dir_rel, literal, src);
    const resolved = (try resolveRelativeInsideArchiveAlloc(allocator, file_dir_rel, literal)) orelse {
        std.debug.print("qpk publish: {s}: {s} contains path escaping source archive ('{s}')\n", .{ pkg_name, file_rel, literal });
        if (neighbours) |n| try n.explain(allocator, pkg_name, file_dir_rel, literal);
        return error.NotStandalone;
    };
    defer allocator.free(resolved);

    const st_opt = try fsopen.statAnyOptional(allocator, archive_root_fd, resolved, .{
        .source = .project,
        .max_bytes = 0,
    });
    if (st_opt) |st| {
        if (st.kind == .file or st.kind == .directory) {
            if (referenced_paths) |refs| {
                try appendUniquePath(allocator, refs, resolved);
            }
            return;
        }
    }

    std.debug.print(
        "qpk publish: {s}: {s} references '{s}' (resolved '{s}'), which is missing from --source-archive\n",
        .{ pkg_name, file_rel, literal, resolved },
    );
    return error.NotStandalone;
}

fn checkZigFileInArchive(
    allocator: Allocator,
    archive_root_fd: fsopen.Fd,
    pkg_name: []const u8,
    file_rel: []const u8,
    file_dir_rel: []const u8,
    bytes: []const u8,
    is_zon: bool,
    referenced_paths: ?*std.ArrayListUnmanaged([]u8),
    neighbours: ?*const Neighbours,
) !void {
    if (std.mem.indexOfScalar(u8, bytes, 0) != null) {
        std.debug.print("qpk publish: {s}: {s} contains NUL byte\n", .{ pkg_name, file_rel });
        return error.NotStandalone;
    }
    const src_z = try allocator.dupeSentinel(u8, bytes, 0);
    defer allocator.free(src_z);

    var tok = std.zig.Tokenizer.init(src_z);
    while (true) {
        const t = tok.next();
        switch (t.tag) {
            .eof => break,
            .invalid => {
                std.debug.print("qpk publish: {s}: {s} has invalid Zig token\n", .{ pkg_name, file_rel });
                return error.NotStandalone;
            },
            .string_literal => {
                const raw = src_z[t.loc.start..t.loc.end];
                const decoded = std.zig.string_literal.parseAlloc(allocator, raw) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        std.debug.print("qpk publish: {s}: {s} has invalid string literal\n", .{ pkg_name, file_rel });
                        return error.NotStandalone;
                    },
                };
                defer allocator.free(decoded);
                try checkArchiveRelativeLiteral(allocator, archive_root_fd, pkg_name, file_rel, file_dir_rel, decoded, is_zon, referenced_paths, neighbours, src_z);
            },
            .multiline_string_literal_line => {
                const raw = src_z[t.loc.start..t.loc.end];
                const line = if (std.mem.startsWith(u8, raw, "\\\\")) raw[2..] else raw;
                try checkArchiveRelativeLiteral(allocator, archive_root_fd, pkg_name, file_rel, file_dir_rel, line, is_zon, referenced_paths, neighbours, src_z);
            },
            else => {},
        }
    }
}

fn validateArchiveDirRecursive(
    allocator: Allocator,
    archive_root_fd: fsopen.Fd,
    dir_fd: fsopen.Fd,
    dir_rel: []const u8,
    pkg_name: []const u8,
    referenced_paths: ?*std.ArrayListUnmanaged([]u8),
    neighbours: ?*const Neighbours,
) !void {
    var it = try fsopen.iterate(allocator, dir_fd);
    defer it.deinit();
    while (try it.next()) |entry| {
        const child_rel = if (dir_rel.len == 0)
            try allocator.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_rel, entry.name });
        defer allocator.free(child_rel);

        switch (entry.kind) {
            .directory => {
                var sub = try fsopen.openDir(allocator, dir_fd, entry.name, .{
                    .source = .walk,
                    .max_bytes = 0,
                });
                defer sub.close();
                try validateArchiveDirRecursive(allocator, archive_root_fd, sub.fd, child_rel, pkg_name, referenced_paths, neighbours);
            },
            .file => {
                const is_zon = std.mem.eql(u8, entry.name, "build.zig.zon");
                const is_bz = std.mem.eql(u8, entry.name, "build.zig");
                if (!is_zon and !is_bz) continue;
                if (is_zon) {
                    const bz_st = try fsopen.statOptional(allocator, dir_fd, "build.zig", .{
                        .source = .walk,
                        .max_bytes = 0,
                    }, .file);
                    if (bz_st == null) {
                        std.debug.print("qpk publish: {s}: {s} present without sibling build.zig\n", .{ pkg_name, child_rel });
                        return error.NotStandalone;
                    }
                }
                const bytes = try fsopen.readAlloc(allocator, dir_fd, entry.name, .{
                    .source = .walk,
                    .max_bytes = MAX_ZIG_BUILD_FILE_BYTES,
                });
                defer allocator.free(bytes);
                try checkZigFileInArchive(allocator, archive_root_fd, pkg_name, child_rel, dir_rel, bytes, is_zon, referenced_paths, neighbours);
            },
            else => {
                std.debug.print("qpk publish: {s}: unsupported non-regular entry '{s}' in --source-archive\n", .{ pkg_name, child_rel });
                return error.NotStandalone;
            },
        }
    }
}

/// Moves the standalone check onto an unpacked `--source-archive` tree (#1549):
/// - Verifies a root `LICENSE` (`LICENSE` / `LICENSE.md` / `LICENSE.txt`) exists in the archive;
/// - Refuses symlinks and non-regular files anywhere in the archive;
/// - Verifies every `build.zig.zon` and `build.zig` inside the archive has no escaping `..`
///   path literals (every `..` path resolves inside the archive AND exists there) and no
///   absolute paths in `build.zig.zon`;
/// - Optionally collects every resolved `..` target path into `referenced_paths` so the caller
///   can verify full-subtree presence against the committed ODB tree.
pub fn validateStandaloneArchiveCollectRefs(
    allocator: Allocator,
    archive_root_fd: fsopen.Fd,
    pkg_name: []const u8,
    referenced_paths: ?*std.ArrayListUnmanaged([]u8),
) !void {
    try requireRootLicense(allocator, archive_root_fd, pkg_name);
    try validateArchiveDirRecursive(allocator, archive_root_fd, archive_root_fd, "", pkg_name, referenced_paths, null);
}

fn requireRootLicense(allocator: Allocator, archive_root_fd: fsopen.Fd, pkg_name: []const u8) !void {
    const lic_names = [_][]const u8{ "LICENSE", "LICENSE.md", "LICENSE.txt" };
    var has_license = false;
    for (lic_names) |ln| {
        if ((try fsopen.statOptional(allocator, archive_root_fd, ln, .{
            .source = .walk,
            .max_bytes = 0,
        }, .file)) != null) {
            has_license = true;
            break;
        }
    }
    if (!has_license) {
        std.debug.print("qpk publish: {s}: the source archive is missing root LICENSE file\n", .{pkg_name});
        return error.NotStandalone;
    }
}

test "error-path: requireRootLicense" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "libs/demo");
    try tmp.dir.writeFile(io, .{ .sub_path = "libs/demo/LICENSE", .data = "Apache-2.0\n" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(root);
    var project = try fsopen.openDir(std.testing.allocator, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer project.close();

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, fd: fsopen.Fd) !void {
            var tree = try fsopen.openDir(a, fd, "libs/demo", .{ .source = .walk, .max_bytes = 0 });
            defer tree.close();
            try requireRootLicense(a, tree.fd, "demo");
        }
    }.body, .{project.fd});
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.NotStandalone, requireRootLicense(std.testing.allocator, project.fd, "demo"));
}

/// The same check for the archive of one package folder, which may name the folders of `neighbours`.
pub fn validateStandaloneArchive(
    allocator: Allocator,
    archive_root_fd: fsopen.Fd,
    pkg_name: []const u8,
    neighbours: *const Neighbours,
) !void {
    try requireRootLicense(allocator, archive_root_fd, pkg_name);
    try validateArchiveDirRecursive(allocator, archive_root_fd, archive_root_fd, "", pkg_name, null, neighbours);
}

const no_neighbours: Neighbours = .{ .repo = null, .pkg_rel = "packages/pkg", .name = "pkg", .deps = &.{} };

test "a package may name the folder of a dependency, and no other path outside (#1291)" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const repo = "acme/mono";
    const installed = "../../.quickpack/libs/sib";
    const head = "package:\n  name: pkg\n  version: 0.1.0\n";
    const own = head ++ "libs:\n  sib:\n    source: github\n    repo: Acme/Mono\n    subdir: packages/sib\n    version: \"^0.1.0\"\n";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.createDirPath(io, "tools");
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    var dir = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    const Case = struct {
        yaml: []const u8 = own,
        pkg_rel: []const u8 = "packages/pkg",
        kind: manifest.DepKind = .lib,
        repo: ?[]const u8 = repo,
        path: []const u8 = "../sib",
        /// The path is in build.zig, not in build.zig.zon.
        in_build: bool = false,
        ok: bool = false,
    };
    for ([_]Case{
        .{ .ok = true },
        .{ .path = "../sib/", .ok = true },
        // Right here, but not in a project: another depth, another kind, another name.
        .{ .pkg_rel = "packages/groups/pkg", .path = "../../sib" },
        .{ .kind = .kernel },
        .{ .yaml = head ++ "libs:\n  other:\n    source: github\n    repo: Acme/Mono\n    subdir: packages/sib\n    version: \"^0.1.0\"\n" },
        // Another package, a part of the dependency, a folder above it, another depth.
        .{ .path = "../other" },
        .{ .path = "../sib/src" },
        .{ .path = ".." },
        .{ .path = "../../../sib" },
        .{ .pkg_rel = "packages/groups/pkg", .path = "../sib" },
        .{ .in_build = true },
        .{ .yaml = head },
        // qpk does not install the folder as it is.
        .{ .yaml = own ++ "    files:\n      - packages/sib/src\n" },
        .{ .yaml = own ++ "    patches:\n      - fix.patch\n" },
        // A dependency from another repository lies beside the package in a project, for both build files.
        .{ .repo = "acme/fork", .ok = true },
        .{ .repo = null, .ok = true },
        .{ .repo = "acme/fork", .in_build = true, .ok = true },
        .{ .repo = "acme/fork", .pkg_rel = "packages/groups/pkg", .in_build = true, .ok = true },
        .{ .repo = "acme/fork", .kind = .kernel, .in_build = true },
        .{ .repo = "acme/fork", .kind = .kernel, .path = "../../libs/sib", .in_build = true, .ok = true },
        // A package at the top of its repository may name the place in a project, of its own packages too.
        .{ .repo = "acme/fork", .pkg_rel = ".", .ok = true },
        .{ .repo = "acme/fork", .pkg_rel = "", .in_build = true, .ok = true },
        .{ .pkg_rel = ".", .ok = true },
        .{ .pkg_rel = ".", .in_build = true },
        .{ .repo = "acme/fork", .pkg_rel = ".", .path = "../other" },
        .{ .repo = "acme/fork", .pkg_rel = ".", .path = "../../sib" },
        // An older qpk has it at the top of the repository. That place alone is not enough.
        .{ .repo = "acme/fork", .path = installed },
        .{ .repo = "acme/fork", .path = installed, .in_build = true },
        .{ .repo = "acme/fork", .path = "../sib\", .old = \"" ++ installed, .ok = true },
        .{ .repo = "acme/fork", .path = "../sib\", .old = \"" ++ installed, .in_build = true, .ok = true },
        .{ .repo = "acme/fork", .path = installed ++ "\", .new = \"../sib", .in_build = true, .ok = true },
        .{ .repo = "acme/fork", .path = installed ++ "/src", .in_build = true },
        .{ .repo = "acme/fork", .path = "../../.quickpack/libs/other", .in_build = true },
        .{ .repo = "acme/fork", .path = "../../.quickpack/kernels/sib", .in_build = true },
        .{ .path = installed, .in_build = true },
    }, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const text = try std.fmt.allocPrint(gpa, ".{{ .p = \"{s}\" }}\n", .{case.path});
        defer gpa.free(text);
        try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = if (case.in_build) text else "" });
        try tmp.dir.writeFile(io, .{ .sub_path = "build.zig.zon", .data = if (case.in_build) ".{}\n" else text });
        var m = try manifest.Manifest.parseFromYaml(gpa, case.yaml);
        defer m.deinit();
        const neighbours: Neighbours = .{ .repo = case.repo, .pkg_rel = case.pkg_rel, .kind = case.kind, .name = "pkg", .deps = m.deps.items };
        const folder = validateStandalonePackage(gpa, dir.fd, &m, &neighbours);
        const archive = validateStandaloneArchive(gpa, dir.fd, "pkg", &neighbours);
        if (case.ok) {
            try std.testing.expect(try folder);
            try archive;
        } else {
            try std.testing.expectError(error.NotStandalone, folder);
            try std.testing.expectError(error.NotStandalone, archive);
        }
    }

    // A build file in a folder of the package starts from that folder.
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig.zon", .data = ".{ .p = \"../sib\" }\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tools/build.zig", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tools/build.zig.zon", .data = ".{ .p = \"../../sib\" }\n" });
    var m = try manifest.Manifest.parseFromYaml(gpa, own);
    defer m.deinit();
    const neighbours: Neighbours = .{ .repo = repo, .pkg_rel = "packages/pkg", .name = "pkg", .deps = m.deps.items };
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, fd: fsopen.Fd, mf: *const manifest.Manifest, n: *const Neighbours) !void {
            try std.testing.expect(try validateStandalonePackage(a, fd, mf, n));
            try validateStandaloneArchive(a, fd, "pkg", n);
        }
    }.body, .{ dir.fd, &m, &neighbours });
    try std.testing.expect(runs >= 2);
}

test "error-path: validateStandalonePackage" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Clean standalone package with build.zig + build.zig.zon (and ../ in a comment only) passes.
    var clean_tmp = std.testing.tmpDir(.{});
    defer clean_tmp.cleanup();
    try clean_tmp.dir.writeFile(io, .{
        .sub_path = "build.zig",
        .data = "// comment mentioning ../ok\nconst std = @import(\"std\");\npub fn build(b: *std.Build) void { _ = b; }\n",
    });
    try clean_tmp.dir.writeFile(io, .{
        .sub_path = "build.zig.zon",
        .data = "// comment ../ignored\n.{ .name = .ok, .version = \"0.1.0\", .paths = .{ \"build.zig\", \"src\" }, .dependencies = .{} }\n",
    });
    const cwd_path = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(cwd_path);
    const clean_root = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &clean_tmp.sub_path });
    defer gpa.free(clean_root);

    var m_clean = try manifest.Manifest.initDefault(gpa, "ok");
    defer m_clean.deinit();
    try m_clean.scripts.append(gpa, .{
        .name = try gpa.dupe(u8, "build"),
        .script_text = try gpa.dupe(u8, "zig build -Doptimize=ReleaseFast"),
    });

    const runs = try qsgate.run(struct {
        fn runClean(a: Allocator, dir_path: []const u8, mf: *const manifest.Manifest) !void {
            var dir_h = try fsopen.openDir(a, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 });
            defer dir_h.close();
            const has_bz = try validateStandalonePackage(a, dir_h.fd, mf, &no_neighbours);
            try std.testing.expect(has_bz);
        }
    }.runClean, .{ clean_root, &m_clean });
    try std.testing.expect(runs >= 2);

    // 2. Red test: build.zig.zon with ../ path is refused (error.NotStandalone).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = "pub fn build() void {}\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "build.zig.zon",
            .data = ".{ .name = .bad, .version = \"0.1.0\", .dependencies = .{ .fsopen = .{ .path = \"../fsopen\" } } }\n",
        });
        const root = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(root);
        var dir_h = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
        defer dir_h.close();
        try std.testing.expectError(error.NotStandalone, validateStandalonePackage(gpa, dir_h.fd, &m_clean, &no_neighbours));
    }

    // 3. Red test: build.zig.zon with absolute path is refused.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = "pub fn build() void {}\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "build.zig.zon",
            .data = ".{ .name = .bad, .version = \"0.1.0\", .dependencies = .{ .ext = .{ .path = \"/opt/ext\" } } }\n",
        });
        const root = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(root);
        var dir_h = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
        defer dir_h.close();
        try std.testing.expectError(error.NotStandalone, validateStandalonePackage(gpa, dir_h.fd, &m_clean, &no_neighbours));
    }

    // 4. Red test: build.zig with ../ path literal is refused.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{
            .sub_path = "build.zig",
            .data = "const p = \"../shared/foo.zig\";\n",
        });
        const root = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(root);
        var dir_h = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
        defer dir_h.close();
        try std.testing.expectError(error.NotStandalone, validateStandalonePackage(gpa, dir_h.fd, &m_clean, &no_neighbours));
    }

    // 5. Red test: manifest invoking `zig build` without build.zig is refused.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(root);
        var dir_h = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
        defer dir_h.close();
        try std.testing.expectError(error.NotStandalone, validateStandalonePackage(gpa, dir_h.fd, &m_clean, &no_neighbours));
    }

    // 6. Control: non-Zig package (no build.zig, no build.zig.zon, no zig build script) returns false.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(root);
        var dir_h = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
        defer dir_h.close();
        var m_plain = try manifest.Manifest.initDefault(gpa, "plain");
        defer m_plain.deinit();
        try std.testing.expectEqual(false, try validateStandalonePackage(gpa, dir_h.fd, &m_plain, &no_neighbours));
    }
}

test "error-path: validateStandaloneArchive, validateStandaloneArchiveCollectRefs" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const cwd_path = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(cwd_path);

    // 1. Valid closure archive with ../ sibling inside archive + root LICENSE passes and collects refs.
    var ok_tmp = std.testing.tmpDir(.{});
    defer ok_tmp.cleanup();
    try ok_tmp.dir.createDirPath(io, "packages/pkg");
    try ok_tmp.dir.createDirPath(io, "packages/sib");
    try ok_tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
    try ok_tmp.dir.writeFile(io, .{ .sub_path = "packages/pkg/build.zig", .data = "const p = \"../sib/lib.zig\";\n" });
    try ok_tmp.dir.writeFile(io, .{
        .sub_path = "packages/pkg/build.zig.zon",
        .data = ".{ .name = .pkg, .version = \"0.1.0\", .dependencies = .{ .sib = .{ .path = \"../sib\" } } }\n",
    });
    try ok_tmp.dir.writeFile(io, .{ .sub_path = "packages/sib/lib.zig", .data = "pub const x = 1;\n" });
    const ok_root = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &ok_tmp.sub_path });
    defer gpa.free(ok_root);

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, root_p: []const u8) !void {
            var dir_h = try fsopen.openDir(a, fsopen.CWD, root_p, .{ .source = .typed, .max_bytes = 0 });
            defer dir_h.close();
            try validateStandaloneArchive(a, dir_h.fd, "pkg", &no_neighbours);
            var refs: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (refs.items) |r| a.free(r);
                refs.deinit(a);
            }
            try validateStandaloneArchiveCollectRefs(a, dir_h.fd, "pkg", &refs);
            try std.testing.expect(refs.items.len >= 2);
        }
    }.body, .{ok_root});
    try std.testing.expect(runs >= 2);

    // 2. Missing sibling target inside archive -> NotStandalone.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "packages/pkg");
        try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/pkg/build.zig", .data = "pub fn build() void {}\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/pkg/build.zig.zon",
            .data = ".{ .name = .pkg, .version = \"0.1.0\", .dependencies = .{ .sib = .{ .path = \"../missing\" } } }\n",
        });
        const r = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(r);
        var dh = try fsopen.openDir(gpa, fsopen.CWD, r, .{ .source = .typed, .max_bytes = 0 });
        defer dh.close();
        try std.testing.expectError(error.NotStandalone, validateStandaloneArchive(gpa, dh.fd, "pkg", &no_neighbours));
    }

    // 3. Escaping archive root (../../../outside) -> NotStandalone.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "packages/pkg");
        try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/pkg/build.zig", .data = "const p = \"../../../outside\";\n" });
        const r = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(r);
        var dh = try fsopen.openDir(gpa, fsopen.CWD, r, .{ .source = .typed, .max_bytes = 0 });
        defer dh.close();
        try std.testing.expectError(error.NotStandalone, validateStandaloneArchive(gpa, dh.fd, "pkg", &no_neighbours));
    }

    // 4. Missing root LICENSE -> NotStandalone.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "packages/pkg");
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/pkg/build.zig", .data = "pub fn build() void {}\n" });
        const r = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(r);
        var dh = try fsopen.openDir(gpa, fsopen.CWD, r, .{ .source = .typed, .max_bytes = 0 });
        defer dh.close();
        try std.testing.expectError(error.NotStandalone, validateStandaloneArchive(gpa, dh.fd, "pkg", &no_neighbours));
    }

    // 5. Absolute path in build.zig.zon -> NotStandalone.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "packages/pkg");
        try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/pkg/build.zig", .data = "pub fn build() void {}\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/pkg/build.zig.zon",
            .data = ".{ .name = .pkg, .version = \"0.1.0\", .dependencies = .{ .ext = .{ .path = \"/opt/ext\" } } }\n",
        });
        const r = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(r);
        var dh = try fsopen.openDir(gpa, fsopen.CWD, r, .{ .source = .typed, .max_bytes = 0 });
        defer dh.close();
        try std.testing.expectError(error.NotStandalone, validateStandaloneArchive(gpa, dh.fd, "pkg", &no_neighbours));
    }

    // 6. build.zig.zon without sibling build.zig -> NotStandalone.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "packages/pkg");
        try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/pkg/build.zig.zon",
            .data = ".{ .name = .pkg, .version = \"0.1.0\", .dependencies = .{} }\n",
        });
        const r = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(r);
        var dh = try fsopen.openDir(gpa, fsopen.CWD, r, .{ .source = .typed, .max_bytes = 0 });
        defer dh.close();
        try std.testing.expectError(error.NotStandalone, validateStandaloneArchive(gpa, dh.fd, "pkg", &no_neighbours));
    }

    // 7. Symlink inside archive -> NotStandalone.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "packages/pkg");
        try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/pkg/build.zig", .data = "pub fn build() void {}\n" });
        try tmp.dir.symLink(io, "LICENSE", "packages/pkg/link.txt", .{});
        const r = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
        defer gpa.free(r);
        var dh = try fsopen.openDir(gpa, fsopen.CWD, r, .{ .source = .typed, .max_bytes = 0 });
        defer dh.close();
        try std.testing.expectError(error.NotStandalone, validateStandaloneArchive(gpa, dh.fd, "pkg", &no_neighbours));
    }
}

test "error-path: publishLicenseGate" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, ".quickpack/libs/dep");
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: MIT\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "src/lib.zig",
        .data = "// " ++ license.MARKER_ASCII ++ " MIT\npub const ok = 1;\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack/libs/dep/quickpack.yaml",
        .data = "package:\n  name: dep\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack/libs/dep/LICENSE",
        .data = "Apache License\nVersion 2.0, January 2004\n",
    });

    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var proj_dir = try store.Dir.openPath(gpa, root);
    defer proj_dir.close();

    var opened_st = try store.Store.open(gpa, root, .live);
    defer opened_st.deinit(gpa);
    const st = &opened_st.ok;

    var opened_dep = try st.openPackage(.lib, "dep");
    defer opened_dep.deinit(gpa);
    const dep_hash = try fetcher.hashTreeFd(gpa, opened_dep.ok.fd);
    const dep_sha = try std.fmt.allocPrint(gpa, "sha256-tree-v2:{s}", .{&dep_hash});
    defer gpa.free(dep_sha);

    const lock_yaml = try std.fmt.allocPrint(gpa,
        \\version: 5
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    provided_backends:
        \\      - metal
        \\    build_mode: no-build
        \\    resolution: null
        \\    packages:
        \\      dep:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:upstream/dep
        \\        base_identity_sha256: "{s}0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        \\        install_path: .quickpack/libs/dep
        \\        prepared_sha256: "{s}"
        \\        edges:
        \\          - from: "root:demo"
        \\            want: head
        \\
    , .{ manifest.BASE_INPUTS_PREFIX, dep_sha });
    defer gpa.free(lock_yaml);
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-lock", .data = lock_yaml });

    var lf = try manifest.Lockfile.decodeForReader(gpa, lock_yaml);
    defer lf.deinit();
    const entries = lf.sections.items[0].entries.items;

    const notices = try manifest.generateNoticesForEntries(gpa, io, st, "demo", "0.1.0", entries);
    defer gpa.free(notices);
    try tmp.dir.writeFile(io, .{ .sub_path = "THIRD_PARTY_NOTICES.md", .data = notices });
    const citations = try manifest.generateCitationsForEntries(gpa, io, st, "demo", "0.1.0", null, entries);
    defer gpa.free(citations);
    try tmp.dir.writeFile(io, .{ .sub_path = "CITATIONS.md", .data = citations });

    const opts: GateOptions = .{
        .project_name = "demo",
        .project_version = "0.1.0",
        .project_dir = &proj_dir,
        .store_opt = st,
        .entries = entries,
        .section_key = "metal/macos/arm64",
        .policy = null,
        .mode = .publish,
    };
    {
        var base = try publishLicenseGate(gpa, io, opts);
        defer base.deinit();
        try std.testing.expect(!base.isBlocked());
        try std.testing.expect(base.notices_checked);
        try std.testing.expect(base.citations_checked);
    }

    // Missing CITATIONS.md blocks publish with citations_mismatch while notices still match.
    try tmp.dir.deleteFile(io, "CITATIONS.md");
    {
        var missing_cit = try publishLicenseGate(gpa, io, opts);
        defer missing_cit.deinit();
        try std.testing.expect(missing_cit.isBlocked());
        try std.testing.expect(!missing_cit.notices_mismatch);
        try std.testing.expect(missing_cit.citations_mismatch);
    }
    // Stale 1-byte drifted CITATIONS.md blocks publish with citations_mismatch.
    const drifted_cit = try std.fmt.allocPrint(gpa, "{s} ", .{citations});
    defer gpa.free(drifted_cit);
    try tmp.dir.writeFile(io, .{ .sub_path = "CITATIONS.md", .data = drifted_cit });
    {
        var drift_cit = try publishLicenseGate(gpa, io, opts);
        defer drift_cit.deinit();
        try std.testing.expect(drift_cit.isBlocked());
        try std.testing.expect(!drift_cit.notices_mismatch);
        try std.testing.expect(drift_cit.citations_mismatch);
    }
    // An address with a login in it is named with its line.
    try tmp.dir.writeFile(io, .{ .sub_path = "CITATIONS.md", .data = "# Citations\n\n- Source: `git+https://key@host/a.git`\n" });
    {
        var with_login = try publishLicenseGate(gpa, io, opts);
        defer with_login.deinit();
        try std.testing.expect(std.mem.indexOf(u8, with_login.citations_reason.?, "line 3, has an address with a login") != null);
        try std.testing.expect(std.mem.indexOf(u8, with_login.citations_reason.?, "key") == null);
    }
    // Restore valid CITATIONS.md for OOM gate loop below.
    try tmp.dir.writeFile(io, .{ .sub_path = "CITATIONS.md", .data = citations });

    const runs = try qsgate.run(struct {
        fn runGate(a: Allocator, io_h: std.Io, proj_root: []const u8, lock_entries: []const manifest.LockEntry) !void {
            var pdir = try store.Dir.openPath(a, proj_root);
            defer pdir.close();
            var ost = try store.Store.open(a, proj_root, .live);
            defer ost.deinit(a);
            const s = switch (ost) {
                .ok => |*v| v,
                else => return error.IoFailed,
            };
            var rep = try publishLicenseGate(a, io_h, .{
                .project_name = "demo",
                .project_version = "0.1.0",
                .project_dir = &pdir,
                .store_opt = s,
                .entries = lock_entries,
                .section_key = "metal/macos/arm64",
                .policy = null,
                .mode = .publish,
            });
            rep.deinit();
        }
    }.runGate, .{ io, root, entries });
    try std.testing.expect(runs >= 2);
}
