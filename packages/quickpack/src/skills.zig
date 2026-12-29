//! Single owner of the bundled `qpk` agent skill catalog (`packages/quickpack/skills/`).
//!
//! Every bundled skill is embedded at compile time via `packages/quickpack/build.zig`
//! (`addSkillImports`) and validated at comptime for safe directory names, unique IDs,
//! and matching YAML frontmatter `name:` headers.

const std = @import("std");

pub const DEFAULT_SKILL_NAME = "quickpack";

pub const Category = enum {
    core,
    kgdag,
    perf,

    pub fn label(self: Category) []const u8 {
        return switch (self) {
            .core => "core",
            .kgdag => "kgdag",
            .perf => "perf",
        };
    }
};

pub const Skill = struct {
    name: []const u8,
    category: Category,
    /// True for machine- and platform-agnostic development skills installed by `--dev`
    /// (and mirrored in repo `.agents/skills/`).
    is_dev: bool,
    summary: []const u8,
    content: []const u8,
};

pub const ALL = [_]Skill{
    // --- Core CLI, serving, and repo development ---
    .{
        .name = "quickpack",
        .category = .core,
        .is_dev = false,
        .summary = "Full `qpk` operating & paranoid supply-chain security protocol",
        .content = @embedFile("skill_quickpack"),
    },
    .{
        .name = "qpk-simple",
        .category = .core,
        .is_dev = true,
        .summary = "Concise everyday `qpk` and `qsrv` cheatsheet (minimal flags, zero unnecessary `qpk init`)",
        .content = @embedFile("skill_qpk-simple"),
    },
    .{
        .name = "quickserve",
        .category = .core,
        .is_dev = true,
        .summary = "Serve models and troubleshoot `qsrv` (recipes, OpenAI API, `kl-eval`, global fallback)",
        .content = @embedFile("skill_quickserve"),
    },
    .{
        .name = "quicksilver-dev",
        .category = .core,
        .is_dev = true,
        .summary = "Platform-agnostic Quicksilver monorepo, Zig build, and verification gate guide",
        .content = @embedFile("skill_quicksilver-dev"),
    },
    .{
        .name = "quickpack-authoring",
        .category = .core,
        .is_dev = true,
        .summary = "Author, adapt, patch, inspect, and publish `qpk` packages and releases",
        .content = @embedFile("skill_quickpack-authoring"),
    },
    .{
        .name = "quickengine-authoring",
        .category = .core,
        .is_dev = true,
        .summary = "Author standalone `qsrv` model engines (`qs_engine_plugin_init_v2`, option schemas, recipes)",
        .content = @embedFile("skill_quickengine-authoring"),
    },
    .{
        .name = "quickbackend-authoring",
        .category = .core,
        .is_dev = true,
        .summary = "Author and wire modular GPU backend plugins (`qs_backend_plugin_init_v3`, `quickdevice`)",
        .content = @embedFile("skill_quickbackend-authoring"),
    },
    .{
        .name = "quickllm-and-quant",
        .category = .core,
        .is_dev = true,
        .summary = "Compose native `quickllm` GPU steps and convert/KLD-score weights with `quickquant`",
        .content = @embedFile("skill_quickllm-and-quant"),
    },

    // --- KGDAG & kernel porting ---
    .{
        .name = "kgdag-architecture",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Decomposing GPU kernels into composable KGDAG cores, loaders, hooks, and stores",
        .content = @embedFile("skill_kgdag-architecture"),
    },
    .{
        .name = "kgdag-hook-design",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Writing zero-overhead `.qkh.hpp` weight hooks, inline dequant loaders, and epilogues",
        .content = @embedFile("skill_kgdag-hook-design"),
    },
    .{
        .name = "kgdag-op-contract-dispatch",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Fail-closed `op_contract` dispatch, comptime ABI slots, barriers, and AOT capture",
        .content = @embedFile("skill_kgdag-op-contract-dispatch"),
    },
    .{
        .name = "kgdag-row-fold-and-tile-reuse",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Amortizing inline quantized weight unpacking across row blocks in MoE/GEMM kernels",
        .content = @embedFile("skill_kgdag-row-fold-and-tile-reuse"),
    },
    .{
        .name = "kgdag-air-zero-overhead",
        .category = .kgdag,
        .is_dev = true,
        .summary = "LLVM AIR zero-overhead proofs, spill/alloca budgets, outlining, and occupancy gates",
        .content = @embedFile("skill_kgdag-air-zero-overhead"),
    },
    .{
        .name = "kgdag-verification-parity",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Bit-exact 0-ULP parity proofs, negative contract tests, and multi-shape A/B gates",
        .content = @embedFile("skill_kgdag-verification-parity"),
    },
    .{
        .name = "kernel-port-numerics",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Common numerical errors when porting GPU kernels (rounding, reductions, FMA, NaNs)",
        .content = @embedFile("skill_kernel-port-numerics"),
    },
    .{
        .name = "kernel-port-speed",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Common speed regressions in bit-exact GPU kernel ports (runtime sizes, 64-bit math, spills)",
        .content = @embedFile("skill_kernel-port-speed"),
    },
    .{
        .name = "cuda-backend-porting",
        .category = .kgdag,
        .is_dev = true,
        .summary = "Port NVIDIA CUDA kernels: dynamic driver/NVRTC loading, math modes, and fail-closed errors",
        .content = @embedFile("skill_cuda-backend-porting"),
    },

    // --- Benchmarking & GPU performance diagnostic lenses ---
    .{
        .name = "benchmark-standard",
        .category = .perf,
        .is_dev = true,
        .summary = "Mandatory LLM benchmark columns, greedy+card sweeps, concurrency/recovery, and chart spec",
        .content = @embedFile("skill_benchmark-standard"),
    },
    .{
        .name = "perf-lens-platform-state",
        .category = .perf,
        .is_dev = true,
        .summary = "Pre-flight clock, PCIe runtime-PM, thermal, power-cap, and cold-load checks",
        .content = @embedFile("skill_perf-lens-platform-state"),
    },
    .{
        .name = "perf-lens-algorithmic-work",
        .category = .perf,
        .is_dev = true,
        .summary = "Algorithmic work-reduction and dead-output diagnostic lens",
        .content = @embedFile("skill_perf-lens-algorithmic-work"),
    },
    .{
        .name = "perf-lens-determinism-parity",
        .category = .perf,
        .is_dev = true,
        .summary = "Determinism, numerical parity, fast-math NaN safety, and regime-isolation lens",
        .content = @embedFile("skill_perf-lens-determinism-parity"),
    },
    .{
        .name = "perf-lens-bubbles",
        .category = .perf,
        .is_dev = true,
        .summary = "Inter-dispatch and inter-phase GPU idle-bubble diagnostic lens",
        .content = @embedFile("skill_perf-lens-bubbles"),
    },
    .{
        .name = "perf-lens-drains",
        .category = .perf,
        .is_dev = true,
        .summary = "GPU pipeline-drain, barrier, and synchronization-flush diagnostic lens",
        .content = @embedFile("skill_perf-lens-drains"),
    },
    .{
        .name = "perf-lens-stalls",
        .category = .perf,
        .is_dev = true,
        .summary = "GPU and host execution-stall diagnostic lens (sync, barrier, memory, atomic stalls)",
        .content = @embedFile("skill_perf-lens-stalls"),
    },
    .{
        .name = "perf-lens-starvation",
        .category = .perf,
        .is_dev = true,
        .summary = "GPU core and command-queue starvation lens (underfilled grids, wave-tail, skew)",
        .content = @embedFile("skill_perf-lens-starvation"),
    },
    .{
        .name = "perf-lens-threadgroup-scheduling",
        .category = .perf,
        .is_dev = true,
        .summary = "Threadgroup sizing, grid geometry, work partitioning, and co-scheduling lens",
        .content = @embedFile("skill_perf-lens-threadgroup-scheduling"),
    },
    .{
        .name = "perf-lens-occupancy",
        .category = .perf,
        .is_dev = true,
        .summary = "Threadgroup/simdgroup occupancy, register pressure, allocas, and SRAM/LDS limits",
        .content = @embedFile("skill_perf-lens-occupancy"),
    },
    .{
        .name = "perf-lens-memory-hierarchy",
        .category = .perf,
        .is_dev = true,
        .summary = "DRAM bandwidth, coalescing, bank conflicts, and traffic amplification lens",
        .content = @embedFile("skill_perf-lens-memory-hierarchy"),
    },
    .{
        .name = "perf-lens-slc-residency",
        .category = .perf,
        .is_dev = true,
        .summary = "Last-level cache (SLC/MALL/L2) residency, strip-mining, and tile-swizzle lens",
        .content = @embedFile("skill_perf-lens-slc-residency"),
    },
    .{
        .name = "perf-lens-compute-unit",
        .category = .perf,
        .is_dev = true,
        .summary = "Compute-unit and tensor-core utilization lens (precision pipe, tile efficiency, ALU)",
        .content = @embedFile("skill_perf-lens-compute-unit"),
    },
};

pub fn isSafeSkillName(name: []const u8) bool {
    if (name.len == 0 or name.len > 64) return false;
    if (name[0] == '-' or name[name.len - 1] == '-') return false;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '-';
        if (!ok) return false;
    }
    return true;
}

comptime {
    @setEvalBranchQuota(20_000);
    for (ALL, 0..) |s, i| {
        if (!isSafeSkillName(s.name)) @compileError("unsafe skill name: " ++ s.name);
        if (s.content.len == 0) @compileError("empty skill content: " ++ s.name);
        const expected_prefix = "---\nname: " ++ s.name ++ "\n";
        if (!std.mem.startsWith(u8, s.content, expected_prefix)) {
            @compileError("frontmatter prefix/name mismatch for skill: " ++ s.name);
        }
        for (ALL[i + 1 ..]) |other| {
            if (std.mem.eql(u8, s.name, other.name)) {
                @compileError("duplicate skill name: " ++ s.name);
            }
        }
    }
}

pub fn lookup(name: []const u8) ?*const Skill {
    for (&ALL) |*s| {
        if (std.mem.eql(u8, s.name, name)) return s;
    }
    return null;
}

pub const SelectError = error{
    UnknownSkill,
    ConflictingSelection,
    OutOfMemory,
};

pub const SelectionResult = struct {
    items: std.ArrayListUnmanaged(*const Skill) = .empty,
    unknown_name: ?[]const u8 = null,

    pub fn deinit(self: *SelectionResult, gpa: std.mem.Allocator) void {
        self.items.deinit(gpa);
    }
};

/// Resolves which skills `qpk skill install` should install.
/// Validates all names upfront before any filesystem write occurs.
pub fn selectForInstall(
    gpa: std.mem.Allocator,
    install_all: bool,
    install_dev: bool,
    names: []const []const u8,
) SelectError!SelectionResult {
    if (install_all and install_dev) return error.ConflictingSelection;
    if ((install_all or install_dev) and names.len > 0) return error.ConflictingSelection;

    var res: SelectionResult = .{};
    errdefer res.deinit(gpa);

    if (install_all) {
        try res.items.ensureTotalCapacity(gpa, ALL.len);
        for (&ALL) |*s| res.items.appendAssumeCapacity(s);
        return res;
    }
    if (install_dev) {
        for (&ALL) |*s| {
            if (s.is_dev) try res.items.append(gpa, s);
        }
        return res;
    }
    if (names.len == 0) {
        const def = lookup(DEFAULT_SKILL_NAME) orelse unreachable;
        try res.items.append(gpa, def);
        return res;
    }

    for (names) |name| {
        const found = lookup(name) orelse {
            res.unknown_name = name;
            return error.UnknownSkill;
        };
        var seen = false;
        for (res.items.items) |prev| {
            if (prev == found) {
                seen = true;
                break;
            }
        }
        if (!seen) try res.items.append(gpa, found);
    }
    return res;
}

pub fn formatListAlloc(gpa: std.mem.Allocator) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);

    var max_name: usize = 0;
    for (ALL) |s| max_name = @max(max_name, s.name.len);

    try out.appendSlice(gpa, "Bundled agent skills:\n");
    for (ALL) |s| {
        try out.appendSlice(gpa, "  ");
        try out.appendSlice(gpa, s.name);
        const pad = max_name - s.name.len + 2;
        for (0..pad) |_| try out.append(gpa, ' ');
        try out.append(gpa, '[');
        try out.appendSlice(gpa, s.category.label());
        try out.appendSlice(gpa, "]");
        const cat_pad = 6 - s.category.label().len;
        for (0..cat_pad) |_| try out.append(gpa, ' ');
        try out.appendSlice(gpa, s.summary);
        try out.append(gpa, '\n');
    }
    try out.appendSlice(gpa,
        \\
        \\Install examples:
        \\  qpk skill install                 # install default `quickpack` skill globally
        \\  qpk skill install --dev           # install all development/kernel/perf skills globally
        \\  qpk skill install --all --local   # install every bundled skill into ./.agents/skills/
        \\  qpk skill print <name>            # print a skill to stdout
        \\
    );
    return out.toOwnedSlice(gpa);
}

test "skills: catalog integrity and lookup" {
    try std.testing.expectEqual(@as(usize, 30), ALL.len);
    const qp = lookup("quickpack").?;
    try std.testing.expect(!qp.is_dev);
    try std.testing.expectEqual(Category.core, qp.category);

    const qs = lookup("qpk-simple").?;
    try std.testing.expect(qs.is_dev);
    try std.testing.expect(lookup("quickserve") != null);
    try std.testing.expect(lookup("quicksilver-dev") != null);
    try std.testing.expect(lookup("quickpack-authoring") != null);
    try std.testing.expect(lookup("quickengine-authoring") != null);
    try std.testing.expect(lookup("quickbackend-authoring") != null);
    try std.testing.expect(lookup("quickllm-and-quant") != null);
    try std.testing.expect(lookup("cuda-backend-porting") != null);
    try std.testing.expect(lookup("kgdag-architecture") != null);
    try std.testing.expect(lookup("benchmark-standard") != null);
    try std.testing.expect(lookup("perf-lens-occupancy") != null);
    try std.testing.expect(lookup("does-not-exist") == null);
    try std.testing.expect(!isSafeSkillName("../escape"));
    try std.testing.expect(!isSafeSkillName("a/b"));
    try std.testing.expect(!isSafeSkillName(""));
}

test "skills: selectForInstall default, --dev, --all, named, dedup, errors" {
    const gpa = std.testing.allocator;

    // Default (no flags, no names) -> quickpack only (backwards compatible).
    {
        var sel = try selectForInstall(gpa, false, false, &.{});
        defer sel.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), sel.items.items.len);
        try std.testing.expectEqualStrings("quickpack", sel.items.items[0].name);
    }

    // --dev -> all dev skills (excludes paranoid quickpack doc with scanner fixtures).
    {
        var sel = try selectForInstall(gpa, false, true, &.{});
        defer sel.deinit(gpa);
        try std.testing.expectEqual(@as(usize, ALL.len - 1), sel.items.items.len);
        for (sel.items.items) |s| try std.testing.expect(s.is_dev);
    }

    // --all -> all bundled skills.
    {
        var sel = try selectForInstall(gpa, true, false, &.{});
        defer sel.deinit(gpa);
        try std.testing.expectEqual(ALL.len, sel.items.items.len);
    }

    // Explicit names deduplicate in argument order.
    {
        var sel = try selectForInstall(gpa, false, false, &.{ "qpk-simple", "quickserve", "qpk-simple" });
        defer sel.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), sel.items.items.len);
        try std.testing.expectEqualStrings("qpk-simple", sel.items.items[0].name);
        try std.testing.expectEqualStrings("quickserve", sel.items.items[1].name);
    }

    // Unknown name fails closed before writing anything.
    try std.testing.expectError(error.UnknownSkill, selectForInstall(gpa, false, false, &.{ "qpk-simple", "nope" }));
    // Conflicting flag combinations fail closed.
    try std.testing.expectError(error.ConflictingSelection, selectForInstall(gpa, true, true, &.{}));
    try std.testing.expectError(error.ConflictingSelection, selectForInstall(gpa, true, false, &.{"qpk-simple"}));
    try std.testing.expectError(error.ConflictingSelection, selectForInstall(gpa, false, true, &.{"qpk-simple"}));
}

test "skills: formatListAlloc lists every bundled skill" {
    const gpa = std.testing.allocator;
    const txt = try formatListAlloc(gpa);
    defer gpa.free(txt);
    for (ALL) |s| {
        try std.testing.expect(std.mem.indexOf(u8, txt, s.name) != null);
    }
}

test "error-path: selectForInstall" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: std.mem.Allocator) !void {
            var s1 = try selectForInstall(a, false, true, &.{});
            defer s1.deinit(a);
            var s2 = try selectForInstall(a, true, false, &.{});
            defer s2.deinit(a);
            var s3 = try selectForInstall(a, false, false, &.{ "qpk-simple", "quickserve" });
            defer s3.deinit(a);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: formatListAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: std.mem.Allocator) !void {
            const txt = try formatListAlloc(a);
            defer a.free(txt);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}
