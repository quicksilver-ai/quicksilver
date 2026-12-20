//! Shared helpers for the GPU tests (NAX and residency-set gates, BF16/F32 tolerance helpers, guarded outputs).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");

pub const RequireNaxMode = enum { optional, required };

pub fn parseRequireNaxValue(raw: ?[]const u8) !RequireNaxMode {
    const val = raw orelse return .optional;
    if (val.len == 0) return .optional;
    const enabled = qs.qsenv.parseBool01(val) catch |err| {
        std.debug.print("[quicksilver] invalid QS_REQUIRE_NAX='{s}' (expected '0' or '1')\n", .{val});
        return err;
    };
    return if (enabled) .required else .optional;
}

pub fn requireNaxFromEnv() !RequireNaxMode {
    const raw = if (std.c.getenv("QS_REQUIRE_NAX")) |p| std.mem.span(p) else null;
    return parseRequireNaxValue(raw);
}

pub fn checkOptionalNaxSectionWithMode(supports_nax: bool, mode: RequireNaxMode, test_label: []const u8) !bool {
    if (supports_nax) return true;
    switch (mode) {
        .required => {
            std.debug.print("[quicksilver] FAIL {s}: QS_REQUIRE_NAX=1 requires Metal 4.0 NAX support, but device reports supportsNax()=false\n", .{test_label});
            return error.NaxRequired;
        },
        .optional => {
            std.debug.print("[quicksilver] Skipping NAX section of {s} (Metal 4.0 NAX unavailable)\n", .{test_label});
            return false;
        },
    }
}

pub fn checkOptionalNaxSection(info: qs.backend.DeviceInfo, test_label: []const u8) !bool {
    const mode = try requireNaxFromEnv();
    return checkOptionalNaxSectionWithMode(info.supportsNax(), mode, test_label);
}

pub fn requireNax(info: qs.backend.DeviceInfo, test_label: []const u8) !void {
    if (!try checkOptionalNaxSection(info, test_label)) {
        return error.SkipZigTest;
    }
}

pub fn checkResidencySetsWithMode(
    supported: bool,
    mode: RequireNaxMode,
    test_label: []const u8,
    dev_name: []const u8,
) !void {
    if (supported) return;
    switch (mode) {
        .required => {
            std.debug.print("[quicksilver] FAIL {s}: QS_REQUIRE_NAX=1 requires MTLResidencySet support, but device '{s}' lacks it\n", .{ test_label, dev_name });
            return error.ResidencySetUnsupported;
        },
        .optional => {
            std.debug.print("[quicksilver] Skipping {s} (MTLResidencySet unsupported on device '{s}')\n", .{ test_label, dev_name });
            return error.SkipZigTest;
        },
    }
}

/// Single owner of the `MTLResidencySet` capability gate for residency-set GPU tests.
/// Probes `MTLDevice` directly (independent of `qs_queue_create`) so:
/// - non-macOS, dynamic Metal plugins, macOS < 15, or GPUs without Metal 3
///   `MTLResidencySet` support (e.g. Apple Paravirtual Apple5 GPU) skip loudly with
///   a reason (unless `QS_REQUIRE_NAX=1`, which fails closed);
/// - Metal 3 / Apple Silicon macOS 15+ hardware never skips: if `qs_queue_create`
///   fails to create `QsQueueState.rs`, the test still fails hard.
pub fn requireResidencySets(test_label: []const u8) !void {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) {
        std.debug.print("[quicksilver] Skipping {s} (MTLResidencySet requires macOS 15+)\n", .{test_label});
        return error.SkipZigTest;
    }
    if (qs.BackendRegistry.isDynamicallyLoaded(.metal)) {
        std.debug.print("[quicksilver] Skipping {s} (dynamic Metal plugin does not expose internal test probes)\n", .{test_label});
        return error.SkipZigTest;
    }
    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();
    const mode = try requireNaxFromEnv();
    try checkResidencySetsWithMode(
        qs.backend.metal.supportsResidencySetsForTest(dev.raw),
        mode,
        test_label,
        dev.info.name(),
    );
}

pub fn handleMissingDeviceWithMode(err: anyerror, mode: RequireNaxMode) anyerror {
    return switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => switch (mode) {
            .required => err,
            .optional => error.SkipZigTest,
        },
        else => err,
    };
}

pub fn handleMissingDevice(err: anyerror) anyerror {
    const mode = requireNaxFromEnv() catch |env_err| return env_err;
    return handleMissingDeviceWithMode(err, mode);
}

pub fn lcgNext(state: *u64) u32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @intCast(state.* >> 32);
}

pub fn randUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(lcgNext(state) & 0x00ff_ffff)) / 16777216.0;
    return lo + (hi - lo) * u;
}

pub const GuardedOutTensor = struct {
    pub const GUARD_BYTES: usize = 64;
    pub const SENTINEL: u8 = 0xA5;

    buf: qs.Buffer,
    tensor: qs.Tensor,
    out_bytes: usize,

    pub fn init(ctx: *qs.Context, dims: []const i32, dtype: qs.DType) !GuardedOutTensor {
        var elems: usize = 1;
        for (dims) |d| {
            try std.testing.expect(d >= 0);
            elems *= @intCast(d);
        }
        const out_bytes = elems * dtype.byteSize();
        var buf = try ctx.allocBuffer(out_bytes + GUARD_BYTES);
        errdefer buf.deinit();
        @memset(buf.bytes().?, SENTINEL);
        const tensor = try buf.asTensor(dims, dtype);
        return .{ .buf = buf, .tensor = tensor, .out_bytes = out_bytes };
    }

    pub fn deinit(self: *GuardedOutTensor) void {
        self.buf.deinit();
    }

    pub fn expectGuardIntact(self: *const GuardedOutTensor) !void {
        const tail = self.buf.bytes().?[self.out_bytes .. self.out_bytes + GUARD_BYTES];
        for (tail) |b| {
            try std.testing.expectEqual(SENTINEL, b);
        }
    }
};

pub fn fusionBufSlot(comptime root: anytype, comptime name: []const u8) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown fusion buffer operand: " ++ name);
    };
}

pub fn fusionParamsSlot(comptime root: anytype) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}
