const std = @import("std");
const hal = @import("backend/backend.zig");
const registry = @import("backend/registry.zig");

test "QuickRDNA selects distinct native blobs and backend slots" {
    const rdna35 = hal.BackendKind.fromEndpointName("rdna35") orelse return error.MissingBackend;
    try std.testing.expectEqual(@as(u8, 4), @intFromEnum(rdna35));
    try std.testing.expect(registry.isBackendLibFilename("libquickrdna35.so", ".so"));
    const bundle: hal.KernelBundle = .{
        .fn_name_z = "k_copy_f32",
        .plasm_gfx1151 = "halo",
        .plasm_gfx1201 = "navi",
    };
    try std.testing.expectEqualStrings("halo", bundle.sourceFor(rdna35).?.src);
    try std.testing.expectEqualStrings("navi", bundle.sourceFor(.rdna4_hsa).?.src);
    try std.testing.expectEqual(@as(u8, 5), @intFromEnum(bundle.sourceFor(rdna35).?.lang));
    try std.testing.expect(bundle.sourceFor(.hip) == null);
}

test "QuickRDNA loads the installed backend through Quicksilver" {
    const path = std.c.getenv("QS_TEST_RDNA_PLUGIN") orelse return error.SkipZigTest;
    const kind = try registry.loadBackendPlugin(std.mem.span(path));
    const expected = std.c.getenv("QS_TEST_RDNA_ENDPOINT") orelse return error.MissingEndpoint;
    try std.testing.expectEqualStrings(std.mem.span(expected), kind.endpointName());
    try std.testing.expect(registry.isDynamicallyLoaded(kind));
    try std.testing.expectEqual(kind, registry.lookupRegistered(kind).?.kind);
}
