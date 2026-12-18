const std = @import("std");

pub const PrecompiledMetalShader = struct {
    path: []const u8,
    /// Comma-separated math modes to precompile for this shader.
    modes: []const u8,
};

pub const PrecompileStep = struct {
    run: *std.Build.Step.Run,
    out_dir: std.Build.LazyPath,
};

pub fn addPrecompileStep(
    b: *std.Build,
    qs_root: std.Build.LazyPath,
    shaders: []const PrecompiledMetalShader,
) PrecompileStep {
    const cmd = b.addSystemCommand(&.{"bash"});
    cmd.setName("precompile-metallibs");
    cmd.addFileArg(qs_root.path(b, "scripts/precompile_metallibs.sh"));
    const out_dir = cmd.addOutputDirectoryArg2("precompiled_metallibs", .{});
    cmd.addArg("--depfile");
    _ = cmd.addDepFileOutputArg("precompiled_metallibs.d");
    for (shaders) |shader| {
        cmd.addArg("--shader");
        cmd.addFileArg2(qs_root.path(b, shader.path), .{ .suffix = b.fmt(":{s}", .{shader.modes}) });
    }
    return .{ .run = cmd, .out_dir = out_dir };
}
