// Keep the CLI template and the standalone adapter on the same sources.
pub const yaml = @embedFile("quickpack.yaml");
pub const files = .{ "plugin.c", "build.sh", "exports.map", "quicksilver_backend.h" };
pub fn content(comptime name: []const u8) []const u8 {
    return @embedFile(name);
}
