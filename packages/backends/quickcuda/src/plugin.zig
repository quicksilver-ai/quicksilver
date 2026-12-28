//! `quickcuda` — Standalone NVIDIA CUDA Driver API / NVRTC / CUgraph Backend Extension.
//! Built as `libquickcuda.{so,dylib}` and installed via `qpk add backend:cuda`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;
const plugin_export = @import("backend_plugin_export");

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = plugin_export.exportZigVTable(&qs.backend.cuda.vtable, version.VERSION);

comptime {
    plugin_export.exportPluginInit(&c_vtable);
}

/// Borrowed NUL-terminated NVRTC source, valid until plugin unload.
/// Launch qs_rms_norm_f32 with one 32 to 256 thread warp-aligned block per row.
pub export fn qs_quickcuda_rmsnorm_f32_source() callconv(.c) [*:0]const u8 {
    return @embedFile("rmsnorm.cu").ptr;
}
