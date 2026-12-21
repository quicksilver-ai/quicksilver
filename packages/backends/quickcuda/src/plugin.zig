//! `quickcuda` — Standalone NVIDIA CUDA Driver API / NVRTC / CUgraph Backend Extension.
//! Built as `libquickcuda.{so,dylib}` and installed via `qpk add backend:cuda`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.cuda.vtable, version.VERSION);

pub export fn qs_backend_plugin_init_v3(
    out_vt_opt: ?*reg.QsBackendVTable,
    out_cap: u32,
    out_written_opt: ?*u32,
    out_abi_version_opt: ?*u32,
) callconv(.c) c_int {
    return reg.copyOutPluginInit(&c_vtable, out_vt_opt, out_cap, out_written_opt, out_abi_version_opt);
}

/// Borrowed NUL-terminated NVRTC source, valid until plugin unload.
/// Launch qs_rms_norm_f32 with one 32 to 256 thread warp-aligned block per row.
pub export fn qs_quickcuda_rmsnorm_f32_source() callconv(.c) [*:0]const u8 {
    return qs.ops.CUDA_RMS_NORM.ptr;
}
