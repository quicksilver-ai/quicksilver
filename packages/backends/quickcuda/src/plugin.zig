//! `quickcuda` — Standalone NVIDIA CUDA Driver API / NVRTC / CUgraph Backend Extension.
//! Built as `libquickcuda.{so,dylib}` and installed via `qpk add backend:cuda`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.cuda.vtable, qs.backend.catalog.byKind(.cuda).lib_name, version.VERSION);

pub export fn qs_backend_plugin_init(
    out_vt_opt: ?*?*const reg.QsBackendVTable,
    out_abi_version_opt: ?*u32,
) callconv(.c) c_int {
    const out_vt = out_vt_opt orelse return -1;
    const out_abi_version = out_abi_version_opt orelse return -1;
    out_vt.* = &c_vtable;
    out_abi_version.* = reg.QS_BACKEND_ABI_VERSION;
    return 0;
}

/// Borrowed NUL-terminated NVRTC source, valid until plugin unload.
/// Launch qs_rms_norm_f32 with one 32 to 256 thread warp-aligned block per row.
pub export fn qs_quickcuda_rmsnorm_f32_source() callconv(.c) [*:0]const u8 {
    return qs.ops.CUDA_RMS_NORM.ptr;
}
