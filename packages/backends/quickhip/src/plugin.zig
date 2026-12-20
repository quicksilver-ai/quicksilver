//! `quickhip` — Standalone AMD ROCm/HIP / hipRTC / hipGraph Backend Extension.
//! Built as `libquickhip.{so,dylib}` and installed via `qpk add backend:hip`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.hip.vtable, qs.backend.catalog.byKind(.hip).lib_name, version.VERSION);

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
