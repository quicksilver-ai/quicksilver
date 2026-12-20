//! `quickmetal` — Standalone Apple Metal + Metal 4.0 NAX Backend Extension.
//! Built as `libquickmetal.dylib` and installed via `qpk add backend:metal`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.metal.vtable, qs.backend.catalog.byKind(.metal).lib_name, version.VERSION);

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
