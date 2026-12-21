//! `quickhip` — Standalone AMD ROCm/HIP / hipRTC / hipGraph Backend Extension.
//! Built as `libquickhip.{so,dylib}` and installed via `qpk add backend:hip`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.hip.vtable, version.VERSION);

pub export fn qs_backend_plugin_init_v3(
    out_vt_opt: ?*reg.QsBackendVTable,
    out_cap: u32,
    out_written_opt: ?*u32,
    out_abi_version_opt: ?*u32,
) callconv(.c) c_int {
    return reg.copyOutPluginInit(&c_vtable, out_vt_opt, out_cap, out_written_opt, out_abi_version_opt);
}
