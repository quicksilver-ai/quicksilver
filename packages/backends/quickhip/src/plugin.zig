//! `quickhip` — Standalone AMD ROCm/HIP / hipRTC / hipGraph Backend Extension.
//! Built as `libquickhip.{so,dylib}` and installed via `qpk add backend:hip`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;
const plugin_export = @import("backend_plugin_export");

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = plugin_export.exportZigVTable(&qs.backend.hip.vtable, version.VERSION);

comptime {
    plugin_export.exportPluginInit(&c_vtable);
}
