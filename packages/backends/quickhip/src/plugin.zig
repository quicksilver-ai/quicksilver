//! `quickhip` — Standalone AMD ROCm/HIP / hipRTC / hipGraph Backend Extension.
//! Built as `libquickhip.{so,dylib}` and installed via `qpk add backend:hip`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.hip.vtable, version.VERSION);

comptime {
    reg.exportPluginInit(&c_vtable);
}
