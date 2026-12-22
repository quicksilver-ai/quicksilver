//! `quickmetal` — Standalone Apple Metal + Metal 4.0 NAX Backend Extension.
//! Built as `libquickmetal.dylib` and installed via `qpk add backend:metal`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.metal.vtable, version.VERSION);

comptime {
    reg.exportPluginInit(&c_vtable);
}
