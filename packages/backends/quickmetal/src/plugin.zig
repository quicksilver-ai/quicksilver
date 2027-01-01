//! `quickmetal` — Standalone Apple Metal + Metal 4.0 NAX Backend Extension.
//! Built as `libquickmetal.dylib` and installed via `qpk add backend:metal`.

const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const reg = qs.BackendRegistry;
const plugin_export = @import("backend_plugin_export");

const version = @import("version.zig");

/// Registers embedded AOT `.metallib` entries through the single `precompiled_catalog` owner
/// (`#1644` B1) so hosts at older Quicksilver pins keep `rt_jit == 0` when loading this plugin,
/// while `packages/quicksilver-core/backend/metal.zig` imports zero catalog modules.
fn pluginDeviceInitDefault(cfg: qs.backend.BackendConfig, out_info: *qs.backend.DeviceInfo) qs.Error!*anyopaque {
    const raw = try qs.backend.metal.vtable.deviceInitDefault(cfg, out_info);
    errdefer qs.backend.metal.vtable.deviceRelease(raw);
    const effective_lang_ver = qs.backend.effectiveMetalLangVer(out_info.api_version);
    try catalog.precompiled_catalog.ensureRegisteredVTable(&qs.backend.metal.vtable, raw, effective_lang_ver);
    return raw;
}

const plugin_vtable: qs.backend.VTable = blk: {
    var vt = qs.backend.metal.vtable;
    vt.deviceInitDefault = pluginDeviceInitDefault;
    break :blk vt;
};

const c_vtable: reg.QsBackendVTable = plugin_export.exportZigVTable(&plugin_vtable, version.VERSION);

comptime {
    plugin_export.exportPluginInit(&c_vtable);
}
