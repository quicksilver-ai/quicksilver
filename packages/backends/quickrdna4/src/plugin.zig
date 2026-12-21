//! `quickrdna4` — Standalone Direct AMD RDNA 4 (GFX12: `gfx1200`/`gfx1201`) `/dev/kfd` HSA-AQL + HSACO Backend Extension.
//! Built as `libquickrdna4.{so,dylib}` and installed via `qpk add backend:rdna4`.
//!
//! Strictly targets AMD RDNA 4 (GFX12, `-mcpu=gfx1201`, Wave32, 64 KiB LDS/CU, RDNA 4 WMMA v2
//! FP8/BF16/FP16/INT8, dynamic VGPR allocation). Older RDNA 1/2/3/3.5 (`gfx10xx`/`gfx11xx`) and
//! CDNA (`gfx9xx`) are explicitly rejected by `isSupportedRdna4Isa`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

pub const isSupportedRdna4Isa = qs.backend.rdna4_hsa.isSupportedRdna4Isa;

const version = @import("version.zig");

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.rdna4_hsa.vtable, version.VERSION);

pub export fn qs_backend_plugin_init_v3(
    out_vt_opt: ?*reg.QsBackendVTable,
    out_cap: u32,
    out_written_opt: ?*u32,
    out_abi_version_opt: ?*u32,
) callconv(.c) c_int {
    return reg.copyOutPluginInit(&c_vtable, out_vt_opt, out_cap, out_written_opt, out_abi_version_opt);
}
