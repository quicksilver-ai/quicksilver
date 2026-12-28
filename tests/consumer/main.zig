// SPDX-License-Identifier: Apache-2.0
//! Broad consumer surface fixture: references public Quicksilver APIs across every leaf
//! (`qsenv`, `op_contract`, `devmatch` + `qsyaml`, `quickformats` + `fsopen`, `cabi_error`,
//! `quickgroup_llm` + `quickgroup_common_header`, `qs_metal_c`, `precompiled_metallibs`)
//! so Zig cannot skip broken module imports via lazy resolution.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const op_contract = @import("op_contract");
const lifecycle_handle = @import("lifecycle_handle");
const qsenv = @import("qsenv");
const quickformats = @import("quickformats");
const quickllm = @import("quickllm");
const quickmlx = @import("quickmlx");
const quickweights = @import("quickweights");
const quickgroup_elem = @import("quickgroup_elem");
const quickgroup_llm = @import("quickgroup_llm");
const quickgroup_llm_host = @import("quickgroup_llm_host");
const quickgroup_ops_host = @import("quickgroup_ops_host");
const quickgroup_ops = @import("quickgroup_ops");
const quickgroup_nax = @import("quickgroup_nax");
const quickgroup_catalog = @import("quickgroup_catalog");
const metal_units = @import("metal_units");
const all_exports = @import("all_exports");
const consumer_opts = @import("consumer_opts");

comptime {
    _ = all_exports;
    if (consumer_opts.exported_module_count < 20) {
        @compileError("expected at least 20 exported quicksilver modules");
    }
}

export fn consumerSurfaceCheck() usize {
    // Core types, env, op_contract, lifecycle_handle (via `quicksilver` and direct exported modules)
    const dt_sz = @sizeOf(qs.DType) + @sizeOf(lifecycle_handle.Handle);
    const env_sz = @sizeOf(qs.EnvConfig) + @sizeOf(qsenv.Config);
    _ = &qs.op_contract.validate;
    _ = &op_contract.validate;
    _ = &quickformats.safetensors_meta.parseHeader;
    _ = quickgroup_elem.GATHER_MM_ENTRIES.len;
    _ = &quickgroup_llm.lookupManifestMathMode;
    _ = quickgroup_ops.COPY_MSL.len;
    _ = quickgroup_nax.GEMM_THIN_MSL.len;
    _ = &metal_units.expectedPrecompiledEntryCount;
    _ = &quickgroup_catalog.precompiled_catalog.missCount;

    // devmatch -> qsyaml (nested leaf import)
    _ = &qs.kernel_groups.devmatch.parseTargetYaml;

    // quickweights -> quicksilver, quickformats and fsopen (nested leaf import)
    _ = &quickweights.SafetensorsFile.open;

    // quickllm -> quicksilver, quickcache, quickgroup_llm, op_contract and metal_units (nested leaf import)
    _ = &quickllm.llm.Step.begin;
    _ = &quickllm.kv_pool.KvPool.init;

    // quickmlx -> quicksilver, mlx_stock_metal, quickformats, op_contract and metal_units (nested leaf import)
    _ = &quickmlx.mlx.mlx_array_new;
    _ = &quickmlx.custom_kernel.generateSource;
    _ = &quickmlx.mlx_mxfp.stockQuantizeDims;

    // ext + cabi_error
    _ = &qs.ext.Registry.registerKernel;

    // quickgroup_llm_host -> quicksilver, quickcache, quickgroup_llm, op_contract and metal_units (nested leaf import)
    _ = &quickgroup_llm_host.llm.groupLlmCoreBundle;

    // quickgroup_ops_host -> quicksilver, qsenv, quickgroup_ops, quickgroup_nax, op_contract and metal_units (nested leaf import)
    _ = &quickgroup_ops_host.ops.rmsNorm;
    _ = &quickgroup_ops_host.mlx_sdpa_stock.plan;

    // backend/metal -> qs_metal_c + precompiled_metallibs
    _ = &qs.backend.metal.vtable;

    return dt_sz + env_sz;
}

test "B-T4 consumer dep.module embeds all precompiled metal_units entries on macOS" {
    if (builtin.os.tag != .macos) return;
    const expected = quickgroup_catalog.metal_units.expectedPrecompiledEntryCount();
    try std.testing.expect(expected >= 11);
    for (quickgroup_catalog.metal_units.units) |u| {
        if (u.aot != .precompiled) continue;
        const bytes = quickgroup_catalog.precompiled_catalog.precompiledMetallibBytes(u.name) orelse return error.MissingConsumerPrecompiledMetallib;
        try std.testing.expect(std.mem.startsWith(u8, bytes, "MTLB"));
    }
}
