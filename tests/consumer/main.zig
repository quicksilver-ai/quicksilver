// SPDX-License-Identifier: Apache-2.0
//! Broad consumer surface fixture: references public Quicksilver APIs across every leaf
//! (`qsenv`, `op_contract`, `devmatch` + `qsyaml`, `quickformats` + `fsopen`, `cabi_error`,
//! `quickgroup_llm` + `quickgroup_common_header`, `qs_metal_c`, `precompiled_metallibs`)
//! so Zig cannot skip broken module imports via lazy resolution.

const qs = @import("quicksilver");

export fn consumerSurfaceCheck() usize {
    // Core types, env, op_contract
    const dt_sz = @sizeOf(qs.DType);
    const env_sz = @sizeOf(qs.EnvConfig);
    _ = &qs.op_contract.validate;

    // devmatch -> qsyaml (nested leaf import)
    _ = &qs.kernel_groups.devmatch.parseTargetYaml;

    // quickformats -> fsopen (nested leaf import)
    _ = &qs.weights.SafetensorsFile.open;

    // ext + cabi_error
    _ = &qs.ext.Registry.registerKernel;

    // quickgroup_llm -> quickgroup_common_header (nested leaf import)
    _ = &qs.ext.llm.groupLlmCoreBundle;

    // backend/metal -> qs_metal_c + precompiled_metallibs
    _ = &qs.backend.metal.vtable;

    return dt_sz + env_sz;
}
