// SPDX-License-Identifier: Apache-2.0
//! The `aot_hook_impl` of a core that must get a kernel catalog, until `setKernelCatalog` in `build.zig` replaces it.

comptime {
    @compileError("this quicksilver needs a kernel catalog, but the build gives it none; call setKernelCatalog, or build without precompile-metal");
}
