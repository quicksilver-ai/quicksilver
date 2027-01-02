// SPDX-License-Identifier: Apache-2.0
//! Row family `fs` (FS-1, FS-2, FS-D, FS-N, FS-N5, FS-N6) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

const BENCH_COOL_REASON = "qsrv bench's cool gate reads the SoC temperature sensors through IOHIDEventSystem, as the shared harness does";
const BENCH_COOL_REMOVER = "none: macOS sensor read without sudo";

/// Single deny-by-default table of allowed `std.*` paths outside `packages/fsopen` (`FS-N`, #755).
/// Longest matching prefix wins. Every `std.*` path not covered here requires a per-site allow row
/// (callee-only unless `allow_type = true`). Classified against pinned Zig 0.17.1 `lib/std/`.
pub const ALLOWED_STD_PATHS = [_]root.StdPathEntry{
    // Pure non-FS subtrees (memory, math, formatting, containers, crypto, concurrency, syntax).
    .{ .path = "ArrayList", .kind = .subtree },
    .{ .path = "ArrayListUnmanaged", .kind = .subtree },
    .{ .path = "AutoHashMap", .kind = .subtree },
    .{ .path = "AutoHashMapUnmanaged", .kind = .subtree },
    .{ .path = "EnumArray", .kind = .subtree },
    .{ .path = "MultiArrayList", .kind = .subtree },
    .{ .path = "Random", .kind = .subtree },
    .{ .path = "StaticStringMap", .kind = .subtree },
    .{ .path = "StringArrayHashMap", .kind = .subtree },
    .{ .path = "StringArrayHashMapUnmanaged", .kind = .subtree },
    .{ .path = "StringHashMap", .kind = .subtree },
    .{ .path = "StringHashMapUnmanaged", .kind = .subtree },
    .{ .path = "Thread", .kind = .subtree },
    .{ .path = "ascii", .kind = .subtree },
    .{ .path = "atomic", .kind = .subtree },
    .{ .path = "base64", .kind = .subtree },
    .{ .path = "builtin", .kind = .subtree },
    .{ .path = "crypto.hash", .kind = .subtree },
    .{ .path = "enums", .kind = .subtree },
    .{ .path = "fmt", .kind = .subtree },
    .{ .path = "hash", .kind = .subtree },
    .{ .path = "heap", .kind = .subtree },
    .{ .path = "heap.pageSize", .kind = .owned, .owner_row_id = "PS-1" },
    // std.json (mixed root: types & Stringify/fmt allowed; parsing owned by JSON-1;
    // binding `std.json` as a value is denied so aliases cannot bypass JSON-1).
    .{ .path = "json.Value", .kind = .constant },
    .{ .path = "json.ObjectMap", .kind = .subtree },
    .{ .path = "json.Array", .kind = .subtree },
    .{ .path = "json.Parsed", .kind = .constant },
    .{ .path = "json.ParseOptions", .kind = .constant },
    .{ .path = "json.Stringify", .kind = .subtree },
    .{ .path = "json.fmt", .kind = .member },
    .{ .path = "json.parseFromSlice", .kind = .owned, .owner_row_id = "JSON-1" },
    .{ .path = "json.parseFromSliceLeaky", .kind = .owned, .owner_row_id = "JSON-1" },
    .{ .path = "json.parseFromTokenSource", .kind = .owned, .owner_row_id = "JSON-1" },
    .{ .path = "json.parseFromTokenSourceLeaky", .kind = .owned, .owner_row_id = "JSON-1" },
    .{ .path = "json.Value.jsonParse", .kind = .owned, .owner_row_id = "JSON-1" },
    .{ .path = "json.Value.jsonParseFromValue", .kind = .owned, .owner_row_id = "JSON-1" },
    .{ .path = "json.Scanner.initCompleteInput", .kind = .owned, .owner_row_id = "JSON-1" },
    .{ .path = "log", .kind = .subtree },
    .{ .path = "macho", .kind = .subtree },
    .{ .path = "math", .kind = .subtree },
    .{ .path = "mem", .kind = .subtree },
    .{ .path = "meta", .kind = .subtree },
    .{ .path = "simd", .kind = .subtree },
    .{ .path = "sort", .kind = .subtree },
    .{ .path = "time", .kind = .subtree },
    .{ .path = "unicode", .kind = .subtree },
    .{ .path = "zon", .kind = .subtree },

    // std.fs (pure path string helpers & path constants only; everything else denied).
    .{ .path = "fs.path", .kind = .subtree },
    .{ .path = "fs.max_path_bytes", .kind = .constant },
    .{ .path = "fs.max_name_bytes", .kind = .constant },

    // std.http (protocol types & server framing; Client stays denied as TLS loads system CA certs).
    .{ .path = "http.Method", .kind = .constant },
    .{ .path = "http.Status", .kind = .constant },
    .{ .path = "http.Version", .kind = .constant },
    .{ .path = "http.Header", .kind = .constant },
    .{ .path = "http.Server", .kind = .subtree },
    .{ .path = "http.BodyWriter", .kind = .subtree },
    .{ .path = "http.HeadParser", .kind = .subtree },
    .{ .path = "http.ChunkParser", .kind = .subtree },
    .{ .path = "http.HeaderIterator", .kind = .subtree },

    // std.Io (mixed root: `std.Io` is type-only; non-FS primitives & stdio are allowed;
    // Dir, File, Threaded, net are denied and require per-site rows).
    .{ .path = "Io", .kind = .type },
    .{ .path = "Io.Writer", .kind = .subtree },
    .{ .path = "Io.Reader", .kind = .subtree },
    .{ .path = "Io.Mutex", .kind = .subtree },
    .{ .path = "Io.Condition", .kind = .subtree },
    .{ .path = "Io.Clock", .kind = .subtree },
    .{ .path = "Io.Timestamp", .kind = .subtree },
    .{ .path = "Io.Duration", .kind = .subtree },
    .{ .path = "Io.sleep", .kind = .member },
    .{ .path = "Io.File.stdout", .kind = .member },
    .{ .path = "Io.File.stdin", .kind = .member },
    .{ .path = "Io.File.stderr", .kind = .member },
    .{ .path = "Io.File.Kind", .kind = .constant },
    .{ .path = "Io.File.Permissions", .kind = .constant },
    .{ .path = "Io.File.OpenError", .kind = .constant },
    .{ .path = "Io.Dir.Entry", .kind = .constant },

    // std.debug (mixed root: print/assert/panic/runtime_safety allowed; SelfInfo/DWARF stays denied).
    .{ .path = "debug.print", .kind = .subtree },
    .{ .path = "debug.assert", .kind = .subtree },
    .{ .path = "debug.panic", .kind = .subtree },
    .{ .path = "debug.runtime_safety", .kind = .constant },
    .{ .path = "debug.sys_can_stack_trace", .kind = .constant },

    // std.zig (mixed root: pure syntax/lexer/parser allowed; std.zig.system stays denied).
    .{ .path = "zig.Ast", .kind = .subtree },
    .{ .path = "zig.Tokenizer", .kind = .subtree },
    .{ .path = "zig.Token", .kind = .subtree },
    .{ .path = "zig.BuiltinFn", .kind = .subtree },
    .{ .path = "zig.Zoir", .kind = .subtree },
    .{ .path = "zig.ZonGen", .kind = .subtree },
    .{ .path = "zig.string_literal", .kind = .subtree },

    // std.testing (mixed root: expect*/allocator/io/FailingAllocator/refAllDecls allowed;
    // tmpDir & TmpDir are denied; environ is owned by ENV-1a).
    .{ .path = "testing.expect", .kind = .subtree },
    .{ .path = "testing.expectEqual", .kind = .subtree },
    .{ .path = "testing.expectEqualDeep", .kind = .subtree },
    .{ .path = "testing.expectEqualSlices", .kind = .subtree },
    .{ .path = "testing.expectEqualSentinel", .kind = .subtree },
    .{ .path = "testing.expectEqualStrings", .kind = .subtree },
    .{ .path = "testing.expectError", .kind = .subtree },
    .{ .path = "testing.expectApproxEqAbs", .kind = .subtree },
    .{ .path = "testing.expectApproxEqRel", .kind = .subtree },
    .{ .path = "testing.expectFmt", .kind = .subtree },
    .{ .path = "testing.expectStringStartsWith", .kind = .subtree },
    .{ .path = "testing.expectStringEndsWith", .kind = .subtree },
    .{ .path = "testing.allocator", .kind = .constant },
    .{ .path = "testing.io", .kind = .constant },
    .{ .path = "testing.FailingAllocator", .kind = .constant },
    .{ .path = "testing.refAllDecls", .kind = .member },
    .{ .path = "testing.checkAllAllocationFailures", .kind = .member },

    // std.process (mixed root: exit/Init + D4 Child/run/spawn/replace;
    // setCurrentPath/unlisted env APIs stay denied; Environ/env APIs governed by ENV-1a/1b).
    // currentPath and currentPathAlloc are denied too: in qpk, only `home_env.currentFolder` gives the
    // current folder, because it says why when there is no usable path (#2090).
    .{ .path = "process.exit", .kind = .member },
    .{ .path = "process.run", .kind = .member },
    .{ .path = "process.spawn", .kind = .member },
    .{ .path = "process.replace", .kind = .member },
    .{ .path = "process.Child", .kind = .constant },
    .{ .path = "process.SpawnOptions", .kind = .constant },
    .{ .path = "process.SpawnError", .kind = .constant },
    .{ .path = "process.Init", .kind = .type },

    // std.c (D2 fd-only & non-FS libc carve-outs; path operations stay denied).
    .{ .path = "c.pthread_", .kind = .member_prefix },
    .{ .path = "c.PTHREAD_MUTEX_INITIALIZER", .kind = .constant },
    .{ .path = "c.PTHREAD_COND_INITIALIZER", .kind = .constant },
    .{ .path = "c.mode_t", .kind = .constant },
    .{ .path = "c.off_t", .kind = .constant },
    .{ .path = "c.pid_t", .kind = .constant },
    .{ .path = "c.fd_t", .kind = .constant },
    .{ .path = "c.timespec", .kind = .constant },
    .{ .path = "c.CLOCK", .kind = .constant },
    .{ .path = "c.AT", .kind = .constant },
    .{ .path = "c.S", .kind = .constant },
    .{ .path = "c.W", .kind = .constant },
    .{ .path = "c.X_OK", .kind = .constant },
    .{ .path = "c.AF", .kind = .constant },
    .{ .path = "c.SOCK", .kind = .constant },
    .{ .path = "c.SOL", .kind = .constant },
    .{ .path = "c.SO", .kind = .constant },
    .{ .path = "c.sockaddr", .kind = .constant },
    .{ .path = "c.socklen_t", .kind = .constant },
    .{ .path = "c.close", .kind = .member },
    .{ .path = "c.read", .kind = .member },
    .{ .path = "c.write", .kind = .member },
    .{ .path = "c.fstat", .kind = .member },
    .{ .path = "c.fcntl", .kind = .member },
    .{ .path = "c.malloc", .kind = .member },
    .{ .path = "c.free", .kind = .member },
    .{ .path = "c.sysctlbyname", .kind = .owned, .owner_row_id = "CAP-4" },
    .{ .path = "c.geteuid", .kind = .member },
    .{ .path = "c.clock_gettime", .kind = .member },
    .{ .path = "c.nanosleep", .kind = .member },
    .{ .path = "c.waitpid", .kind = .member },
    .{ .path = "c.dup", .kind = .member },
    .{ .path = "c.dup2", .kind = .member },
    .{ .path = "c.pipe", .kind = .member },
    .{ .path = "c.shutdown", .kind = .member },
    .{ .path = "c.errno", .kind = .member },

    // std.posix (D2 fd-only & non-FS constants/types/calls; open/openatZ/stat/creat stay denied).
    .{ .path = "posix.fd_t", .kind = .constant },
    .{ .path = "posix.pid_t", .kind = .constant },
    .{ .path = "posix.AT", .kind = .constant },
    .{ .path = "posix.O", .kind = .constant },
    .{ .path = "posix.F", .kind = .constant },
    .{ .path = "posix.FD_CLOEXEC", .kind = .constant },
    .{ .path = "posix.MSG", .kind = .constant },
    .{ .path = "posix.S", .kind = .constant },
    .{ .path = "posix.W", .kind = .constant },
    .{ .path = "posix.POLL", .kind = .constant },
    .{ .path = "posix.SHUT", .kind = .constant },
    .{ .path = "posix.SIG", .kind = .constant },
    .{ .path = "posix.SA", .kind = .constant },
    .{ .path = "posix.PATH_MAX", .kind = .constant },
    .{ .path = "posix.STDERR_FILENO", .kind = .constant },
    .{ .path = "posix.STDOUT_FILENO", .kind = .constant },
    .{ .path = "posix.Sigaction", .kind = .constant },
    .{ .path = "posix.pollfd", .kind = .constant },
    .{ .path = "posix.munmap", .kind = .member },
    .{ .path = "posix.read", .kind = .member },
    .{ .path = "posix.errno", .kind = .member },
    .{ .path = "posix.poll", .kind = .member },
    .{ .path = "posix.sigaction", .kind = .member },
    .{ .path = "posix.sigemptyset", .kind = .member },
    .{ .path = "posix.system.kill", .kind = .member },

    // std.os (constants only; syscalls stay denied).
    .{ .path = "os.linux.AT", .kind = .constant },
    .{ .path = "os.linux.SYS", .kind = .constant },
    .{ .path = "os.linux.PR", .kind = .constant },

    // Dynamic loader paths governed by PLG-DLOPEN (owners + allow rows).
    .{ .path = "DynLib", .kind = .owned, .owner_row_id = "PLG-DLOPEN", .type_only = true },
    .{ .path = "DynLib.open", .kind = .owned, .owner_row_id = "PLG-DLOPEN", .allow_name = "DynLib" },
    .{ .path = "c.dlopen", .kind = .owned, .owner_row_id = "PLG-DLOPEN" },
    .{ .path = "c.dlsym", .kind = .owned, .owner_row_id = "PLG-DLOPEN" },
    .{ .path = "c.dlclose", .kind = .owned, .owner_row_id = "PLG-DLOPEN" },

    // Environment access paths governed by ENV-1a / ENV-1b (rev 2.3: owners + allow rows).
    .{ .path = "c.getenv", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "posix.getenv", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "c.environ", .kind = .owned, .owner_row_id = "ENV-1a", .allow_value = true },
    .{ .path = "os.environ", .kind = .owned, .owner_row_id = "ENV-1a", .allow_value = true },
    .{ .path = "testing.environ", .kind = .owned, .owner_row_id = "ENV-1a", .allow_value = true },
    .{ .path = "process.getEnvVarOwned", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "process.getEnvMap", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "process.hasEnvVar", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "process.hasEnvVarConstant", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "process.parseEnvVarInt", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "process.environString", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "Io.Threaded.global_single_threaded.environString", .kind = .owned, .owner_row_id = "ENV-1a" },
    .{ .path = "process.Environ", .kind = .owned, .owner_row_id = "ENV-1b", .type_only = true },
    .{ .path = "process.Environ.Map", .kind = .owned, .owner_row_id = "ENV-1b", .allow_name = "Environ", .type_only = true },
    .{ .path = "process.Environ.Map.init", .kind = .owned, .owner_row_id = "ENV-1b", .allow_name = "Environ" },
    .{ .path = "process.Environ.createMap", .kind = .owned, .owner_row_id = "ENV-1b", .allow_name = "Environ" },
};

pub const rows = [_]Row{
    .{
        .id = "FS-1",
        .added_by = "fsopen",
        .scope = &.{""},
        .except = &.{
            .{ .path = "build.zig", .names = &.{ "openDirAbsolute", "realPathFileAlloc", "statFile" }, .reason = root.Except.build_program },
            .{ .path = "scripts/build_graph_audit.zig", .names = &.{ "readFileAlloc", "realPathFileAlloc" }, .reason = root.Except.build_program },
            .{ .path = "scripts/emit_audit_scope.zig", .names = &.{ "openDirAbsolute", "writeFile" }, .reason = root.Except.build_program },
            .{
                .path = "packages/quickgroup-common/metal_flatten.zig",
                .names = &.{ "access", "createDirPath", "createFile", "readFileAlloc", "writeFile" },
                .reason = root.Except.build_program,
            },
            .{
                .path = "packages/quickgroup-catalog/src/qs_aot.zig",
                .names = &.{ "createDir", "createDirPath", "createFile", "deleteFile", "deleteTree", "readFileAlloc", "realPathFileAlloc", "rename" },
                .reason = root.Except.build_program,
            },
        },
        .owners = &.{
            .{ .path = "packages/fsopen/src/fsopen.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "compileSmokeMetallibForTest" },
                .name = "realPathFileAlloc",
                .count = 1,
                .reason = "dev/build Metal toolchain validator tool outside product runtime",
                .remover = "none: build validator tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "compileSmokeMetallibForTest" },
                .name = "writeFile",
                .count = 2,
                .reason = "dev/build Metal toolchain validator tool outside product runtime",
                .remover = "none: build validator tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "snapshotRegularFile" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "dev/build Metal toolchain validator tool outside product runtime",
                .remover = "none: build validator tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "snapshotRegularFile" },
                .name = "statFile",
                .count = 1,
                .reason = "dev/build Metal toolchain validator tool outside product runtime",
                .remover = "none: build validator tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitAllMatrixHeaders" },
                .name = "createDirPath",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitAllMatrixHeaders" },
                .name = "writeFile",
                .count = 2,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitDeviceMslBundle" },
                .name = "createDirPath",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitDeviceMslBundle" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool reading --only-file subset list",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitDeviceMslBundle" },
                .name = "writeFile",
                .count = 3,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitHeaderForRoot" },
                .name = "writeFile",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "loadFusionKernelFiles" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "main" },
                .name = "writeFile",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "compileSyntheticCppExpectFail" },
                .name = "writeFile",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "emitMutatedHeaderExpectFail" },
                .name = "writeFile",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "main" },
                .name = "createDirPath",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "main" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "main" },
                .name = "writeFile",
                .count = 3,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "checkMetalFpContractPolicy" },
                .name = "readFileAlloc",
                .count = 2,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "checkMetalFpContractPolicy" },
                .name = "writeFile",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "main" },
                .name = "createDirPath",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "main" },
                .name = "readFileAlloc",
                .count = 19,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "main" },
                .name = "writeFile",
                .count = 10,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "main" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "differential YAML oracle test runner tool",
                .remover = "none: test oracle tool",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/cabi_audit_tool.zig", .decl = "readFileZ" },
                .name = "readFileAllocOptions",
                .count = 1,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "deleteFileDurable" },
                .name = "deleteFile",
                .count = 1,
                .reason = "transaction temp/journal cleanup in activation staging",
                .remover = "none: transaction staging cleanup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.materializeWinningWalk" },
                .name = "createDirPath",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "checkNoEscapingSymlinksDir" },
                .name = "realpathAlloc",
                .count = 1,
                .reason = "containment realpath check on extracted/installed store path",
                .remover = "none: containment realpath",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "copySelection" },
                .name = "createDirPath",
                .count = 2,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "copyWholeCheckout" },
                .name = "createDirPath",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "extractSubdirClean" },
                .name = "createDirPath",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
                .name = "createDirPath",
                .count = 7,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
                .name = "realpathAlloc",
                .count = 3,
                .reason = "containment realpath check on extracted/installed store path",
                .remover = "none: containment realpath",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runPackageBuild" },
                .name = "realpathAlloc",
                .count = 2,
                .reason = "absolute home folder of a build, and containment realpath check on its result",
                .remover = "none: containment realpath",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "makeUniqueStagingDirIn" },
                .name = "createDirPath",
                .count = 2,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "realpathAlloc" },
                .name = "realpathAlloc",
                .count = 1,
                .reason = "containment realpath check on extracted/installed store path",
                .remover = "none: containment realpath",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "resetStageClean" },
                .name = "createDirPath",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runtimeLibrariesImpl" },
                .name = "createDirPath",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runtimeLibrariesImpl" },
                .name = "deleteFile",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runtimeLibrariesImpl" },
                .name = "realpathAlloc",
                .count = 1,
                .reason = "containment realpath check on extracted/installed store path",
                .remover = "none: containment realpath",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "validateSubdirContained" },
                .name = "realpathAlloc",
                .count = 2,
                .reason = "containment realpath check on extracted/installed store path",
                .remover = "none: containment realpath",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "verifySection" },
                .name = "realpathAlloc",
                .count = 1,
                .reason = "containment realpath check on extracted/installed store path",
                .remover = "none: containment realpath",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/golden_tests.zig", .decl = "buildTreeFixture" },
                .name = "createDirPath",
                .count = 2,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/golden_tests.zig", .decl = "buildTreeFixture" },
                .name = "writeFile",
                .count = 5,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_odb.zig", .decl = "extractCommitTreeFromOdb" },
                .name = "createDirPath",
                .count = 2,
                .reason = "process-created ODB commit extraction staging tree",
                .remover = "none: process-created staging dir",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_odb.zig", .decl = "extractCommitTreeFromOdb" },
                .name = "createFile",
                .count = 1,
                .reason = "process-created ODB commit extraction staging tree",
                .remover = "none: process-created staging dir",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store_tests.zig", .decl = "countOpenFds" },
                .name = "opendir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store_tests.zig", .decl = "countOpenFds" },
                .name = "readdir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "checkConsumerManifestNoQuickmetal" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "repoRootPrefix" },
                .name = "statFile",
                .count = 2,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "setUp" },
                .name = "createDirPath",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "setUp" },
                .name = "writeFile",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "collectTree" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "collectTree" },
                .name = "access",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools_tests.zig", .decl = "writeExecScript" },
                .name = "writeFile",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools_tests.zig", .decl = "SteppedGit.write" },
                .name = "writeFile",
                .count = 2,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools_tests.zig", .decl = "SteppedGit.follow" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "Dir.write" },
                .name = "writeFile",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "runWith" },
                .name = "createDirPath",
                .count = 2,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "runWith" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "tests/abi_facts_tests.zig", .decl = "readManifestVersion" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "tests/abi_facts_tests.zig", .decl = "resolveEntryKind" },
                .name = "statFile",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .decl = "open" },
                .name = "dlopen",
                .count = 1,
                .reason = "fixed system loader name for libcuda",
                .remover = "none: fixed system loader name",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/objc_no_env_neg_check.zig", .decl = "main" },
                .name = "createDirPath",
                .count = 1,
                .reason = "build-time negative compile-check tool for Objective-C env rule",
                .remover = "none: build negative-check tool",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/objc_no_env_neg_check.zig", .decl = "main" },
                .name = "writeFile",
                .count = 1,
                .reason = "build-time negative compile-check tool for Objective-C env rule",
                .remover = "none: build negative-check tool",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/objc_no_env_neg_check.zig", .decl = "runFixture" },
                .name = "writeFile",
                .count = 1,
                .reason = "build-time negative compile-check tool for Objective-C env rule",
                .remover = "none: build negative-check tool",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "dlopen" },
                .name = "dlopen",
                .count = 1,
                .reason = "single plugin-boundary owner extern dlopen declaration (#896)",
                .remover = "none: plugin_boundary single owner (#896)",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "open" },
                .name = "dlopen",
                .count = 1,
                .reason = "dlopen immediately after fsopen preflight inside plugin_boundary.open (#896)",
                .remover = "none: plugin_boundary single owner (#896)",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "pinImage" },
                .name = "dlopen",
                .count = 1,
                .reason = "RTLD_NOLOAD image pin for already-loaded code images (#896)",
                .remover = "none: plugin_boundary single owner (#896)",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "selfImage" },
                .name = "dlopen",
                .count = 1,
                .reason = "dlopen(null, RTLD_NOW) main executable base lookup on Linux (#896)",
                .remover = "none: plugin_boundary single owner (#896)",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "readFileAlloc",
                .count = 3,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/cabi_audit_tool.zig", .decl = "readFileZ" },
                .name = "readFileAllocOptions",
                .count = 1,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "compileSharedCExtra" },
                .name = "writeFile",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "dlopen" },
                .name = "dlopen",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "readFileLimited" },
                .name = "readFileAlloc",
                .count = 1,
                .reason = "std-only static checker shared bounded file reader (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only walker",
            },
            .{
                .site = .{ .path = "tools/zigcheck/resolved_graph.zig", .decl = "resolveImportTarget" },
                .name = "realPathFileAlloc",
                .count = 1,
                .reason = "std-only static checker resolved-graph verifier (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only verifier",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "resolveEntryKind" },
                .name = "statFile",
                .count = 1,
                .reason = "std-only static checker repo walker (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only walker",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "statFile",
                .count = 1,
                .reason = "configure-time presence check for qpk-materialized mlx_serve_text vendor adapter in build.zig",
                .remover = "none: build.zig configure-time adapter presence guard",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "readFileAlloc",
                .count = 2,
                .reason = "configure-time lockfile stamp comparison for qpk-materialized mlx_serve_text vendor adapter in build.zig",
                .remover = "none: build.zig configure-time adapter freshness guard",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "openat" },
                    .{ .exact = "openatZ" },
                    .{ .exact = "openZ" },
                    .{ .exact = "fopen" },
                    .{ .exact = "openFileAbsolute" },
                    .{ .exact = "openDirAbsolute" },
                    .{ .exact = "readFile" },
                    .{ .exact = "readFileAlloc" },
                    .{ .exact = "readFileAllocOptions" },
                    .{ .exact = "statFile" },
                    .{ .exact = "writeFile" },
                    .{ .exact = "createFile" },
                    .{ .exact = "createFileAbsolute" },
                    .{ .exact = "createDirPath" },
                    .{ .exact = "createDirPathOpen" },
                    .{ .exact = "makePath" },
                    .{ .exact = "deleteTree" },
                    .{ .exact = "createDir" },
                    .{ .exact = "deleteFile" },
                    .{ .exact = "deleteDir" },
                    .{ .exact = "dlopen" },
                    .{ .exact = "mmap" },
                    .{ .exact = "opendir" },
                    .{ .exact = "fdopendir" },
                    .{ .exact = "readdir" },
                    .{ .exact = "mkdirat" },
                    .{ .exact = "unlinkat" },
                    .{ .exact = "fstatat" },
                    .{ .exact = "lstat" },
                    .{ .exact = "statx" },
                    .{ .exact = "access" },
                    .{ .exact = "faccessat" },
                    .{ .exact = "readlink" },
                    .{ .exact = "readlinkat" },
                    .{ .exact = "realpath" },
                    .{ .exact = "realpathAlloc" },
                    .{ .exact = "realPath" },
                    .{ .exact = "realPathFile" },
                    .{ .exact = "realPathFileAlloc" },
                    .{ .exact = "rename" },
                    .{ .exact = "renameat" },
                    .{ .exact = "renameat2" },
                },
            },
        },
    },
    .{
        .id = "FS-2",
        .added_by = "fsopen",
        .scope = &.{""},
        .except = &.{
            .{ .path = "scripts/emit_audit_scope.zig", .names = &.{"openDir"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-common/metal_flatten.zig", .names = &.{"openDir"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-catalog/src/qs_aot.zig", .names = &.{ "openDir", "openFile" }, .reason = root.Except.build_program },
        },
        .owners = &.{
            .{ .path = "packages/fsopen/src/fsopen.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickdevice/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "openDir",
                .count = 1,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "collectTree" },
                .name = "openDir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "dirHasAnyEntry" },
                .name = "openDir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools_tests.zig", .decl = "SteppedGit.follow" },
                .name = "openFile",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "runWith" },
                .name = "openDir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "collectTrackedDirFiles" },
                .name = "openDir",
                .count = 1,
                .reason = "shared build.zig configure-time tracked directory listing helper (#1591)",
                .remover = "none: build.zig configure-time tracked directory listing",
            },
            .{
                .site = .{ .path = "tests/abi_facts_tests.zig", .decl = "collectManifests" },
                .name = "openDir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "openDir",
                .count = 1,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "walkDir" },
                .name = "openDir",
                .count = 2,
                .reason = "std-only static checker repo walker (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only walker",
            },
        },
        .include_tests = false,
        .rule = .{
            .receiver_aware_calls = .{
                .allowed_import_module = "fsopen",
                .owner_module_methods = &.{ "openFile", "openDir" },
            },
        },
    },
    .{
        .id = "FS-D",
        .added_by = "fsopen",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/fsopen/src/fsopen.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickserve/src/bench.zig", .decl = "writeRecord" },
                .name = "output",
                .count = 1,
                .reason = "qsrv bench writes its run record to the explicit --json output file",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/api_key.zig", .decl = "loadFileAlloc" },
                .name = "output",
                .count = 1,
                .reason = "qsrv --api-key-file opens an explicit user path following parent dirs while refusing symlink leaves (O_NOFOLLOW)",
                .remover = "none: audited key-file open policy",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench.zig", .decl = "makeRunDir" },
                .name = "output",
                .count = 1,
                .reason = "qsrv bench makes each run's folder (its server's HOME) below the explicit --runs output folder",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench.zig", .decl = "writeRunFile" },
                .name = "output",
                .count = 1,
                .reason = "qsrv bench keeps each run's server log and memory timeline in its run folder below --runs",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/home_env.zig", .decl = "hasManifest" },
                .name = "typed",
                .count = 1,
                .reason = "the current folder, or the folder below QUICKPACK_HOME or HOME; the user may reach either through a link (#2168)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/device_file.zig", .decl = "writeComplete" },
                .name = "output",
                .count = 1,
                .reason = "`quickdevice declare --file` writes the path of the user (follows parent dirs, refuses symlink leaf, #366/#687)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/device_file.zig", .decl = "statOrNull" },
                .name = "statFollow",
                .count = 1,
                .reason = "tells whether `declare --file` names the user's device file through a link (#2362)",
                .remover = "none: compares two files, opens nothing",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/device_file.zig", .decl = "writeOverlay" },
                .name = "output",
                .count = 1,
                .reason = "`quickdevice init` and `declare` write ~/.quickdevice/device.yaml or --out (follows parent dirs, refuses symlink leaf, #366/#687)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "readCompleteProfileFile" },
                .name = "typed",
                .count = 1,
                .reason = "single-owner complete-profile file reader refusing quickdevice.yaml (#366/#687)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "loadOverlayWithSource" },
                .name = "home_config",
                .count = 1,
                .reason = "user home config ~/.quickdevice/device.yaml follows dotfile symlinks (D7)",
                .remover = "none: audited home_config source (D7)",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "loadOverlayWithSource" },
                .name = "typed",
                .count = 1,
                .reason = "env var QUICKSILVER_DEVICE_FILE overlay path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "probeLinux" },
                .name = "typed",
                .count = 7,
                .reason = "fixed Linux /proc and /sys hardware probe paths",
                .remover = "none: audited fixed system paths",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "readSysfsAttr" },
                .name = "typed",
                .count = 1,
                .reason = "fixed Linux /sys device attribute path",
                .remover = "none: audited fixed system path",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/resolve.zig", .decl = "saveBackendChoice" },
                .name = "home_config",
                .count = 1,
                .reason = "per-project saved backend choice ~/.quickdevice/choices/<hash>.yaml (#826)",
                .remover = "none: audited home_config choice write",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/resolve.zig", .decl = "loadBackendChoice" },
                .name = "home_config",
                .count = 1,
                .reason = "per-project saved backend choice ~/.quickdevice/choices/<hash>.yaml (#826)",
                .remover = "none: audited home_config choice read",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/recipes.zig", .decl = "loadRecipesLayered" },
                .name = "typed",
                .count = 2,
                .reason = "caller-supplied recipe directories and YAML files (#826)",
                .remover = "none: audited recipe directory/file read",
            },
            .{
                .site = .{ .path = "packages/quickformats/src/containers/gguf.zig", .decl = "GgufFile.open" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied GGUF model file path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickformats/src/containers/gguf.zig", .decl = "GgufFile.openMetadata" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied GGUF model file path for metadata-only read (#1661)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickformats/src/containers/gguf.zig", .decl = "GgufFile.openMetadataAt" },
                .name = "entry",
                .count = 1,
                .reason = "single-component .gguf file inside anchored model directory for metadata-only read (supports HF Hub snapshot blob symlinks, #1661)",
                .remover = "none: audited entry source",
            },
            .{
                .site = .{ .path = "packages/quickformats/src/containers/gguf.zig", .decl = "GgufWriter.writeToFile" },
                .name = "output",
                .count = 1,
                .reason = "caller-supplied GGUF output path atomically replaced via fsopen.replaceFile (#1815)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickquant/src/main.zig", .decl = "writeConvertOutput" },
                .name = "output",
                .count = 1,
                .reason = "CLI qquant convert output path (.gguf / .safetensors) atomically replaced via fsopen.replaceFileTracked (#1815, #1860)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickquant/src/safetensors_writer.zig", .decl = "SafetensorsWriter.writeToFile" },
                .name = "output",
                .count = 1,
                .reason = "caller-supplied Safetensors output path atomically replaced via fsopen.replaceFile (#1815)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "setCurrent" },
                .name = "typed",
                .count = 1,
                .reason = "user/env QUICKPACK_HOME directory anchor for atomic current symlink replacement",
                .remover = "none: audited typed home anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "openHomeDir" },
                .name = "typed",
                .count = 1,
                .reason = "single-owner QUICKPACK_HOME directory anchor for shared content-addressed store and global project (#1272)",
                .remover = "none: audited typed home anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "openBinDir" },
                .name = "typed",
                .count = 1,
                .reason = "single-owner QPK_INSTALL_DIR / ~/.local/bin directory anchor for user command symlinks (#1550)",
                .remover = "none: audited typed bin anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "ensureLineInRcFileImpl" },
                .name = "typed",
                .count = 1,
                .reason = "single-owner shell profile parent directory anchor (HOME, ZDOTDIR, XDG_CONFIG_HOME/fish/conf.d) matching install-qpk.sh (#1550)",
                .remover = "none: audited typed shell profile anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_release.zig", .decl = "openTypedDir" },
                .name = "typed",
                .count = 2,
                .reason = "single-owner staging/verify directory anchor for pinned GitHub release publishing (#1549)",
                .remover = "none: audited typed publish staging anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/release_fetch.zig", .decl = "verifyFrozenEntryReleasePin" },
                .name = "typed",
                .count = 1,
                .reason = "single-owner temp verify directory anchor for frozen release archive SHA-256 verification (#1549)",
                .remover = "none: audited typed frozen verify anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "writeFileDurable" },
                .name = "typed",
                .count = 1,
                .reason = "absolute parent directory anchor for atomic replaceFile",
                .remover = "none: audited typed parent anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "detectAndSynthesize" },
                .name = "typed",
                .count = 1,
                .reason = "CLI/caller-supplied model directory path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "writeAdaptedManifest" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied output directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "writeStandaloneManifest" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied output directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/approval.zig", .decl = "check" },
                .name = "typed",
                .count = 2,
                .reason = "user/env quickpack approvals directory",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied local path dependency root directory",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "readNoticesFileOptional" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied package output directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "sha256File" },
                .name = "typed",
                .count = 1,
                .reason = "staged artifact file path for SHA-256 verification",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/zig_preflight.zig", .decl = "programSha256" },
                .name = "typed",
                .count = 1,
                .reason = "the user's own zig and clang, resolved from PATH and DEVELOPER_DIR, hashed for the build key",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "writeNoticesFile" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied package output directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "assertNoGitMetadataInTree" },
                .name = "typed",
                .count = 1,
                .reason = "test helper opens test fixture root directory",
                .remover = "none: test helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/inspect.zig", .decl = "inspectBinaryTyped" },
                .name = "typed",
                .count = 1,
                .reason = "CLI/caller-supplied shared library path for read-only qpk inspect export parsing",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/inspect.zig", .decl = "parseHeaderTyped" },
                .name = "typed",
                .count = 1,
                .reason = "anchors local #include traversal strictly beneath CLI/caller-supplied --header parent directory with .project policy",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdSkillInstall" },
                .name = "typed",
                .count = 1,
                .reason = "CLI skill install output path outside project",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "findScanProjectRoot" },
                .name = "typed",
                .count = 1,
                .reason = "ancestor directory anchor for quickpack.yaml lookup (qpk-optional-read rev 2.2 §4.1)",
                .remover = "none: audited typed anchor",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "validatePublishPackage" },
                .name = "typed",
                .count = 1,
                .reason = "CLI publish <dir> argument",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/openai.zig", .decl = "loadGenerationConfigPartial" },
                .name = "typed",
                .count = 1,
                .reason = "CLI --model directory anchor for --use-generation-config",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tokenizer.zig", .decl = "dirHasRegularFile" },
                .name = "typed",
                .count = 1,
                .reason = "CLI --model / weight directory anchor for missing-tokenizer diagnostic",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tokenizer.zig", .decl = "dirIsMissing" },
                .name = "typed",
                .count = 1,
                .reason = "CLI --model / weight directory existence check for the missing-directory diagnostic",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/openai.zig", .decl = "loadGenerationConfigPartial" },
                .name = "entry",
                .count = 1,
                .reason = "single-component generation_config.json inside CLI --model directory (supports HF Hub snapshot blob symlinks)",
                .remover = "none: audited entry source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/diag.zig", .decl = "hashBinaryFileSha256Hex" },
                .name = "typed",
                .count = 1,
                .reason = "stream-hash engine shared library or qsrv binary for startup diagnostic report",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/diag.zig", .decl = "readLinuxProcStatusFootprint" },
                .name = "typed",
                .count = 1,
                .reason = "fixed Linux /proc/self/status process footprint telemetry (VmRSS/VmHWM)",
                .remover = "none: audited fixed system path",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench.zig", .decl = "loadWorkloads" },
                .name = "typed",
                .count = 1,
                .reason = "CLI --prompts directory anchor for qsrv bench",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval.zig", .decl = "loadText" },
                .name = "typed",
                .count = 1,
                .reason = "CLI --prompt-file of qsrv kl-eval",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval.zig", .decl = "writeNewFile" },
                .name = "output",
                .count = 1,
                .reason = "the folder of the explicit --out file of qsrv kl-eval",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickserve/test/table_engine.zig", .decl = "readTable" },
                .name = "typed",
                .count = 1,
                .reason = "test engine: the weights in the model folder that qsrv passes in Open.model_dir (a C ABI argument)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quicktok/src/root.zig", .decl = "ModelDir.open" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied model directory anchor for the tokenizer, the chat templates and the special tokens",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quicktok/src/root.zig", .decl = "ModelDir.fillSpecialTokens" },
                .name = "entry",
                .count = 1,
                .reason = "whether a single-component tokenizer.json exists inside model directory",
                .remover = "none: audited entry source",
            },
            .{
                .site = .{ .path = "packages/quicktok/src/root.zig", .decl = "readTemplateFile" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied --chat-template file (allowlist-verified at load)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quicktok/src/root.zig", .decl = "openOptionalSubdir" },
                .name = "entry",
                .count = 1,
                .reason = "single-component additional_chat_templates subdirectory inside model directory",
                .remover = "none: audited entry source",
            },
            .{
                .site = .{ .path = "packages/quicktok/src/root.zig", .decl = "readOptionalEntry" },
                .name = "entry",
                .count = 1,
                .reason = "single-component tokenizer.json / chat_template.jinja / tokenizer_config.json / special_tokens_map.json inside model directory (supports HF Hub snapshot blob symlinks)",
                .remover = "none: audited entry source",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/recipes.zig", .decl = "dirExists" },
                .name = "typed",
                .count = 1,
                .reason = "probe optional engine-package or project recipes/ directory before passing to quickdevice.loadRecipes",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patch_probe.zig", .decl = "main" },
                .name = "typed",
                .count = 2,
                .reason = "CLI patch probe cases directory and case file",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "openPkgRootDir" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied package root directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patchsrc.zig", .decl = "openTypedFile" },
                .name = "typed",
                .count = 2,
                .reason = "CLI/env overlay parent directory and file path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "loadReader" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied recipe directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "proveSection" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied project directory, which git -C gets too",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "others" },
                .name = "typed",
                .count = 1,
                .reason = "/proc, a fixed path of the kernel (#2386)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "scan" },
                .name = "typed",
                .count = 1,
                .reason = "/proc/<pid>/cmdline and maps, fixed paths of the kernel (#2386)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "seeOpenFolders" },
                .name = "typed",
                .count = 1,
                .reason = "/proc/<pid>/fd, a fixed path of the kernel (#2386)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "seeOpenFolders" },
                .name = "statFollow",
                .count = 1,
                .reason = "asks if an open file of another program is a folder; /proc shows it as a link (#2386)",
                .remover = "none: reads only the kind",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "ProcessInfo.readProc" },
                .name = "statFollow",
                .count = 1,
                .reason = "the user of a process is the owner of /proc/<pid>, a folder of the kernel (#2386)",
                .remover = "none: reads only the owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "ProcessInfo.readProc" },
                .name = "typed",
                .count = 1,
                .reason = "/proc/<pid>/stat, a fixed path of the kernel (#2386)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "openRootDirNoFollow" },
                .name = "typed",
                .count = 3,
                .reason = "CLI scan target directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanPathWithTrust" },
                .name = "typed",
                .count = 1,
                .reason = "CLI scan target directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Dir.openPath" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied store root directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Store.open" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied store root directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Store.openRoot" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied store root directory anchor",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickquant/src/main.zig", .decl = "main" },
                .name = "typed",
                .count = 2,
                .reason = "CLI input safetensors/model file paths",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "open" },
                .name = "typed",
                .count = 1,
                .reason = "C ABI / CLI explicit plugin library path preflight (#896)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "resolveOpenedImageBaseDarwin" },
                .name = "typed",
                .count = 2,
                .reason = "dyld loaded image path fstat (dev, ino) match against opened plugin (#896)",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "scanBackendDir" },
                .name = "entry",
                .count = 1,
                .reason = "QUICKSILVER_BACKEND_PATH leaf entry may symlink to versioned dylib (D7)",
                .remover = "none: audited entry source (D7)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "scanBackendDir" },
                .name = "typed",
                .count = 1,
                .reason = "env var QUICKSILVER_BACKEND_PATH directory",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "openLoadInput" },
                .name = "typed",
                .count = 1,
                .reason = "MLX-C caller-supplied .npy/safetensors input file path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "SaveTarget.write" },
                .name = "typed",
                .count = 1,
                .reason = "MLX-C caller-supplied safetensors output file path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickweights/src/weights.zig", .decl = "openShardFileIfExists" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied safetensors model file path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickweights/src/weights.zig", .decl = "ShardedSafetensors.openDir" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied sharded model directory path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickweights/src/weights.zig", .decl = "readRegularFileIfExists" },
                .name = "typed",
                .count = 1,
                .reason = "caller-supplied model index/config file path",
                .remover = "none: audited typed source",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/logits_dump.zig", .decl = "validatePath" },
                .name = "output",
                .count = 1,
                .reason = "single-owner KLD diagnostic prompt-logits dump open validation (0600, O_NOFOLLOW, refuses symlink/non-empty/wide-mode)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/logits_dump.zig", .decl = "currentSize" },
                .name = "output",
                .count = 1,
                .reason = "single-owner KLD diagnostic prompt-logits dump pre-request watermark stat (O_NOFOLLOW)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/logits_dump.zig", .decl = "truncateTo" },
                .name = "output",
                .count = 1,
                .reason = "single-owner KLD diagnostic prompt-logits dump rollback truncate on error/cancel (O_NOFOLLOW)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/logits_dump.zig", .decl = "appendRows" },
                .name = "output",
                .count = 1,
                .reason = "single-owner KLD diagnostic prompt-logits dump record append (0600, O_NOFOLLOW, refuses symlink leaf)",
                .remover = "none: audited output source",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/logits_dump.zig", .decl = "RowReader.open" },
                .name = "output",
                .count = 1,
                .reason = "single-owner KLD diagnostic prompt-logits dump reader (refuses symlink leaf)",
                .remover = "none: audited output source",
            },
        },
        .include_tests = false,
        .rule = .{
            .literal_arg = .{
                .import_module = "fsopen",
                .callees = &.{
                    .{ .name = "openDir", .arg_index = 3 },
                    .{ .name = "makeDirBeneath", .arg_index = 3 },
                    .{ .name = "openFile", .arg_index = 3 },
                    .{ .name = "readAlloc", .arg_index = 3 },
                    .{ .name = "mapReadOnly", .arg_index = 3 },
                    .{ .name = "checkLoadable", .arg_index = 2 },
                    .{ .name = "checkLoadableInDir", .arg_index = 3 },
                    .{ .name = "replaceFile", .arg_index = 4 },
                    .{ .name = "replaceVerifiedFile", .arg_index = 4 },
                    .{ .name = "replaceFileTracked", .arg_index = 4 },
                    .{ .name = "replaceFileChunks", .arg_index = 4 },
                    .{ .name = "appendChunks", .arg_index = 5 },
                    .{ .name = "openOutputEmptyOrCreate", .arg_index = 4 },
                    .{ .name = "statOutput", .arg_index = 3 },
                    .{ .name = "truncateRegular", .arg_index = 4 },
                },
                .tag_field = "source",
                .struct_type_name = "Policy",
                .audited_tags = &.{ "typed", "entry", "home_config", "output" },
                .allowed_tags = &.{ "project", "field", "walk" },
                .audited_callees = &.{"statFollow"},
            },
        },
    },
    .{
        .id = "FS-N",
        .added_by = "fsopen-755",
        .scope = &.{""},
        .except = &.{
            .{
                .path = "build.zig",
                .names = &.{ "std.Build", "std.Io.Dir.cwd", "std.Io.Dir.openDirAbsolute" },
                .reason = root.Except.build_program,
            },
            .{
                .path = "scripts/build_graph_audit.zig",
                .names = &.{ "std.Build", "std.HashMapUnmanaged", "std.Io.Dir.cwd" },
                .reason = root.Except.build_program,
            },
            .{
                .path = "scripts/ci/filtered_test_runner.zig",
                .names = &.{ "std.debug.dumpErrorReturnTrace", "std.process.Init.Minimal", "std.testing" },
                .reason = "a test runner: it takes the place of the one in std",
            },
            .{
                .path = "scripts/ci/gpu_test_runner.zig",
                .names = &.{
                    "std.Io.File",                    "std.Io.Threaded",          "std.Options",
                    "std.debug.dumpErrorReturnTrace", "std.process.Init.Minimal", "std.testing",
                    "std.zig.Server",
                },
                .reason = "a test runner: it takes the place of the one in std",
            },
            .{ .path = "scripts/emit_audit_scope.zig", .names = &.{"std.Io.Dir"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-common/metal_flatten.zig", .names = &.{"std.Io.Dir"}, .reason = root.Except.build_program },
            .{
                .path = "packages/quickgroup-catalog/src/qs_aot.zig",
                .names = &.{ "std.Io.Dir", "std.Io.File", "std.c.getpid", "std.posix.Stat", "std.posix.system.fstat", "std.process.RunResult" },
                .reason = root.Except.build_program,
            },
            .{ .path = "packages/mlx_stock_metal/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-catalog/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-common/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-elem/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-formats/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-fusion/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-gather/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-llm/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-llm-host/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-nax/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-nax-bf16/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-nax-int8/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-ops/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-ops-host/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-rdna-attn/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-rdna-drafter/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-rdna-matmul/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-rdna-moe/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-rdna-recurrent/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-rdna-sampling/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickllm/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickmlx/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickquant/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quicksilver-core/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickweights/build.zig", .names = &.{"std.Build"}, .reason = root.Except.build_program },
            .{ .path = "tests/consumer/build.zig", .names = &.{"std.Build"}, .reason = root.Except.consumer_test },
        },
        .owners = &.{
            .{ .path = "packages/fsopen/src/fsopen.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/fsopen/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/tests.zig", .decl = "tmpRoot" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "compileSmokeMetallibForTest" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "dev/build Metal toolchain validator tool outside product runtime",
                .remover = "none: build validator tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "snapshotRegularFile" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "dev/build Metal toolchain validator tool outside product runtime",
                .remover = "none: build validator tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitAllMatrixHeaders" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitDeviceMslBundle" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "emitHeaderForRoot" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = true,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "loadFusionKernelFiles" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/fusion_gen_main.zig", .decl = "main" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time fusion header and MSL code generator tool",
                .remover = "none: build codegen tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "invokeEnter" },
                .name = "@TypeOf",
                .count = 1,
                .reason = "comptime fusion AST visitor return-type reflection on non-Io value",
                .remover = "none: fusion comptime visitor reflection",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "invokeVoid" },
                .name = "@TypeOf",
                .count = 1,
                .reason = "comptime fusion AST visitor return-type reflection on non-Io value",
                .remover = "none: fusion comptime visitor reflection",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "slotValueAsOpt" },
                .name = "@TypeOf",
                .count = 1,
                .reason = "comptime fusion AST slot-value type inspection on non-Io value",
                .remover = "none: fusion comptime slot reflection",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "compileSyntheticCppExpectFail" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "emitMutatedHeaderExpectFail" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "main" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "checkMetalFpContractPolicy" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = true,
                .reason = "build-time fusion zero-overhead verification binary",
                .remover = "none: build verification binary",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "main" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "fusion compile-fail / zero-overhead verification harness",
                .remover = "none: test harness tool",
            },
            .{
                .site = .{ .path = "packages/qsenv/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/qslifecycle/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/qsyaml/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "checkCase" },
                .name = "std.Io.File",
                .count = 2,
                .allow_type = true,
                .reason = "differential oracle test harness child-process pipe handle",
                .remover = "none: differential oracle harness",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "main" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "differential YAML oracle test runner tool",
                .remover = "none: test oracle tool",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "queryOracle" },
                .name = "std.Io.File",
                .count = 2,
                .allow_type = true,
                .reason = "differential oracle test harness child-process pipe handle",
                .remover = "none: differential oracle harness",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "readExact" },
                .name = "std.Io.File",
                .count = 1,
                .allow_type = true,
                .reason = "differential oracle test harness child-process pipe handle",
                .remover = "none: differential oracle harness",
            },
            .{
                .site = .{ .path = "packages/quickbatch/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickcache/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "addBuiltinRecipesModule" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "addBuiltinRecipesModule" },
                .name = "std.Build.Module",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "addBuiltinRecipesModule" },
                .name = "std.Build.ResolvedTarget",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "attachMacosSdkPaths" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "attachMacosSdkPaths" },
                .name = "std.Build.Module",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "attachMacosSdkPaths" },
                .name = "std.Build.ResolvedTarget",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "attachMacosSdkPaths" },
                .name = "std.zig.system.darwin.getSdk",
                .count = 1,
                .reason = "macOS SDK path lookup for Objective-C framework compilation in build.zig",
                .remover = "none: build.zig macOS SDK lookup",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "attachObserverMetal" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "attachObserverMetal" },
                .name = "std.Build.Module",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "attachObserverMetal" },
                .name = "std.Build.ResolvedTarget",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "buildExportControlledSharedLib" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "buildExportControlledSharedLib" },
                .name = "std.Build.Module",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "buildExportControlledSharedLib" },
                .name = "std.Build.ResolvedTarget",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "buildExportControlledSharedLib" },
                .name = "std.Build.LazyPath",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "collectTrackedDirFiles" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "objcFlags" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "objcFlags" },
                .name = "std.Build.Cache.Path",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "objcFlagsForDep" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "objcFlagsForDep" },
                .name = "std.Build.Dependency",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "objcObserverFlags" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/build.zig", .decl = "objcObserverFlags" },
                .name = "std.Build.Cache.Path",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "std.Io.Dir.cwd",
                .count = 2,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/cabi_audit_tool.zig", .decl = "readFileZ" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickdraft/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickengine/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/model_vtable.zig", .decl = "reg_io" },
                .name = "std.Io.Threaded.global_single_threaded.io",
                .count = 1,
                .reason = "quickengine internal runtime I/O handle for synchronization and logging",
                .remover = "none: runtime internal Io handle",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/runtime.zig", .decl = "io" },
                .name = "std.Io.Threaded.global_single_threaded.io",
                .count = 1,
                .reason = "quickengine internal runtime I/O handle for synchronization and logging",
                .remover = "none: runtime internal Io handle",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createHostRevModule" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createHostRevModule" },
                .name = "std.Build.Module",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createHostRevModule" },
                .name = "std.Build.ResolvedTarget",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createQpkModule" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createQpkModule" },
                .name = "std.Build.LazyPath",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickplan/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/qsgate/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/qsgate/build.zig", .decl = "build" },
                .name = "std.Build.Step.Run.create",
                .count = 2,
                .reason = "direct Run step for expected-abort panic self-test executables",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/qsgate/src/root.zig", .decl = "FailOnce.getStackTrace" },
                .name = "std.debug.StackTrace",
                .count = 1,
                .allow_type = true,
                .reason = "error-path test helper stack trace return type",
                .remover = "none: test-only qsgate stack capture",
            },
            .{
                .site = .{ .path = "packages/qsgate/src/root.zig", .decl = "FailOnce.alloc" },
                .name = "std.debug.captureCurrentStackTrace",
                .count = 1,
                .reason = "capture induced allocation failure stack trace in FailOnce",
                .remover = "none: test-only qsgate stack capture",
            },
            .{
                .site = .{ .path = "packages/qsgate/src/root.zig", .decl = "run" },
                .name = "std.debug.dumpStackTrace",
                .count = 1,
                .reason = "dump induced allocation failure stack trace on leak detection",
                .remover = "none: test-only qsgate stack capture",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createQpkModule" },
                .name = "std.Build.Module",
                .count = 9,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickterm/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickterm/src/root.zig", .decl = "isTty" },
                .name = "std.c.isatty",
                .count = 1,
                .reason = "POSIX TTY detection for interactive terminal picker",
                .remover = "none: terminal UI TTY check",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createQpkModule" },
                .name = "std.Build.Module.CreateOptions",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickpack/build.zig", .decl = "createQpkModule" },
                .name = "std.Build.ResolvedTarget",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "deleteFileDurable" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "transaction temp/journal cleanup in activation staging",
                .remover = "none: transaction staging cleanup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.materializeWinningWalk" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "copySelection" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "copyWholeCheckout" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "extractSubdirClean" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "makeUniqueStagingDirIn" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "resetStageClean" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runtimeLibrariesImpl" },
                .name = "std.Io.Dir.cwd",
                .count = 2,
                .reason = "process-created staging, extraction, and store pruning directory operations",
                .remover = "none: process-created staging/store lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "LoopbackHttp" },
                .name = "std.Io.net.Server",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "LoopbackHttp.start" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "makeAbsTmpPath" },
                .name = "std.process.currentPath",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/golden_tests.zig", .decl = "buildTreeFixture" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/golden_tests.zig", .decl = "buildTreeFixture" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "collectTree" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "collectTree" },
                .name = "std.c.access",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "dirHasAnyEntry" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "setUp" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "setUp" },
                .name = "std.c.chmod",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_odb.zig", .decl = "extractCommitTreeFromOdb" },
                .name = "std.Io.Dir.cwd",
                .count = 4,
                .reason = "process-created ODB commit extraction staging tree",
                .remover = "none: process-created staging dir",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store_tests.zig", .decl = "countOpenFds" },
                .name = "std.c.closedir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store_tests.zig", .decl = "countOpenFds" },
                .name = "std.c.opendir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store_tests.zig", .decl = "countOpenFds" },
                .name = "std.c.readdir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "checkConsumerManifestNoQuickmetal" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "repoRootPrefix" },
                .name = "std.Io.Dir.cwd",
                .count = 2,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "onSignal" },
                .name = "std.c._errno",
                .count = 2,
                .reason = "a signal handler keeps the errno of the code that it interrupts",
                .remover = "none: signal handler",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "adoptOrphans" },
                .name = "std.os.linux.prctl",
                .count = 1,
                .reason = "Linux: collects what a program leaves behind, also where the first process does not (#2028)",
                .remover = "none: no call in std.posix does this",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "openTerminal" },
                .name = "std.c.open",
                .count = 1,
                .reason = "opens /dev/tty to ask who is in front of the terminal; fsopen refuses devices",
                .remover = "none: terminal, not a file",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "pipeIsClosed" },
                .name = "std.Io.File",
                .count = 1,
                .allow_type = true,
                .reason = "reads the rest of a pipe of a child process",
                .remover = "none: subprocess pipe handle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "Program.deinit" },
                .name = "std.Io.File",
                .count = 1,
                .allow_type = true,
                .reason = "closes the pipes of a child process",
                .remover = "none: subprocess pipe handle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "others" },
                .name = "std.c.getpid",
                .count = 1,
                .reason = "leaves out this process and its parents when it looks for users of a package (#2386)",
                .remover = "none: process number, not a file",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "look" },
                .name = "std.c.getpid",
                .count = 1,
                .reason = "asks macOS about this process, to see if it still answers the question for mapped files (#2386)",
                .remover = "none: process number, not a file",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "BatchPipe.stdoutFile" },
                .name = "std.Io.File",
                .count = 1,
                .allow_type = true,
                .reason = "child-process stdout pipe handle type",
                .remover = "none: subprocess pipe handle",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools_tests.zig", .decl = "writeExecScript" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools_tests.zig", .decl = "SteppedGit" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/diag.zig", .decl = "readFootprint" },
                .name = "std.c.getpid",
                .count = 1,
                .reason = "macOS proc_pid_rusage(getpid(), RUSAGE_INFO_V4) physical footprint reader (Q3)",
                .remover = "none: OS process footprint telemetry",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.listenExclusiveLinux" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "Linux SO_REUSEADDR-only exclusive TCP listener (#1576)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.listenExclusiveLinux" },
                .name = "std.Io.net.Server",
                .count = 1,
                .allow_type = true,
                .reason = "Linux SO_REUSEADDR-only exclusive TCP listener (#1576)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer" },
                .name = "std.Io.net.Server",
                .count = 1,
                .allow_type = true,
                .reason = "quickserve HTTP server TCP listener and stream transport",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "main" },
                .name = "std.process.executablePathAlloc",
                .count = 1,
                .reason = "qsrv bench starts each run's server child from this same qsrv executable",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/media.zig", .decl = "decodePngWithOptionsAlloc" },
                .name = "std.compress.flate.Decompress.init",
                .count = 1,
                .reason = "in-memory inflate of a PNG IDAT, no file access",
                .remover = "none: PNG IDAT inflate",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "exchange" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "polls the own server child's /health (the harness's ready rule) and sends the requests of qsrv kl-eval, on loopback",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "sendChat" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "qsrv bench sends the measured request to its own server child on loopback",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "drainPipe" },
                .name = "std.Io.File",
                .count = 1,
                .allow_type = true,
                .reason = "qsrv bench reads its server child's stderr pipe (no file path)",
                .remover = "none: child process pipe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fault_cli.zig", .decl = "inject" },
                .name = "std.c.raise",
                .count = 1,
                .reason = "the fault-injection test program stops itself so that a test can run another command (#1976)",
                .remover = "none: test-only process control",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/check_abi.zig", .decl = "run" },
                .name = "std.posix.kill",
                .count = 1,
                .reason = "ends the qsrv check-abi child with SIGKILL, which a plugin that hangs cannot block (#2090)",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/check_abi.zig", .decl = "runWorker" },
                .name = "std.c._exit",
                .count = 3,
                .reason = "ends the qsrv check-abi child without the exit handlers of the plugin (#2146)",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "Running.stop" },
                .name = "std.posix.kill",
                .count = 2,
                .reason = "qsrv bench and qsrv kl-eval stop their own server child with SIGTERM so the server drains and logs its request line, and SIGKILL after 60 s as run1 does",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "Guard.run" },
                .name = "std.posix.kill",
                .count = 1,
                .reason = "qsrv bench's memory guard stops its own server child with SIGTERM past the limit (the harness's GUARD_GIB)",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "Watchdog" },
                .name = "std.Io.net.Stream",
                .count = 2,
                .allow_type = true,
                .reason = "qsrv bench's watchdog shuts down its own loopback socket to its server child at the deadline",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "startChild" },
                .name = "std.Io.File",
                .count = 1,
                .allow_type = true,
                .reason = "hands the server child's two log pipes to the drain threads (no file path)",
                .remover = "none: child process pipe",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "runOne" },
                .name = "std.c.getpid",
                .count = 1,
                .reason = "qsrv bench's empty-box wait leaves its own process out of the qsrv processes it counts",
                .remover = "none: process identity",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_box.zig", .decl = "othersRunning" },
                .name = "std.c.getuid",
                .count = 1,
                .reason = "qsrv bench's empty-box wait counts this user's servers (the harness's pgrep -u)",
                .remover = "none: process identity",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_tests.zig", .decl = "Stub" },
                .name = "std.Io.net.Server",
                .count = 1,
                .allow_type = true,
                .reason = "test: the loopback stub server that stands in for a qsrv child's HTTP side",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_tests.zig", .decl = "Stub.start" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test: the loopback stub server that stands in for a qsrv child's HTTP side",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_tests.zig", .decl = "Stub.end" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test: one loopback connection that ends the stub server's wait",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_tests.zig", .decl = "Stub.end" },
                .name = "std.Io.net.IpAddress.connect",
                .count = 1,
                .reason = "test: one loopback connection that ends the stub server's wait",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "Dir" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "Dir.init" },
                .name = "std.testing.tmpDir",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "Http" },
                .name = "std.Io.net.Server",
                .count = 1,
                .allow_type = true,
                .reason = "test: the loopback stub server that stands in for the HTTP side of both qsrv children",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "Http.answer" },
                .name = "std.Io.net.Stream",
                .count = 1,
                .allow_type = true,
                .reason = "test: the loopback stub server that stands in for the HTTP side of both qsrv children",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "runWith" },
                .name = "std.Io.net.IpAddress",
                .count = 2,
                .allow_type = true,
                .reason = "test: the address of the loopback stub server, and one connection that ends its wait",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "runWith" },
                .name = "std.posix.kill",
                .count = 1,
                .reason = "test: asks whether the child still runs after qsrv kl-eval has ended",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.bind" },
                .name = "std.Io.net.IpAddress.parse",
                .count = 1,
                .reason = "quickserve HTTP server TCP listener and stream transport",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "raiseNofileForConnections" },
                .name = "std.posix.getrlimit",
                .count = 2,
                .reason = "read process RLIMIT_NOFILE before/after raising soft limit to size default --max-connections",
                .remover = "none: process fd limit query",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "raiseNofileForConnections" },
                .name = "std.posix.setrlimit",
                .count = 2,
                .reason = "raise process soft RLIMIT_NOFILE within existing hard limit for high-concurrency HTTP sockets",
                .remover = "none: process fd limit adjustment",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/browser_guard.zig", .decl = "parseStrictIpv4" },
                .name = "std.Io.net.IpAddress.parse",
                .count = 1,
                .reason = "pure IPv4 literal parser for Host and --allow-origin validation (opens no socket or file)",
                .remover = "none: pure IP address string parse",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/browser_guard.zig", .decl = "parseStrictIpv6" },
                .name = "std.Io.net.IpAddress.parse",
                .count = 1,
                .reason = "pure IPv6 literal parser for Host and --allow-origin validation (opens no socket or file)",
                .remover = "none: pure IP address string parse",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.listenExclusiveLinux" },
                .name = "std.c.socket",
                .count = 1,
                .reason = "Linux SO_REUSEADDR-only exclusive TCP listener without SO_REUSEPORT (#1576)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.listenExclusiveLinux" },
                .name = "std.c.setsockopt",
                .count = 1,
                .reason = "Linux SO_REUSEADDR-only exclusive TCP listener without SO_REUSEPORT (#1576)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.listenExclusiveLinux" },
                .name = "std.c.bind",
                .count = 1,
                .reason = "Linux SO_REUSEADDR-only exclusive TCP listener without SO_REUSEPORT (#1576)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.listenExclusiveLinux" },
                .name = "std.c.listen",
                .count = 1,
                .reason = "Linux SO_REUSEADDR-only exclusive TCP listener without SO_REUSEPORT (#1576)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.listenExclusiveLinux" },
                .name = "std.c.getsockname",
                .count = 1,
                .reason = "Linux SO_REUSEADDR-only exclusive TCP listener without SO_REUSEPORT (#1576)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.acceptNonBlocking" },
                .name = "std.c.accept",
                .count = 1,
                .reason = "single-owner non-blocking accept on poll-ready listener (#1618)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "handleSignal" },
                .name = "std.c._exit",
                .count = 1,
                .reason = "async-signal-safe immediate termination on second SIGINT/SIGTERM during drain (#1618)",
                .remover = "none: POSIX signal handler",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "handleStopLimit" },
                .name = "std.c._exit",
                .count = 1,
                .reason = "async-signal-safe end of a stop in which a request or thread hangs (#1969)",
                .remover = "none: POSIX signal handler",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "handleSignal" },
                .name = "std.c.alarm",
                .count = 1,
                .reason = "starts the time limit of a stop; alarm(2) is async-signal-safe (#1969)",
                .remover = "none: POSIX signal handler",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "main" },
                .name = "std.c.alarm",
                .count = 1,
                .reason = "ends the time limit of a stop when no request is left (#1969)",
                .remover = "none: POSIX signal handler",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/connection.zig", .decl = "Connection.send" },
                .name = "std.c.sendmsg",
                .count = 1,
                .reason = "the one non-blocking write of a client socket, so that a write limit can apply (#1969)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/connection.zig", .decl = "Connection.send" },
                .name = "std.posix.msghdr_const",
                .count = 1,
                .allow_type = true,
                .reason = "message header of the one write of a client socket (#1969)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/connection.zig", .decl = "Connection.send" },
                .name = "std.posix.iovec_const",
                .count = 1,
                .allow_type = true,
                .reason = "buffers of the one write of a client socket (#1969)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/connection.zig", .decl = "Connection.drain" },
                .name = "std.posix.iovec_const",
                .count = 1,
                .allow_type = true,
                .reason = "buffers of the one write of a client socket (#1969)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/connection.zig", .decl = "Connection.addPart" },
                .name = "std.posix.iovec_const",
                .count = 1,
                .allow_type = true,
                .reason = "buffers of the one write of a client socket (#1969)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "ConnClient.open" },
                .name = "std.c.socket",
                .count = 1,
                .reason = "test: loopback client socket",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "ConnClient.open" },
                .name = "std.c.connect",
                .count = 1,
                .reason = "test: loopback client socket",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "ConnClient.sendAll" },
                .name = "std.c.send",
                .count = 1,
                .reason = "test: loopback client socket",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "ConnPair.open" },
                .name = "std.c.socketpair",
                .count = 1,
                .reason = "test: a connection without a server",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "ConnPair.fill" },
                .name = "std.c.send",
                .count = 1,
                .reason = "test: a connection without a server",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/connection.zig", .decl = "Connection.socketIsClosed" },
                .name = "std.c.recv",
                .count = 1,
                .reason = "non-blocking MSG_PEEK disconnect probe on active client socket (#1618)",
                .remover = "none: network socket transport",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "sendRawHttp" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/quicktok_tests.zig", .decl = "postJson" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickformats/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickstream/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "std.Build.ResolvedTarget",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "std.Build.Module",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "std.Build.LazyPath",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "std.Io.Dir.accessAbsolute",
                .count = 1,
                .reason = "configure-time presence check for absolute -Dquicktok-mlx-serve-dir path in build.zig",
                .remover = "none: build.zig configure-time adapter presence guard",
            },
            .{
                .site = .{ .path = "packages/quicktok/build.zig", .decl = "createMlxServeTextModule" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "configure-time lockfile stamp read for absolute -Dquicktok-mlx-serve-dir path in build.zig",
                .remover = "none: build.zig configure-time adapter freshness guard",
            },
            .{
                .site = .{ .path = "tests/abi_facts_tests.zig", .decl = "collectManifests" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "tests/abi_facts_tests.zig", .decl = "readManifestVersion" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "tests/abi_facts_tests.zig", .decl = "resolveEntryKind" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/objc_no_env_neg_check.zig", .decl = "main" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time negative compile-check tool for Objective-C env rule",
                .remover = "none: build negative-check tool",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/objc_no_env_neg_check.zig", .decl = "runFixture" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time negative compile-check tool for Objective-C env rule",
                .remover = "none: build negative-check tool",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "std.Io.Dir.cwd",
                .count = 4,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/cabi_audit_tool.zig", .decl = "readFileZ" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "build-time C-ABI symbol audit tool",
                .remover = "none: build audit tool",
            },
            .{
                .site = .{ .path = "packages/op_contract/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/quickgrammar/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/qs_nonfinite/build.zig", .decl = "build" },
                .name = "std.Build",
                .count = 1,
                .allow_type = true,
                .reason = "Zig build script type signature",
                .remover = "none: build.zig build graph",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "linuxAddressInExecPtLoad.Cb.visit" },
                .name = "std.c.dl_phdr_info",
                .count = 1,
                .allow_type = true,
                .reason = "single-owner plugin boundary inspects ELF PT_LOAD headers in-memory for acceptCode (B01/B09)",
                .remover = "none: plugin_boundary owner",
            },
            .{
                .site = .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "linuxAddressInExecPtLoad" },
                .name = "std.c.dl_iterate_phdr",
                .count = 1,
                .reason = "single-owner plugin boundary inspects loaded ELF program headers for acceptCode (B01/B09)",
                .remover = "none: plugin_boundary owner",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "compileSharedC" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "compileSharedCWithFilename" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "compileSharedCExtra" },
                .name = "std.testing.TmpDir",
                .count = 1,
                .allow_type = true,
                .reason = "test helper outside test block in test suite file",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/test_operands.zig", .decl = "Case.dimsAllow" },
                .name = "@TypeOf",
                .count = 1,
                .reason = "comptime named-dim reflection over caller anonymous dim struct (non-Io)",
                .remover = "none: test-only named-dim owner reflection",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/test_operands.zig", .decl = "LayoutSpec.fromContract" },
                .name = "@TypeOf",
                .count = 2,
                .reason = "comptime op_contract ArgType/RouteType reflection (non-Io)",
                .remover = "none: test-only op-contract reflection",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "readFileLimited" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "std-only static checker shared bounded file reader (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only walker",
            },
            .{
                .site = .{ .path = "tools/zigcheck/resolved_graph.zig", .decl = "resolveImportTarget" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "std-only static checker resolved-graph verifier (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only verifier",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "resolveEntryKind" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = true,
                .reason = "std-only static checker repo walker (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only walker",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "listGitSources" },
                .name = "std.Io.Dir.cwd",
                .count = 1,
                .reason = "std-only static checker repo walker (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only walker",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "walkDir" },
                .name = "std.Io.Dir.cwd",
                .count = 2,
                .reason = "std-only static checker repo walker (cannot depend on fsopen)",
                .remover = "none: zigcheck std-only walker",
            },
        },
        .include_tests = false,
        .rule = .{
            .std_path_gate = .{
                .allowed_paths = &ALLOWED_STD_PATHS,
            },
        },
    },
    .{
        .id = "FS-N5",
        .added_by = "fsopen-755",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/fsopen/src/fsopen.zig" },
        },
        .allow = &.{
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFStringCreateWithCString" }, .name = "CFStringCreateWithCString", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFNumberCreate" }, .name = "CFNumberCreate", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFDictionarySetValue" }, .name = "CFDictionarySetValue", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFArrayGetCount" }, .name = "CFArrayGetCount", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFArrayGetValueAtIndex" }, .name = "CFArrayGetValueAtIndex", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFStringGetCString" }, .name = "CFStringGetCString", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFRelease" }, .name = "CFRelease", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "IOServiceMatching" }, .name = "IOServiceMatching", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "CFDictionaryRemoveAllValues" }, .name = "CFDictionaryRemoveAllValues", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "IOHIDEventSystemClientCreate" }, .name = "IOHIDEventSystemClientCreate", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "IOHIDEventSystemClientSetMatching" }, .name = "IOHIDEventSystemClientSetMatching", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "IOHIDEventSystemClientCopyServices" }, .name = "IOHIDEventSystemClientCopyServices", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "IOHIDServiceClientCopyProperty" }, .name = "IOHIDServiceClientCopyProperty", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "IOHIDServiceClientCopyEvent" }, .name = "IOHIDServiceClientCopyEvent", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{ .site = .{ .path = "packages/quickserve/src/bench_cool.zig", .decl = "IOHIDEventGetFloatValue" }, .name = "IOHIDEventGetFloatValue", .count = 1, .reason = BENCH_COOL_REASON, .remover = BENCH_COOL_REMOVER },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "c.getpgrp" },
                .name = "getpgrp",
                .count = 1,
                .reason = "asks whether our process group is in front of the terminal (#2028)",
                .remover = "none: the one owner of process groups and the terminal (TL-2)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "c.tcgetpgrp" },
                .name = "tcgetpgrp",
                .count = 1,
                .reason = "asks whether our process group is in front of the terminal (#2028)",
                .remover = "none: the one owner of process groups and the terminal (TL-2)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "c.tcsetpgrp" },
                .name = "tcsetpgrp",
                .count = 1,
                .reason = "gives the terminal to a script after `fg`, and takes it back (#2028)",
                .remover = "none: the one owner of process groups and the terminal (TL-2)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "darwin.proc_listallpids" },
                .name = "proc_listallpids",
                .count = 1,
                .reason = "macOS: lists the processes that can use a package (#2386)",
                .remover = "none: the one owner of questions about other processes",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "darwin.proc_pidinfo" },
                .name = "proc_pidinfo",
                .count = 1,
                .reason = "macOS: user, start time, folders and mapped files of a process (#2386)",
                .remover = "none: the one owner of questions about other processes",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "darwin.proc_pidfdinfo" },
                .name = "proc_pidfdinfo",
                .count = 1,
                .reason = "macOS: the path of a folder that a process holds open (#2386)",
                .remover = "none: the one owner of questions about other processes",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "darwin.sysctl" },
                .name = "sysctl",
                .count = 1,
                .reason = "macOS: the command line of a process, KERN_PROCARGS2 (#2386)",
                .remover = "none: the one owner of questions about other processes",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/compile_groups_test.zig", .decl = "mlx_oracle_primitive" },
                .name = "mlx_oracle_primitive",
                .count = 1,
                .reason = "test-only C entry point of MLX's own compile passes, built into the same test",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/compile_groups_test.zig", .decl = "mlx_oracle_plan" },
                .name = "mlx_oracle_plan",
                .count = 1,
                .reason = "test-only C entry point of MLX's own compile passes, built into the same test",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "scripts/ci/gpu_test_runner.zig", .decl = "qs_gpu_test_before_each" },
                .name = "qs_gpu_test_before_each",
                .count = 1,
                .reason = "a test runner is the root module and cannot import the tests, which export this hook",
                .remover = "none: test runner top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/device.zig", .decl = "darwin_qos.pthread_self" },
                .name = "pthread_self",
                .count = 1,
                .reason = "records builder pthread handle for single-flight background-compile QoS promotion on macOS",
                .remover = "none: non-filesystem Darwin libc thread identity query",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/device.zig", .decl = "darwin_qos.qos_class_self" },
                .name = "qos_class_self",
                .count = 1,
                .reason = "reads foreground waiter QoS class for single-flight background-compile promotion on macOS",
                .remover = "none: non-filesystem Darwin libc thread QoS query",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/device.zig", .decl = "darwin_qos.pthread_override_qos_class_start_np" },
                .name = "pthread_override_qos_class_start_np",
                .count = 1,
                .reason = "temporarily boosts an in-flight background pre-warm thread when a foreground caller waits on the same key on macOS",
                .remover = "none: non-filesystem Darwin libc thread QoS override",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/device.zig", .decl = "darwin_qos.pthread_override_qos_class_end_np" },
                .name = "pthread_override_qos_class_end_np",
                .count = 1,
                .reason = "releases temporary QoS boost once the foreground single-flight waiter wakes on macOS",
                .remover = "none: non-filesystem Darwin libc thread QoS override",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/prewarm.zig", .decl = "darwin_qos.pthread_set_qos_class_self_np" },
                .name = "pthread_set_qos_class_self_np",
                .count = 1,
                .reason = "sets QOS_CLASS_UTILITY on the #1477 background pre-warm worker thread on macOS",
                .remover = "none: non-filesystem Darwin libc thread QoS setter",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "macos_ffi.sysctlbyname" },
                .name = "sysctlbyname",
                .count = 1,
                .reason = "macOS hardware capability sysctl query",
                .remover = "none: non-filesystem sysctl probe",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/diag.zig", .decl = "proc_pid_rusage" },
                .name = "proc_pid_rusage",
                .count = 1,
                .reason = "macOS process physical memory footprint (RUSAGE_INFO_V4) for qsrv diagnostics",
                .remover = "none: non-filesystem macOS process rusage query",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/golden_tests.zig", .decl = "posix_c.symlink" },
                .name = "symlink",
                .count = 1,
                .reason = "test-only top-level extern symlink helper in golden_tests",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/golden_tests.zig", .decl = "posix_c.chmod" },
                .name = "chmod",
                .count = 1,
                .reason = "test-only top-level extern chmod helper in golden_tests",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store_tests.zig", .decl = "posix_c.symlink" },
                .name = "symlink",
                .count = 1,
                .reason = "test-only top-level extern symlink helper in store_tests",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "dlopen" },
                .name = "dlopen",
                .count = 1,
                .reason = "test-only extern dlopen for foreign-image RTLD_NOLOAD pin verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "dlsym" },
                .name = "dlsym",
                .count = 1,
                .reason = "test-only extern dlsym for foreign-image RTLD_NOLOAD pin verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "dlclose" },
                .name = "dlclose",
                .count = 1,
                .reason = "test-only extern dlclose for foreign-image RTLD_NOLOAD pin verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "fork" },
                .name = "fork",
                .count = 1,
                .reason = "test-only extern fork for subprocess lifecycle verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "pipe" },
                .name = "pipe",
                .count = 1,
                .reason = "test-only extern pipe for subprocess lifecycle verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "_exit" },
                .name = "_exit",
                .count = 1,
                .reason = "test-only extern _exit for subprocess lifecycle verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "usleep" },
                .name = "usleep",
                .count = 1,
                .reason = "test-only extern usleep for concurrency scheduling",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "usleep" },
                .name = "usleep",
                .count = 1,
                .reason = "test-only extern usleep for concurrency scheduling",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "pthread_create" },
                .name = "pthread_create",
                .count = 1,
                .reason = "test-only extern pthread_create for residency hold race test",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "pthread_join" },
                .name = "pthread_join",
                .count = 1,
                .reason = "test-only extern pthread_join for residency hold race test",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/residency_hold_tests.zig", .decl = "usleep" },
                .name = "usleep",
                .count = 1,
                .reason = "test-only extern usleep for concurrency scheduling",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickllm/src/residency_hold_tests.zig", .decl = "usleep" },
                .name = "usleep",
                .count = 1,
                .reason = "test-only extern usleep for concurrency scheduling",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/residency_hold_tests.zig", .decl = "usleep" },
                .name = "usleep",
                .count = 1,
                .reason = "test-only extern usleep for concurrency scheduling",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/residency_hold_tests.zig", .decl = "pthread_create" },
                .name = "pthread_create",
                .count = 1,
                .reason = "test-only extern pthread_create for residency hold race test",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/residency_hold_tests.zig", .decl = "pthread_join" },
                .name = "pthread_join",
                .count = 1,
                .reason = "test-only extern pthread_join for residency hold race test",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "c_time.usleep" },
                .name = "usleep",
                .count = 1,
                .reason = "test-only extern usleep for concurrency scheduling",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "c_time.pthread_create" },
                .name = "pthread_create",
                .count = 1,
                .reason = "test-only extern pthread_create for epoch race test",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "c_time.pthread_join" },
                .name = "pthread_join",
                .count = 1,
                .reason = "test-only extern pthread_join for epoch race test",
                .remover = "none: test file top-level extern decl",
            },
        },
        .include_tests = false,
        .rule = .{
            .extern_gate = .{
                .exempt_prefixes = &.{ "packages/fsopen/src/fsopen.zig", "packages/fsopen/src/tests.zig" },
                .owner_rows = &.{
                    .{ .path = "packages/quicksilver-core/backend/metal.zig", .plg_row_id = "PLG-METAL-C", .allow_pub = true },
                    .{ .path = "packages/quickdevice/src/observe.zig", .decl = "c_ffi", .prefixes = &.{"qd_"}, .allow_pub = true, .forbid_pub_container = true },
                    .{ .path = "packages/quickdevice/src/objc_pool.zig", .decl = "raw_pool", .prefixes = &.{"objc_"}, .allow_pub = false, .forbid_pub_container = true },
                    .{ .path = "packages/fsopen/src/plugin_boundary.zig", .plg_row_id = "PLG-DLOPEN", .allow_pub = false },
                    .{
                        .path = "packages/quickmlx/src/linalg.zig",
                        .decl = "accel",
                        .prefixes = &.{
                            "spotrf$",      "dpotrf$",
                            "sgetrf$",      "dgetrf$",
                            "sgetri$",      "dgetri$",
                            "strtri$",      "dtrtri$",
                            "sgeqrf$",      "dgeqrf$",
                            "sorgqr$",      "dorgqr$",
                            "sgesdd$",      "dgesdd$",
                            "cgesdd$",      "ssyevd$",
                            "dsyevd$",      "cheevd$",
                            "sgeev$",       "dgeev$",
                            "cgeev$",       "cblas_sgemm$",
                            "cblas_dgemm$", "cblas_cgemm$",
                        },
                        .allow_pub = false,
                        .forbid_pub_container = true,
                    },
                    .{
                        .path = "packages/quickmlx/src/host_libm.zig",
                        .decl = "sys",
                        .prefixes = &.{
                            "sinf",           "cosf",           "sinhf",           "coshf",
                            "expf",           "logf",           "log2f",           "log1pf",
                            "logbf",          "scalbnf",        "hypotf",          "atan2f",
                            "rintf",          "sin",            "cos",             "tan",
                            "acos",           "asin",           "atan",            "exp",
                            "log",            "pow",            "erf",             "rint",
                            "fmod",           "remainder",      "__sincosf_stret", "qs_simd_precise_rsqrt_f4",
                            "_simd_log_f4",   "_simd_log_d2",   "_simd_log2_d2",   "_simd_log10_d2",
                            "_simd_log1p_d2", "_simd_pow_d2",   "_simd_acos_d2",   "_simd_acosh_d2",
                            "_simd_asin_d2",  "_simd_asinh_d2", "_simd_atan_d2",   "_simd_atanh_d2",
                            "_simd_atan2_d2", "_simd_cosh_d2",  "_simd_expm1_d2",  "_simd_remainder_d2",
                            "_simd_sinh_d2",  "_simd_tan_d2",   "_simd_tanh_d2",   "__mulsc3",
                        },
                        .allow_pub = false,
                        .forbid_pub_container = true,
                    },
                },
            },
        },
    },
    .{
        .id = "FS-N6",
        .added_by = "fsopen-755",
        .scope = &.{""},
        .owners = &.{},
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickdevice/src/cpu_level.zig", .decl = "cpuid" },
                .name = "asm",
                .count = 1,
                .reason = "CPUID names the features of an x86-64 processor; std has no public function for it (#2449)",
                .remover = "none: reads the processor, calls nothing",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/cpu_level.zig", .decl = "readXcr0" },
                .name = "asm",
                .count = 1,
                .reason = "XGETBV says which registers the operating system saves; std has no public function for it (#2449)",
                .remover = "none: reads the processor, calls nothing",
            },
        },
        .include_tests = true,
        .rule = .{ .no_inline_asm = {} },
    },
};

test "FS-1, FS-2, FS-D: live table invariants and FS-1 red/green fixtures" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const expectCleanParse = th.expectCleanParse;
    const containsIgnoreCase = th.containsIgnoreCase;
    const findLiveRow = th.findLiveRow;
    const runFsRowFixture = th.runFsRowFixture;
    const a = std.testing.allocator;

    // 1. Live table row-id uniqueness across all rows, FS-* placement between C1 and FUS-1,
    //    and FS-1 / FS-2 / FS-D / FS-N owner/scope/allowlist hygiene invariants.
    var idx_c1: ?usize = null;
    var idx_fs1: ?usize = null;
    var idx_fs2: ?usize = null;
    var idx_fsd: ?usize = null;
    var idx_fsn: ?usize = null;
    var idx_fsn5: ?usize = null;
    var idx_fsn6: ?usize = null;
    var idx_fus1: ?usize = null;
    for (zc.table.rows, 0..) |row, i| {
        for (zc.table.rows[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, row.id, other.id));
        }
        if (std.mem.eql(u8, row.id, "C1")) idx_c1 = i;
        if (std.mem.eql(u8, row.id, "FS-1")) idx_fs1 = i;
        if (std.mem.eql(u8, row.id, "FS-2")) idx_fs2 = i;
        if (std.mem.eql(u8, row.id, "FS-D")) idx_fsd = i;
        if (std.mem.eql(u8, row.id, "FS-N")) idx_fsn = i;
        if (std.mem.eql(u8, row.id, "FS-N5")) idx_fsn5 = i;
        if (std.mem.eql(u8, row.id, "FS-N6")) idx_fsn6 = i;
        if (std.mem.eql(u8, row.id, "FUS-1")) idx_fus1 = i;
    }
    try std.testing.expect(idx_c1.? < idx_fs1.?);
    try std.testing.expect(idx_fs1.? < idx_fs2.?);
    try std.testing.expect(idx_fs2.? < idx_fsd.?);
    try std.testing.expect(idx_fsd.? < idx_fsn.?);
    try std.testing.expect(idx_fsn.? < idx_fsn5.?);
    try std.testing.expect(idx_fsn5.? < idx_fsn6.?);
    try std.testing.expect(idx_fsn6.? < idx_fus1.?);

    const fs1_live = findLiveRow("FS-1") orelse return error.MissingFs1Row;
    const fs2_live = findLiveRow("FS-2") orelse return error.MissingFs2Row;
    const fsd_live = findLiveRow("FS-D") orelse return error.MissingFsDRow;
    const fsn_live = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    const fsn5_live = findLiveRow("FS-N5") orelse return error.MissingFsN5Row;
    const fsn6_live = findLiveRow("FS-N6") orelse return error.MissingFsN6Row;

    var temp_follow_up_count: usize = 0;
    for ([_]zc.Row{ fs1_live, fs2_live, fsd_live, fsn_live }) |row| {
        try std.testing.expectEqual(@as(usize, 1), row.owners.len);
        try std.testing.expectEqualStrings("packages/fsopen/src/fsopen.zig", row.owners[0].path);
        try std.testing.expect(row.owners[0].decl == null);
        try std.testing.expect(!row.include_tests);
        try std.testing.expectEqualDeep(@as([]const []const u8, &.{""}), row.scope);
        for (row.allow) |al| {
            try std.testing.expect(al.name != null and al.name.?.len > 0);
            try std.testing.expect(al.count >= 1);
            // Temporary PR 1 migration reason must never appear in FS-* rows.
            try std.testing.expect(!containsIgnoreCase(al.reason, "routed in pr 2"));
            try std.testing.expect(!containsIgnoreCase(al.remover, "routed in pr 2"));
            if (std.mem.eql(u8, al.reason, "routed in a follow-up")) {
                temp_follow_up_count += 1;
                // Every temporary follow-up entry must name its tracking issue (`#NNN`).
                try std.testing.expect(std.mem.indexOfScalar(u8, al.remover, '#') != null);
            } else {
                // Non-temporary entries must be permanent (`none: ...`) and cannot smuggle follow-ups.
                try std.testing.expect(std.mem.startsWith(u8, al.remover, "none:"));
                try std.testing.expect(!containsIgnoreCase(al.reason, "follow-up"));
                try std.testing.expect(!containsIgnoreCase(al.remover, "follow-up"));
            }
        }
    }
    // Shrink-only exact pin on temporary `"routed in a follow-up"` entries across FS-1/FS-2/FS-D/FS-N:
    // all 6 #369 writer entries (#1815) and all 6 #909 FS-N raw path-op entries are now routed through fsopen.
    try std.testing.expectEqual(@as(usize, 0), temp_follow_up_count);

    // FS-N5 whole-repo extern gate invariants (25 allow rows, 0 follow-up rows, 6 owner rows:
    // scattered libm allow rows consolidated into single host_libm.zig owner row, #1484;
    // +1 Darwin pthread_set_qos_class_self_np for #1477 QOS_CLASS_UTILITY pre-warm worker;
    // +4 Darwin pthread QoS override externs in PipelineCache for single-flight bg->fg promotion;
    // mlx_oracle_{primitive,plan} are the entry points of the mx.compile grouping test, #1351;
    // +1 qs_gpu_test_before_each, the hook of the GPU test runner;
    // +5 usleep and pthread externs: the residency tests are three files and a shared fake backend, #1644;
    // +3 process group and terminal calls of program.zig, #2028;
    // +4 macOS questions about other processes in running.zig, #2386).
    try std.testing.expectEqual(@as(usize, 1), fsn5_live.scope.len);
    try std.testing.expectEqualStrings("", fsn5_live.scope[0]);
    try std.testing.expect(!fsn5_live.include_tests);
    try std.testing.expectEqual(@as(usize, 6), fsn5_live.rule.extern_gate.owner_rows.len);
    try std.testing.expectEqual(@as(usize, 53), fsn5_live.allow.len);
    var fsn5_follow_up_count: usize = 0;
    for (fsn5_live.allow) |al| {
        try std.testing.expect(al.name != null and al.name.?.len > 0);
        try std.testing.expect(al.count >= 1);
        if (std.mem.eql(u8, al.reason, "routed in a follow-up")) {
            fsn5_follow_up_count += 1;
            try std.testing.expect(std.mem.indexOfScalar(u8, al.remover, '#') != null);
        } else {
            try std.testing.expect(std.mem.startsWith(u8, al.remover, "none:"));
            try std.testing.expect(!containsIgnoreCase(al.reason, "follow-up"));
            try std.testing.expect(!containsIgnoreCase(al.remover, "follow-up"));
        }
    }
    try std.testing.expectEqual(@as(usize, 0), fsn5_follow_up_count);

    // FS-N6 whole-repo inline asm gate invariants (include_tests = true, 0 owners, 2 allow rows:
    // cpu_level.zig reads CPUID and XCR0, #2449).
    try std.testing.expectEqual(@as(usize, 1), fsn6_live.scope.len);
    try std.testing.expectEqualStrings("", fsn6_live.scope[0]);
    try std.testing.expect(fsn6_live.include_tests);
    try std.testing.expectEqual(@as(usize, 0), fsn6_live.owners.len);
    try std.testing.expectEqual(@as(usize, 2), fsn6_live.allow.len);

    // store.zig and license.zig must carry zero raw FS-1 / FS-2 / FS-N / FS-N5 allow entries.
    for ([_]zc.Row{ fs1_live, fs2_live, fsn_live, fsn5_live }) |row| {
        for (row.allow) |al| {
            try std.testing.expect(!std.mem.eql(u8, al.site.path, "packages/quickpack/src/store.zig"));
            try std.testing.expect(!std.mem.eql(u8, al.site.path, "packages/quickpack/src/license.zig"));
        }
    }

    // 2. FS-1 red fixtures: raw FS primitives caught in the core and in another package.
    var fs1 = fs1_live;
    fs1.allow = &.{};

    const bad_fs1_cases = [_][]const u8{
        "pub fn f(d: anytype) void { _ = d.openat(0, \"a\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.openatZ(0, \"a\", 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.openZ(\"a\", 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.fopen(\"a\", \"r\"); }\n",
        "pub fn f(d: anytype) void { _ = d.openFileAbsolute(\"/tmp/a\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.openDirAbsolute(\"/tmp\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.readFile(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.readFileAlloc(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.readFileAllocOptions(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.statFile(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.writeFile(\"a\", \"b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.createFile(\"a\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.createFileAbsolute(\"/tmp/a\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.createDirPath(\"a/b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.createDirPathOpen(\"a/b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.makePath(\"a/b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.deleteTree(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.createDir(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.deleteFile(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.deleteDir(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.dlopen(\"a.so\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.mmap(null, 4096, 1, 1, 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.opendir(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.fdopendir(0); }\n",
        "pub fn f(d: anytype) void { _ = d.readdir(d); }\n",
        "pub fn f(d: anytype) void { _ = d.mkdirat(0, \"a\", 0o755); }\n",
        "pub fn f(d: anytype) void { _ = d.unlinkat(0, \"a\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.fstatat(0, \"a\", null, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.lstat(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.statx(0, \"a\", 0, 0, null); }\n",
        "pub fn f(d: anytype) void { _ = d.access(\"a\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.faccessat(0, \"a\", 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.readlink(\"a\", null, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.readlinkat(0, \"a\", null, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.realpath(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.realpathAlloc(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.realPath(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.realPathFile(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.realPathFileAlloc(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.rename(\"a\", \"b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.renameat(0, \"a\", 0, \"b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.renameat2(0, \"a\", 0, \"b\", 0); }\n",
        "pub fn f(d: anytype) void { _ = @field(d, \"openatZ\"); }\n",
        "pub fn f(d: anytype) void { _ = d.@\"openat\"; }\n",
    };

    for ([_][]const u8{ "packages/quicksilver-core/rogue.zig", "packages/quickpack/src/rogue.zig" }) |tpath| {
        for (bad_fs1_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runFsRowFixture(a, fs1, tpath, src);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("FS-1", r.findings.items[0].row_id);
        }
    }

    // 3. FS-1 green fixtures: sole owner, test blocks, and safe colliding APIs pass with 0 findings.
    {
        for (bad_fs1_cases) |src| {
            var r_own = try runFsRowFixture(a, fs1, "packages/fsopen/src/fsopen.zig", src);
            defer r_own.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
        }

        const safe_src =
            \\const fsopen = @import("fsopen");
            \\pub fn ok(store_dir: anytype, GgufFile: anytype, ast: anytype, ent: anytype) void {
            \\    _ = fsopen.openFile(a, fsopen.CWD, "x", .{ .source = .project, .max_bytes = 10 });
            \\    _ = fsopen.openDir(a, fsopen.CWD, "d", .{ .source = .walk, .max_bytes = 0 });
            \\    _ = fsopen.iterate(a, 0);
            \\    _ = store_dir.iterate();
            \\    _ = GgufFile.open(a, "m.gguf");
            \\    _ = ast.walk(a, null, null, void);
            \\    _ = ent.stat.mode;
            \\}
            \\test "in test skipped" {
            \\    _ = std.posix.openatZ(0, "a", .{}, 0);
            \\}
            \\
        ;
        try expectCleanParse(a, safe_src);
        var r_safe = try runFsRowFixture(a, fs1, "src/safe.zig", safe_src);
        defer r_safe.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_safe.findings.items.len);
    }
}

test "FS-2 receiver_aware_calls: catches colliding raw openFile/openDir; allows safe APIs" {
    const std = @import("std");
    const th = @import("../tests.zig");
    const expectSingleFinding = th.expectSingleFinding;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const runFsRowFixture = th.runFsRowFixture;
    const a = std.testing.allocator;
    var fs2 = findLiveRow("FS-2") orelse return error.MissingFs2Row;
    fs2.allow = &.{};

    const Case = struct {
        src: []const u8,
        line: u32,
        col: u32,
        decl: []const u8,
    };

    const bad_cases = [_]Case{
        // Non-fsopen .openFile / .openDir calls and non-call function values
        .{ .src = "pub fn f(dir: anytype) void {\n    _ = dir.openFile(\"a\", .{});\n}\n", .line = 2, .col = 13, .decl = "f" },
        .{ .src = "pub fn f(dir: anytype) void {\n    _ = dir.openDir(\"a\", .{});\n}\n", .line = 2, .col = 13, .decl = "f" },
        .{ .src = "pub fn f(dir: anytype) void {\n    const g = dir.openFile;\n    _ = g;\n}\n", .line = 2, .col = 19, .decl = "f" },
        .{ .src = "pub fn f(dir: anytype) void {\n    _ = @field(dir, \"openFile\")(\"a\", .{});\n}\n", .line = 2, .col = 21, .decl = "f" },
        // Bare openFile / openDir calls
        .{ .src = "pub fn f() void {\n    _ = openFile(\"a\");\n}\n", .line = 2, .col = 9, .decl = "f" },
        .{ .src = "pub fn f() void {\n    _ = openDir(\"a\");\n}\n", .line = 2, .col = 9, .decl = "f" },
        // Shadowed @import("fsopen") alias fails closed
        .{
            .src =
            \\const fsopen = @import("fsopen");
            \\pub fn f(fsopen: anytype) void {
            \\    _ = fsopen.openFile("a", .{});
            \\}
            \\
            ,
            .line = 3,
            .col = 16,
            .decl = "f",
        },
    };

    for (bad_cases) |c| {
        try expectCleanParse(a, c.src);
        var r = try runFsRowFixture(a, fs2, "src/bad_fs2.zig", c.src);
        defer r.deinit(a);
        try expectSingleFinding(&r, "FS-2", c.line, c.col, c.decl);
    }

    // Green controls: fsopen + aliased fsopen + direct import + safe colliding APIs + test block + owner.
    const clean_src =
        \\const std = @import("std");
        \\const fsopen = @import("fsopen");
        \\const fs = @import("fsopen");
        \\pub fn ok(a: anytype, store_dir: anytype, GgufFile: anytype, ast: anytype, ent: anytype) void {
        \\    _ = fsopen.openFile(a, fsopen.CWD, "x", .{ .source = .project, .max_bytes = 10 });
        \\    _ = fsopen.openDir(a, fsopen.CWD, "d", .{ .source = .walk, .max_bytes = 0 });
        \\    _ = fsopen.iterate(a, 0);
        \\    _ = fs.openFile(a, fs.CWD, "y", .{ .source = .field, .max_bytes = 10 });
        \\    _ = fs.openDir(a, fs.CWD, "e", .{ .source = .project, .max_bytes = 0 });
        \\    _ = @import("fsopen").openFile(a, 0, "z", .{ .source = .project, .max_bytes = 10 });
        \\    _ = store_dir.iterate();
        \\    _ = GgufFile.open(a, "model.gguf");
        \\    _ = ast.walk(a, null, null, void);
        \\    _ = ent.stat.mode;
        \\    _ = .{ .source = .walk };
        \\}
        \\test "raw calls inside test skipped" {
        \\    _ = std.Io.Dir.cwd().openFile(std.testing.io, "a", .{});
        \\    _ = std.posix.open;
        \\    _ = std.posix.system.open("a", .{}, 0);
        \\}
        \\
    ;
    try expectCleanParse(a, clean_src);
    var r_ok = try runFsRowFixture(a, fs2, "src/clean_fs2.zig", clean_src);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

    // Sole owner packages/fsopen/src/fsopen.zig passes even with raw calls.
    for (bad_cases) |c| {
        var r_own = try runFsRowFixture(a, fs2, "packages/fsopen/src/fsopen.zig", c.src);
        defer r_own.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
    }
}

test "FS-N std_path_gate: deny-by-default std paths, N1-N3, B1/B2, O2, and rev 2.3 owned env/loader" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const expectSingleFinding = th.expectSingleFinding;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const runFsRowFixture = th.runFsRowFixture;
    const a = std.testing.allocator;
    const fsn_live = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    const env1a_live = findLiveRow("ENV-1a") orelse return error.MissingEnv1aRow;
    const env1b_live = findLiveRow("ENV-1b") orelse return error.MissingEnv1bRow;
    const plg_dlopen_live = findLiveRow("PLG-DLOPEN") orelse return error.MissingPlgDlopenRow;

    var fsn = fsn_live;
    fsn.allow = &.{};

    // 1. Red fixtures: every previously MISSED alias/root/unlisted form (#755 map §3a/§4) + B1.
    const bad_fsn_cases = [_][]const u8{
        // Direct denied paths (map 3a#1, syscalls, 16c unlisted libc path ops)
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.open(\"a\", 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.os.linux.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.system.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.stat(\"a\", null); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.stat(\"a\", null); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.system.creat(\"a\", 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.Io.Dir.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.fs.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.os.linux.syscall3(.openat, 0, 0, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.os.linux.syscall5(.renameat2, 0, 0, 0, 0, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.chmod(\"a\", 0o700); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.chdir(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.mkdir(\"a\", 0o700); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.unlink(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.rmdir(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.symlink(\"a\", \"b\"); }\n",
        // N1: root alias (3), pub/var/shadowed root alias (3b), inline @import("std") (13), local std, bare std value
        "const s = @import(\"std\");\npub fn f() void { _ = s.posix.open(\"a\", .{}, 0); }\n",
        "pub const std = @import(\"std\");\npub fn f() void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "var std = @import(\"std\");\npub fn f() void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "const std = @import(\"std\");\npub fn f(std: anytype) void { _ = std; }\n",
        "pub fn f(std: anytype) void { _ = std; }\n",
        "pub fn f(std: anytype) void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "const std = @import(\"std\");\npub fn f(opt: ?u8) void { if (opt) |std| { _ = std; } }\n",
        "pub fn f(opt: ?u8) void { if (opt) |std| { _ = std; } }\n",
        "pub fn f(opt: ?u8) void { if (opt) |std| { _ = std.mem.eql(u8, \"a\", \"b\"); } }\n",
        "const std = @import(\"other.zig\");\npub fn f() void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "pub fn f() void { const std = @import(\"std\"); _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @import(\"std\").posix.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { const s = std; _ = s; }\n",
        "const std = @import(\"std\");\npub fn f(g: anytype) void { g(std); }\n",
        // N2/N3: local alias (2), multi-hop (4), alias-of-alias (4b), ambiguous (5), struct-const (6)
        "const std = @import(\"std\");\nconst p = std.posix;\npub fn f() void { _ = p.open; }\n",
        "const std = @import(\"std\");\nconst os = std.os;\nconst l = os.linux;\npub fn f() void { _ = l.stat; }\n",
        "const std = @import(\"std\");\nconst a = std.posix;\nconst b = a;\npub fn f() void { _ = b.open; }\n",
        "const std = @import(\"std\");\npub fn f1() void { const p = std.posix; _ = p.open; }\npub fn f2() void { const p = std.posix; _ = p.open; }\n",
        "const std = @import(\"std\");\nconst NS = struct { const p = std.posix; };\npub fn f() void { _ = NS.p.open; }\n",
        // @field literal on std (9)
        "const std = @import(\"std\");\npub fn f() void { _ = @field(std, \"posix\").open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @field(std.posix, \"open\")(\"a\", .{}, 0); }\n",
        // Function returning namespace (10), cross-file pub alias/re-export (11, 11c, 12)
        "const std = @import(\"std\");\nfn ns() type { return std.posix; }\npub fn f() void { _ = ns().open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub const p = std.posix;\n",
        "const std = @import(\"std\");\npub const sys = std.posix.system;\n",
        // switch / if gated alias (14, 14b), comptime var alias (21)
        "const std = @import(\"std\");\npub fn f(tag: u8) void { const sys = switch (tag) { 0 => std.os.linux, else => std.c }; _ = sys; }\n",
        "const std = @import(\"std\");\npub fn f(cond: bool) void { const sys = if (cond) std.posix else std.c; _ = sys; }\n",
        "const std = @import(\"std\");\npub fn f() void { comptime var p = std.posix; _ = p.open; }\n",
        // B1: deny-by-default std root & mixed-root members
        "const std = @import(\"std\");\nconst Io = std.Io;\npub fn f() void { _ = Io.Dir.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.process.setCurrentPath(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.Io.Threaded.global_single_threaded.io(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @typeInfo(std.Io); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @FieldType(std.Io, \"vtable\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @TypeOf(std.posix); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.newRoot.x(); }\n",
        "const std = @import(\"std\");\npub fn f(b: *std.crypto.Certificate.Bundle) void { _ = b; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.crypto.Certificate.Bundle.addCertsFromFilePathAbsolute; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.testing.tmpDir(.{}); }\n",
        "const std = @import(\"std\");\npub fn f(t: *std.testing.TmpDir) void { _ = t; }\n",
        // @hasDecl on denied std member
        "const std = @import(\"std\");\npub const has_open = @hasDecl(std.posix, \"open\");\n",
        // N2: every value position rejected for member, member_prefix, and type entries
        "const std = @import(\"std\");\nconst c_close = std.c.close;\npub fn f() void { _ = c_close; }\n",
        "const std = @import(\"std\");\npub fn f() @TypeOf(std.c.close) { return std.c.close; }\n",
        "const std = @import(\"std\");\npub fn f(g: anytype) void { g(std.c.close); }\n",
        "const std = @import(\"std\");\npub fn f(cond: bool) void { _ = if (cond) std.c.close else std.c.read; }\n",
        "const std = @import(\"std\");\npub fn f(k: u8) void { _ = switch (k) { 0 => std.c.close, else => std.c.read }; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @TypeOf(std.c.close); }\n",
        "const std = @import(\"std\");\nconst lock = std.c.pthread_mutex_lock;\npub fn f() void { _ = lock; }\n",
        "const std = @import(\"std\");\nconst IoPtr = *std.Io;\npub fn f() void { _ = IoPtr; }\n",
        "const std = @import(\"std\");\nconst IoErr = anyerror!std.Io;\npub fn f() void { _ = IoErr; }\n",
        // Denied path as struct-init field value and array-init element value
        "const std = @import(\"std\");\npub fn f() void { _ = .{ .f = std.c.mkdir }; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = .{ std.c.mkdir }; }\n",
        // Denied type in annotation and struct-init without an allow_type row
        "const std = @import(\"std\");\npub fn f(d: std.Io.Dir) void { _ = d; }\n",
        "const std = @import(\"std\");\npub fn f() void { const x: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } }; _ = x; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.Io.net.IpAddress{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } }; }\n",
    };

    for (bad_fsn_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/bad_fsn.zig", src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 2. O2: `usingnamespace std.posix;` fails closed through ZC-PARSE on Zig 0.17.1.
    {
        const using_src = "const std = @import(\"std\");\nusingnamespace std.posix;\n";
        var r = try runFsRowFixture(a, fsn, "src/bad_using.zig", using_src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-PARSE"));
    }

    // 3. Non-literal `@field(std.posix, dyn)` fails closed under FS-N even with ZC-COMPUTED allowlisted.
    {
        const dyn_field_src =
            \\const std = @import("std");
            \\pub fn f(comptime nm: []const u8) void {
            \\    _ = @field(std.posix, nm)("a", .{}, 0);
            \\}
            \\
        ;
        try expectCleanParse(a, dyn_field_src);
        const comp_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/bad_fsn.zig", .decl = "f" },
            .name = "@field",
            .count = 1,
            .reason = "test computed allow",
            .remover = "none: test",
        }};
        const single = [_]zc.Row{fsn};
        var st = try zc.rules.RunState.init(a, &single, &comp_allow);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/fsopen/src/fsopen.zig", "pub const CWD = 0;\n", &single, &comp_allow, &st, &r);
        try zc.rules.checkBytes(a, "src/bad_fsn.zig", dyn_field_src, &single, &comp_allow, &st, &r);
        try st.finalize(a, &single, &comp_allow, &r);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 4. B2: rowed denied paths cannot escape as values; callee-only vs allow_type=true; struct-init + annotation.
    {
        const b2_allows = [_]zc.Allow{
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "mk" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "passArg" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "atCall" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "retRowed" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "structFieldVal" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "arrayElemVal" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "dirParamNoType" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = false,
                .reason = "test callee-only row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "ipBind" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test type row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "typedStructFieldVal" },
                .name = "std.Io.net.IpAddress",
                .count = 2,
                .allow_type = true,
                .reason = "test typed struct-init field value must stay value, not type_pos",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "typedArrayElemVal" },
                .name = "std.c.mkdir",
                .count = 1,
                .allow_type = true,
                .reason = "test typed array-init element value must stay value, not type_pos",
                .remover = "none: test",
            },
        };
        var fsn_b2 = fsn_live;
        fsn_b2.allow = &b2_allows;

        const b2_bad_cases = [_][]const u8{
            "const std = @import(\"std\");\npub const mk = std.c.mkdir;\n",
            "const std = @import(\"std\");\npub fn passArg(g: anytype) void { g(std.c.mkdir); }\n",
            "const std = @import(\"std\");\npub fn atCall() void { _ = @call(.auto, std.c.mkdir, .{ \"a\", 0o700 }); }\n",
            "const std = @import(\"std\");\npub fn retRowed() @TypeOf(std.c.mkdir) { return std.c.mkdir; }\n",
            "const std = @import(\"std\");\npub fn structFieldVal() void { _ = .{ .f = std.c.mkdir }; }\n",
            "const std = @import(\"std\");\npub fn arrayElemVal() void { _ = .{ std.c.mkdir }; }\n",
            "const std = @import(\"std\");\npub fn dirParamNoType(d: std.Io.Dir) void { _ = d; }\n",
            "const std = @import(\"std\");\npub const ipBind = std.Io.net.IpAddress;\n",
            "const std = @import(\"std\");\npub fn typedStructFieldVal() void { _ = std.Io.net.IpAddress{ .ip4 = std.Io.net.IpAddress }; }\n",
            "const std = @import(\"std\");\npub fn typedArrayElemVal() void { _ = [_]u32{ std.c.mkdir }; }\n",
        };
        for (b2_bad_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runFsRowFixture(a, fsn_b2, "src/b2_test.zig", src);
            defer r.deinit(a);
            try std.testing.expect(hasFindingId(&r, "FS-N"));
        }

        // Nameless FS-N allow rows must never absorb N1, N2, or N3 findings (and fail ZC-STALE).
        {
            const nameless = [_]zc.Allow{.{
                .site = .{ .path = "src/nameless.zig", .decl = "bad" },
                .name = null,
                .count = 1,
                .reason = "synthetic nameless row",
                .remover = "none: test",
            }};
            var fsn_nl = fsn_live;
            fsn_nl.allow = &nameless;
            for ([_][]const u8{
                "const std = @import(\"std\");\npub fn bad() void { const s = std; _ = s; }\n",
                "const std = @import(\"std\");\npub fn bad() void { const f = std.c.close; _ = f; }\n",
                "const std = @import(\"std\");\npub fn bad() void { _ = std.c.chmod(\"a\", 0o700); }\n",
            }) |src| {
                try expectCleanParse(a, src);
                var r = try runFsRowFixture(a, fsn_nl, "src/nameless.zig", src);
                defer r.deinit(a);
                try std.testing.expect(hasFindingId(&r, "FS-N"));
                try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
            }
        }

        // Green with matching callee row + matching allow_type=true rows (both annotation and struct-init).
        const b2_ok_allows = [_]zc.Allow{
            .{
                .site = .{ .path = "src/b2_ok.zig", .decl = "okCall" },
                .name = "std.c.chmod",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_ok.zig", .decl = "okTypeAnnot" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test type row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_ok.zig", .decl = "okStructInit" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test struct-init type row",
                .remover = "none: test",
            },
        };
        var fsn_ok = fsn_live;
        fsn_ok.allow = &b2_ok_allows;
        const b2_ok_src =
            \\const std = @import("std");
            \\pub fn okCall() void { _ = std.c.chmod("a", 0o700); }
            \\pub fn okTypeAnnot() void {
            \\    const addr: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } };
            \\    _ = addr;
            \\}
            \\pub fn okStructInit() void {
            \\    const addr = std.Io.net.IpAddress{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } };
            \\    _ = addr;
            \\}
            \\
        ;
        try expectCleanParse(a, b2_ok_src);
        var r_ok = try runFsRowFixture(a, fsn_ok, "src/b2_ok.zig", b2_ok_src);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
    }

    // 5. Rev 2.3 owned env & PLG-DLOPEN fixtures (red + green, no double-count, no ZC-STALE).
    {
        var env1a_clean = env1a_live;
        env1a_clean.allow = &.{};
        var env1b_clean = env1b_live;
        env1b_clean.allow = &.{};
        var plg_clean = plg_dlopen_live;
        plg_clean.allow = &.{};
        const combo = [_]zc.Row{ env1a_clean, env1b_clean, fsn, plg_clean };

        const runCombo = struct {
            fn call(alloc: std.mem.Allocator, test_rows: []const zc.Row, target_path: []const u8, src: []const u8) !zc.Report {
                var st = try zc.rules.RunState.init(alloc, test_rows, th.NO_ALLOW);
                defer st.deinit(alloc);
                var r: zc.Report = .{};
                errdefer r.deinit(alloc);
                var seen: std.StringHashMapUnmanaged(void) = .empty;
                defer seen.deinit(alloc);
                try seen.put(alloc, target_path, {});
                for (test_rows) |row| {
                    for (row.owners) |own| {
                        if (seen.contains(own.path)) continue;
                        try seen.put(alloc, own.path, {});
                        try zc.rules.checkBytes(alloc, own.path, "pub const STUB = 0;\n", test_rows, th.NO_ALLOW, &st, &r);
                    }
                }
                try zc.rules.checkBytes(alloc, target_path, src, test_rows, th.NO_ALLOW, &st, &r);
                try st.finalize(alloc, test_rows, th.NO_ALLOW, &r);
                return r;
            }
        }.call;

        // Unknown std.process env member -> FS-N
        {
            const src = "const std = @import(\"std\");\npub fn f() void { _ = std.process.getEnvFoo(); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/rogue.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "FS-N", 2, 35, "f");
        }
        // std.c.getenv outside ENV-1a owners -> single ENV-1a finding (no double-count)
        {
            const src = "const std = @import(\"std\");\npub fn f() void { _ = std.c." ++ "get" ++ "env" ++ "(\"X\"); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/rogue.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "ENV-1a", 2, 29, "f");
        }
        // const E = std.process.Environ; (binding rejected even inside ENV-1b owner) -> FS-N
        {
            const src = "const std = @import(\"std\");\nconst E = std.process.Environ;\npub fn f() void { _ = E; }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "packages/quickpack/src/main.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "FS-N", 2, 23, "E");
        }
        // std.testing.environ in a *tests.zig helper outside a test block -> ENV-1a
        {
            const src = "const std = @import(\"std\");\nfn helper() void { _ = std.testing." ++ "env" ++ "iron" ++ "; }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/foo_tests.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "ENV-1a", 2, 36, "helper");
        }
        // std.DynLib.open outside PLG-DLOPEN owners -> PLG-DLOPEN
        {
            const src = "const std = @import(\"std\");\npub fn f() void { _ = std.DynLib.open(\"x\"); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/rogue.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "PLG-DLOPEN", 2, 27, "f");
        }
        // Green: std.process.getEnvVarOwned at a site with an ENV-1a allow row named getEnvVarOwned -> 0 findings & 0 ZC-STALE
        {
            const env_allow = [_]zc.Allow{.{
                .site = .{ .path = "src/allow_env.zig", .decl = "f" },
                .name = "getEnvVarOwned",
                .count = 1,
                .reason = "test rev 2.3 owned allow row",
                .remover = "none: test",
            }};
            var env1a_with_allow = env1a_live;
            env1a_with_allow.allow = &env_allow;
            const combo_allow = [_]zc.Row{ env1a_with_allow, env1b_clean, fsn, plg_clean };
            const src = "const std = @import(\"std\");\npub fn f(alloc: std.mem.Allocator) ![]u8 { return std.process.getEnvVarOwned(alloc, \"X\"); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo_allow, "src/allow_env.zig", src);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
        }
        // Green: ENV-1a / ENV-1b / PLG-DLOPEN owners pass with 0 findings.
        {
            var r1 = try runCombo(a, &combo, "packages/qsenv/src/qsenv.zig", "const std = @import(\"std\");\npub fn f() void { _ = std.c." ++ "get" ++ "env" ++ "(\"X\"); }\n");
            defer r1.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r1.findings.items.len);

            var r2 = try runCombo(a, &combo, "packages/quickpack/src/main.zig", "const std = @import(\"std\");\npub fn f(m: *std.process.Environ.Map, alloc: std.mem.Allocator) void { _ = m; _ = std.process.Environ.Map.init(alloc); }\n");
            defer r2.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r2.findings.items.len);

            var r3 = try runCombo(a, &combo, "packages/fsopen/src/plugin_boundary.zig", "const std = @import(\"std\");\npub fn f() void { _ = std.c.dlopen(\"a\", .{}); }\n");
            defer r3.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r3.findings.items.len);
        }
    }

    // 6. Green fixtures for every ALLOWED_STD_PATHS kind + @hasDecl + owner + test block.
    {
        const green_src =
            \\const std = @import("std");
            \\const mem = std.mem;
            \\pub const has_sigaction = @hasDecl(std.posix, "sigaction");
            \\pub fn ok(io: std.Io, opt_io: ?*const std.Io, fd: std.posix.fd_t, m: anytype) !std.Io {
            \\    _ = opt_io;
            \\    _ = mem.eql(u8, "a", "b");
            \\    _ = std.testing.expectEqual(@as(u8, 1), 1);
            \\    _ = std.fs.path.basename("a/b");
            \\    _ = std.posix.O{};
            \\    var t: std.process.Child.Term = undefined;
            \\    _ = t;
            \\    _ = std.c.close(fd);
            \\    _ = std.c.pthread_mutex_lock(m);
            \\    return io;
            \\}
            \\test "in test block skipped" {
            \\    const p = std.posix;
            \\    _ = p.open;
            \\    _ = std.Io.Dir.cwd();
            \\    _ = std.testing.tmpDir(.{});
            \\}
            \\
        ;
        try expectCleanParse(a, green_src);
        var r_green = try runFsRowFixture(a, fsn, "src/green_fsn.zig", green_src);
        defer r_green.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_green.findings.items.len);

        // Sole owner packages/fsopen/src/fsopen.zig passes raw std paths.
        const owner_src =
            \\const std = @import("std");
            \\const p = std.posix;
            \\pub fn raw() void {
            \\    _ = p.open("a", .{}, 0);
            \\    _ = std.Io.Dir.cwd();
            \\}
            \\
        ;
        var r_own = try runFsRowFixture(a, fsn, "packages/fsopen/src/fsopen.zig", owner_src);
        defer r_own.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
    }
}

test "FS-N N4: catches @TypeOf base/init/return and .vtable.dir*/file* escapes; allows non-FS vtable and rowed @TypeOf" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const runFsRowFixture = th.runFsRowFixture;
    const a = std.testing.allocator;
    const fsn_live = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    var fsn = fsn_live;
    fsn.allow = &.{};

    // 1. N4a red fixtures: @TypeOf as member-access base, @field base, decl initializer, or return (map 3a#8b).
    const bad_typeof_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @TypeOf(io).Dir.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = (@TypeOf(io)).Dir; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @field(@TypeOf(io), \"Dir\"); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { const T = @TypeOf(io); _ = T; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { comptime var T = @TypeOf(io); _ = T; }\n",
        "const std = @import(\"std\");\npub fn ty(io: std.Io) type { return @TypeOf(io); }\n",
    };
    for (bad_typeof_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/bad_n4.zig", src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 2. N4b red fixtures: <x>.vtable.dir[A-Z] and <x>.vtable.file[A-Z] + @field variants (map 3a#19).
    const bad_vtable_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io, d: anytype) void { _ = io.vtable.dirOpenFile(io.userdata, d, \"a\", .{}); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.dirSymLink; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.fileStat; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.fileOpen; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @field(io.vtable, \"dirOpenFile\"); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @field(@field(io, \"vtable\"), \"fileReadPositional\"); }\n",
    };
    for (bad_vtable_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/bad_n4.zig", src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 3. Non-literal @field on .vtable fails closed under FS-N even with ZC-COMPUTED allowlisted.
    {
        const dyn_vt_src =
            \\const std = @import("std");
            \\pub fn f(io: std.Io, comptime nm: []const u8) void {
            \\    _ = @field(io.vtable, nm);
            \\}
            \\
        ;
        try expectCleanParse(a, dyn_vt_src);
        const comp_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/bad_n4.zig", .decl = "f" },
            .name = "@field",
            .count = 1,
            .reason = "test computed allow",
            .remover = "none: test",
        }};
        const single = [_]zc.Row{fsn};
        var st = try zc.rules.RunState.init(a, &single, &comp_allow);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/fsopen/src/fsopen.zig", "pub const CWD = 0;\n", &single, &comp_allow, &st, &r);
        try zc.rules.checkBytes(a, "src/bad_n4.zig", dyn_vt_src, &single, &comp_allow, &st, &r);
        try st.finalize(a, &single, &comp_allow, &r);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 4. Nameless FS-N row cannot absorb N4 findings; counted @TypeOf row allows decl init and enforces ZC-STALE.
    {
        const nameless = [_]zc.Allow{.{
            .site = .{ .path = "src/n4_nl.zig", .decl = "f" },
            .name = null,
            .count = 1,
            .reason = "synthetic nameless",
            .remover = "none: test",
        }};
        var fsn_nl = fsn_live;
        fsn_nl.allow = &nameless;
        for ([_][]const u8{
            "const std = @import(\"std\");\npub fn f(io: std.Io) void { const T = @TypeOf(io); _ = T; }\n",
            "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.dirOpenFile; }\n",
        }) |src| {
            try expectCleanParse(a, src);
            var r = try runFsRowFixture(a, fsn_nl, "src/n4_nl.zig", src);
            defer r.deinit(a);
            try std.testing.expect(hasFindingId(&r, "FS-N"));
            try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
        }

        const typeof_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/n4_ok.zig", .decl = "f" },
            .name = "@TypeOf",
            .count = 1,
            .reason = "test @TypeOf allow",
            .remover = "none: test",
        }};
        var fsn_ok = fsn_live;
        fsn_ok.allow = &typeof_allow;
        const ok_rowed = "pub fn f(val: anytype) void { const T = @TypeOf(val); _ = T; }\n";
        try expectCleanParse(a, ok_rowed);
        var r_ok = try runFsRowFixture(a, fsn_ok, "src/n4_ok.zig", ok_rowed);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
    }

    // 5. Green controls: non-base/init @TypeOf, non-FS vtable members (incl. lowercase dir*/file*), owner, test block.
    {
        const green_src =
            \\const std = @import("std");
            \\pub fn ok(x: anytype, be: anytype, comptime cb: fn (@TypeOf(x)) void) void {
            \\    cb(x);
            \\    if (@TypeOf(x) == bool) {}
            \\    _ = @typeInfo(@TypeOf(x));
            \\    var copy: @TypeOf(x) = x;
            \\    _ = copy;
            \\    _ = be.vtable.alloc;
            \\    _ = be.vtable.destroy;
            \\    _ = be.vtable.direction;
            \\    _ = be.vtable.filename;
            \\    _ = be.vtable.dir;
            \\    _ = be.vtable.file;
            \\}
            \\test "N4 skipped inside test block" {
            \\    const io = std.testing.io;
            \\    const T = @TypeOf(io);
            \\    _ = T;
            \\    _ = io.vtable.dirOpenFile;
            \\}
            \\
        ;
        try expectCleanParse(a, green_src);
        var r_green = try runFsRowFixture(a, fsn, "src/green_n4.zig", green_src);
        defer r_green.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_green.findings.items.len);

        const owner_src =
            \\const std = @import("std");
            \\pub fn raw(io: std.Io) void {
            \\    const T = @TypeOf(io);
            \\    _ = T;
            \\    _ = @TypeOf(io).Dir;
            \\    _ = io.vtable.dirOpenFile;
            \\}
            \\
        ;
        var r_own = try runFsRowFixture(a, fsn, "packages/fsopen/src/fsopen.zig", owner_src);
        defer r_own.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
    }
}

test "FS-D literal_arg: enforces literal Policy, catches escapes/aliases/@field, audits typed/entry/home_config/output with ZC-STALE" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const expectSingleFinding = th.expectSingleFinding;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const runFsRowFixture = th.runFsRowFixture;
    const a = std.testing.allocator;
    const fsd_live = findLiveRow("FS-D") orelse return error.MissingFsDRow;

    // Verify all 8 Policy-taking callees and audited link-following callees on the live FS-D row.
    const live_spec = switch (fsd_live.rule) {
        .literal_arg => |s| s,
        else => return error.UnexpectedRuleKind,
    };
    try std.testing.expectEqual(@as(usize, 15), live_spec.callees.len);
    try std.testing.expectEqual(@as(usize, 1), live_spec.audited_callees.len);
    try std.testing.expectEqualStrings("statFollow", live_spec.audited_callees[0]);

    var fsd = fsd_live;
    fsd.allow = &.{};

    // 1. Green: all 8 callees with .project/.field/.walk, expression .max_bytes, both `.{ ... }`
    //    and `fsopen.Policy{ ... }`, aliased `@import("fsopen")`, direct `@import("fsopen").openFile`,
    //    and non-policy fsopen members (`CWD`, `Error`, `iterate`, `isSafePathComponent`).
    {
        const ok_src =
            \\const fsopen = @import("fsopen");
            \\const fs = @import("fsopen");
            \\pub const isSafe = fsopen.isSafePathComponent;
            \\pub fn okAll(a: anytype, d: fsopen.Fd, cap: usize) !void {
            \\    _ = try fsopen.openDir(a, d, "a", .{ .source = .project, .max_bytes = 0 });
            \\    _ = try fsopen.makeDirBeneath(a, d, "a/b", .{ .source = .field, .max_bytes = cap });
            \\    _ = try fsopen.openFile(a, d, "f", .{ .source = .walk, .max_bytes = cap * 2 });
            \\    _ = try fsopen.readAlloc(a, d, "f", fsopen.Policy{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
            \\    _ = try fsopen.mapReadOnly(a, d, "m", .{ .source = .field, .max_bytes = std.math.maxInt(usize) });
            \\    try fsopen.checkLoadable(a, "x/lib.so", .{ .source = .walk, .max_bytes = cap });
            \\    try fsopen.checkLoadableInDir(a, d, "lib.so", .{ .source = .walk, .max_bytes = cap });
            \\    try fsopen.replaceFile(a, d, "out", "bytes", fsopen.Policy{ .source = .project, .max_bytes = 0 });
            \\    try fsopen.replaceFileChunks(a, d, "out2", &.{ "a", "b" }, .{ .source = .project, .max_bytes = 0 });
            \\    try fsopen.appendChunks(a, d, "out3", &.{ "a", "b" }, 0o600, .{ .source = .project, .max_bytes = 0 });
            \\    _ = try fsopen.openOutputEmptyOrCreate(a, d, "out4", 0o600, .{ .source = .project, .max_bytes = 0 });
            \\    _ = try fsopen.statOutput(a, d, "out4", .{ .source = .project, .max_bytes = 0 });
            \\    try fsopen.truncateRegular(a, d, "out4", 0, .{ .source = .project, .max_bytes = 0 });
            \\    _ = try fs.openFile(a, fs.CWD, "q", fs.Policy{ .source = .field, .max_bytes = cap });
            \\    _ = try @import("fsopen").openFile(a, d, "r", .{ .source = .walk, .max_bytes = cap });
            \\    _ = fsopen.iterate(a, d);
            \\    _ = try fsopen.statNoFollow(a, d, "f");
            \\    _ = fsopen.Error.NotFound;
            \\}
            \\test "test block skipped" {
            \\    const p: fsopen.Policy = .{ .source = .typed, .max_bytes = 0 };
            \\    _ = try fsopen.openFile(a, 0, "x", p);
            \\}
            \\
        ;
        try expectCleanParse(a, ok_src);
        var r = try runFsRowFixture(a, fsd, "src/ok_fsd.zig", ok_src);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Red structural violations (non-literal policy, non-literal .source, missing/duplicate .source,
    //    function-value bypass, @field bypass, escaped @import("fsopen"), aliased re-bind, shadowed alias,
    //    unknown tag, too few args). Also verify a `.typed` allow entry in the same decl NEVER swallows them!
    const bad_structural = [_][]const u8{
        // Non-literal policy variable
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, pol: fsopen.Policy) void {\n    _ = fsopen.openFile(a, d, \"x\", pol);\n}\n",
        // Conditional policy expression (not a struct literal)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, c: bool) void {\n    _ = fsopen.openFile(a, d, \"x\", if (c) .{ .source = .project, .max_bytes = 0 } else .{ .source = .walk, .max_bytes = 0 });\n}\n",
        // Non-literal .source (variable)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, src: fsopen.Source) void {\n    _ = fsopen.readAlloc(a, d, \"x\", .{ .source = src, .max_bytes = 10 });\n}\n",
        // Non-literal .source whose identifier name matches an allowed_tags entry (`project`) — tests
        // the `.enum_literal` check independently of the `allowed_tags` fallback (kills M2 mutant).
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    const project = fsopen.Source.typed;\n    _ = fsopen.readAlloc(a, d, \"x\", .{ .source = project, .max_bytes = 10 });\n}\n",
        // Non-literal .source (qualified enum rather than .enum_literal)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.readAlloc(a, d, \"x\", .{ .source = fsopen.Source.project, .max_bytes = 10 });\n}\n",
        // Non-literal .source (conditional)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, c: bool) void {\n    _ = fsopen.openDir(a, d, \"x\", .{ .source = if (c) .project else .walk, .max_bytes = 0 });\n}\n",
        // Missing .source field
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\", .{ .max_bytes = 10 });\n}\n",
        // Duplicate .source field
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\", .{ .source = .project, .source = .walk, .max_bytes = 10 });\n}\n",
        // Function-value alias bypass (const binding)
        "const fsopen = @import(\"fsopen\");\npub fn bad() void {\n    const f = fsopen.openFile;\n    _ = f;\n}\n",
        // Function-value alias bypass (passed to helper)
        "const fsopen = @import(\"fsopen\");\npub fn bad(pass: anytype) void {\n    pass(fsopen.readAlloc);\n}\n",
        // Function-value alias bypass (@call)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = @call(.auto, fsopen.openFile, .{ a, d, \"x\", .{ .source = .project, .max_bytes = 0 } });\n}\n",
        // Function-value bypass on direct @import("fsopen")
        "pub fn bad() void {\n    const f = @import(\"fsopen\").openDir;\n    _ = f;\n}\n",
        // @field bypass on fsopen alias
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = @field(fsopen, \"openFile\")(a, d, \"x\", .{ .source = .project, .max_bytes = 0 });\n}\n",
        // @import("fsopen") re-exported via `pub const`
        "pub const bad = @import(\"fsopen\");\n",
        // @import("fsopen") bound to `var`
        "pub fn bad() void {\n    var fs = @import(\"fsopen\");\n    _ = &fs;\n}\n",
        // @import("fsopen") passed directly to a helper
        "pub fn bad(helper: anytype) void {\n    helper(@import(\"fsopen\"));\n}\n",
        // Tracked alias re-bound to another const
        "const fs = @import(\"fsopen\");\npub fn bad() void {\n    const fs2 = fs;\n    _ = fs2;\n}\n",
        // Aliased @import("fsopen") passing non-literal policy to replaceFile (arg 4)
        "const fso = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, pol: fso.Policy) void {\n    _ = fso.replaceFile(a, d, \"x\", \"data\", pol);\n}\n",
        // checkLoadable (arg 2) with non-literal policy
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, pol: fsopen.Policy) void {\n    _ = fsopen.checkLoadable(a, \"/tmp/a.so\", pol);\n}\n",
        // Missing policy arg (too few params)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\");\n}\n",
        // Unrecognized source tag
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\", .{ .source = .unknown_tag, .max_bytes = 0 });\n}\n",
        // Shadowed @import("fsopen") alias fails closed
        "const fs = @import(\"fsopen\");\npub fn bad(fs: u32) u32 {\n    return fs;\n}\n",
    };

    for (bad_structural) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsd, "src/bad_fsd.zig", src);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-D", r.findings.items[0].row_id);
    }

    // Structural violation in a decl with a `"typed"` allowlist entry is NOT swallowed by that entry.
    {
        var fsd_with_typed_allow = fsd_live;
        const allow_typed = [_]zc.Allow{.{
            .site = .{ .path = "src/mix.zig", .decl = "mix" },
            .name = "typed",
            .count = 1,
            .reason = "test allow",
            .remover = "none: test",
        }};
        fsd_with_typed_allow.allow = &allow_typed;
        const mix_src =
            \\const fsopen = @import("fsopen");
            \\pub fn mix(a: anytype, d: anytype, pol: fsopen.Policy) void {
            \\    _ = fsopen.openFile(a, d, "a", .{ .source = .typed, .max_bytes = 10 });
            \\    _ = fsopen.openFile(a, d, "b", pol);
            \\}
            \\
        ;
        try expectCleanParse(a, mix_src);
        var r = try runFsRowFixture(a, fsd_with_typed_allow, "src/mix.zig", mix_src);
        defer r.deinit(a);
        try expectSingleFinding(&r, "FS-D", 4, 36, "mix");
    }

    // 3. Audited tags (.typed, .entry, .home_config, .output): unlisted fails, exact count passes,
    //    excess count reports 2nd hit, 0 hits triggers ZC-STALE, aliased import + quoted tag caught.
    for ([_][]const u8{ "typed", "entry", "home_config", "output" }) |tag| {
        const allow_one = [_]zc.Allow{.{
            .site = .{ .path = "src/aud.zig", .decl = "load" },
            .name = tag,
            .count = 1,
            .reason = "audited source test",
            .remover = "none: test",
        }};
        var fsd_allow = fsd_live;
        fsd_allow.allow = &allow_one;

        const one_src = try std.fmt.allocPrint(
            a,
            "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype, cap: usize) void {{\n    _ = fs.readAlloc(a, d, \"x\", .{{ .source = .{s}, .max_bytes = cap }});\n}}\n",
            .{tag},
        );
        defer a.free(one_src);
        try expectCleanParse(a, one_src);

        // Unlisted -> 1 FS-D finding.
        {
            var r_unlisted = try runFsRowFixture(a, fsd, "src/aud.zig", one_src);
            defer r_unlisted.deinit(a);
            try expectSingleFinding(&r_unlisted, "FS-D", 3, 47, "load");
        }
        // Quoted enum literal `.@"typed"` also caught without allowlist.
        {
            const q_src = try std.fmt.allocPrint(
                a,
                "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype) void {{\n    _ = fs.readAlloc(a, d, \"x\", .{{ .source = .@\"{s}\", .max_bytes = 10 }});\n}}\n",
                .{tag},
            );
            defer a.free(q_src);
            try expectCleanParse(a, q_src);
            var r_q = try runFsRowFixture(a, fsd, "src/aud.zig", q_src);
            defer r_q.deinit(a);
            try expectSingleFinding(&r_q, "FS-D", 3, 47, "load");
        }
        // Exact count = 1 -> 0 findings.
        {
            var r_ok = try runFsRowFixture(a, fsd_allow, "src/aud.zig", one_src);
            defer r_ok.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
        }
        // 2 hits with count = 1 -> 2nd hit reported as FS-D.
        {
            const two_src = try std.fmt.allocPrint(
                a,
                "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype) void {{\n    _ = fs.readAlloc(a, d, \"x\", .{{ .source = .{s}, .max_bytes = 10 }});\n    _ = fs.openDir(a, d, \"y\", .{{ .source = .{s}, .max_bytes = 0 }});\n}}\n",
                .{ tag, tag },
            );
            defer a.free(two_src);
            try expectCleanParse(a, two_src);
            var r_over = try runFsRowFixture(a, fsd_allow, "src/aud.zig", two_src);
            defer r_over.deinit(a);
            try expectSingleFinding(&r_over, "FS-D", 4, 45, "load");
        }
        // 0 hits with count = 1 -> ZC-STALE.
        {
            const zero_src = "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype) void {\n    _ = fs.readAlloc(a, d, \"x\", .{ .source = .project, .max_bytes = 10 });\n}\n";
            var r_stale = try runFsRowFixture(a, fsd_allow, "src/aud.zig", zero_src);
            defer r_stale.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_stale.findings.items.len);
            try std.testing.expectEqualStrings("ZC-STALE", r_stale.findings.items[0].row_id);
        }
    }

    // 4. Audited no-Policy link-following callee (`fsopen.statFollow`): unlisted fails, function-value
    //    and @field bypasses fail closed (not swallowed by allowlist), exact count passes, over-count
    //    fails, and 0 hits triggers ZC-STALE.
    {
        const allow_sf = [_]zc.Allow{.{
            .site = .{ .path = "src/sf.zig", .decl = "probe" },
            .name = "statFollow",
            .count = 1,
            .reason = "audited statFollow test",
            .remover = "none: test",
        }};
        var fsd_sf = fsd_live;
        fsd_sf.allow = &allow_sf;

        const sf_one =
            \\const fs = @import("fsopen");
            \\pub fn probe(a: anytype, d: anytype) void {
            \\    _ = fs.statFollow(a, d, "x");
            \\}
            \\
        ;
        try expectCleanParse(a, sf_one);

        // Unlisted -> 1 FS-D finding.
        {
            var r_unlisted = try runFsRowFixture(a, fsd, "src/sf.zig", sf_one);
            defer r_unlisted.deinit(a);
            try expectSingleFinding(&r_unlisted, "FS-D", 3, 12, "probe");
        }
        // Direct @import("fsopen").statFollow -> 1 FS-D finding.
        {
            const sf_direct =
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = @import("fsopen").statFollow(a, d, "x");
                \\}
                \\
            ;
            try expectCleanParse(a, sf_direct);
            var r_dir = try runFsRowFixture(a, fsd, "src/sf.zig", sf_direct);
            defer r_dir.deinit(a);
            try expectSingleFinding(&r_dir, "FS-D", 2, 27, "probe");
        }
        // Exact count = 1 -> 0 findings.
        {
            var r_ok = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_one);
            defer r_ok.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
        }
        // Function-value bypass is NOT swallowed by the `"statFollow"` allowlist entry.
        {
            const sf_fnval =
                \\const fs = @import("fsopen");
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = fs.statFollow(a, d, "x");
                \\    const g = fs.statFollow;
                \\    _ = g;
                \\}
                \\
            ;
            try expectCleanParse(a, sf_fnval);
            var r_fnval = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_fnval);
            defer r_fnval.deinit(a);
            try expectSingleFinding(&r_fnval, "FS-D", 4, 18, "probe");
        }
        // 2 hits with count = 1 -> 2nd hit reported as FS-D.
        {
            const sf_two =
                \\const fs = @import("fsopen");
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = fs.statFollow(a, d, "x");
                \\    _ = fs.statFollow(a, d, "y");
                \\}
                \\
            ;
            try expectCleanParse(a, sf_two);
            var r_over = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_two);
            defer r_over.deinit(a);
            try expectSingleFinding(&r_over, "FS-D", 4, 12, "probe");
        }
        // 0 hits with count = 1 -> ZC-STALE.
        {
            const sf_zero =
                \\const fs = @import("fsopen");
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = fs.statNoFollow(a, d, "x");
                \\}
                \\
            ;
            var r_stale = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_zero);
            defer r_stale.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_stale.findings.items.len);
            try std.testing.expectEqualStrings("ZC-STALE", r_stale.findings.items[0].row_id);
        }
    }
}

test "FS-N5 extern_gate & FS-N6 no_inline_asm: catches all extern/asm forms, enforces B2 and D5 owner rows" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const runExternGateFixture = th.runExternGateFixture;
    const a = std.testing.allocator;
    var fsn5 = findLiveRow("FS-N5") orelse return error.MissingFsN5Row;
    fsn5.allow = &.{};
    var fsn6 = findLiveRow("FS-N6") orelse return error.MissingFsN6Row;
    fsn6.allow = &.{};

    // 1. N6 red fixtures: asm volatile in fn, container-level comptime { asm }, asm inside test block,
    //    asm inside fsopen (no exemption), and asm inside scripts/ (whole-repo scope).
    const n6_bad = [_]struct { path: []const u8, src: []const u8 }{
        .{
            .path = "src/asm_fn.zig",
            .src =
            \\pub fn f() void {
            \\    asm volatile ("bl _dlopen");
            \\}
            \\
            ,
        },
        .{
            .path = "src/asm_operands.zig",
            .src =
            \\pub fn f() usize {
            \\    return asm volatile ("svc #0x80"
            \\        : [ret] "={x0}" (-> usize),
            \\        : [num] "{x16}" (@as(usize, 20)),
            \\    );
            \\}
            \\
            ,
        },
        .{
            .path = "src/asm_comptime.zig",
            .src =
            \\comptime {
            \\    asm (".globl foo");
            \\}
            \\
            ,
        },
        .{
            .path = "src/asm_in_test.zig",
            .src =
            \\test "asm inside test is caught by N6" {
            \\    asm volatile ("nop");
            \\}
            \\
            ,
        },
        .{
            .path = "packages/fsopen/src/fsopen.zig",
            .src =
            \\pub fn f() void {
            \\    asm volatile ("nop");
            \\}
            \\
            ,
        },
        .{
            .path = "scripts/tool.zig",
            .src =
            \\pub fn main() void {
            \\    asm volatile ("nop");
            \\}
            \\
            ,
        },
    };
    for (n6_bad) |c| {
        try expectCleanParse(a, c.src);
        const test_rows = [_]zc.Row{fsn6};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, c.path, c.src, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N6", r.findings.items[0].row_id);
    }

    // 2. N5 red fixtures: every extern form outside owner files, including whole-repo scripts/ scope.
    const n5_bad = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" fn NSLookupSymbolInModule() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" fn CFBundleLoadExecutableAndReturnError() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" fn MTLCreateSystemDefaultDevice() ?*anyopaque;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"System\" fn x() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern fn x() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern var x: c_int;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" const open: *const fn ([*:0]const u8, c_int) callconv(.c) c_int;\n" },
        .{
            .path = "src/bad_n5.zig",
            .src =
            \\pub fn f() void {
            \\    const p = @extern(*const fn () callconv(.c) void, .{ .name = "_dyld_lookup_and_bind" });
            \\    _ = p;
            \\}
            \\
            ,
        },
        .{
            .path = "scripts/tool.zig",
            .src = "extern \"c\" fn custom_sym() void;\n",
        },
    };
    for (n5_bad) |c| {
        try expectCleanParse(a, c.src);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = c.path, .src = c.src }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
    }

    // Whole-repo scope: scripts/tool.zig with `extern "c" fn dlopen` triggers both FS-N5 and PLG-DLOPEN.
    {
        const s = "extern \"c\" fn dlopen(p: [*:0]const u8, f: c_int) ?*anyopaque;\n";
        try expectCleanParse(a, s);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "scripts/tool.zig", .src = s }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N5"));
        try std.testing.expect(hasFindingId(&r, "PLG-DLOPEN"));
    }

    // Non-literal `@extern` `.name` fails closed under FS-N5 even when ZC-COMPUTED is allowlisted.
    {
        const dyn_src =
            \\pub fn f(comptime sym: []const u8) void {
            \\    const p = @extern(*const fn () callconv(.c) void, .{ .name = sym });
            \\    _ = p;
            \\}
            \\
        ;
        try expectCleanParse(a, dyn_src);
        const comp_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/dyn.zig", .decl = "f" },
            .name = "@extern",
            .count = 1,
            .reason = "test computed allow",
            .remover = "none: test",
        }};
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "src/dyn.zig", .src = dyn_src }}, &comp_allow);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
    }

    // 3. B2 red fixtures: `pub extern` and `pub const x = @extern(...)` are rejected even with a matching allow row.
    {
        var fsn5_with_row = fsn5;
        const rows_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/b2.zig" },
            .name = "rmdir",
            .count = 1,
            .reason = "test row",
            .remover = "none: test",
        }};
        fsn5_with_row.allow = &rows_allow;

        const b2_cases = [_][]const u8{
            "pub extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\n",
            "pub const rmdir = @extern(*const fn ([*:0]const u8) callconv(.c) c_int, .{ .name = \"rmdir\" });\n",
            "pub const rmdir = blk: { const p = @extern(*const fn ([*:0]const u8) callconv(.c) c_int, .{ .name = \"rmdir\" }); break :blk p; };\n",
        };
        for (b2_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runExternGateFixture(a, fsn5_with_row, &.{.{ .path = "src/b2.zig", .src = src }}, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expect(hasFindingId(&r, "FS-N5"));
        }
    }

    // Owner row with `allow_pub = false` (plugin_boundary.zig) rejects `pub extern "c" fn dlopen`.
    {
        const pub_dlopen = "pub extern \"c\" fn dlopen(p: [*:0]const u8, f: c_int) ?*anyopaque;\n";
        try expectCleanParse(a, pub_dlopen);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "packages/fsopen/src/plugin_boundary.zig", .src = pub_dlopen }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N5"));
    }

    // 4. D5 owner row precision: non-matching extern in owner file still needs its own row,
    //    and an unused owner row fails with ZC-STALE.
    {
        const metal_extra =
            \\pub extern "c" fn qs_buffer_create() void;
            \\extern "c" fn MTLCreateSystemDefaultDevice() ?*anyopaque;
            \\
        ;
        try expectCleanParse(a, metal_extra);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "packages/quicksilver-core/backend/metal.zig", .src = metal_extra }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
    }
    {
        const metal_empty = "pub const X = 0;\n";
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "packages/quicksilver-core/backend/metal.zig", .src = metal_empty }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ZC-STALE", r.findings.items[0].row_id);
    }

    // Nameless allow row cannot absorb an FS-N5 hit (reports both FS-N5 and ZC-STALE).
    {
        var fsn5_nameless = fsn5;
        const nameless = [_]zc.Allow{.{
            .site = .{ .path = "src/nl.zig" },
            .name = null,
            .count = 1,
            .reason = "nameless test",
            .remover = "none: test",
        }};
        fsn5_nameless.allow = &nameless;
        var r = try runExternGateFixture(a, fsn5_nameless, &.{.{ .path = "src/nl.zig", .src = "extern \"c\" fn getpid() c_int;\n" }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N5"));
        try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
    }

    // 5. Green fixtures: owner rows (metal.zig pub qs_*, plugin_registry.zig non-pub dlopen),
    //    extern struct/union/enum, export/inline fn, extern inside test block, packages/fsopen/** exempt,
    //    and non-pub extern / local @extern with exact counted allow rows.
    {
        var fsn5_rowed = fsn5;
        const ok_allows = [_]zc.Allow{
            .{
                .site = .{ .path = "src/ok_n5.zig", .decl = "getpid" },
                .name = "getpid",
                .count = 1,
                .reason = "test allow row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/ok_n5.zig", .decl = "callExtern" },
                .name = "getuid",
                .count = 1,
                .reason = "test local @extern allow row",
                .remover = "none: test",
            },
        };
        fsn5_rowed.allow = &ok_allows;

        const ok_src =
            \\const S = extern struct { x: i32 };
            \\const U = extern union { a: i32, b: f32 };
            \\const E = enum(c_int) { a = 0 };
            \\export fn exportedFn() void {}
            \\inline fn inlineFn() void {}
            \\extern "c" fn getpid() c_int;
            \\pub fn callExtern() c_int {
            \\    return getpid() + @extern(*const fn () callconv(.c) c_int, .{ .name = "getuid" })();
            \\}
            \\test "extern inside test is ignored by FS-N5" {
            \\    const T = struct {
            \\        extern "c" fn mkfifo(p: [*:0]const u8, m: u32) c_int;
            \\    };
            \\    _ = T.mkfifo;
            \\}
            \\
        ;
        const fsopen_test_src =
            \\extern "c" fn openat(dirfd: c_int, p: [*:0]const u8, flags: c_int) c_int;
            \\pub const OK = openat;
            \\
        ;
        try expectCleanParse(a, ok_src);
        try expectCleanParse(a, fsopen_test_src);
        var r = try runExternGateFixture(
            a,
            fsn5_rowed,
            &.{
                .{ .path = "src/ok_n5.zig", .src = ok_src },
                .{ .path = "packages/fsopen/src/tests.zig", .src = fsopen_test_src },
            },
            NO_ALLOW,
        );
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
}

test "FS-N (#965): raw std.c.madvise, std.c.MADV, and std.posix.MADV are forbidden outside packages/fsopen" {
    const std = @import("std");
    const th = @import("../tests.zig");
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const runFsRowFixture = th.runFsRowFixture;
    const a = std.testing.allocator;
    var fsn = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    fsn.allow = &.{};

    const red_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(p: *anyopaque) void { _ = std.c.madvise(p, 4096, 0); }\n",
        "const std = @import(\"std\");\npub fn f() c_int { return std.c.MADV.DONTNEED; }\n",
        "const std = @import(\"std\");\npub fn f() u32 { return std.posix.MADV.WILLNEED; }\n",
    };
    for (red_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/madvise_probe.zig", src);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N", r.findings.items[0].row_id);
    }

    // Owner packages/fsopen/src/fsopen.zig may still use std.posix.madvise / std.posix.MADV.
    const owner_src =
        \\const std = @import("std");
        \\pub fn f(p: []align(4096) u8) void {
        \\    std.posix.madvise(p.ptr, p.len, std.posix.MADV.DONTNEED) catch {};
        \\}
        \\
    ;
    try expectCleanParse(a, owner_src);
    var r_ok = try runFsRowFixture(a, fsn, "packages/fsopen/src/fsopen.zig", owner_src);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}

test "FS-N5 (#974): rowed externs are direct-callee-only and owner_rows check PLG row owners" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const runExternGateFixture = th.runExternGateFixture;
    const a = std.testing.allocator;
    var fsn5 = findLiveRow("FS-N5") orelse return error.MissingFsN5Row;
    fsn5.allow = &.{};

    // 1. Live table invariant: every FS-N5 owner_row naming a plg_row_id must appear in that PLG row's owners.
    for (fsn5.rule.extern_gate.owner_rows) |orow| {
        if (orow.plg_row_id) |plg_id| {
            const plg_row = findLiveRow(plg_id) orelse return error.MissingPlgRow;
            var matched = false;
            for (plg_row.owners) |owner| {
                if (std.mem.eql(u8, owner.path, orow.path)) {
                    matched = true;
                    break;
                }
            }
            try std.testing.expect(matched);
        }
    }

    // 2. Red: rowed `extern fn` re-exported, aliased, escaped, or placed in a pub / escaped container.
    {
        var fsn5_rowed = fsn5;
        const allows = [_]zc.Allow{.{
            .site = .{ .path = "src/rowed_bad.zig" },
            .name = "rmdir",
            .count = 1,
            .reason = "test row",
            .remover = "none: test",
        }};
        fsn5_rowed.allow = &allows;

        const bad_decl_cases = [_][]const u8{
            // Direct re-export / alias / return / address-of / argument escape
            "extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\npub const mk = rmdir;\n",
            "extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\npub fn get() *const fn ([*:0]const u8) callconv(.c) c_int { return rmdir; }\n",
            "extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\npub fn f(p: [*:0]const u8) c_int { const fp = &rmdir; return fp(p); }\n",
            "extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\npub const mk = @This().rmdir;\n",
            "extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\nconst Self = @This();\npub const mk = Self.rmdir;\n",
            "extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\npub const mk = @field(@This(), \"rmdir\");\n",
            "extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\nfn take(f: *const fn ([*:0]const u8) callconv(.c) c_int, p: [*:0]const u8) c_int { return f(p); }\npub fn g(p: [*:0]const u8) c_int { return take(rmdir, p); }\n",
            "extern \"c\" const rmdir: *const fn ([*:0]const u8) callconv(.c) c_int;\npub const mk = rmdir;\n",
            // Container escapes: pub container, container alias/re-export, member re-export, nested container escape, returned anonymous container
            "pub const ns = struct { extern \"c\" fn rmdir(p: [*:0]const u8) c_int; };\npub fn f(p: [*:0]const u8) c_int { return ns.rmdir(p); }\n",
            "const ns = struct { extern \"c\" fn rmdir(p: [*:0]const u8) c_int; };\npub const leak = ns;\n",
            "const ns = struct { extern \"c\" fn rmdir(p: [*:0]const u8) c_int; };\npub const mk = ns.rmdir;\n",
            "const outer = struct { const inner = struct { extern \"c\" fn rmdir(p: [*:0]const u8) c_int; }; };\npub const leak = outer.inner;\n",
            "pub fn get() type { return struct { extern \"c\" fn rmdir(p: [*:0]const u8) c_int; }; }\n",
        };
        for (bad_decl_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runExternGateFixture(a, fsn5_rowed, &.{.{ .path = "src/rowed_bad.zig", .src = src }}, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
        }
    }

    // 3. Red: rowed `@extern(...)` not used directly as a call callee (returned or bound to local).
    {
        var fsn5_rowed = fsn5;
        const allows = [_]zc.Allow{.{
            .site = .{ .path = "src/at_extern_bad.zig" },
            .name = "getuid",
            .count = 1,
            .reason = "test row",
            .remover = "none: test",
        }};
        fsn5_rowed.allow = &allows;

        const bad_builtin_cases = [_][]const u8{
            "pub fn get() *const fn () callconv(.c) c_int { return @extern(*const fn () callconv(.c) c_int, .{ .name = \"getuid\" }); }\n",
            "pub fn f() c_int { const p = @extern(*const fn () callconv(.c) c_int, .{ .name = \"getuid\" }); return p(); }\n",
            "pub fn f() c_int { const p = @extern(*const fn () callconv(.c) c_int, .{ .name = \"getuid\" }).*; return p(); }\n",
        };
        for (bad_builtin_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runExternGateFixture(a, fsn5_rowed, &.{.{ .path = "src/at_extern_bad.zig", .src = src }}, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
        }
    }

    // 4. Red: N5 owner row naming a PLG row whose owners do NOT include that file.
    {
        var bad_owner_rows: [7]zc.ExternOwnerRow = undefined;
        @memcpy(bad_owner_rows[0..6], fsn5.rule.extern_gate.owner_rows);
        bad_owner_rows[6] = .{
            .path = "src/not_plg_owner.zig",
            .plg_row_id = "PLG-DLOPEN",
            .allow_pub = false,
        };
        var fsn5_bad_owner = fsn5;
        fsn5_bad_owner.rule.extern_gate.owner_rows = &bad_owner_rows;

        // 4a: file declares matching extern symbol — rejected by FS-N5 (not admitted by owner row).
        const with_dlopen = "extern \"c\" fn dlopen(p: [*:0]const u8, f: c_int) ?*anyopaque;\n";
        try expectCleanParse(a, with_dlopen);
        var r1 = try runExternGateFixture(a, fsn5_bad_owner, &.{.{ .path = "src/not_plg_owner.zig", .src = with_dlopen }}, NO_ALLOW);
        defer r1.deinit(a);
        try std.testing.expect(hasFindingId(&r1, "FS-N5"));
        var found_owner_err1 = false;
        for (r1.findings.items) |f| {
            if (std.mem.eql(u8, f.row_id, "FS-N5") and std.mem.indexOf(u8, f.message, "is not listed in owners of 'PLG-DLOPEN'") != null) {
                found_owner_err1 = true;
            }
        }
        try std.testing.expect(found_owner_err1);

        // 4b: file declares no externs — finalize still catches the mismatched PLG owner path with FS-N5.
        const empty_file = "pub const X = 0;\n";
        var r2 = try runExternGateFixture(a, fsn5_bad_owner, &.{.{ .path = "src/not_plg_owner.zig", .src = empty_file }}, NO_ALLOW);
        defer r2.deinit(a);
        try std.testing.expect(hasFindingId(&r2, "FS-N5"));
        var found_owner_err2 = false;
        for (r2.findings.items) |f| {
            if (std.mem.eql(u8, f.row_id, "FS-N5") and std.mem.indexOf(u8, f.message, "is not listed in owners of 'PLG-DLOPEN'") != null) {
                found_owner_err2 = true;
            }
        }
        try std.testing.expect(found_owner_err2);
    }

    // 5. Green: direct callee calls for top-level extern fn/const, private/conditional containers, and direct @extern calls.
    {
        var fsn5_ok = fsn5;
        const allows = [_]zc.Allow{
            .{ .site = .{ .path = "src/rowed_ok.zig", .decl = "getpid" }, .name = "getpid", .count = 1, .reason = "test", .remover = "none: test" },
            .{ .site = .{ .path = "src/rowed_ok.zig", .decl = "getppid" }, .name = "getppid", .count = 1, .reason = "test", .remover = "none: test" },
            .{ .site = .{ .path = "src/rowed_ok.zig", .decl = "ns.rmdir" }, .name = "rmdir", .count = 1, .reason = "test", .remover = "none: test" },
            .{ .site = .{ .path = "src/rowed_ok.zig", .decl = "cond_ns.umask" }, .name = "umask", .count = 1, .reason = "test", .remover = "none: test" },
            .{ .site = .{ .path = "src/rowed_ok.zig", .decl = "callAll" }, .name = "getuid", .count = 2, .reason = "test", .remover = "none: test" },
        };
        fsn5_ok.allow = &allows;

        const ok_src =
            \\extern "c" fn getpid() c_int;
            \\extern "c" const getppid: *const fn () callconv(.c) c_int;
            \\const ns = struct {
            \\    extern "c" fn rmdir(p: [*:0]const u8) c_int;
            \\};
            \\const cond_ns = if (true) struct {
            \\    extern "c" fn umask(m: u32) u32;
            \\} else struct {
            \\    fn umask(_: u32) u32 { return 0; }
            \\};
            \\pub fn callAll(p: [*:0]const u8) c_int {
            \\    _ = cond_ns.umask(0);
            \\    return getpid() + getppid() + ns.rmdir(p) +
            \\        @extern(*const fn () callconv(.c) c_int, .{ .name = "getuid" })() +
            \\        @extern(*const fn () callconv(.c) c_int, .{ .name = "getuid" }).*();
            \\}
            \\
        ;
        try expectCleanParse(a, ok_src);
        var r_ok = try runExternGateFixture(a, fsn5_ok, &.{.{ .path = "src/rowed_ok.zig", .src = ok_src }}, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
    }
}
