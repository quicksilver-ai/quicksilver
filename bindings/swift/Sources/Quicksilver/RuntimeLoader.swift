import CQuicksilver
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Dynamically resolved C ABI symbol table loaded from `libquicksilver` via `dlopen`/`dlsym`.
final class LoadedSymbols: @unchecked Sendable {
    typealias AbiVersionFn = @convention(c) () -> UInt32
    typealias VersionStringFn = @convention(c) () -> UnsafePointer<CChar>?
    typealias LastErrorFn = @convention(c) () -> UnsafePointer<CChar>?
    typealias InitBackendFn = @convention(c) (Int32) -> Int32
    typealias ShutdownFn = @convention(c) () -> Int32
    typealias BackendLoadFn = @convention(c) (UnsafePointer<CChar>?) -> Int32
    typealias BackendDiscoverFn = @convention(c) () -> Int32
    typealias BackendIsLoadedFn = @convention(c) (UInt8) -> Int32
    typealias BackendNameFn = @convention(c) (UInt8) -> UnsafePointer<CChar>?
    typealias ArenaCreateFn = @convention(c) (Int) -> UnsafeMutableRawPointer?
    typealias ArenaDestroyFn = @convention(c) (UnsafeMutableRawPointer?) -> Void
    typealias ArenaResetFn = @convention(c) (UnsafeMutableRawPointer?) -> Void
    typealias ArenaUsedFn = @convention(c) (UnsafeMutableRawPointer?) -> Int
    typealias ArenaHighWaterFn = @convention(c) (UnsafeMutableRawPointer?) -> Int
    typealias GraphCreateFn = @convention(c) () -> UnsafeMutableRawPointer?
    typealias GraphDestroyFn = @convention(c) (UnsafeMutableRawPointer?) -> Void
    typealias GraphCmdCountFn = @convention(c) (UnsafeMutableRawPointer?) -> Int
    typealias FreezeFn = @convention(c) () -> Int32
    typealias OpCountFn = @convention(c) (UnsafeMutablePointer<Int>?) -> Int32
    typealias HasOpFn = @convention(c) (UnsafePointer<CChar>?) -> Int32
    typealias ListOpsFn = @convention(c) (
        UnsafeMutablePointer<CChar>?,
        Int,
        UnsafeMutablePointer<Int>?,
        UnsafeMutablePointer<Int>?
    ) -> Int32

    let handle: UnsafeMutableRawPointer
    let path: String

    let qs_abi_version: AbiVersionFn
    let qs_version_string: VersionStringFn
    let qs_ext_last_error: LastErrorFn
    let qs_ext_init_backend: InitBackendFn
    let qs_ext_shutdown: ShutdownFn
    let qs_backend_load: BackendLoadFn
    let qs_backend_discover: BackendDiscoverFn
    let qs_backend_is_loaded: BackendIsLoadedFn
    let qs_backend_name: BackendNameFn
    let qs_ext_arena_create: ArenaCreateFn
    let qs_ext_arena_destroy: ArenaDestroyFn
    let qs_ext_arena_reset: ArenaResetFn
    let qs_ext_arena_used: ArenaUsedFn
    let qs_ext_arena_high_water: ArenaHighWaterFn
    let qs_ext_graph_create: GraphCreateFn
    let qs_ext_graph_destroy: GraphDestroyFn
    let qs_ext_graph_cmd_count: GraphCmdCountFn
    let qs_ext_freeze: FreezeFn
    let qs_ext_op_count: OpCountFn
    let qs_ext_has_op: HasOpFn
    let qs_ext_list_ops: ListOpsFn

    private static func resolve<T>(
        _ handle: UnsafeMutableRawPointer,
        symbol: String,
        path: String,
        as type: T.Type
    ) throws -> T {
        guard let raw = symbol.withCString({ dlsym(handle, $0) }) else {
            let detail = dlerror().map { String(cString: $0) } ?? "symbol not found"
            throw QuicksilverError.libraryLoadFailed(
                path: path,
                message: "missing required C ABI symbol '\(symbol)': \(detail)"
            )
        }
        return unsafeBitCast(raw, to: type)
    }

    init(path: String) throws {
        guard let handle = path.withCString({ dlopen($0, RTLD_NOW | RTLD_LOCAL) }) else {
            let detail = dlerror().map { String(cString: $0) } ?? "dlopen returned NULL"
            throw QuicksilverError.libraryLoadFailed(path: path, message: detail)
        }
        var committed = false
        defer {
            if !committed {
                _ = dlclose(handle)
            }
        }

        self.handle = handle
        self.path = path
        self.qs_abi_version = try Self.resolve(handle, symbol: "qs_abi_version", path: path, as: AbiVersionFn.self)
        self.qs_version_string = try Self.resolve(handle, symbol: "qs_version_string", path: path, as: VersionStringFn.self)
        self.qs_ext_last_error = try Self.resolve(handle, symbol: "qs_ext_last_error", path: path, as: LastErrorFn.self)
        self.qs_ext_init_backend = try Self.resolve(handle, symbol: "qs_ext_init_backend", path: path, as: InitBackendFn.self)
        self.qs_ext_shutdown = try Self.resolve(handle, symbol: "qs_ext_shutdown", path: path, as: ShutdownFn.self)
        self.qs_backend_load = try Self.resolve(handle, symbol: "qs_backend_load", path: path, as: BackendLoadFn.self)
        self.qs_backend_discover = try Self.resolve(handle, symbol: "qs_backend_discover", path: path, as: BackendDiscoverFn.self)
        self.qs_backend_is_loaded = try Self.resolve(handle, symbol: "qs_backend_is_loaded", path: path, as: BackendIsLoadedFn.self)
        self.qs_backend_name = try Self.resolve(handle, symbol: "qs_backend_name", path: path, as: BackendNameFn.self)
        self.qs_ext_arena_create = try Self.resolve(handle, symbol: "qs_ext_arena_create", path: path, as: ArenaCreateFn.self)
        self.qs_ext_arena_destroy = try Self.resolve(handle, symbol: "qs_ext_arena_destroy", path: path, as: ArenaDestroyFn.self)
        self.qs_ext_arena_reset = try Self.resolve(handle, symbol: "qs_ext_arena_reset", path: path, as: ArenaResetFn.self)
        self.qs_ext_arena_used = try Self.resolve(handle, symbol: "qs_ext_arena_used", path: path, as: ArenaUsedFn.self)
        self.qs_ext_arena_high_water = try Self.resolve(handle, symbol: "qs_ext_arena_high_water", path: path, as: ArenaHighWaterFn.self)
        self.qs_ext_graph_create = try Self.resolve(handle, symbol: "qs_ext_graph_create", path: path, as: GraphCreateFn.self)
        self.qs_ext_graph_destroy = try Self.resolve(handle, symbol: "qs_ext_graph_destroy", path: path, as: GraphDestroyFn.self)
        self.qs_ext_graph_cmd_count = try Self.resolve(handle, symbol: "qs_ext_graph_cmd_count", path: path, as: GraphCmdCountFn.self)
        self.qs_ext_freeze = try Self.resolve(handle, symbol: "qs_ext_freeze", path: path, as: FreezeFn.self)
        self.qs_ext_op_count = try Self.resolve(handle, symbol: "qs_ext_op_count", path: path, as: OpCountFn.self)
        self.qs_ext_has_op = try Self.resolve(handle, symbol: "qs_ext_has_op", path: path, as: HasOpFn.self)
        self.qs_ext_list_ops = try Self.resolve(handle, symbol: "qs_ext_list_ops", path: path, as: ListOpsFn.self)

        let actualABI = self.qs_abi_version()
        let expectedABI = UInt32(QUICKSILVER_ABI_VERSION)
        guard actualABI == expectedABI else {
            throw QuicksilverError.abiMismatch(expected: expectedABI, actual: actualABI)
        }
        committed = true
    }
}

/// Thread-safe single owner for `libquicksilver` path resolution and dynamic loading (#971).
///
/// Fixed path rule pinned by `packages/quickpack/testdata/runtime-resolve.tsv`:
/// 1. Explicit `explicitPath` argument.
/// 2. `QPK_RUNTIME_LIB` (exported by `qpk run`).
/// 3. `QUICKSILVER_LIB` (explicit user override).
/// 4. `./.quickpack/runtime/lib/libquicksilver.<ext>` in cwd only (no parent walk).
/// 5. `<QUICKPACK_HOME or $HOME/.quickpack>/current/lib/libquicksilver.<ext>`.
/// Missing selected runtime fails closed with `QuicksilverError.libraryNotFound` (no fall-through).
final class RuntimeLibrary: @unchecked Sendable {
    static let shared = RuntimeLibrary()

    /// Frozen relative library subdirectory pinned by `runtime-resolve.tsv`.
    private static let runtimeLibSubdir = "lib"

    static var libraryFilename: String {
        #if os(macOS)
        return "libquicksilver.dylib"
        #elseif os(Windows)
        return "quicksilver.dll"
        #else
        return "libquicksilver.so"
        #endif
    }

    private let lock = NSLock()
    private var loaded: LoadedSymbols?

    private init() {}

    var loadedPath: String? {
        lock.lock()
        defer { lock.unlock() }
        return loaded?.path
    }

    static func findLibrary(
        explicitPath: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectory: String = FileManager.default.currentDirectoryPath
    ) throws -> String {
        // 0. Explicit argument.
        if let explicitPath {
            let candidate = joinPath(currentDirectory, explicitPath)
            guard isRegularFileFollow(candidate) else {
                throw QuicksilverError.libraryNotFound("Quicksilver library not found at \(explicitPath)")
            }
            return canonicalize(candidate)
        }

        // 1. QPK_RUNTIME_LIB (set by `qpk run`).
        if let qpkRuntimeLib = environment["QPK_RUNTIME_LIB"], !qpkRuntimeLib.isEmpty {
            let candidate = joinPath(currentDirectory, qpkRuntimeLib)
            guard isRegularFileFollow(candidate) else {
                throw QuicksilverError.libraryNotFound("QPK_RUNTIME_LIB points to missing file: \(qpkRuntimeLib)")
            }
            return canonicalize(candidate)
        }

        // 2. Explicit QUICKSILVER_LIB.
        if let envLib = environment["QUICKSILVER_LIB"], !envLib.isEmpty {
            let candidate = joinPath(currentDirectory, envLib)
            guard isRegularFileFollow(candidate) else {
                throw QuicksilverError.libraryNotFound("QUICKSILVER_LIB points to missing file: \(envLib)")
            }
            return canonicalize(candidate)
        }

        // 3. Project pin in current directory only (no parent walk).
        let projectPin = joinPath(currentDirectory, ".quickpack/runtime")
        if pathLExists(projectPin) {
            return try resolveSlotLib(slotRoot: projectPin, label: ".quickpack/runtime")
        }

        // 4. Global active runtime `<QUICKPACK_HOME or $HOME/.quickpack>/current`.
        if let homeRoot = homeRuntimeRoot(environment: environment), pathLExists(homeRoot) {
            return try resolveSlotLib(slotRoot: homeRoot, label: homeRoot)
        }

        throw QuicksilverError.libraryNotFound(
            "Could not locate \(libraryFilename). Set QUICKSILVER_LIB or install a runtime with `qpk runtime install`."
        )
    }

    @discardableResult
    func load(explicitPath: String? = nil) throws -> LoadedSymbols {
        let resolved = try Self.findLibrary(explicitPath: explicitPath)
        lock.lock()
        defer { lock.unlock() }
        if let existing = loaded, existing.path == resolved {
            return existing
        }
        let symbols = try LoadedSymbols(path: resolved)
        loaded = symbols
        return symbols
    }

    func requireLoaded() throws -> LoadedSymbols {
        lock.lock()
        if let existing = loaded {
            lock.unlock()
            return existing
        }
        lock.unlock()
        return try load(explicitPath: nil)
    }

    private static func homeRuntimeRoot(environment: [String: String]) -> String? {
        if let qpkHome = environment["QUICKPACK_HOME"], !qpkHome.isEmpty {
            return joinPath(qpkHome, "current")
        }
        if let home = environment["HOME"], !home.isEmpty {
            return joinPath(home, ".quickpack/current")
        }
        return nil
    }

    private static func resolveSlotLib(slotRoot: String, label: String) throws -> String {
        let candidate = joinPath(joinPath(slotRoot, runtimeLibSubdir), libraryFilename)
        guard isRegularFileFollow(candidate) else {
            throw QuicksilverError.libraryNotFound(
                "Selected Quicksilver runtime (\(label): \(slotRoot)) is missing library: \(candidate)"
            )
        }
        return canonicalize(candidate)
    }

    private static func joinPath(_ base: String, _ rel: String) -> String {
        if rel.hasPrefix("/") { return rel }
        if base.hasSuffix("/") { return base + rel }
        return base + "/" + rel
    }

    private static func pathLExists(_ path: String) -> Bool {
        var st = stat()
        return path.withCString { lstat($0, &st) == 0 }
    }

    private static func isRegularFileFollow(_ path: String) -> Bool {
        var st = stat()
        guard path.withCString({ stat($0, &st) == 0 }) else { return false }
        return (st.st_mode & S_IFMT) == S_IFREG
    }

    private static func canonicalize(_ path: String) -> String {
        guard let resolved = path.withCString({ realpath($0, nil) }) else {
            return URL(fileURLWithPath: path).standardizedFileURL.path
        }
        defer { free(resolved) }
        return String(cString: resolved)
    }
}
