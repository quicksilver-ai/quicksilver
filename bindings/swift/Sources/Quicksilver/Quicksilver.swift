import CQuicksilver
import Foundation

/// GPU backend kind matching `QsBackendKind` in `quicksilver_ext.h`.
public enum BackendKind: Int32, CaseIterable, Sendable {
    case metal = 0
    case cuda = 1
    case hip = 2
    case rdna4HSA = 3
}

/// Errors thrown by the Quicksilver Swift wrapper when a C ABI call fails.
public enum QuicksilverError: Error, LocalizedError, Equatable, Sendable {
    case abiMismatch(expected: UInt32, actual: UInt32)
    case backendInitFailed(BackendKind, message: String)
    case backendLoadFailed(path: String, message: String)
    case allocationFailed(String)
    case pluginLoadFailed(path: String, message: String)
    case invalidState(String)

    public var errorDescription: String? {
        switch self {
        case let .abiMismatch(expected, actual):
            return "Quicksilver C ABI mismatch: expected v\(expected), runtime reports v\(actual)"
        case let .backendInitFailed(kind, message):
            return message.isEmpty
                ? "Failed to initialize Quicksilver backend \(kind)"
                : "Failed to initialize Quicksilver backend \(kind): \(message)"
        case let .backendLoadFailed(path, message):
            return message.isEmpty
                ? "Failed to load Quicksilver backend extension at '\(path)'"
                : "Failed to load Quicksilver backend extension at '\(path)': \(message)"
        case let .allocationFailed(detail):
            return detail
        case let .pluginLoadFailed(path, message):
            return message.isEmpty
                ? "Failed to load Quicksilver plugin at '\(path)'"
                : "Failed to load Quicksilver plugin at '\(path)': \(message)"
        case let .invalidState(detail):
            return detail
        }
    }
}

/// Top-level runtime queries, backend selection, and modular backend discovery.
public enum QuicksilverRuntime {
    /// Expected C ABI version compiled from `quicksilver.h`.
    public static let expectedABIVersion: UInt32 = UInt32(QUICKSILVER_ABI_VERSION)

    /// Runtime C ABI version reported by `libquicksilver`.
    public static var abiVersion: UInt32 {
        qs_abi_version()
    }

    /// Semantic version string reported by `libquicksilver`.
    public static var version: String {
        guard let cstr = qs_version_string() else { return "" }
        return String(cString: cstr)
    }

    /// Last error message recorded by `libquicksilver`.
    public static var lastError: String {
        guard let cstr = qs_ext_last_error() else { return "" }
        return String(cString: cstr)
    }

    /// Verify that the linked `libquicksilver` matches the header ABI version.
    public static func verifyABI() throws {
        let actual = abiVersion
        guard actual == expectedABIVersion else {
            throw QuicksilverError.abiMismatch(expected: expectedABIVersion, actual: actual)
        }
    }

    /// Select and initialize the active GPU backend.
    public static func initBackend(_ kind: BackendKind) throws {
        let rc = qs_ext_init_backend(kind.rawValue)
        guard rc == 0 else {
            throw QuicksilverError.backendInitFailed(kind, message: lastError)
        }
    }

    /// Close the global custom-op registry first, then shut down the active backend runtime.
    /// Throws while readers (for example a live op invocation) are still using the registry,
    /// leaving both the frozen registry and the active runtime untouched.
    /// Once shutdown succeeds, the global registry remains permanently closed for the rest
    /// of the process lifetime; subsequent registry calls and repeated `shutdown()` throw.
    public static func shutdown() throws {
        let rc = qs_ext_shutdown()
        guard rc == 0 else {
            let detail = lastError
            let suffix = detail.isEmpty ? "" : ": \(detail)"
            throw QuicksilverError.invalidState("Failed to shut down Quicksilver runtime (rc=\(rc))\(suffix)")
        }
    }

    /// Dynamically load a modular GPU backend extension (`.dylib` / `.so`).
    public static func loadBackend(at path: String) throws {
        let rc = path.withCString { qs_backend_load($0) }
        guard rc == 0 else {
            throw QuicksilverError.backendLoadFailed(path: path, message: lastError)
        }
    }

    /// Discover and load backend extensions from `QUICKSILVER_BACKEND_PATH` and `.quickpack/backends`.
    @discardableResult
    public static func discoverBackends() -> Int {
        Int(qs_backend_discover())
    }

    /// Returns `true` if a modular backend extension for `kind` is loaded.
    public static func isBackendLoaded(_ kind: BackendKind) -> Bool {
        qs_backend_is_loaded(UInt8(kind.rawValue)) != 0
    }

    /// Returns the name of the loaded backend extension for `kind`, or `nil` if not loaded.
    public static func backendName(_ kind: BackendKind) -> String? {
        guard let cstr = qs_backend_name(UInt8(kind.rawValue)) else { return nil }
        return String(cString: cstr)
    }
}

/// Static 256-byte-aligned bump-pointer scratch arena with safe ARC `deinit` cleanup.
public final class Arena {
    private var handle: UnsafeMutableRawPointer?

    public init(capacityBytes: Int) throws {
        guard capacityBytes > 0 else {
            throw QuicksilverError.allocationFailed("Arena capacityBytes must be > 0")
        }
        guard let raw = qs_ext_arena_create(capacityBytes) else {
            let detail = QuicksilverRuntime.lastError
            let msg = detail.isEmpty
                ? "Failed to allocate Arena of \(capacityBytes) bytes"
                : "Failed to allocate Arena of \(capacityBytes) bytes: \(detail)"
            throw QuicksilverError.allocationFailed(msg)
        }
        self.handle = raw
    }

    deinit {
        close()
    }

    /// Explicitly destroy the underlying native arena (idempotent; also called by `deinit`).
    public func close() {
        if let h = handle {
            handle = nil
            qs_ext_arena_destroy(h)
        }
    }

    /// Reset the arena bump pointer to zero without freeing backing memory.
    public func reset() {
        guard let h = handle else { return }
        qs_ext_arena_reset(h)
    }

    /// Current allocated bytes in the arena.
    public var used: Int {
        guard let h = handle else { return 0 }
        return Int(qs_ext_arena_used(h))
    }

    /// Peak allocated bytes observed in the arena.
    public var highWater: Int {
        guard let h = handle else { return 0 }
        return Int(qs_ext_arena_high_water(h))
    }

    /// Underlying opaque C handle, or `nil` if closed.
    public var rawHandle: UnsafeMutableRawPointer? {
        handle
    }
}

/// Zero-allocation command-buffer replay graph with safe ARC `deinit` cleanup.
public final class ReplayGraph {
    private var handle: UnsafeMutableRawPointer?

    public init() throws {
        guard let raw = qs_ext_graph_create() else {
            let detail = QuicksilverRuntime.lastError
            let msg = detail.isEmpty
                ? "Failed to create ReplayGraph"
                : "Failed to create ReplayGraph: \(detail)"
            throw QuicksilverError.allocationFailed(msg)
        }
        self.handle = raw
    }

    deinit {
        close()
    }

    /// Explicitly destroy the underlying native replay graph (idempotent; also called by `deinit`).
    public func close() {
        if let h = handle {
            handle = nil
            qs_ext_graph_destroy(h)
        }
    }

    /// Number of recorded commands in this graph.
    public var cmdCount: Int {
        guard let h = handle else { return 0 }
        return Int(qs_ext_graph_cmd_count(h))
    }

    /// Underlying opaque C handle, or `nil` if closed.
    public var rawHandle: UnsafeMutableRawPointer? {
        handle
    }
}

/// Interface to the global Quicksilver custom-op registry.
public enum PluginRegistry {
    /// Freeze the global registry, committing all registered ops for invocation.
    public static func freeze() throws {
        let rc = qs_ext_freeze()
        guard rc == 0 else {
            throw QuicksilverError.invalidState("Failed to freeze op registry: \(QuicksilverRuntime.lastError)")
        }
    }

    /// Number of currently registered custom ops.
    public static func opCount() throws -> Int {
        var count = 0
        let rc = qs_ext_op_count(&count)
        guard rc == 0 else {
            throw QuicksilverError.invalidState("Failed to query op count: \(QuicksilverRuntime.lastError)")
        }
        return count
    }

    /// Returns `true` if a custom op named `name` is registered.
    public static func hasOp(_ name: String) throws -> Bool {
        let rc = name.withCString { qs_ext_has_op($0) }
        guard rc >= 0 else {
            throw QuicksilverError.invalidState("Failed to query op '\(name)': \(QuicksilverRuntime.lastError)")
        }
        return rc != 0
    }

    /// Returns the list of all currently registered custom op names.
    public static func listOps() throws -> [String] {
        var total = 0
        var required = 0
        guard qs_ext_list_ops(nil, 0, &total, &required) == 0 else {
            throw QuicksilverError.invalidState("Failed to list ops: \(QuicksilverRuntime.lastError)")
        }
        while required > 0 {
            var buf = [CChar](repeating: 0, count: required)
            var count = 0
            var needed = 0
            let rc = buf.withUnsafeMutableBufferPointer { ptr -> Int32 in
                qs_ext_list_ops(ptr.baseAddress, ptr.count, &count, &needed)
            }
            guard rc == 0 else {
                throw QuicksilverError.invalidState("Failed to list ops: \(QuicksilverRuntime.lastError)")
            }
            if needed == 0 {
                return []
            }
            if needed <= required {
                var names: [String] = []
                names.reserveCapacity(count)
                var offset = 0
                for _ in 0..<count {
                    let start = offset
                    while offset < needed && buf[offset] != 0 {
                        offset += 1
                    }
                    let slice = buf[start..<offset].map { UInt8(bitPattern: $0) }
                    names.append(String(decoding: slice, as: UTF8.self))
                    offset += 1
                }
                return names
            }
            // Names were added between the sizing call and the copy; retry with the larger size.
            required = needed
        }
        return []
    }
}
