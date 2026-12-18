import CQuicksilver
import XCTest
@testable import Quicksilver

final class QuicksilverTests: XCTestCase {
    func testStructABISizes() {
        XCTAssertEqual(MemoryLayout<QsTensorView>.size, 136)
        XCTAssertEqual(MemoryLayout<QsOpContext>.size, 96)
        XCTAssertEqual(MemoryLayout<QsOpDesc>.size, 56)
    }

    func testVersionAndABI() throws {
        try QuicksilverRuntime.verifyABI()
        XCTAssertEqual(QuicksilverRuntime.abiVersion, 2)
        XCTAssertEqual(QuicksilverRuntime.version, "0.1.0")
    }

    func testBackendDiscovery() {
        XCTAssertEqual(BackendKind.metal.rawValue, 0)
        XCTAssertEqual(BackendKind.cuda.rawValue, 1)
        XCTAssertEqual(BackendKind.hip.rawValue, 2)
        XCTAssertEqual(BackendKind.rdna4HSA.rawValue, 3)

        let count = QuicksilverRuntime.discoverBackends()
        XCTAssertGreaterThanOrEqual(count, 0)
        for kind in BackendKind.allCases {
            _ = QuicksilverRuntime.isBackendLoaded(kind)
            _ = QuicksilverRuntime.backendName(kind)
        }
    }

    func testReplayGraphLifecycle() throws {
        let graph = try ReplayGraph()
        XCTAssertEqual(graph.cmdCount, 0)
        graph.close()
        graph.close() // idempotent
        XCTAssertNil(graph.rawHandle)
    }

    func testPluginRegistryQueriesAndErrors() throws {
        XCTAssertEqual(try PluginRegistry.opCount(), 0)
        XCTAssertEqual(try PluginRegistry.listOps(), [])
        XCTAssertFalse(try PluginRegistry.hasOp("swift.test.missing"))
        XCTAssertThrowsError(try QuicksilverRuntime.loadBackend(at: "/nonexistent/backend.dylib"))
    }

    /// NOTE: Must run last in serial XCTest execution (do not run with `swift test --parallel` or
    /// randomized test ordering) because `QuicksilverRuntime.shutdown()` permanently closes the
    /// process-wide global registry for the rest of the process lifetime (rev 4 addendum 7b).
    func testZ_PluginRegistryFreezeAndPermanentShutdown() throws {
        XCTAssertEqual(try PluginRegistry.opCount(), 0)
        try PluginRegistry.freeze()
        // Freezing again is a no-op success.
        try PluginRegistry.freeze()
        XCTAssertEqual(try PluginRegistry.listOps(), [])

        // Shutdown leaves the global registry permanently closed for the rest of the process (7b).
        try QuicksilverRuntime.shutdown()
        XCTAssertThrowsError(try QuicksilverRuntime.shutdown())
        XCTAssertThrowsError(try PluginRegistry.freeze())
        XCTAssertThrowsError(try PluginRegistry.listOps())
        XCTAssertThrowsError(try PluginRegistry.opCount())
        XCTAssertThrowsError(try PluginRegistry.hasOp("swift.test.missing"))
    }
}
