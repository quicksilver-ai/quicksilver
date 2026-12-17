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
        XCTAssertEqual(PluginRegistry.pluginCount, 0)
        XCTAssertEqual(PluginRegistry.opCount, 0)
        XCTAssertEqual(try PluginRegistry.listOps(), [])
        XCTAssertFalse(PluginRegistry.hasOp("swift.test.missing"))

        XCTAssertThrowsError(try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib"))
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", entrypoint: "qs_plugin_init_rdna4")
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(
                at: "/nonexistent/plugin.dylib",
                entrypoint: "qs_plugin_init_metal",
                shutdownSymbol: "qs_plugin_shutdown_metal"
            )
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", for: .rdna4HSA)
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", endpoint: "rdna4-gfx1201")
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", endpoint: "../invalid")
        )
        XCTAssertThrowsError(try QuicksilverRuntime.loadBackend(at: "/nonexistent/backend.dylib"))
        XCTAssertThrowsError(try PluginRegistry.loadPlugins(inDirectory: "/nonexistent/plugin-dir"))
    }

    func testZ_PluginRegistryFreezeAndPermanentShutdown() throws {
        XCTAssertEqual(PluginRegistry.opCount, 0)
        try PluginRegistry.freeze()
        // Freezing again is a no-op success.
        try PluginRegistry.freeze()
        XCTAssertEqual(PluginRegistry.pluginCount, 0)
        XCTAssertEqual(try PluginRegistry.listOps(), [])
        // After freeze, loading plugins is refused.
        XCTAssertThrowsError(try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib"))
        XCTAssertThrowsError(try PluginRegistry.loadPlugins(inDirectory: "/nonexistent/plugin-dir"))

        // Shutdown leaves the global registry permanently closed for the rest of the process (7b).
        try QuicksilverRuntime.shutdown()
        XCTAssertThrowsError(try QuicksilverRuntime.shutdown())
        XCTAssertThrowsError(try PluginRegistry.freeze())
        XCTAssertThrowsError(try PluginRegistry.listOps())
        XCTAssertThrowsError(try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib"))
        XCTAssertFalse(PluginRegistry.hasOp("swift.test.missing"))
    }
}
