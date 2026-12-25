import CQuicksilver
import Foundation
import XCTest
@testable import Quicksilver
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

private func canonicalPath(_ path: String) -> String {
    guard let resolved = realpath(path, nil) else {
        return URL(fileURLWithPath: path).standardizedFileURL.path
    }
    defer { free(resolved) }
    return String(cString: resolved)
}

private func writeFile(_ url: URL, _ contents: String) throws {
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try contents.write(to: url, atomically: true, encoding: .utf8)
}

final class QuicksilverTests: XCTestCase {
    func test0_GettersFailClosedWithoutRuntime() throws {
        XCTAssertNil(
            QuicksilverRuntime.loadedLibraryPath,
            "test0_ must run before any test loads libquicksilver"
        )
        let savedQsLib = getenv("QUICKSILVER_LIB").map { String(cString: $0) }
        let savedQpkLib = getenv("QPK_RUNTIME_LIB").map { String(cString: $0) }
        defer {
            if let v = savedQsLib { setenv("QUICKSILVER_LIB", v, 1) } else { unsetenv("QUICKSILVER_LIB") }
            if let v = savedQpkLib { setenv("QPK_RUNTIME_LIB", v, 1) } else { unsetenv("QPK_RUNTIME_LIB") }
        }
        unsetenv("QPK_RUNTIME_LIB")
        setenv("QUICKSILVER_LIB", "/nonexistent/quicksilver-971/libquicksilver.dylib", 1)

        func expectNotFound<T>(_ label: String, _ body: () throws -> T) {
            XCTAssertThrowsError(try body(), "\(label) must fail closed when runtime is missing") { err in
                guard case QuicksilverError.libraryNotFound = err else {
                    XCTFail("\(label): expected QuicksilverError.libraryNotFound, got \(err)")
                    return
                }
            }
        }

        expectNotFound("abiVersion") { try QuicksilverRuntime.abiVersion }
        expectNotFound("version") { try QuicksilverRuntime.version }
        expectNotFound("discoverBackends") { try QuicksilverRuntime.discoverBackends() }
        expectNotFound("isBackendLoaded") { try QuicksilverRuntime.isBackendLoaded(.metal) }
        expectNotFound("backendName") { try QuicksilverRuntime.backendName(.metal) }
        XCTAssertNil(QuicksilverRuntime.loadedLibraryPath)
    }

    func testA_RuntimeResolveVectorTable() throws {
        let fm = FileManager.default
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // QuicksilverTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift
            .deletingLastPathComponent() // bindings
            .deletingLastPathComponent() // repo root
        let tsvURL = repoRoot
            .appendingPathComponent("packages/quickpack/testdata/runtime-resolve.tsv")
        XCTAssertTrue(fm.fileExists(atPath: tsvURL.path), "missing vector table: \(tsvURL.path)")

        let libName = QuicksilverRuntime.libraryFilename
        let raw = try String(contentsOf: tsvURL, encoding: .utf8)
        var rows: [(id: String, setup: String, env: String, cwdRel: String, qpkExp: String, pyExp: String)] = []
        for rawLine in raw.components(separatedBy: .newlines) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || line.hasPrefix("#") { continue }
            let parts = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
            guard parts.count == 6 else {
                XCTFail("malformed vector row: \(line)")
                continue
            }
            rows.append((parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]))
        }
        XCTAssertEqual(rows.count, 32, "expected 32 shared runtime-resolve.tsv rows")

        func makeSlot(_ slotDir: URL, markerKind: String) throws -> URL {
            try fm.createDirectory(at: slotDir.appendingPathComponent("bin"), withIntermediateDirectories: true)
            try fm.createDirectory(at: slotDir.appendingPathComponent("lib"), withIntermediateDirectories: true)
            try writeFile(slotDir.appendingPathComponent("bin/qpk"), "qpk-stub\n")
            let libFile = slotDir.appendingPathComponent("lib").appendingPathComponent(libName)
            try writeFile(libFile, "lib-stub\n")
            switch markerKind {
            case "normal":
                try writeFile(
                    slotDir.appendingPathComponent(".qpk-runtime"),
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=lib\n"
                )
            case "pre502":
                try writeFile(
                    slotDir.appendingPathComponent(".qpk-runtime"),
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\n"
                )
            case "bad_marker":
                try writeFile(
                    slotDir.appendingPathComponent(".qpk-runtime"),
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=.git\n"
                )
            case "corrupt_hash":
                let z64 = String(repeating: "0", count: 64)
                try writeFile(
                    slotDir.appendingPathComponent(".qpk-runtime"),
                    "v1\nversion=v1\ncommit=0000000000000000000000000000000000000000\nepoch=1\nlib_dir=lib\nbin_sha256=\(z64)\nlib_sha256=\(z64)\n"
                )
            case "no_marker":
                break
            case "no_lib_file":
                try fm.removeItem(at: libFile)
                try writeFile(slotDir.appendingPathComponent("lib/other.txt"), "not-the-lib\n")
            default:
                XCTFail("unknown markerKind: \(markerKind)")
            }
            return libFile
        }

        for row in rows {
            let tmpBase = fm.temporaryDirectory.appendingPathComponent("qs-swift-resolve-\(UUID().uuidString)")
            try fm.createDirectory(at: tmpBase, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: tmpBase) }
            let tmp = URL(fileURLWithPath: canonicalPath(tmpBase.path))

            let qpHome = tmp.appendingPathComponent("qp_home")
            let userHome = tmp.appendingPathComponent("user_home")
            let proj = tmp.appendingPathComponent("proj")
            let outside = tmp.appendingPathComponent("outside")
            for d in [qpHome, userHome, proj, outside] {
                try fm.createDirectory(at: d, withIntermediateDirectories: true)
            }

            var expectedLibs: [String: URL] = [:]
            var slotDirs: [String: URL] = [:]
            let exLib = tmp.appendingPathComponent("explicit").appendingPathComponent(libName)
            let exRelLib = "../explicit/\(libName)"
            let missingLib = tmp.appendingPathComponent("missing").appendingPathComponent(libName)

            if row.setup != "-" {
                for rawItem in row.setup.split(separator: ",") {
                    let item = String(rawItem)
                    if item.hasPrefix("slot:") {
                        let name = String(item.dropFirst("slot:".count))
                        let sdir = qpHome.appendingPathComponent("toolchains/quicksilver").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "normal")
                    } else if item.hasPrefix("slot_pre502:") {
                        let name = String(item.dropFirst("slot_pre502:".count))
                        let sdir = qpHome.appendingPathComponent("toolchains/quicksilver").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "pre502")
                    } else if item.hasPrefix("slot_bad_marker:") {
                        let name = String(item.dropFirst("slot_bad_marker:".count))
                        let sdir = qpHome.appendingPathComponent("toolchains/quicksilver").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "bad_marker")
                    } else if item.hasPrefix("slot_corrupt_hash:") {
                        let name = String(item.dropFirst("slot_corrupt_hash:".count))
                        let sdir = qpHome.appendingPathComponent("toolchains/quicksilver").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "corrupt_hash")
                    } else if item.hasPrefix("slot_no_marker:") {
                        let name = String(item.dropFirst("slot_no_marker:".count))
                        let sdir = qpHome.appendingPathComponent("toolchains/quicksilver").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "no_marker")
                    } else if item.hasPrefix("slot_no_lib_file:") {
                        let name = String(item.dropFirst("slot_no_lib_file:".count))
                        let sdir = qpHome.appendingPathComponent("toolchains/quicksilver").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "no_lib_file")
                    } else if item.hasPrefix("slot_alt_in_home:") {
                        let name = String(item.dropFirst("slot_alt_in_home:".count))
                        let sdir = qpHome.appendingPathComponent("alt").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "normal")
                    } else if item.hasPrefix("current_alt:") {
                        let name = String(item.dropFirst("current_alt:".count))
                        try fm.createSymbolicLink(atPath: qpHome.appendingPathComponent("current").path, withDestinationPath: slotDirs[name]!.path)
                    } else if item.hasPrefix("tc_symlink_slot:") {
                        let name = String(item.dropFirst("tc_symlink_slot:".count))
                        let tcReal = qpHome.appendingPathComponent("tc_real")
                        let sdir = tcReal.appendingPathComponent("quicksilver").appendingPathComponent(name)
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "normal")
                        try fm.createSymbolicLink(atPath: qpHome.appendingPathComponent("toolchains").path, withDestinationPath: tcReal.path)
                    } else if item.hasPrefix("current_tc_symlink:") {
                        let name = String(item.dropFirst("current_tc_symlink:".count))
                        try fm.createSymbolicLink(
                            atPath: qpHome.appendingPathComponent("current").path,
                            withDestinationPath: qpHome.appendingPathComponent("toolchains/quicksilver").appendingPathComponent(name).path
                        )
                    } else if item.hasPrefix("pending_tc_symlink:") {
                        let name = String(item.dropFirst("pending_tc_symlink:".count))
                        let hdir = qpHome.appendingPathComponent("tc_real/quicksilver/.history").appendingPathComponent(name)
                        try writeFile(hdir.appendingPathComponent("pending"), "v1\n")
                    } else if item.hasPrefix("pin_real_dir:") {
                        let name = String(item.dropFirst("pin_real_dir:".count))
                        let pinD = proj.appendingPathComponent(".quickpack/runtime")
                        slotDirs[name] = pinD
                        expectedLibs[name] = try makeSlot(pinD, markerKind: "normal")
                    } else if item.hasPrefix("store_symlink_to_pin:") {
                        let name = String(item.dropFirst("store_symlink_to_pin:".count))
                        let realStore = tmp.appendingPathComponent("real_store")
                        try fm.createDirectory(at: realStore, withIntermediateDirectories: true)
                        try fm.createSymbolicLink(atPath: realStore.appendingPathComponent("runtime").path, withDestinationPath: slotDirs[name]!.path)
                        try fm.createSymbolicLink(atPath: proj.appendingPathComponent(".quickpack").path, withDestinationPath: realStore.path)
                    } else if item.hasPrefix("pin_relative:") {
                        let name = String(item.dropFirst("pin_relative:".count))
                        try fm.createDirectory(at: proj.appendingPathComponent(".quickpack"), withIntermediateDirectories: true)
                        try fm.createSymbolicLink(
                            atPath: proj.appendingPathComponent(".quickpack/runtime").path,
                            withDestinationPath: "../../qp_home/toolchains/quicksilver/\(name)"
                        )
                    } else if item.hasPrefix("pin_to_file:") {
                        try fm.createDirectory(at: proj.appendingPathComponent(".quickpack"), withIntermediateDirectories: true)
                        try fm.createSymbolicLink(atPath: proj.appendingPathComponent(".quickpack/runtime").path, withDestinationPath: exLib.path)
                    } else if item.hasPrefix("home_slot:") {
                        let name = String(item.dropFirst("home_slot:".count))
                        let sdir = userHome.appendingPathComponent(".quickpack/toolchains/quicksilver").appendingPathComponent(name)
                        slotDirs["HOME_\(name)"] = sdir
                        expectedLibs["HOME_\(name)"] = try makeSlot(sdir, markerKind: "normal")
                    } else if item.hasPrefix("slot_outside:") {
                        let name = String(item.dropFirst("slot_outside:".count))
                        let sdir = tmp.appendingPathComponent("outside_slot")
                        slotDirs[name] = sdir
                        expectedLibs[name] = try makeSlot(sdir, markerKind: "normal")
                    } else if item.hasPrefix("pin:") {
                        let name = String(item.dropFirst("pin:".count))
                        try fm.createDirectory(at: proj.appendingPathComponent(".quickpack"), withIntermediateDirectories: true)
                        try fm.createSymbolicLink(atPath: proj.appendingPathComponent(".quickpack/runtime").path, withDestinationPath: slotDirs[name]!.path)
                    } else if item == "pin_dangling" {
                        try fm.createDirectory(at: proj.appendingPathComponent(".quickpack"), withIntermediateDirectories: true)
                        try fm.createSymbolicLink(
                            atPath: proj.appendingPathComponent(".quickpack/runtime").path,
                            withDestinationPath: qpHome.appendingPathComponent("toolchains/quicksilver/nonexistent").path
                        )
                    } else if item == "pin_outside" {
                        try fm.createDirectory(at: proj.appendingPathComponent(".quickpack"), withIntermediateDirectories: true)
                        try fm.createSymbolicLink(
                            atPath: proj.appendingPathComponent(".quickpack/runtime").path,
                            withDestinationPath: tmp.appendingPathComponent("outside_slot").path
                        )
                    } else if item.hasPrefix("pin_chained:") {
                        let name = String(item.dropFirst("pin_chained:".count))
                        let hop = qpHome.appendingPathComponent("link_hop")
                        try fm.createSymbolicLink(atPath: hop.path, withDestinationPath: slotDirs[name]!.path)
                        try fm.createDirectory(at: proj.appendingPathComponent(".quickpack"), withIntermediateDirectories: true)
                        try fm.createSymbolicLink(atPath: proj.appendingPathComponent(".quickpack/runtime").path, withDestinationPath: hop.path)
                    } else if item.hasPrefix("current:") {
                        let name = String(item.dropFirst("current:".count))
                        try fm.createSymbolicLink(atPath: qpHome.appendingPathComponent("current").path, withDestinationPath: slotDirs[name]!.path)
                    } else if item.hasPrefix("home_current:") {
                        let name = String(item.dropFirst("home_current:".count))
                        try fm.createSymbolicLink(
                            atPath: userHome.appendingPathComponent(".quickpack/current").path,
                            withDestinationPath: slotDirs["HOME_\(name)"]!.path
                        )
                    } else if item.hasPrefix("pending:") {
                        let name = String(item.dropFirst("pending:".count))
                        let hdir = qpHome.appendingPathComponent("toolchains/quicksilver/.history").appendingPathComponent(name)
                        try writeFile(hdir.appendingPathComponent("pending"), "v1\n")
                    } else if item.hasPrefix("journal:") {
                        let name = String(item.dropFirst("journal:".count))
                        let hdir = qpHome.appendingPathComponent("toolchains/quicksilver/.history").appendingPathComponent(name)
                        try writeFile(hdir.appendingPathComponent("journal"), "stage=x\n")
                    } else if item.hasPrefix("explicit:") {
                        let name = String(item.dropFirst("explicit:".count))
                        try writeFile(exLib, "explicit-stub\n")
                        expectedLibs[name] = exLib
                    } else if item == "intree_zigout" {
                        try writeFile(proj.appendingPathComponent("zig-out/lib").appendingPathComponent(libName), "intree-stub\n")
                    } else if item.hasPrefix("subdir:") {
                        let rel = String(item.dropFirst("subdir:".count))
                        try fm.createDirectory(at: tmp.appendingPathComponent(rel), withIntermediateDirectories: true)
                    } else {
                        XCTFail("unknown setup token '\(item)' in row \(row.id)")
                    }
                }
            }

            let slotA = slotDirs["A"] ?? qpHome.appendingPathComponent("toolchains/quicksilver/A")
            let slotBLib = expectedLibs["B"] ?? qpHome.appendingPathComponent("toolchains/quicksilver/B/lib").appendingPathComponent(libName)
            let replacements: [(String, String)] = [
                ("$QP_HOME", qpHome.path),
                ("$USER_HOME", userHome.path),
                ("$EX_REL_LIB", exRelLib),
                ("$EX_LIB", exLib.path),
                ("$MISSING_LIB", missingLib.path),
                ("$SLOT_A", slotA.path),
                ("$SLOT_B_LIB", slotBLib.path),
            ]
            var rowEnv: [String: String] = [:]
            if row.env != "-" {
                for rawKV in row.env.split(separator: ",") {
                    let kv = String(rawKV)
                    guard let eq = kv.firstIndex(of: "=") else {
                        XCTFail("malformed env entry '\(kv)' in row \(row.id)")
                        continue
                    }
                    let k = String(kv[..<eq])
                    var v = String(kv[kv.index(after: eq)...])
                    for (tok, repl) in replacements {
                        v = v.replacingOccurrences(of: tok, with: repl)
                    }
                    rowEnv[k] = v
                }
            }

            let cwdDir = tmp.appendingPathComponent(row.cwdRel)
            if row.pyExp == "error" {
                XCTAssertThrowsError(
                    try QuicksilverRuntime.findLibrary(explicitPath: nil, environment: rowEnv, currentDirectory: cwdDir.path),
                    "\(row.id): expected libraryNotFound"
                ) { err in
                    guard case QuicksilverError.libraryNotFound = err else {
                        XCTFail("\(row.id): expected QuicksilverError.libraryNotFound, got \(err)")
                        return
                    }
                }
            } else if row.pyExp.hasPrefix("selected:") {
                let wantKey = String(row.pyExp.dropFirst("selected:".count))
                let got = try QuicksilverRuntime.findLibrary(explicitPath: nil, environment: rowEnv, currentDirectory: cwdDir.path)
                XCTAssertTrue(got.hasPrefix("/"), "\(row.id): expected absolute path, got \(got)")
                XCTAssertEqual(
                    canonicalPath(got),
                    canonicalPath(expectedLibs[wantKey]!.path),
                    "\(row.id): wrong resolved library"
                )
            } else {
                XCTFail("unknown py_expect '\(row.pyExp)' in row \(row.id)")
            }
        }
    }

    func testB_ExplicitPathAndDynamicLoadMetadata() throws {
        // Explicit path fails closed without falling through to env.
        XCTAssertThrowsError(
            try QuicksilverRuntime.findLibrary(
                explicitPath: "/nonexistent/quicksilver-971/libquicksilver.dylib",
                environment: ProcessInfo.processInfo.environment,
                currentDirectory: FileManager.default.currentDirectoryPath
            )
        ) { err in
            guard case QuicksilverError.libraryNotFound = err else {
                XCTFail("expected libraryNotFound, got \(err)")
                return
            }
        }
        // Loading a non-library file fails closed with libraryLoadFailed.
        let badFile = FileManager.default.temporaryDirectory.appendingPathComponent("qs-bad-dylib-\(UUID().uuidString).dylib")
        try writeFile(badFile, "not a mach-o dylib\n")
        defer { try? FileManager.default.removeItem(at: badFile) }
        XCTAssertThrowsError(try QuicksilverRuntime.loadLibrary(at: badFile.path)) { err in
            guard case QuicksilverError.libraryLoadFailed = err else {
                XCTFail("expected libraryLoadFailed, got \(err)")
                return
            }
        }

        // Empty QPK_RUNTIME_LIB falls through to QUICKSILVER_LIB (does not join cwd + "").
        let stubTarget = FileManager.default.temporaryDirectory
            .appendingPathComponent("qs-empty-qpk-env-\(UUID().uuidString)")
            .appendingPathComponent(QuicksilverRuntime.libraryFilename)
        try writeFile(stubTarget, "stub\n")
        defer { try? FileManager.default.removeItem(at: stubTarget.deletingLastPathComponent()) }
        let resolvedFallthrough = try QuicksilverRuntime.findLibrary(
            explicitPath: nil,
            environment: ["QPK_RUNTIME_LIB": "", "QUICKSILVER_LIB": stubTarget.path],
            currentDirectory: FileManager.default.currentDirectoryPath
        )
        XCTAssertEqual(canonicalPath(resolvedFallthrough), canonicalPath(stubTarget.path))

        // Loading a library whose qs_abi_version() disagrees with the header fails closed with abiMismatch.
        let abiTmp = FileManager.default.temporaryDirectory.appendingPathComponent("qs-abi-stub-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: abiTmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: abiTmp) }
        let stubSrc = abiTmp.appendingPathComponent("stub.c")
        let stubDylib = abiTmp.appendingPathComponent(QuicksilverRuntime.libraryFilename)
        let wrongABI: UInt32 = QuicksilverRuntime.expectedABIVersion + 97
        try writeFile(stubSrc, """
        #include <stddef.h>
        #include <stdint.h>
        uint32_t qs_abi_version(void) { return \(wrongABI)u; }
        const char *qs_version_string(void) { return "0.0.0-stub"; }
        const char *qs_ext_last_error(void) { return ""; }
        int32_t qs_ext_init_backend(int32_t k) { (void)k; return 0; }
        int32_t qs_ext_shutdown(void) { return 0; }
        int32_t qs_backend_load(const char *p) { (void)p; return 0; }
        int32_t qs_backend_discover(void) { return 0; }
        int32_t qs_backend_is_loaded(uint8_t k) { (void)k; return 0; }
        const char *qs_backend_name(uint8_t k) { (void)k; return NULL; }
        void *qs_ext_arena_create(size_t n) { (void)n; return NULL; }
        void qs_ext_arena_destroy(void *a) { (void)a; }
        void qs_ext_arena_reset(void *a) { (void)a; }
        size_t qs_ext_arena_used(void *a) { (void)a; return 0; }
        size_t qs_ext_arena_high_water(void *a) { (void)a; return 0; }
        void *qs_ext_graph_create(void) { return NULL; }
        void qs_ext_graph_destroy(void *g) { (void)g; }
        size_t qs_ext_graph_cmd_count(void *g) { (void)g; return 0; }
        int32_t qs_ext_freeze(void) { return 0; }
        int32_t qs_ext_op_count(size_t *out) { (void)out; return 0; }
        int32_t qs_ext_has_op(const char *n) { (void)n; return 0; }
        int32_t qs_ext_list_ops(char *b, size_t c, size_t *w, size_t *r) { (void)b; (void)c; (void)w; (void)r; return 0; }
        """)
        let cc = Process()
        cc.executableURL = URL(fileURLWithPath: "/usr/bin/cc")
        cc.arguments = ["-shared", "-fPIC", stubSrc.path, "-o", stubDylib.path]
        try cc.run()
        cc.waitUntilExit()
        XCTAssertEqual(cc.terminationStatus, 0, "failed to compile ABI mismatch stub dylib")
        XCTAssertThrowsError(try QuicksilverRuntime.loadLibrary(at: stubDylib.path)) { err in
            XCTAssertEqual(
                err as? QuicksilverError,
                .abiMismatch(expected: QuicksilverRuntime.expectedABIVersion, actual: wrongABI)
            )
        }
        XCTAssertNil(QuicksilverRuntime.loadedLibraryPath)

        // Default resolution loads real libquicksilver dynamically and records its path.
        let expectedPath = try QuicksilverRuntime.findLibrary()
        try QuicksilverRuntime.loadLibrary()
        XCTAssertEqual(QuicksilverRuntime.loadedLibraryPath, expectedPath)
    }

    func testStructABISizes() {
        XCTAssertEqual(MemoryLayout<QsTensorView>.size, 136)
        XCTAssertEqual(MemoryLayout<QsOpContext>.size, 96)
        XCTAssertEqual(MemoryLayout<QsOpDesc>.size, 312)
    }

    func testVersionAndABI() throws {
        try QuicksilverRuntime.verifyABI()
        XCTAssertEqual(try QuicksilverRuntime.abiVersion, QuicksilverRuntime.expectedABIVersion)
        XCTAssertEqual(try QuicksilverRuntime.version, QuicksilverRuntime.expectedVersionString)
    }

    func testBackendDiscovery() throws {
        XCTAssertEqual(BackendKind.metal.rawValue, Int32(QS_BACKEND_METAL.rawValue))
        XCTAssertEqual(BackendKind.cuda.rawValue, Int32(QS_BACKEND_CUDA.rawValue))
        XCTAssertEqual(BackendKind.hip.rawValue, Int32(QS_BACKEND_HIP.rawValue))
        XCTAssertEqual(BackendKind.rdna4HSA.rawValue, Int32(QS_BACKEND_RDNA4_HSA.rawValue))

        let count = try QuicksilverRuntime.discoverBackends()
        XCTAssertGreaterThanOrEqual(count, 0)
        for kind in BackendKind.allCases {
            _ = try QuicksilverRuntime.isBackendLoaded(kind)
            _ = try QuicksilverRuntime.backendName(kind)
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
