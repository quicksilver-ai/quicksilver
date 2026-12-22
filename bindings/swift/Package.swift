// swift-tools-version: 5.9
// Quicksilver SwiftPM bindings wrapping the versioned C ABI (`../../include/quicksilver.h`).
//
// Build/test against a locally built `libquicksilver.dylib` (loaded dynamically via `dlopen`):
//   zig build lib -Doptimize=ReleaseFast
//   QUICKSILVER_LIB="$PWD/zig-out/lib/libquicksilver.dylib" swift test --package-path bindings/swift

import PackageDescription

let package = Package(
    name: "Quicksilver",
    platforms: [
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "QuicksilverSwift",
            targets: ["Quicksilver"]
        ),
    ],
    targets: [
        .systemLibrary(
            name: "CQuicksilver",
            path: "Sources/CQuicksilver"
        ),
        .target(
            name: "Quicksilver",
            dependencies: ["CQuicksilver"],
            path: "Sources/Quicksilver"
        ),
        .testTarget(
            name: "QuicksilverTests",
            dependencies: ["Quicksilver"],
            path: "Tests/QuicksilverTests"
        ),
    ]
)
