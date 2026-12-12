// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "WNNDashboard",
    platforms: [
        .iOS(.v26),
        .macOS(.v26)
    ],
    products: [
        .library(
            name: "WNNDashboard",
            targets: ["WNNDashboard"]
        )
    ],
    dependencies: [
        .package(url: "https://github.com/jpsim/Yams", exact: "6.2.2")
    ],
    targets: [
        .target(
            name: "WNNDashboard",
            dependencies: [
                .product(name: "Yams", package: "Yams")
            ],
            resources: [
                .process("Resources")
            ]
        )
    ],
    swiftLanguageModes: [.v5]   // tools 6.2 for the iOS / macOS 26 platforms; the sources stay in Swift 5 mode
)
