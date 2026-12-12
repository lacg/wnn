// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "WNNDashboard",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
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
    ]
)
