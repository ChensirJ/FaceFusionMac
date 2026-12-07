// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "FaceFusionMac",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "FaceFusionMac", targets: ["FaceFusionMac"])
    ],
    targets: [
        .executableTarget(
            name: "FaceFusionMac",
            path: "Sources/FaceFusionMac"
        )
    ]
)
