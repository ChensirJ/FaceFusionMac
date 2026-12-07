import AppKit
import SwiftUI

@main
struct FaceFusionMacApp: App {
    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { _ in
            ONNXBridgeClient.shared.shutdown()
        }
    }

    var body: some Scene {
        WindowGroup("FaceFusion Mac Studio · 原生 CoreML 工作台") {
            ContentView()
                .frame(minWidth: 980, idealWidth: 1180, minHeight: 680, idealHeight: 780)
        }
        .windowResizability(.contentMinSize)
    }
}
