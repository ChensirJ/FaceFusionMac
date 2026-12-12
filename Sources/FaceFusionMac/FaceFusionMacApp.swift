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
            HeadGeneration.releaseSharedSession()
        }
    }

    var body: some Scene {
        WindowGroup("FaceFusionMac Studio") {
            ContentView()
                .frame(minWidth: 980, idealWidth: 1180, minHeight: 680, idealHeight: 780)
        }
        .windowResizability(.contentMinSize)
    }
}
