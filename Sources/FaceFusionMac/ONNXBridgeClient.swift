import AppKit
import CoreGraphics
import Darwin
import Foundation

/// Lazy-started persistent local worker for DDColor (Colorizer), FRAN (Age Modifier),
/// and LivePortrait (Face Editor / Expression Restorer).
/// Runs completely silently in the background with zero browser/Gradio overhead.
final class ONNXBridgeClient {
    static let shared = ONNXBridgeClient()

    private let lock = NSLock()
    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private var stdoutBuffer = Data()
    private(set) var lastError: String?

    private let pythonPath: String?
    private let scriptPath: String?

    private init() {
        signal(SIGPIPE, SIG_IGN)
        self.pythonPath = Self.resolvePythonPath()
        self.scriptPath = Self.resolveScriptPath()
    }

    deinit {
        shutdown()
    }

    private static func resolvePythonPath() -> String? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let envPy = ProcessInfo.processInfo.environment["FACEFUSION_PYTHON"], !envPy.isEmpty {
            candidates.append(envPy)
        }
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        candidates.append(appParent.appendingPathComponent(".converter_venv/bin/python").path)
        candidates.append(appParent.appendingPathComponent(".venv/bin/python").path)
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        candidates.append(cwd.appendingPathComponent(".converter_venv/bin/python").path)
        candidates.append(cwd.appendingPathComponent(".venv/bin/python").path)
        candidates.append((NSHomeDirectory() as NSString).appendingPathComponent("PycharmProjects/facefusion/.venv/bin/python"))
        candidates.append("/opt/homebrew/bin/python3")
        candidates.append("/usr/local/bin/python3")
        candidates.append("/usr/bin/python3")
        return candidates.first { fm.isExecutableFile(atPath: $0) }
    }

    private static func resolveScriptPath() -> String? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let res = Bundle.main.resourceURL?.appendingPathComponent("native_onnx_bridge.py") {
            candidates.append(res.path)
        }
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        candidates.append(appParent.appendingPathComponent("scripts/native_onnx_bridge.py").path)
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        candidates.append(cwd.appendingPathComponent("scripts/native_onnx_bridge.py").path)
        return candidates.first { fm.fileExists(atPath: $0) }
    }

    func shutdown() {
        lock.lock()
        defer { lock.unlock() }
        resetProcessLocked()
    }

    private func resetProcessLocked() {
        if let p = process, p.isRunning {
            p.terminate()
        }
        try? stdinPipe?.fileHandleForWriting.close()
        try? stdoutPipe?.fileHandleForReading.close()
        process = nil
        stdinPipe = nil
        stdoutPipe = nil
        stdoutBuffer.removeAll(keepingCapacity: false)
    }

    private func ensureStartedLocked() throws {
        if let p = process, p.isRunning { return }
        resetProcessLocked()

        guard let pythonPath, FileManager.default.isExecutableFile(atPath: pythonPath),
              let scriptPath, FileManager.default.fileExists(atPath: scriptPath)
        else {
            throw NSError(domain: "ONNXBridgeClient", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "未找到本地 Python 桥接环境（可设置 FACEFUSION_PYTHON 环境变量）"
            ])
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = [scriptPath]
        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice
        try proc.run()

        self.process = proc
        self.stdinPipe = inPipe
        self.stdoutPipe = outPipe
        self.stdoutBuffer = Data()
    }

    func run(op: String, image: CGImage, extra: [String: Any]) -> CGImage? {
        lock.lock()
        defer { lock.unlock() }

        do {
            try ensureStartedLocked()
            let tmpDir = FileManager.default.temporaryDirectory
            let uid = UUID().uuidString
            let inURL = tmpDir.appendingPathComponent("ff_in_\(uid).png")
            let outURL = tmpDir.appendingPathComponent("ff_out_\(uid).png")
            defer {
                try? FileManager.default.removeItem(at: inURL)
                try? FileManager.default.removeItem(at: outURL)
            }

            try MediaProcessor.saveImage(image, to: inURL)

            var payload: [String: Any] = [
                "op": op,
                "input_path": inURL.path,
                "output_path": outURL.path
            ]
            for (k, v) in extra { payload[k] = v }

            var jsonData = try JSONSerialization.data(withJSONObject: payload)
            jsonData.append(0x0A) // newline
            try stdinPipe?.fileHandleForWriting.write(contentsOf: jsonData)

            guard let lineData = readLineLocked() else {
                lastError = "本地桥接进程意外退出，将在下次调用时自动重启"
                resetProcessLocked()
                return nil
            }
            guard let resp = try JSONSerialization.jsonObject(with: lineData) as? [String: Any],
                  resp["ok"] as? Bool == true,
                  let nsImg = NSImage(contentsOf: outURL),
                  let outCG = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil)
            else {
                let errMsg = (try? JSONSerialization.jsonObject(with: lineData) as? [String: Any])?["error"] as? String
                lastError = errMsg ?? "本地桥接处理失败"
                return nil
            }
            lastError = nil
            return outCG
        } catch {
            lastError = error.localizedDescription
            resetProcessLocked()
            return nil
        }
    }

    private func readLineLocked() -> Data? {
        guard let handle = stdoutPipe?.fileHandleForReading else { return nil }
        while true {
            if let nlRange = stdoutBuffer.firstRange(of: Data([0x0A])) {
                let line = stdoutBuffer.subdata(in: 0..<nlRange.lowerBound)
                stdoutBuffer.removeSubrange(0..<nlRange.upperBound)
                return line
            }
            let chunk = handle.availableData
            if chunk.isEmpty { return nil }
            stdoutBuffer.append(chunk)
        }
    }
}
