import CoreGraphics
import Foundation

/// Long-lived local LivePortrait ONNX neural driving worker.
/// Takes a single FLUX.2 head-swapped anchor image and animates its eyes, eyebrows,
/// lips, and 3D head pose in real time using the original video frames as the driver.
final class LivePortraitDriverSession {
    private let language: AppLanguage
    private let workDir: URL
    private let sourceFile: URL
    private let drivingCropFile: URL
    private let drivingRawFile: URL
    private let outputRawFile: URL
    private let process: Process
    private let stdinPipe: Pipe
    private let stdoutPipe: Pipe
    private let lock = NSLock()
    private var stdoutBuffer = Data()
    private var isClosed = false
    private var cropRect: CGRect = .zero

    static func resolveModelDirectory(language: AppLanguage) throws -> (python: URL, modelDir: URL) {
        let runtime = try HeadGeneration.resolveRuntime(language: language)
        let manager = FileManager.default
        let candidates = [
            runtime.root.appendingPathComponent("live_portrait", isDirectory: true),
            Bundle.main.resourceURL?.appendingPathComponent("Models/live_portrait", isDirectory: true)
        ].compactMap { $0 }

        let required = [
            "live_portrait_feature_extractor.onnx",
            "live_portrait_motion_extractor.onnx",
            "live_portrait_generator.onnx",
            "live_portrait_stitcher.onnx"
        ]
        for dir in candidates {
            if required.allSatisfy({ manager.fileExists(atPath: dir.appendingPathComponent($0).path) }) {
                return (runtime.python, dir)
            }
        }
        throw NSError(
            domain: "FaceFusionMac.LivePortraitDriver",
            code: 1,
            userInfo: [
                NSLocalizedDescriptionKey: language.t(
                    "LivePortrait ONNX models not found under HeadRuntime/live_portrait/.",
                    "未找到 LivePortrait 驱动模型（需位于 HeadRuntime/live_portrait/ 目录）。"
                )
            ]
        )
    }

    init(language: AppLanguage) throws {
        self.language = language
        let (python, modelDir) = try Self.resolveModelDirectory(language: language)
        let manager = FileManager.default
        let work = manager.temporaryDirectory.appendingPathComponent("FaceFusionLP-\(UUID().uuidString)")
        try manager.createDirectory(at: work, withIntermediateDirectories: true)
        self.workDir = work
        self.sourceFile = work.appendingPathComponent("anchor_source.png")
        self.drivingCropFile = work.appendingPathComponent("driving_256.png")
        self.drivingRawFile = work.appendingPathComponent("driving_256.rgba")
        self.outputRawFile = work.appendingPathComponent("driven.rgba")

        let scriptURL = work.appendingPathComponent("lp_worker.py")
        try Self.pythonWorkerSource.write(to: scriptURL, atomically: true, encoding: .utf8)

        let proc = Process()
        proc.executableURL = python
        proc.qualityOfService = .userInitiated
        proc.arguments = ["-u", scriptURL.path, "--models", modelDir.path]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = "6"
        proc.environment = env
        proc.currentDirectoryURL = work

        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice

        self.process = proc
        self.stdinPipe = inPipe
        self.stdoutPipe = outPipe

        do {
            try proc.run()
            guard let ready = readResponseLine(), (ready["ready"] as? Bool) == true else {
                throw Self.failure("LivePortrait driver worker failed to start.", "LivePortrait 驱动进程启动失败。", language: language)
            }
        } catch {
            close()
            throw error
        }
    }

    deinit {
        close()
    }

    static func headCropRect(for faceBox: CGRect, imageWidth imgW: CGFloat, imageHeight imgH: CGFloat) -> CGRect {
        // Wide square crop covering the whole head, jaw, and hairline (~2.25x face width).
        let side = min(min(imgW, imgH), max(faceBox.width, faceBox.height) * 2.25)
        let cx = faceBox.midX
        let cy = faceBox.midY - faceBox.height * 0.08
        let x0 = min(max(0, cx - side * 0.5), max(0, imgW - side))
        let y0 = min(max(0, cy - side * 0.5), max(0, imgH - side))
        return CGRect(x: floor(x0), y: floor(y0), width: max(16, floor(side)), height: max(16, floor(side)))
    }

    /// Initializes (or re-initializes on scene cut) the LivePortrait source appearance volume and reference driving pose.
    func setAnchor(sourceHead: CGImage, drivingAnchor: CGImage, faceBox: CGRect) throws {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed, process.isRunning else {
            throw Self.failure("LivePortrait driver session is closed.", "LivePortrait 驱动会话已关闭。", language: language)
        }

        let rect = Self.headCropRect(
            for: faceBox,
            imageWidth: CGFloat(sourceHead.width),
            imageHeight: CGFloat(sourceHead.height)
        )
        self.cropRect = rect

        try MediaProcessor.saveImage(sourceHead, to: sourceFile)
        guard let driving256 = Self.cropAndResize256(drivingAnchor, rect: rect) else {
            throw Self.failure("Could not crop anchor driving frame.", "无法裁剪首帧驱动画面。", language: language)
        }
        try MediaProcessor.saveImage(driving256, to: drivingCropFile)

        let req: [String: Any] = [
            "op": "init_anchor",
            "source_path": sourceFile.path,
            "driving_crop_path": drivingCropFile.path,
            "crop": [Int(rect.minX), Int(rect.minY), Int(rect.width)]
        ]
        _ = try request(req, stage: language.t("anchor initialization", "首帧初始化"))
    }

    /// The motion extractor consumes 256x256. The generator returns its own native resolution.
    /// Transport the patch as raw RGBA8, not PNG, and validate the dimensions before decoding.
    func driveFramePatch(_ drivingFrame: CGImage, faceBox: CGRect?) throws -> (patch: CGImage, cropRect: CGRect)? {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed, process.isRunning else {
            throw Self.failure("LivePortrait driver cancelled.", "LivePortrait 驱动已取消。", language: language)
        }
        let rect: CGRect
        if let faceBox {
            rect = Self.headCropRect(
                for: faceBox,
                imageWidth: CGFloat(drivingFrame.width),
                imageHeight: CGFloat(drivingFrame.height)
            )
        } else {
            rect = self.cropRect
        }
        guard let rawRGBA = Self.cropAndResize256RawRGBA(drivingFrame, rect: rect) else {
            return nil
        }
        try rawRGBA.write(to: drivingRawFile, options: .atomic)

        let req: [String: Any] = [
            "op": "drive_patch_raw",
            "driving_raw_path": drivingRawFile.path,
            "output_raw_path": outputRawFile.path
        ]
        let response = try request(req, stage: language.t("frame driving", "帧驱动"))
        guard let width = response["width"] as? Int, let height = response["height"] as? Int,
              width == height, (1...2048).contains(width) else {
            throw Self.failure("Invalid LivePortrait patch dimensions.", "LivePortrait 输出图块尺寸异常。", language: language)
        }
        let rowBytes = width * 4
        guard let outData = try? Data(contentsOf: outputRawFile),
              outData.count == rowBytes * height,
              let provider = CGDataProvider(data: outData as CFData),
              let img = CGImage(
                width: width, height: height,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: rowBytes,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else {
            throw Self.failure("Could not decode LivePortrait frame.", "无法读取 LivePortrait 渲染帧。", language: language)
        }
        return (img, rect)
    }

    func cancel() {
        if process.isRunning {
            process.terminate()
        }
    }

    func close() {
        lock.lock()
        let already = isClosed
        isClosed = true
        lock.unlock()
        guard !already else { return }

        if process.isRunning {
            if let quit = try? JSONSerialization.data(withJSONObject: ["op": "quit"]) {
                var d = quit
                d.append(0x0A)
                try? stdinPipe.fileHandleForWriting.write(contentsOf: d)
            }
            try? stdinPipe.fileHandleForWriting.close()
            let deadline = Date().addingTimeInterval(0.5)
            while process.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.02)
            }
            if process.isRunning {
                process.terminate()
            }
        }
        try? stdoutPipe.fileHandleForReading.close()
        try? FileManager.default.removeItem(at: workDir)
    }

    // One request has exactly one reply, including on failure. Never block waiting
    // for a second line to obtain the error contained in the first one.
    private func request(_ payload: [String: Any], stage: String) throws -> [String: Any] {
        var data = try JSONSerialization.data(withJSONObject: payload)
        data.append(0x0A)
        try stdinPipe.fileHandleForWriting.write(contentsOf: data)
        let reply = readResponseLine()
        guard let reply, reply["ok"] as? Bool == true else {
            let message = reply?["error"] as? String ?? language.t("worker disconnected", "驱动进程已断开")
            let detail = String(message.prefix(400))
            throw Self.failure("LivePortrait \(stage) failed: \(detail)", "LivePortrait \(stage)失败：\(detail)", language: language)
        }
        return reply
    }

    private func readResponseLine() -> [String: Any]? {
        let handle = stdoutPipe.fileHandleForReading
        while true {
            if let nl = stdoutBuffer.firstIndex(of: 0x0A) {
                let line = stdoutBuffer.subdata(in: stdoutBuffer.startIndex..<nl)
                stdoutBuffer.removeSubrange(stdoutBuffer.startIndex...nl)
                if line.isEmpty { continue }
                if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                    return obj
                }
                continue
            }
            let chunk = handle.availableData
            if chunk.isEmpty { return nil }
            stdoutBuffer.append(chunk)
        }
    }

    private static func cropAndResize256(_ image: CGImage, rect: CGRect) -> CGImage? {
        let bounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        let clamped = rect.intersection(bounds)
        guard !clamped.isEmpty, let cropped = image.cropping(to: clamped) else { return nil }
        return HeadGeneration.resized(cropped, width: 256, height: 256)
    }

    private static func cropAndResize256RawRGBA(_ image: CGImage, rect: CGRect) -> Data? {
        let bounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        let clamped = rect.intersection(bounds)
        guard !clamped.isEmpty, let cropped = image.cropping(to: clamped) else { return nil }
        var bytes = [UInt8](repeating: 255, count: 256 * 256 * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &bytes, width: 256, height: 256,
            bitsPerComponent: 8, bytesPerRow: 256 * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .medium
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: 256, height: 256))
        return Data(bytes)
    }

    private static func failure(_ en: String, _ zh: String, language: AppLanguage) -> NSError {
        NSError(domain: "FaceFusionMac.LivePortraitDriver", code: 1,
                userInfo: [NSLocalizedDescriptionKey: language.t(en, zh)])
    }

    private static let pythonWorkerSource = """
    import argparse
    import json
    import os
    import sys
    import cv2
    import numpy as np
    import onnxruntime as ort


    def emit(obj):
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\\n")
        sys.stdout.flush()


    def create_rotation(pitch, yaw, roll):
        p, y, r = np.radians(pitch), np.radians(yaw), np.radians(roll)
        rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]], dtype=np.float32)
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]], dtype=np.float32)
        rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]], dtype=np.float32)
        return (rz @ ry @ rx).astype(np.float32)


    def to_tensor(bgr256):
        return (bgr256[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--models", required=True)
        args = parser.parse_args()

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 4)))
        avail = set(ort.get_available_providers())
        use_coreml = "CoreMLExecutionProvider" in avail

        def load(name):
            path = os.path.join(args.models, name)
            if use_coreml:
                try:
                    return ort.InferenceSession(
                        path,
                        sess_options=opts,
                        providers=[
                            ("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}),
                            "CPUExecutionProvider",
                        ],
                    )
                except Exception:
                    pass
            return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])

        feat_sess = load("live_portrait_feature_extractor.onnx")
        mot_sess = load("live_portrait_motion_extractor.onnx")
        gen_sess = load("live_portrait_generator.onnx")
        stitch_sess = load("live_portrait_stitcher.onnx")

        state = {}
        emit({"ready": True})

        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                op = req.get("op")
                if op == "quit":
                    break
                elif op == "init_anchor":
                    src = cv2.imread(req["source_path"], cv2.IMREAD_COLOR)
                    d0 = cv2.imread(req["driving_crop_path"], cv2.IMREAD_COLOR)
                    x0, y0, side = [int(v) for v in req["crop"]]
                    src_crop = cv2.resize(src[y0:y0+side, x0:x0+side], (256, 256), interpolation=cv2.INTER_AREA)

                    s_in = to_tensor(src_crop)
                    d0_in = to_tensor(d0)
                    fv_s = feat_sess.run(None, {"input": s_in})[0].astype(np.float32)
                    ps, ys, rs, ss, ts, exps, xcs = mot_sess.run(None, {"input": s_in})
                    R_s = create_rotation(float(np.squeeze(ps)), float(np.squeeze(ys)), float(np.squeeze(rs)))
                    kp_s = (ss * (xcs @ R_s.T + exps) + ts).astype(np.float32)

                    p0, y0a, r0, s0, t0, exp0, _ = mot_sess.run(None, {"input": d0_in})
                    R_d0 = create_rotation(float(np.squeeze(p0)), float(np.squeeze(y0a)), float(np.squeeze(r0)))

                    state.update({
                        "fv_s": fv_s, "R_s": R_s, "ss": ss, "ts": ts, "exps": exps, "xcs": xcs, "kp_s": kp_s,
                        "R_d0": R_d0, "s0": s0, "t0": t0, "exp0": exp0,
                        "prev_kp": None,
                    })
                    emit({"ok": True})
                elif op == "drive_patch_raw":
                    raw = np.fromfile(req["driving_raw_path"], dtype=np.uint8).reshape(256, 256, 4)
                    di_in = (raw[:, :, :3].astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None]
                    pi, yi, ri, si, ti, expi, _ = mot_sess.run(None, {"input": di_in})
                    R_di = create_rotation(float(np.squeeze(pi)), float(np.squeeze(yi)), float(np.squeeze(ri)))

                    R_new = (R_di @ state["R_d0"].T) @ state["R_s"]
                    exp_new = state["exps"] + (expi - state["exp0"])
                    s_new = state["ss"] * np.clip(si / np.maximum(state["s0"], 1e-4), 0.88, 1.12)
                    t_new = state["ts"] + np.clip(ti - state["t0"], -0.15, 0.15)
                    kp_new = (s_new * (state["xcs"] @ R_new.T + exp_new) + t_new).astype(np.float32)

                    # Mild temporal smoothing on 3D keypoints to remove micro-jitter without lag
                    if state["prev_kp"] is not None:
                        delta = float(np.max(np.abs(kp_new - state["prev_kp"])))
                        alpha = 0.88 if delta > 0.035 else 0.70
                        kp_new = (state["prev_kp"] * (1.0 - alpha) + kp_new * alpha).astype(np.float32)
                    state["prev_kp"] = kp_new

                    kp_stitched = stitch_sess.run(None, {"target": state["kp_s"], "source": kp_new})[0].astype(np.float32)
                    gen = gen_sess.run(None, {
                        "feature_volume": state["fv_s"],
                        "source": kp_stitched,
                        "target": state["kp_s"],
                    })[0][0]

                    gen_rgb = np.clip(gen.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
                    h, w, channels = gen_rgb.shape
                    if channels != 3 or h != w or not 1 <= w <= 2048:
                        raise ValueError(f"Invalid LivePortrait output shape: {gen_rgb.shape}")
                    out_rgba = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2RGBA)
                    out_rgba.tofile(req["output_raw_path"])
                    emit({"ok": True, "width": w, "height": h})
                else:
                    emit({"ok": False, "error": f"Unknown op: {op}"})
            except Exception as exc:
                emit({"ok": False, "error": str(exc)})


    if __name__ == "__main__":
        main()
    """
}
