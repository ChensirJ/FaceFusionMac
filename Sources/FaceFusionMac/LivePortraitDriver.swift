import CoreGraphics
import Foundation
import ImageIO

/// Long-lived local LivePortrait ONNX neural driving worker.
/// Takes a single FLUX.2 head-swapped anchor image and animates its eyes, eyebrows,
/// lips, and 3D head pose in real time using the original video frames as the driver.
final class LivePortraitDriverSession {
    private let language: AppLanguage
    private let workDir: URL
    private let sourceFile: URL
    private let drivingCropFile: URL
    private let drivingRawFile: URL
    private let outputFile: URL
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
        self.outputFile = work.appendingPathComponent("driven_out.png")
        self.outputRawFile = work.appendingPathComponent("driven_256.rgba")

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
        try sendRequest(req)
        guard let resp = readResponseLine(), (resp["ok"] as? Bool) == true else {
            let msg = (readResponseLine()?["error"] as? String) ?? "anchor init failed"
            throw Self.failure("LivePortrait anchor init failed: \(msg)", "LivePortrait 首帧初始化失败：\(msg)", language: language)
        }
    }

    /// Drives the anchor head using the current frame's dynamic face crop and returns ONLY the 256×256 driven head patch
    /// via zero-compression raw RGBA8 bytes (eliminates 2× PNG zlib encode/decode per frame).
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
        try sendRequest(req)
        guard let resp = readResponseLine(), (resp["ok"] as? Bool) == true else {
            throw Self.failure("LivePortrait frame driving failed.", "LivePortrait 帧驱动失败。", language: language)
        }
        guard let outData = try? Data(contentsOf: outputRawFile),
              outData.count == 256 * 256 * 4,
              let provider = CGDataProvider(data: outData as CFData),
              let img = CGImage(
                width: 256, height: 256,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: 256 * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else {
            throw Self.failure("Could not decode LivePortrait frame.", "无法读取 LivePortrait 渲染帧。", language: language)
        }
        return (img, rect)
    }

    func driveFrame(_ drivingFrame: CGImage) throws -> CGImage {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed, process.isRunning else {
            throw Self.failure("LivePortrait driver cancelled.", "LivePortrait 驱动已取消。", language: language)
        }
        guard let driving256 = Self.cropAndResize256(drivingFrame, rect: cropRect) else {
            return drivingFrame
        }
        try MediaProcessor.saveImage(driving256, to: drivingCropFile)

        let req: [String: Any] = [
            "op": "drive",
            "driving_crop_path": drivingCropFile.path,
            "output_path": outputFile.path
        ]
        try sendRequest(req)
        guard let resp = readResponseLine(), (resp["ok"] as? Bool) == true else {
            throw Self.failure("LivePortrait frame driving failed.", "LivePortrait 帧驱动失败。", language: language)
        }
        guard let bytes = try? Data(contentsOf: outputFile),
              let src = CGImageSourceCreateWithData(bytes as CFData, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary) else {
            throw Self.failure("Could not decode LivePortrait frame.", "无法读取 LivePortrait 渲染帧。", language: language)
        }
        return img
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

    private func sendRequest(_ payload: [String: Any]) throws {
        var data = try JSONSerialization.data(withJSONObject: payload)
        data.append(0x0A)
        stdinPipe.fileHandleForWriting.write(data)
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

                    mask = np.zeros((side, side), dtype=np.float32)
                    pad = max(8, side // 12)
                    mask[pad:side-pad, pad:side-pad] = 1.0
                    mask = cv2.GaussianBlur(mask, (0, 0), pad * 0.45)[..., None]

                    state.update({
                        "src": src, "x0": x0, "y0": y0, "side": side, "mask": mask,
                        "fv_s": fv_s, "R_s": R_s, "ss": ss, "ts": ts, "exps": exps, "xcs": xcs, "kp_s": kp_s,
                        "R_d0": R_d0, "s0": s0, "t0": t0, "exp0": exp0,
                        "prev_kp": None,
                    })
                    emit({"ok": True})
                elif op == "drive" or op == "drive_patch" or op == "drive_patch_raw":
                    if op == "drive_patch_raw":
                        raw = np.fromfile(req["driving_raw_path"], dtype=np.uint8).reshape(256, 256, 4)
                        di_in = (raw[:, :, :3].astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None]
                    else:
                        d = cv2.imread(req["driving_crop_path"], cv2.IMREAD_COLOR)
                        di_in = to_tensor(d)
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

                    if op == "drive_patch_raw":
                        gen_rgb = np.clip(gen.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
                        out_rgba = np.empty((256, 256, 4), dtype=np.uint8)
                        out_rgba[:, :, :3] = gen_rgb
                        out_rgba[:, :, 3] = 255
                        out_rgba.tofile(req["output_raw_path"])
                        emit({"ok": True})
                    elif op == "drive_patch":
                        gen_bgr = np.clip(gen.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
                        cv2.imwrite(req["output_path"], gen_bgr)
                        emit({"ok": True})
                    else:
                        gen_bgr = np.clip(gen.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
                        side = state["side"]
                        x0, y0 = state["x0"], state["y0"]
                        mask = state["mask"]
                        out = state["src"].copy()
                        gen_resized = cv2.resize(gen_bgr, (side, side), interpolation=cv2.INTER_CUBIC)
                        patch = out[y0:y0+side, x0:x0+side].astype(np.float32)
                        out[y0:y0+side, x0:x0+side] = np.clip(gen_resized.astype(np.float32) * mask + patch * (1.0 - mask), 0, 255).astype(np.uint8)
                        cv2.imwrite(req["output_path"], out)
                        emit({"ok": True})
                else:
                    emit({"ok": False, "error": f"Unknown op: {op}"})
            except Exception as exc:
                emit({"ok": False, "error": str(exc)})


    if __name__ == "__main__":
        main()
    """
}
