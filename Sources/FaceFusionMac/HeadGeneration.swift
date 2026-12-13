import CoreGraphics
import Foundation
import ImageIO

enum HeadGeneration {
    static func makePrompt(removeTargetEyewear: Bool) -> String {
        if removeTargetEyewear {
            return """
            head_swap: Keep Picture 1 as the base. Transfer the exact whole head from Picture 2, including \
            its full hair, hairline, bare face without any glasses, facial shape and features. \
            Completely erase and remove all eyeglasses, thin metal rims, temple arms, nose pads, \
            lens reflections, and earphones from Picture 1; the face must have zero glasses anywhere \
            on the eyes, cheeks, or temples. Match the head position, size, pose and scene \
            lighting of Picture 1. Join the jaw to the original neck. Restore only the background exposed \
            by the old head. The gray areas in Picture 2 are only a mask guide. Do not copy any \
            clothes, shoulders, or background from Picture 2. Keep the framing and body in Picture 1 fixed.
            """
        }
        return """
        head_swap: Keep Picture 1 as the base. Transfer the exact whole head from Picture 2, including \
        its hair, hairline, facial shape and features. Match the head position, size, pose and scene \
        lighting of Picture 1. Join the jaw to the original neck. Restore only the background exposed \
        by the old head. The gray areas in Picture 2 are only a mask guide. Do not copy any \
        clothes, shoulders, or background from Picture 2. Keep the framing and body in Picture 1 fixed.
        """
    }

    struct RuntimePaths {
        let root: URL
        let python: URL
        let editor: URL
        let model: URL
        let adapter: URL
    }

    static let userDefaultsKey = "FaceFusionHeadRuntime"

    private static let sharedLock = NSLock()
    private static let sharedRenderLock = NSLock()
    private static var sharedSession: HeadGenerationSession?
    private static var sharedActiveCalls = 0
    private static var sharedIdleWorkItem: DispatchWorkItem?
    private static let sharedIdleTimeoutSec: TimeInterval = 300

    static func setCustomRuntimePath(_ path: String?) {
        if let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            UserDefaults.standard.set(path, forKey: userDefaultsKey)
        } else {
            UserDefaults.standard.removeObject(forKey: userDefaultsKey)
        }
        releaseSharedSession()
    }

    static func releaseSharedSession() {
        sharedLock.lock()
        sharedIdleWorkItem?.cancel()
        sharedIdleWorkItem = nil
        let existing = sharedSession
        sharedSession = nil
        sharedLock.unlock()
        existing?.close()
    }

    /// Releases the shared FLUX.2 worker only when no photo or video head-swap call is actively using it.
    static func releaseSharedSessionIfIdle() {
        sharedLock.lock()
        guard sharedActiveCalls == 0 else {
            sharedLock.unlock()
            return
        }
        sharedIdleWorkItem?.cancel()
        sharedIdleWorkItem = nil
        let existing = sharedSession
        sharedSession = nil
        sharedLock.unlock()
        existing?.close()
    }

    private static func scheduleSharedIdleCleanup() {
        sharedLock.lock()
        sharedIdleWorkItem?.cancel()
        let item = DispatchWorkItem {
            releaseSharedSessionIfIdle()
        }
        sharedIdleWorkItem = item
        sharedLock.unlock()
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + sharedIdleTimeoutSec, execute: item)
    }

    static func validateRuntime(at path: String) -> RuntimePaths? {
        let expanded = (path as NSString).expandingTildeInPath
        let manager = FileManager.default
        let runtime = URL(fileURLWithPath: expanded, isDirectory: true)
        let python = runtime.appendingPathComponent("venv/bin/python")
        let editor = runtime.appendingPathComponent("venv/bin/mflux-generate-flux2-edit")
        let model = runtime.appendingPathComponent("klein-4b-4bit")
        let adapter = runtime.appendingPathComponent("head-swap.safetensors")
        guard manager.isExecutableFile(atPath: python.path),
              [editor, model, adapter].allSatisfy({ manager.fileExists(atPath: $0.path) }) else {
            return nil
        }
        return RuntimePaths(root: runtime, python: python, editor: editor, model: model, adapter: adapter)
    }

    static func detectRuntimePath() -> String? {
        let manager = FileManager.default
        let home = manager.homeDirectoryForCurrentUser.path
        var candidates: [String] = []
        if let env = ProcessInfo.processInfo.environment["FACEFUSION_HEAD_RUNTIME"], !env.isEmpty {
            candidates.append(env)
        }
        if let saved = UserDefaults.standard.string(forKey: userDefaultsKey), !saved.isEmpty {
            candidates.append(saved)
        }
        if let plist = Bundle.main.object(forInfoDictionaryKey: "FaceFusionHeadRuntime") as? String, !plist.isEmpty {
            candidates.append(plist)
        }
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("HeadRuntime").path {
            candidates.append(bundled)
        }
        candidates.append(contentsOf: [
            "\(home)/FaceFusionHeadRuntime",
            "\(home)/Library/Application Support/FaceFusionMac/HeadRuntime",
            "/Applications/FaceFusionMac Beta.app/Contents/Resources/HeadRuntime",
            "/Applications/FaceFusionMac.app/Contents/Resources/HeadRuntime"
        ])
        for candidate in candidates {
            if let valid = validateRuntime(at: candidate) {
                return valid.root.path
            }
        }
        return nil
    }

    static func resolveRuntime(language: AppLanguage) throws -> RuntimePaths {
        func failure(_ english: String, _ chinese: String) -> NSError {
            NSError(domain: "FaceFusionMac.HeadGeneration", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: language.t(english, chinese)])
        }

        if let detected = detectRuntimePath(), let valid = validateRuntime(at: detected) {
            return valid
        }

        let explicit = ProcessInfo.processInfo.environment["FACEFUSION_HEAD_RUNTIME"]
            ?? UserDefaults.standard.string(forKey: userDefaultsKey)
            ?? Bundle.main.object(forInfoDictionaryKey: "FaceFusionHeadRuntime") as? String
        if let explicit, !explicit.isEmpty {
            throw failure(
                "The local head-generation runtime at \(explicit) is incomplete (requires venv/bin/python, mflux-generate-flux2-edit, klein-4b-4bit, head-swap.safetensors).",
                "本地换头运行环境不完整（\(explicit) 缺少 venv、klein-4b-4bit 或 head-swap.safetensors）。"
            )
        }
        throw failure(
            "The local head-generation runtime is not configured. Place HeadRuntime at ~/FaceFusionHeadRuntime or select the folder in Video Studio.",
            "未配置本地换头运行环境。请将换头环境放在 ~/FaceFusionHeadRuntime，或在界面中点击「选择换头环境…」指定目录。"
        )
    }

    static func alignedDimensions(for image: CGImage, maxEdge: Double = 512.0) -> (width: Int, height: Int) {
        let scale = maxEdge / Double(max(1, max(image.width, image.height)))
        func dimension(_ value: Int) -> Int {
            max(64, Int((Double(value) * scale / 16).rounded()) * 16)
        }
        return (dimension(image.width), dimension(image.height))
    }

    static func resized(_ image: CGImage, width: Int, height: Int) -> CGImage? {
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage()
    }

    /// Reuses a shared persistent FLUX.2 worker across Photo Studio & anchor-frame renders
    /// so repeated head swaps skip the ~11s model load & LoRA bake overhead.
    /// Serializes reference update + frame render atomically so parallel Photo/Video calls never clobber each other.
    static func render(
        target: CGImage,
        reference: CGImage,
        language: AppLanguage,
        removeTargetEyewear: Bool = true,
        preset: HeadSwapQualityPreset = .balanced
    ) throws -> CGImage {
        sharedLock.lock()
        sharedActiveCalls += 1
        sharedIdleWorkItem?.cancel()
        sharedLock.unlock()
        defer {
            sharedLock.lock()
            sharedActiveCalls = max(0, sharedActiveCalls - 1)
            sharedLock.unlock()
            scheduleSharedIdleCleanup()
        }

        sharedRenderLock.lock()
        defer { sharedRenderLock.unlock() }

        let session: HeadGenerationSession
        sharedLock.lock()
        if let existing = sharedSession, existing.isAlive {
            session = existing
            sharedLock.unlock()
        } else {
            sharedSession?.close()
            sharedSession = nil
            sharedLock.unlock()
            let created = try HeadGenerationSession(reference: reference, language: language)
            sharedLock.lock()
            sharedSession = created
            session = created
            sharedLock.unlock()
        }

        try session.updateReference(reference)
        let steps = (removeTargetEyewear && preset == .quality) ? 6 : preset.steps
        do {
            return try session.renderFrame(
                target: target,
                seed: 42,
                steps: steps,
                maxEdge: preset.maxEdge,
                removeTargetEyewear: removeTargetEyewear
            )
        } catch {
            // If the shared worker died unexpectedly, recycle it cleanly for next attempt.
            sharedLock.lock()
            let dead = sharedSession
            sharedSession = nil
            sharedLock.unlock()
            dead?.close()
            throw error
        }
    }
}

/// Long-lived local Python worker that loads FLUX.2 Klein 4B + head-swap LoRA once,
/// caches Qwen3 prompt embeddings across frames, runs at utility QoS with a capped MLX
/// cache to keep macOS UI responsive, and serves frames over JSON lines.
final class HeadGenerationSession {
    private let language: AppLanguage
    private let workDir: URL
    private let referenceFile: URL
    private let targetFile: URL
    private let outputFile: URL
    private let process: Process
    private let stdinPipe: Pipe
    private let stdoutPipe: Pipe
    private let lock = NSLock()
    private var stdoutBuffer = Data()
    private var isClosed = false
    private(set) var isPersistentMode = false

    var isAlive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return !isClosed && process.isRunning
    }

    init(reference: CGImage, language: AppLanguage) throws {
        self.language = language
        let paths = try HeadGeneration.resolveRuntime(language: language)
        let manager = FileManager.default
        let work = manager.temporaryDirectory.appendingPathComponent("FaceFusionHeadVideo-\(UUID().uuidString)")
        try manager.createDirectory(at: work, withIntermediateDirectories: true)
        self.workDir = work
        self.referenceFile = work.appendingPathComponent("reference.png")
        self.targetFile = work.appendingPathComponent("target.png")
        self.outputFile = work.appendingPathComponent("result.png")

        try Self.writeScaledReference(reference, to: referenceFile, language: language)

        let workerScript = work.appendingPathComponent("head_worker.py")
        try Self.pythonWorkerSource.write(to: workerScript, atomically: true, encoding: .utf8)

        let proc = Process()
        proc.executableURL = paths.python
        proc.qualityOfService = .utility
        proc.arguments = [
            "-u",
            workerScript.path,
            "--model", paths.model.path,
            "--adapter", paths.adapter.path,
            "--editor", paths.editor.path,
            "--reference", referenceFile.path
        ]
        var environment = ProcessInfo.processInfo.environment
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["MPLCONFIGDIR"] = work.path
        environment["PYTHONUNBUFFERED"] = "1"
        proc.environment = environment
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
            guard let ready = readResponseLine() else {
                throw Self.failure("The local head-generation worker failed to start.",
                                   "本地换头常驻进程启动失败。", language: language)
            }
            if let ok = ready["ready"] as? Bool, ok {
                let mode = ready["mode"] as? String ?? ""
                self.isPersistentMode = (mode == "persistent")
            } else {
                let msg = ready["error"] as? String ?? "Unknown worker error"
                throw Self.failure("Head worker error: \(msg)", "换头引擎初始化失败：\(msg)", language: language)
            }
        } catch {
            close()
            throw error
        }
    }

    deinit {
        close()
    }

    func updateReference(_ reference: CGImage) throws {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed, process.isRunning else {
            throw Self.failure("The head-generation session is closed.", "换头会话已关闭。", language: language)
        }
        try Self.writeScaledReference(reference, to: referenceFile, language: language)
    }

    private static func writeScaledReference(_ reference: CGImage, to url: URL, language: AppLanguage) throws {
        let referenceScale = min(1.0, 480.0 / Double(max(1, max(reference.width, reference.height))))
        guard let referenceInput = HeadGeneration.resized(
            reference,
            width: max(1, Int(Double(reference.width) * referenceScale)),
            height: max(1, Int(Double(reference.height) * referenceScale))
        ) else {
            throw Self.failure("Could not size the reference head input.", "无法准备参考图头部输入尺寸。", language: language)
        }
        try MediaProcessor.saveImage(referenceInput, to: url)
    }

    func renderFrame(
        target: CGImage,
        seed: Int = 42,
        steps: Int = 4,
        maxEdge: Double = 512.0,
        removeTargetEyewear: Bool = true
    ) throws -> CGImage {
        lock.lock()
        defer { lock.unlock() }

        guard !isClosed, process.isRunning else {
            throw Self.failure("The head-generation session was cancelled.", "换头会话已终止。", language: language)
        }

        let (width, height) = HeadGeneration.alignedDimensions(for: target, maxEdge: maxEdge)
        guard let targetInput = HeadGeneration.resized(target, width: width, height: height) else {
            throw Self.failure("Could not size the video frame input.", "无法准备视频帧输入尺寸。", language: language)
        }
        try MediaProcessor.saveImage(targetInput, to: targetFile)
        if FileManager.default.fileExists(atPath: outputFile.path) {
            try? FileManager.default.removeItem(at: outputFile)
        }

        let payload: [String: Any] = [
            "target": targetFile.path,
            "reference": referenceFile.path,
            "output": outputFile.path,
            "width": width,
            "height": height,
            "steps": steps,
            "seed": seed,
            "prompt": HeadGeneration.makePrompt(removeTargetEyewear: removeTargetEyewear)
        ]
        var lineData = try JSONSerialization.data(withJSONObject: payload)
        lineData.append(0x0A)
        stdinPipe.fileHandleForWriting.write(lineData)

        guard let response = readResponseLine() else {
            throw Self.failure("The local head-generation worker exited unexpectedly.",
                               "本地换头进程意外退出。", language: language)
        }
        if (response["ok"] as? Bool) != true {
            let errText = response["error"] as? String ?? "generation failed"
            throw Self.failure("Head generation failed: \(errText)",
                               "本地模型生成替换头部失败：\(errText)", language: language)
        }

        guard let bytes = try? Data(contentsOf: outputFile),
              let imageSource = CGImageSourceCreateWithData(bytes as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(
                imageSource, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
              ) else {
            throw Self.failure("Could not decode the generated replacement head.",
                               "无法读取生成的替换头部图像。", language: language)
        }
        return image
    }

    func cancel() {
        if process.isRunning {
            process.terminate()
        }
    }

    func close() {
        lock.lock()
        let alreadyClosed = isClosed
        isClosed = true
        lock.unlock()
        guard !alreadyClosed else { return }

        if process.isRunning {
            if let quit = try? JSONSerialization.data(withJSONObject: ["quit": true]) {
                var data = quit
                data.append(0x0A)
                try? stdinPipe.fileHandleForWriting.write(contentsOf: data)
            }
            try? stdinPipe.fileHandleForWriting.close()
            let deadline = Date().addingTimeInterval(0.6)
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

    private func readResponseLine() -> [String: Any]? {
        let handle = stdoutPipe.fileHandleForReading
        while true {
            if let newlineIdx = stdoutBuffer.firstIndex(of: 0x0A) {
                let line = stdoutBuffer.subdata(in: stdoutBuffer.startIndex..<newlineIdx)
                stdoutBuffer.removeSubrange(stdoutBuffer.startIndex...newlineIdx)
                if line.isEmpty { continue }
                if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                    return obj
                }
                continue
            }
            let chunk = handle.availableData
            if chunk.isEmpty {
                return nil
            }
            stdoutBuffer.append(chunk)
        }
    }

    private static func failure(_ english: String, _ chinese: String, language: AppLanguage) -> NSError {
        NSError(domain: "FaceFusionMac.HeadGeneration", code: 1,
                userInfo: [NSLocalizedDescriptionKey: language.t(english, chinese)])
    }

    private static let pythonWorkerSource = """
    import argparse
    import contextlib
    import inspect
    import json
    import os
    import subprocess
    import sys

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    try:
        os.nice(10)
    except Exception:
        pass


    def emit(obj):
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\\n")
        sys.stdout.flush()


    def configure_mlx_memory():
        try:
            import mlx.core as mx
            limit = 512 * 1024 * 1024
            if hasattr(mx, "set_cache_limit"):
                mx.set_cache_limit(limit)
            elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
                mx.metal.set_cache_limit(limit)
        except Exception:
            pass


    def clear_mlx_cache():
        try:
            import mlx.core as mx
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass


    def install_prompt_cache(model):
        if not hasattr(model, "_encode_prompt_pair"):
            return
        orig_encode = model._encode_prompt_pair
        cache = {}

        def cached_encode(prompt, negative_prompt=" ", guidance=1.0):
            key = (str(prompt), str(negative_prompt), float(guidance))
            if key in cache:
                return cache[key]
            out = orig_encode(prompt=prompt, negative_prompt=negative_prompt, guidance=guidance)
            try:
                import mlx.core as mx
                mx.eval(*[x for x in out if x is not None])
            except Exception:
                pass
            if len(cache) >= 4:
                cache.clear()
            cache[key] = out
            return out

        model._encode_prompt_pair = cached_encode


    def load_persistent_model(model_path, adapter_path):
        configure_mlx_memory()
        model_config_cls = None
        for mod_name in (
            "mflux.models.common.config.model_config",
            "mflux.models.common.config",
            "mflux.config.model_config",
        ):
            try:
                mod = __import__(mod_name, fromlist=["ModelConfig"])
                model_config_cls = getattr(mod, "ModelConfig", None)
                if model_config_cls is not None:
                    break
            except Exception:
                continue

        edit_cls = None
        for mod_name in (
            "mflux.models.flux2.variants.edit.flux2_klein_edit",
            "mflux.models.flux2.variants",
            "mflux.models.flux2",
        ):
            try:
                mod = __import__(mod_name, fromlist=["Flux2KleinEdit"])
                edit_cls = getattr(mod, "Flux2KleinEdit", None)
                if edit_cls is not None:
                    break
            except Exception:
                continue

        if model_config_cls is None or edit_cls is None:
            return None

        if hasattr(model_config_cls, "flux2_klein_4b"):
            cfg = model_config_cls.flux2_klein_4b()
        elif hasattr(model_config_cls, "from_name"):
            cfg = model_config_cls.from_name(model_name=model_path, base_model="flux2-klein-4b")
        else:
            return None

        sig = inspect.signature(edit_cls.__init__)
        params = sig.parameters
        kwargs = {}
        if "model_config" in params:
            kwargs["model_config"] = cfg
        if "quantize" in params:
            kwargs["quantize"] = 4
        if "model_path" in params:
            kwargs["model_path"] = model_path
        elif "local_path" in params:
            kwargs["local_path"] = model_path
        if "lora_paths" in params:
            kwargs["lora_paths"] = [adapter_path]
        if "lora_scales" in params:
            kwargs["lora_scales"] = [1.0]
        if "low_ram" in params:
            kwargs["low_ram"] = True

        with contextlib.redirect_stdout(sys.stderr):
            model = edit_cls(**kwargs)
        install_prompt_cache(model)
        clear_mlx_cache()
        return model


    def generate_persistent(model, req, default_reference_path):
        ref_path = req.get("reference") or default_reference_path
        sig = inspect.signature(model.generate_image)
        params = sig.parameters
        kwargs = {
            "seed": int(req.get("seed", 42)),
            "prompt": req["prompt"],
            "num_inference_steps": int(req.get("steps", 4)),
            "width": int(req["width"]),
            "height": int(req["height"]),
        }
        if "image_paths" in params:
            kwargs["image_paths"] = [req["target"], ref_path]
        elif "images" in params:
            from PIL import Image
            kwargs["images"] = [Image.open(req["target"]), Image.open(ref_path)]
        if "guidance" in params:
            kwargs["guidance"] = 1.0

        with contextlib.redirect_stdout(sys.stderr):
            result = model.generate_image(**kwargs)

        out_path = req["output"]
        if hasattr(result, "save"):
            save_sig = inspect.signature(result.save)
            if "export_json_metadata" in save_sig.parameters:
                result.save(path=out_path, export_json_metadata=False)
            else:
                result.save(out_path)
        elif hasattr(result, "image") and hasattr(result.image, "save"):
            result.image.save(out_path)
        else:
            raise RuntimeError("Unsupported mflux output object")

        clear_mlx_cache()


    def generate_cli(editor, model_path, adapter_path, default_reference_path, req):
        ref_path = req.get("reference") or default_reference_path
        cmd = [
            sys.executable, editor,
            "--model", model_path,
            "--base-model", "flux2-klein-4b",
            "-q", "4",
            "--low-ram",
            "--lora", adapter_path, "1.0",
            "--image-paths", req["target"], ref_path,
            "--width", str(int(req["width"])),
            "--height", str(int(req["height"])),
            "--steps", str(int(req.get("steps", 4))),
            "--seed", str(int(req.get("seed", 42))),
            "--no-exif",
            "--output", req["output"],
            "--prompt", req["prompt"],
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or "mflux CLI failed").strip()[-300:])


    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", required=True)
        parser.add_argument("--adapter", required=True)
        parser.add_argument("--editor", required=True)
        parser.add_argument("--reference", required=True)
        args = parser.parse_args()

        model = None
        try:
            model = load_persistent_model(args.model, args.adapter)
        except Exception:
            model = None

        emit({"ready": True, "mode": "persistent" if model is not None else "cli_fallback"})

        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except Exception as exc:
                emit({"ok": False, "error": str(exc)})
                continue

            if req.get("quit"):
                break

            try:
                if model is not None:
                    try:
                        generate_persistent(model, req, args.reference)
                    except Exception:
                        model = None
                        generate_cli(args.editor, args.model, args.adapter, args.reference, req)
                else:
                    generate_cli(args.editor, args.model, args.adapter, args.reference, req)
                emit({"ok": True})
            except Exception as exc:
                emit({"ok": False, "error": str(exc)})


    if __name__ == "__main__":
        main()
    """
}
