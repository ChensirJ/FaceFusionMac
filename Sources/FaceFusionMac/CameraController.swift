import AVFoundation
import AppKit
import CoreGraphics
import Foundation
import SwiftUI
import UniformTypeIdentifiers

struct SourceFaceItem: Identifiable {
    let id = UUID()
    let url: URL
    let image: NSImage
}

final class CameraController: NSObject, ObservableObject {
    // MARK: - Workspace & Global State
    @Published var language: AppLanguage = {
        if let envLang = ProcessInfo.processInfo.environment["FACEFUSION_LANG"],
           let parsed = AppLanguage(rawValue: envLang) {
            return parsed
        }
        if let saved = UserDefaults.standard.string(forKey: "app_language"),
           let parsed = AppLanguage(rawValue: saved) {
            return parsed
        }
        return .en
    }()
    @Published var workspaceMode: WorkspaceMode = .webcam
    @Published var modelsReady: Bool = false
    @Published var isLoadingModel: Bool = false
    @Published var statusText: String = "Initializing Apple Silicon CoreML engine..."

    func toggleLanguage() {
        language = (language == .en) ? .zh : .en
        UserDefaults.standard.set(language.rawValue, forKey: "app_language")
        if modelsReady && !isRunning && !isProcessingPhoto && !isProcessingVideo {
            statusText = language.t(
                "CoreML Engine Ready (9 Swappers + Enhancer + Matting + 2× Upscaler + NSFW Guard)",
                "CoreML 原生引擎就绪（9 款换脸 + 高清修复 + 抠图 + 2×超分 + NSFW 防护）"
            )
        }
    }

    // MARK: - Multi-Source Reference Faces
    @Published var sourceFaces: [SourceFaceItem] = []
    @Published var validSourceFaceCount: Int = 0
    @Published var isSourceDropTargeted: Bool = false

    // MARK: - Unified Pipeline Config
    @Published var config = PipelineConfig()

    // MARK: - Webcam State
    let metalSink = MetalFrameSink()
    @Published var isRunning: Bool = false
    @Published var isMirrored: Bool = true
    @Published var fps: Double = 0
    @Published var inferenceMs: Double = 0
    @Published var resolutionPreset: ResolutionPreset = .hd720p

    // MARK: - Photo Studio State
    @Published var photoURL: URL?
    @Published var photoOriginal: CGImage?
    @Published var photoProcessed: CGImage?
    @Published var photoCompareOriginal: Bool = false
    @Published var isProcessingPhoto: Bool = false
    @Published var photoProcessMs: Double = 0
    @Published var isPhotoDropTargeted: Bool = false

    // MARK: - Video Studio & Lip Sync Audio State
    @Published var videoInputURL: URL?
    @Published var videoOutputURL: URL?
    @Published var lipSyncAudioURL: URL?
    @Published var videoCodec: VideoExportCodec = .h264
    @Published var videoPreviewFrame: CGImage?
    @Published var videoInfoText: String = ""
    @Published var videoProgress: Double = 0
    @Published var videoFrameText: String = ""
    @Published var isProcessingVideo: Bool = false
    @Published var isVideoDropTargeted: Bool = false

    enum ResolutionPreset: String, CaseIterable, Identifiable {
        case sd480p = "640×480 (Fast)"
        case hd720p = "1280×720 (HD)"
        var id: String { rawValue }
        func title(_ lang: AppLanguage) -> String {
            switch self {
            case .sd480p: return lang.t("640×480 (Fast)", "640×480 (极速)")
            case .hd720p: return lang.t("1280×720 (HD)", "1280×720 (高清)")
            }
        }
        var avPreset: AVCaptureSession.Preset {
            switch self {
            case .sd480p: return .vga640x480
            case .hd720p: return .hd1280x720
            }
        }
    }

    private let engine = CoreMLSwapEngine()
    private let mediaProcessor = MediaProcessor()
    private var session: AVCaptureSession?
    private let sessionQueue = DispatchQueue(label: "com.facefusionmac.session", qos: .userInitiated)
    private let videoQueue = DispatchQueue(label: "com.facefusionmac.camera", qos: .userInteractive)
    private let modelLoadQueue = DispatchQueue(label: "com.facefusionmac.modelload", qos: .userInitiated)
    private let mediaQueue = DispatchQueue(label: "com.facefusionmac.media", qos: .userInitiated)

    private var isProcessingFrame = false
    private let processingLock = NSLock()
    private let stateLock = NSLock()

    // Thread-safe mirrors for real-time camera thread
    private var isCapturingFlag = false
    private var mirrorFlag = true
    private var configFlag = PipelineConfig()
    private var cancelVideoFlag = false

    // FPS tracking
    private var frameCount = 0
    private var lastFpsTime = CFAbsoluteTimeGetCurrent()

    override init() {
        super.init()
        loadInitialModelsAsync()
    }

    // MARK: - Config Mutation & Lazy Model Loading

    func updateMirror(_ val: Bool) {
        isMirrored = val
        stateLock.lock()
        mirrorFlag = val
        stateLock.unlock()
    }

    func updateConfig(_ mutate: (inout PipelineConfig) -> Void) {
        var next = config
        mutate(&next)
        config = next

        stateLock.lock()
        configFlag = next
        stateLock.unlock()

        isLoadingModel = true
        modelLoadQueue.async { [weak self] in
            guard let self else { return }
            do {
                try self.engine.ensurePipelineModelsLoaded(for: next)
                DispatchQueue.main.async {
                    self.isLoadingModel = false
                    let tags = next.activeSummaryTags
                    self.statusText = tags.isEmpty ? "处理器已全部关闭" : "当前管线：\(tags.joined(separator: " + "))"
                }
            } catch {
                DispatchQueue.main.async {
                    self.isLoadingModel = false
                    self.statusText = "模型加载失败：\(error.localizedDescription)"
                }
            }
        }
    }

    private func loadInitialModelsAsync() {
        modelLoadQueue.async { [weak self] in
            guard let self else { return }
            do {
                try self.engine.loadInitialModels(defaultModel: self.configFlag.swapModel)
                DispatchQueue.main.async {
                    self.modelsReady = true
                    self.statusText = self.language.t(
                        "CoreML Engine Ready (9 Swappers + Enhancer + Matting + 2× Upscaler + NSFW Guard)",
                        "CoreML 原生引擎就绪（9 款换脸 + 高清修复 + 抠图 + 2×超分 + NSFW 防护）"
                    )
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusText = "模型初始化失败：\(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Multi-Source Reference Faces

    func pickSourceImages() {
        let panel = NSOpenPanel()
        panel.title = "选择一张或多张参考人脸照片（多张自动融合特征）"
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        if panel.runModal() == .OK {
            addSourceImages(urls: panel.urls)
        }
    }

    func addSourceImages(urls: [URL]) {
        var added: [SourceFaceItem] = []
        var blockedCount = 0
        for url in urls {
            guard let cg = loadOrientedCGImage(from: url) else { continue }
            if engine.isNSFW(cg) {
                blockedCount += 1
                continue
            }
            let img = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
            added.append(SourceFaceItem(url: url, image: img))
        }
        if blockedCount > 0 && added.isEmpty {
            statusText = "⚠️ 检测到违规/NSFW内容，已自动拦截该参考照片"
            return
        }
        guard !added.isEmpty else { return }
        sourceFaces.append(contentsOf: added)
        rebuildSourceEmbeddings()
        if blockedCount > 0 {
            statusText = "⚠️ 已拦截 \(blockedCount) 张违规参考照片，其余已载入"
        }
    }

    func removeSourceFace(id: UUID) {
        sourceFaces.removeAll { $0.id == id }
        rebuildSourceEmbeddings()
    }

    func clearSourceFaces() {
        sourceFaces.removeAll()
        rebuildSourceEmbeddings()
    }

    private func rebuildSourceEmbeddings() {
        let images = sourceFaces.map(\.image)
        let activeSwapModel = config.swapModel
        statusText = images.isEmpty ? "已清空参考人脸" : "正在提取 \(images.count) 张参考人脸的融合特征..."
        modelLoadQueue.async { [weak self] in
            guard let self else { return }
            let count = self.engine.setSourceImages(images, activeModel: activeSwapModel)
            DispatchQueue.main.async {
                self.validSourceFaceCount = count
                if images.isEmpty {
                    self.statusText = "请上传参考人脸照片"
                } else if count > 0 {
                    self.statusText = "已融合 \(count) 张参考人脸特征（ArcFace 512维均值）"
                } else {
                    self.statusText = "未在上传的照片中检测到清晰人脸，请换正面照"
                }
            }
        }
    }

    // MARK: - Webcam Mode

    func switchWorkspace(to mode: WorkspaceMode) {
        if mode != .webcam && isRunning {
            stopCamera()
        }
        workspaceMode = mode
    }

    func toggleCamera() {
        if isRunning { stopCamera() } else { startCamera() }
    }

    func startCamera() {
        guard modelsReady else {
            statusText = "模型正在初始化，请稍候..."
            return
        }
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self else { return }
            if !granted {
                DispatchQueue.main.async {
                    self.statusText = "未获得摄像头权限，请在「系统设置 → 隐私与安全性 → 摄像头」中允许访问"
                }
                return
            }
            self.stateLock.lock()
            self.cameraGeneration &+= 1
            let gen = self.cameraGeneration
            self.stateLock.unlock()
            self.sessionQueue.async { self.configureAndStartSession(expectedGeneration: gen) }
        }
    }

    private var cameraGeneration: Int = 0
    private var webcamNSFWCounter: Int = 0
    private var webcamNSFWBlocked: Bool = false
    private let photoCIContext = CIContext(options: [.cacheIntermediates: false])

    private func loadOrientedCGImage(from url: URL) -> CGImage? {
        if let ci = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]),
           ci.extent.width > 0, ci.extent.height > 0 {
            let normalized = (ci.extent.origin == .zero)
                ? ci
                : ci.transformed(by: CGAffineTransform(translationX: -ci.extent.origin.x, y: -ci.extent.origin.y))
            if let cg = photoCIContext.createCGImage(normalized, from: normalized.extent) {
                return cg
            }
        }
        return NSImage(contentsOf: url)?.cgImage(forProposedRect: nil, context: nil, hints: nil)
    }

    private func configureAndStartSession(expectedGeneration: Int) {
        stateLock.lock()
        let stillValid = (cameraGeneration == expectedGeneration)
        stateLock.unlock()
        guard stillValid else { return }

        // Tear down any previous session first
        if let old = session {
            if old.isRunning { old.stopRunning() }
            for out in old.outputs {
                (out as? AVCaptureVideoDataOutput)?.setSampleBufferDelegate(nil, queue: nil)
            }
            old.beginConfiguration()
            for input in old.inputs { old.removeInput(input) }
            for output in old.outputs { old.removeOutput(output) }
            old.commitConfiguration()
            self.session = nil
        }

        let newSession = AVCaptureSession()
        newSession.beginConfiguration()

        let preset = resolutionPreset.avPreset
        if newSession.canSetSessionPreset(preset) {
            newSession.sessionPreset = preset
        }

        guard let device = AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device),
              newSession.canAddInput(input)
        else {
            newSession.commitConfiguration()
            DispatchQueue.main.async { self.statusText = "未检测到可用摄像头设备" }
            return
        }
        newSession.addInput(input)

        engine.resetDetectorSmoothing()

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)
        if newSession.canAddOutput(output) { newSession.addOutput(output) }
        newSession.commitConfiguration()

        // Negotiate highest supported frame rate (up to 60 FPS) AFTER commitConfiguration so preset doesn't override it
        if let bestRange = device.activeFormat.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }),
           bestRange.maxFrameRate >= 30.0 {
            let targetFps = min(bestRange.maxFrameRate, 60.0)
            if (try? device.lockForConfiguration()) != nil {
                device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(targetFps))
                device.unlockForConfiguration()
            }
        }

        stateLock.lock()
        let stillCurrent = (cameraGeneration == expectedGeneration)
        if stillCurrent {
            isCapturingFlag = true
        }
        stateLock.unlock()

        guard stillCurrent else {
            output.setSampleBufferDelegate(nil, queue: nil)
            return
        }

        self.session = newSession
        frameCount = 0
        lastFpsTime = CFAbsoluteTimeGetCurrent()
        newSession.startRunning()

        DispatchQueue.main.async {
            self.stateLock.lock()
            let activeNow = (self.cameraGeneration == expectedGeneration)
            self.stateLock.unlock()
            guard activeNow else { return }
            self.isRunning = true
            self.statusText = self.validSourceFaceCount > 0
                ? "实时换脸运行中（原生 CoreML + Metal）"
                : "摄像头预览中 · 上传参考人脸即可实时换脸"
        }
    }

    func stopCamera() {
        // Immediately invalidate any in-flight startCamera() & stop accepting new frames with zero lag
        stateLock.lock()
        cameraGeneration &+= 1
        isCapturingFlag = false
        stateLock.unlock()

        isRunning = false
        fps = 0
        inferenceMs = 0
        statusText = "摄像头已关闭"
        metalSink.clear()

        // Completely tear down and deallocate AVCaptureSession so macOS releases camera hardware immediately
        sessionQueue.async { [weak self] in
            guard let self, let activeSession = self.session else { return }
            for out in activeSession.outputs {
                (out as? AVCaptureVideoDataOutput)?.setSampleBufferDelegate(nil, queue: nil)
            }
            if activeSession.isRunning {
                activeSession.stopRunning()
            }
            activeSession.beginConfiguration()
            for input in activeSession.inputs { activeSession.removeInput(input) }
            for output in activeSession.outputs { activeSession.removeOutput(output) }
            activeSession.commitConfiguration()
            self.session = nil
        }
    }

    // MARK: - Photo Studio Mode

    func pickTargetPhoto() {
        let panel = NSOpenPanel()
        panel.title = "选择要处理的目标图片"
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            loadTargetPhoto(from: url)
        }
    }

    func loadTargetPhoto(from url: URL) {
        guard let cg = loadOrientedCGImage(from: url) else {
            statusText = "无法读取目标图片：\(url.lastPathComponent)"
            return
        }
        if engine.isNSFW(cg) {
            statusText = "⚠️ 检测到违规/NSFW内容，已自动拦截该目标图片"
            return
        }
        photoURL = url
        photoOriginal = cg
        photoProcessed = nil
        photoCompareOriginal = false
        statusText = "已载入目标图片：\(url.lastPathComponent)（\(cg.width)×\(cg.height)）"
    }

    func runPhotoProcessing() {
        guard let orig = photoOriginal, !isProcessingPhoto else { return }
        let snapConfig = config
        isProcessingPhoto = true
        statusText = "正在用原生 CoreML 管线处理图片..."

        mediaQueue.async { [weak self] in
            guard let self else { return }
            do {
                try self.engine.ensurePipelineModelsLoaded(for: snapConfig)
                let res = self.engine.processImage(orig, config: snapConfig)
                DispatchQueue.main.async {
                    self.photoProcessed = res.image
                    self.photoCompareOriginal = false
                    self.photoProcessMs = res.inferenceMs
                    self.isProcessingPhoto = false
                    self.statusText = String(format: "图片处理完成（检测到 %d 张人脸 · 耗时 %.0f ms）", res.faceCount, res.inferenceMs)
                }
            } catch {
                DispatchQueue.main.async {
                    self.isProcessingPhoto = false
                    self.statusText = "图片处理失败：\(error.localizedDescription)"
                }
            }
        }
    }

    func exportProcessedPhoto() {
        guard let img = photoProcessed else { return }
        let panel = NSSavePanel()
        panel.title = "导出处理后的图片"
        panel.allowedContentTypes = [.png, .jpeg]
        let baseName = photoURL?.deletingPathExtension().lastPathComponent ?? "output"
        panel.nameFieldStringValue = "\(baseName)_facefusion.png"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try MediaProcessor.saveImage(img, to: url)
                statusText = "图片已导出至：\(url.lastPathComponent)"
                NSWorkspace.shared.activateFileViewerSelecting([url])
            } catch {
                statusText = "导出失败：\(error.localizedDescription)"
            }
        }
    }

    // MARK: - Video Studio Mode

    func pickTargetVideo() {
        let panel = NSOpenPanel()
        panel.title = "选择要处理的目标视频"
        panel.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie, .movie]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            loadTargetVideo(from: url)
        }
    }

    func loadTargetVideo(from url: URL) {
        videoInputURL = url
        videoOutputURL = nil
        videoProgress = 0
        videoFrameText = ""
        let info = MediaProcessor.inspectVideo(at: url)
        videoPreviewFrame = info.thumbnail
        videoInfoText = String(
            format: "%@ · %.0f×%.0f · %.1f FPS · %.1f 秒",
            url.lastPathComponent, info.size.width, info.size.height, info.fps, info.durationSec
        )
        statusText = "已载入视频：\(url.lastPathComponent)"
    }

    func pickLipSyncAudio() {
        let panel = NSOpenPanel()
        panel.title = "选择驱动口型的音频或视频文件 (MP3 / WAV / M4A / MP4)"
        panel.allowedContentTypes = [.audio, .mpeg4Movie, .quickTimeMovie]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            lipSyncAudioURL = url
            statusText = "已载入口型驱动音频：\(url.lastPathComponent)"
        }
    }

    func resetFaceEditor() {
        updateConfig { cfg in
            cfg.editSmile = 0
            cfg.editMouthOpen = 0
            cfg.editEyebrow = 0
            cfg.editGazeH = 0
            cfg.editGazeV = 0
            cfg.editHeadPitch = 0
            cfg.editHeadYaw = 0
            cfg.editHeadRoll = 0
        }
    }

    func startVideoProcessing() {
        guard let inputURL = videoInputURL, !isProcessingVideo else { return }
        let panel = NSSavePanel()
        panel.title = "选择导出视频位置（保留原音轨）"
        panel.allowedContentTypes = [.mpeg4Movie]
        let baseName = inputURL.deletingPathExtension().lastPathComponent
        panel.nameFieldStringValue = "\(baseName)_facefusion.mp4"
        guard panel.runModal() == .OK, let outputURL = panel.url else { return }

        let snapConfig = config
        let snapAudioURL = lipSyncAudioURL
        let snapCodec = videoCodec
        stateLock.lock()
        cancelVideoFlag = false
        stateLock.unlock()

        isProcessingVideo = true
        videoOutputURL = nil
        videoProgress = 0
        videoFrameText = "正在加载模型并初始化硬件编码器..."
        statusText = "正在异步流水线处理视频（\(snapCodec == .hevc ? "HEVC" : "H.264") 硬件编码 + 保留原音轨）..."

        mediaQueue.async { [weak self] in
            guard let self else { return }
            do {
                try self.mediaProcessor.processVideo(
                    inputURL: inputURL,
                    outputURL: outputURL,
                    codec: snapCodec,
                    lipSyncAudioURL: snapAudioURL,
                    engine: self.engine,
                    config: snapConfig,
                    isCancelled: { [weak self] in
                        guard let self else { return true }
                        self.stateLock.lock()
                        let c = self.cancelVideoFlag
                        self.stateLock.unlock()
                        return c
                    },
                    onProgress: { [weak self] prog, frameIdx, total, exportFps, etaSec, preview in
                        DispatchQueue.main.async {
                            guard let self else { return }
                            self.videoProgress = prog
                            self.videoFrameText = String(
                                format: "已处理 %d / ~%d 帧 (%d%%) · %.1f 帧/秒 · 剩余约 %.0f 秒",
                                frameIdx, total, Int(prog * 100), exportFps, etaSec
                            )
                            if let preview { self.videoPreviewFrame = preview }
                        }
                    }
                )
                self.stateLock.lock()
                let wasCancelled = self.cancelVideoFlag
                self.stateLock.unlock()

                DispatchQueue.main.async {
                    self.isProcessingVideo = false
                    if wasCancelled {
                        self.statusText = "视频处理已取消"
                        self.videoFrameText = "已取消"
                    } else {
                        self.videoOutputURL = outputURL
                        self.videoProgress = 1.0
                        self.statusText = "视频导出成功：\(outputURL.lastPathComponent)"
                        self.videoFrameText = "处理完成，已保留原音轨"
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    self.isProcessingVideo = false
                    self.statusText = "视频处理失败：\(error.localizedDescription)"
                }
            }
        }
    }

    func cancelVideoProcessing() {
        stateLock.lock()
        cancelVideoFlag = true
        stateLock.unlock()
        statusText = "正在取消视频处理..."
    }

    func revealExportedVideo() {
        if let url = videoOutputURL {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        }
    }
}

extension CameraController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        processingLock.lock()
        if isProcessingFrame {
            processingLock.unlock()
            return
        }
        isProcessingFrame = true
        processingLock.unlock()

        defer {
            processingLock.lock()
            isProcessingFrame = false
            processingLock.unlock()
        }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        stateLock.lock()
        let active = isCapturingFlag
        let m = mirrorFlag
        let fullCfg = configFlag
        stateLock.unlock()
        guard active else { return }

        // Keep real-time webcam strictly fast: only run lightweight real-time swap pipeline
        var camCfg = PipelineConfig()
        camCfg.swapEnabled = fullCfg.swapEnabled
        camCfg.swapModel = fullCfg.swapModel
        camCfg.colorTransferEnabled = fullCfg.colorTransferEnabled
        camCfg.useFaceParserMask = fullCfg.useFaceParserMask
        camCfg.faceSelector = .largest

        // Periodic local CoreML NSFW safety check (~once per second, ~2.9 ms overhead)
        webcamNSFWCounter &+= 1
        if webcamNSFWCounter % 30 == 1 {
            let checkCI = CIImage(cvPixelBuffer: pixelBuffer)
            let flagged = engine.isNSFW(checkCI)
            if flagged != webcamNSFWBlocked {
                webcamNSFWBlocked = flagged
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.statusText = flagged
                        ? "⚠️ 检测到违规/NSFW画面，已自动暂停实时换脸"
                        : "实时换脸运行中（原生 CoreML + Metal）"
                }
            }
        }
        if webcamNSFWBlocked {
            camCfg.swapEnabled = false
        }

        let (ciImage, ms) = engine.processFrameToCIImage(pixelBuffer, mirror: m, config: camCfg)

        // Guard against an in-flight frame painting AFTER stopCamera() was clicked!
        stateLock.lock()
        let stillActive = isCapturingFlag
        stateLock.unlock()
        guard stillActive else { return }

        metalSink.submit(ciImage)

        frameCount += 1
        let now = CFAbsoluteTimeGetCurrent()
        let elapsed = now - lastFpsTime
        var updatedFps: Double?
        if elapsed >= 0.5 {
            updatedFps = Double(frameCount) / elapsed
            frameCount = 0
            lastFpsTime = now
        }

        // Only ping SwiftUI main thread twice per second for HUD stats (0 SwiftUI overhead per frame!)
        if let updatedFps {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.inferenceMs = ms
                self.fps = updatedFps
            }
        }
    }
}
