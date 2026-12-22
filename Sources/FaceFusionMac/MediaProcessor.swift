import AVFoundation
import AppKit
import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

/// Native macOS Photo & Video Processor using CoreMLSwapEngine + Apple M5 Metal + VideoToolbox Pipelining.
final class MediaProcessor {
    private let ciContext: CIContext

    init() {
        if let dev = MTLCreateSystemDefaultDevice() {
            self.ciContext = CIContext(mtlDevice: dev, options: [.cacheIntermediates: false])
        } else {
            self.ciContext = CIContext(options: [.cacheIntermediates: false])
        }
    }

    /// Ultra-fast ImageIO hardware-accelerated PNG / JPEG exporter (5-10x faster than NSBitmapImageRep on 4K+ photos).
    static func saveImage(_ cgImage: CGImage, to url: URL, jpegQuality: Int = 94) throws {
        let ext = url.pathExtension.lowercased()
        let isJPEG = (ext == "jpg" || ext == "jpeg")
        let utType = isJPEG ? UTType.jpeg.identifier as CFString : UTType.png.identifier as CFString

        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, utType, 1, nil) else {
            throw NSError(domain: "MediaProcessor", code: -1, userInfo: [NSLocalizedDescriptionKey: "无法创建图片导出目标"])
        }
        let q = min(max(Double(jpegQuality) / 100.0, 0.1), 1.0)
        let props: [CFString: Any] = isJPEG
            ? [kCGImageDestinationLossyCompressionQuality: q]
            : [:]
        CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            throw NSError(domain: "MediaProcessor", code: -1, userInfo: [NSLocalizedDescriptionKey: "ImageIO 图片写入失败"])
        }
    }

    /// Extract the first preview frame and duration/resolution metadata of a video.
    static func inspectVideo(at url: URL) -> (thumbnail: CGImage?, durationSec: Double, fps: Double, size: CGSize) {
        let asset = AVURLAsset(url: url)
        let duration = CMTimeGetSeconds(asset.duration)
        var fps = 30.0
        var size = CGSize(width: 1280, height: 720)
        if let vTrack = asset.tracks(withMediaType: .video).first {
            fps = Double(vTrack.nominalFrameRate)
            if fps <= 0 { fps = 30.0 }
            let transformed = vTrack.naturalSize.applying(vTrack.preferredTransform)
            size = CGSize(width: abs(transformed.width), height: abs(transformed.height))
        }
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        let thumb = try? gen.copyCGImage(at: .zero, actualTime: nil)
        return (thumb, duration.isFinite ? duration : 0, fps, size)
    }

    /// High-throughput Async Pipelined Video Processor:
    /// - Producer thread: AVAssetReader decode + CoreML ANE inference + Metal GPU render into pooled CVPixelBuffers
    /// - Consumer thread: Apple VideoToolbox H.264/HEVC hardware encoder runs in PARALLEL with CoreML inference!
    /// - Bounded 3-frame ring buffer keeps memory usage minimal while overlapping ANE + GPU + Media Engine!
    func processVideo(
        inputURL: URL,
        outputURL: URL,
        codec: VideoExportCodec = .h264,
        lipSyncAudioURL: URL? = nil,
        faceSwapReference: CGImage? = nil,
        headSwapReference: CGImage? = nil,
        headSwapEngineMode: VideoHeadSwapEngineMode = .fastDriven,
        headSwapQualityPreset: HeadSwapQualityPreset = .balanced,
        headSwapTemporalSmoothing: Double = 0.35,
        language: AppLanguage = .zh,
        engine: CoreMLSwapEngine,
        config: PipelineConfig,
        isCancelled: @escaping () -> Bool,
        onPhase: ((String) -> Void)? = nil,
        onProgress: @escaping (_ progress: Double, _ frameIndex: Int, _ totalFrames: Int, _ exportFps: Double, _ etaSec: Double, _ preview: CGImage?) -> Void
    ) throws {
        let isHeadSwap = (headSwapReference != nil)
        let isFastDrivenHead = (isHeadSwap && headSwapEngineMode == .fastDriven)
        let isPerFrameHead = (isHeadSwap && headSwapEngineMode == .perFrame)
        let isHQFaceSwap = (!isHeadSwap && faceSwapReference != nil && config.swapEnabled && config.usesSinglePrimaryFace && !config.hasCustomMaskPadding && !config.maskTypes.contains(.box))
        var effectiveConfig = config
        if isHeadSwap || isHQFaceSwap {
            effectiveConfig.swapEnabled = false
        }
        try engine.ensurePipelineModelsLoaded(for: effectiveConfig)

        let headSession: CoreMLSwapEngine.VideoHeadSwapSession?
        let fastHeadSession: CoreMLSwapEngine.FastDrivenHeadSwapSession?
        if isPerFrameHead, let ref = headSwapReference {
            headSession = try engine.makeVideoHeadSwapSession(
                using: ref,
                language: language,
                temporalSmoothing: headSwapTemporalSmoothing,
                preset: headSwapQualityPreset,
                phaseChanged: onPhase
            )
            fastHeadSession = nil
        } else if isFastDrivenHead, let ref = headSwapReference {
            headSession = nil
            fastHeadSession = try engine.makeFastDrivenHeadSwapSession(
                using: ref,
                language: language,
                preset: headSwapQualityPreset,
                phaseChanged: onPhase
            )
        } else {
            headSession = nil
            fastHeadSession = nil
        }
        defer {
            headSession?.close()
            fastHeadSession?.close()
        }

        let faceSession: CoreMLSwapEngine.VideoFaceSwapSession?
        if isHQFaceSwap, let ref = faceSwapReference {
            onPhase?(language.t("Preparing high-quality face swap session…", "正在初始化高清视频换脸管线（语义遮罩 + 轮廓自适应）…"))
            faceSession = try? engine.makeVideoFaceSwapSession(using: ref, config: config, language: language)
            if faceSession == nil {
                effectiveConfig.swapEnabled = config.swapEnabled
                try engine.ensurePipelineModelsLoaded(for: effectiveConfig)
            }
        } else {
            faceSession = nil
        }

        var melSpec: [[Float]]?
        if effectiveConfig.lipSyncEnabled {
            let audioSrc = lipSyncAudioURL ?? inputURL
            let extractor = AudioMelExtractor()
            melSpec = try? extractor.extractMelSpectrogram(from: audioSrc)
            if melSpec == nil && isFastDrivenHead {
                effectiveConfig.lipSyncEnabled = false
            }
        }

        let asset = AVURLAsset(url: inputURL)
        guard let videoTrack = asset.tracks(withMediaType: .video).first else {
            throw NSError(domain: "MediaProcessor", code: -2, userInfo: [NSLocalizedDescriptionKey: "未找到视频轨道"])
        }

        let fullDurationSec = max(CMTimeGetSeconds(asset.duration), 0.1)
        let trimStart = config.trimEnabled ? min(max(0.0, config.trimStartSec), max(0.0, fullDurationSec - 0.1)) : 0.0
        let rawTrimEnd = (config.trimEnabled && config.trimEndSec > trimStart + 0.05) ? min(config.trimEndSec, fullDurationSec) : fullDurationSec
        let durationSec = max(0.1, rawTrimEnd - trimStart)
        let nominalFps = Double(videoTrack.nominalFrameRate > 0 ? videoTrack.nominalFrameRate : 30.0)
        let estTotalFrames = max(1, Int(durationSec * nominalFps))

        let preferredTransform = videoTrack.preferredTransform
        let transformedSize = videoTrack.naturalSize.applying(preferredTransform)
        let baseW = Int(abs(transformedSize.width))
        let baseH = Int(abs(transformedSize.height))
        let upscaleFactor = (config.frameEnhancerModel != .none) ? 2 : 1
        var rawOutW = baseW * upscaleFactor
        var rawOutH = baseH * upscaleFactor
        if let maxEdge = config.outputResolutionLimit.maxLongEdge, max(rawOutW, rawOutH) > maxEdge {
            let ratio = Double(maxEdge) / Double(max(rawOutW, rawOutH))
            rawOutW = Int((Double(rawOutW) * ratio).rounded())
            rawOutH = Int((Double(rawOutH) * ratio).rounded())
        }
        let outW = max(2, (rawOutW / 2) * 2)
        let outH = max(2, (rawOutH / 2) * 2)

        if FileManager.default.fileExists(atPath: outputURL.path) {
            try FileManager.default.removeItem(at: outputURL)
        }

        let reader = try AVAssetReader(asset: asset)
        let startCMTime = CMTime(seconds: trimStart, preferredTimescale: 600)
        if config.trimEnabled {
            let durCMTime = CMTime(seconds: durationSec, preferredTimescale: 600)
            reader.timeRange = CMTimeRange(start: startCMTime, duration: durCMTime)
        }
        let readerVideoSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        let videoReaderOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: readerVideoSettings)
        videoReaderOutput.alwaysCopiesSampleData = false
        reader.add(videoReaderOutput)

        // Audio track: prefer external lip-sync audio when lipSyncEnabled, else original video audio (if keepAudio is enabled)
        let externalAudioAsset: AVURLAsset? = (config.lipSyncEnabled && lipSyncAudioURL != nil)
            ? AVURLAsset(url: lipSyncAudioURL!)
            : nil
        let audioTrack: AVAssetTrack? = (config.keepAudio || externalAudioAsset != nil)
            ? (externalAudioAsset?.tracks(withMediaType: .audio).first ?? asset.tracks(withMediaType: .audio).first)
            : nil
        let isExternalAudio = (externalAudioAsset != nil && audioTrack?.asset === externalAudioAsset)

        var audioReader: AVAssetReader?
        var audioReaderOutput: AVAssetReaderTrackOutput?
        var audioWriterInput: AVAssetWriterInput?

        let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
        let qNorm = Double(min(max(config.videoQuality, 10), 100)) / 100.0
        let qualityScale = 0.25 + qNorm * 1.45
        let baseBitRate = (codec == .hevc)
            ? Double(max(2_500_000, outW * outH * 3))
            : Double(max(3_500_000, outW * outH * 4))
        let bitRate = Int((baseBitRate * qualityScale).rounded())
        var compressionProps: [String: Any] = [
            AVVideoAverageBitRateKey: bitRate
        ]
        if codec == .h264 {
            compressionProps[AVVideoProfileLevelKey] = AVVideoProfileLevelH264HighAutoLevel
        }
        let videoWriterSettings: [String: Any] = [
            AVVideoCodecKey: codec.avCodec,
            AVVideoWidthKey: outW,
            AVVideoHeightKey: outH,
            AVVideoCompressionPropertiesKey: compressionProps
        ]
        let videoWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoWriterSettings)
        videoWriterInput.expectsMediaDataInRealTime = false

        let pixelBufferAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: outW,
            kCVPixelBufferHeightKey as String: outH,
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoWriterInput,
            sourcePixelBufferAttributes: pixelBufferAttrs
        )
        writer.add(videoWriterInput)

        if let audioTrack {
            let fmtDesc = audioTrack.formatDescriptions.first.map { $0 as! CMFormatDescription }
            let mediaSubType: FourCharCode = fmtDesc.map { CMFormatDescriptionGetMediaSubType($0) } ?? 0
            let canPassThrough = (mediaSubType == kAudioFormatMPEG4AAC ||
                                  mediaSubType == kAudioFormatMPEGLayer3 ||
                                  mediaSubType == kAudioFormatAppleLossless)

            let targetReader: AVAssetReader?
            if isExternalAudio, let extAsset = externalAudioAsset {
                targetReader = try? AVAssetReader(asset: extAsset)
                audioReader = targetReader
            } else {
                targetReader = reader
            }

            if let targetReader {
                if canPassThrough {
                    let aOut = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil)
                    aOut.alwaysCopiesSampleData = false
                    let aIn = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: fmtDesc)
                    aIn.expectsMediaDataInRealTime = false
                    if targetReader.canAdd(aOut), writer.canAdd(aIn) {
                        targetReader.add(aOut)
                        writer.add(aIn)
                        audioReaderOutput = aOut
                        audioWriterInput = aIn
                    }
                } else {
                    // Transcode PCM / WAV / FLAC / Opus to MP4-compatible AAC
                    let pcmSettings: [String: Any] = [
                        AVFormatIDKey: kAudioFormatLinearPCM,
                        AVSampleRateKey: 44100,
                        AVNumberOfChannelsKey: 2,
                        AVLinearPCMBitDepthKey: 16,
                        AVLinearPCMIsFloatKey: false,
                        AVLinearPCMIsBigEndianKey: false,
                        AVLinearPCMIsNonInterleaved: false
                    ]
                    let aacSettings: [String: Any] = [
                        AVFormatIDKey: kAudioFormatMPEG4AAC,
                        AVSampleRateKey: 44100,
                        AVNumberOfChannelsKey: 2,
                        AVEncoderBitRateKey: 192_000
                    ]
                    let aOut = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: pcmSettings)
                    aOut.alwaysCopiesSampleData = false
                    let aIn = AVAssetWriterInput(mediaType: .audio, outputSettings: aacSettings)
                    aIn.expectsMediaDataInRealTime = false
                    if targetReader.canAdd(aOut), writer.canAdd(aIn) {
                        targetReader.add(aOut)
                        writer.add(aIn)
                        audioReaderOutput = aOut
                        audioWriterInput = aIn
                    }
                }
            }
        }

        let audioReaderStarted = (audioReader?.startReading() ?? true)
        guard reader.startReading(), audioReaderStarted, writer.startWriting() else {
            throw NSError(domain: "MediaProcessor", code: -3, userInfo: [
                NSLocalizedDescriptionKey: "无法启动音视频读写器：\(writer.error?.localizedDescription ?? reader.error?.localizedDescription ?? audioReader?.error?.localizedDescription ?? "未知错误")"
            ])
        }
        writer.startSession(atSourceTime: config.trimEnabled ? startCMTime : .zero)

        let group = DispatchGroup()
        let videoDuration = asset.duration

        // 1. Mux audio track (original or external lip-sync audio) in parallel with re-entrancy guard
        if let audioReaderOutput, let audioWriterInput {
            group.enter()
            var audioEnded = false
            let audioQueue = DispatchQueue(label: "com.facefusionmac.audioexport")
            audioWriterInput.requestMediaDataWhenReady(on: audioQueue) {
                guard !audioEnded else { return }
                while audioWriterInput.isReadyForMoreMediaData {
                    if isCancelled() {
                        audioEnded = true
                        audioWriterInput.markAsFinished()
                        group.leave()
                        return
                    }
                    let finished = autoreleasepool { () -> Bool in
                        if let sample = audioReaderOutput.copyNextSampleBuffer() {
                            let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                            if isExternalAudio, videoDuration.isNumeric, CMTimeCompare(pts, videoDuration) > 0 {
                                return true
                            }
                            audioWriterInput.append(sample)
                            return false
                        }
                        return true
                    }
                    if finished {
                        audioEnded = true
                        audioWriterInput.markAsFinished()
                        group.leave()
                        return
                    }
                }
            }
        }

        // 2. Determine whether we can use the Zero-Copy GPU + Accelerate fast path (now works EVEN for rotated iPhone videos!)
        let canUseFastGPUPath = !isHeadSwap &&
            faceSession == nil &&
            config.swapEnabled &&
            config.swapPixelBoost == .x256 &&
            config.usesSinglePrimaryFace &&
            config.enhancerModel == .none &&
            !config.lipSyncEnabled &&
            !config.ageModifierEnabled &&
            !config.hasActiveFaceEditorOffsets &&
            !config.colorizerEnabled &&
            config.bgRemoverModel == .none &&
            config.frameEnhancerModel == .none &&
            !config.debuggerEnabled

        if canUseFastGPUPath {
            engine.resetDetectorSmoothing()
        }

        // 3. Bounded 3-frame Producer-Consumer Async Pipeline:
        //    Producer (decode+CoreML+GPU) runs concurrently with Consumer (VideoToolbox HW encode)!
        let ringLock = NSLock()
        var ringBuffer: [(pb: CVPixelBuffer, pts: CMTime)] = []
        var producerFinished = false
        var nsfwDetected = false
        var producerError: Error? = nil
        let nsfwCheckInterval = max(1, Int(nominalFps.rounded()))
        let freeSlots = DispatchSemaphore(value: 3)
        let readyFrames = DispatchSemaphore(value: 0)

        let cancelWatcher: DispatchSourceTimer?
        if headSession != nil || fastHeadSession != nil {
            let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
            timer.schedule(deadline: .now() + 0.1, repeating: 0.1)
            timer.setEventHandler {
                if isCancelled() {
                    headSession?.cancel()
                    fastHeadSession?.cancel()
                    timer.cancel()
                }
            }
            timer.resume()
            cancelWatcher = timer
        } else {
            cancelWatcher = nil
        }
        defer { cancelWatcher?.cancel() }

        let srgb = CGColorSpaceCreateDeviceRGB()
        let startTime = CFAbsoluteTimeGetCurrent()

        // Producer thread: Decode + CoreML ANE + GPU render
        group.enter()
        let inferQueue = DispatchQueue(label: "com.facefusionmac.videoinfer", qos: .userInitiated)
        inferQueue.async { [weak self] in
            defer {
                ringLock.lock()
                producerFinished = true
                ringLock.unlock()
                readyFrames.signal()
                group.leave()
            }
            guard let self else { return }
            var frameIdx = 0

            while !isCancelled() {
                var shouldBreak = false
                autoreleasepool {
                    guard let sample = videoReaderOutput.copyNextSampleBuffer() else {
                        shouldBreak = true
                        return
                    }
                    let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                    guard let pb = CMSampleBufferGetImageBuffer(sample) else { return }

                    // Timed wait so Cancel wakes up within 50ms and NEVER deadlocks!
                    var acquired = false
                    while !isCancelled() {
                        if freeSlots.wait(timeout: .now() + 0.05) == .success {
                            acquired = true
                            break
                        }
                    }
                    if !acquired || isCancelled() {
                        if acquired { freeSlots.signal() }
                        shouldBreak = true
                        return
                    }

                    var outPB: CVPixelBuffer? = nil
                    var previewFrame: CGImage? = nil

                    var baseCI = CIImage(cvPixelBuffer: pb)
                    if !preferredTransform.isIdentity {
                        if let orientation = Self.orientation(from: preferredTransform) {
                            baseCI = baseCI.oriented(orientation)
                        } else {
                            // Fallback for non-90-degree arbitrary transforms: conjugate by Y-flip to match CIImage bottom-left coords
                            let h = baseCI.extent.height
                            let flipY = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: h)
                            let conjugated = flipY.concatenating(preferredTransform).concatenating(flipY)
                            baseCI = baseCI.transformed(by: conjugated)
                        }
                        let ext = baseCI.extent
                        if ext.origin.x != 0 || ext.origin.y != 0 {
                            baseCI = baseCI.transformed(by: CGAffineTransform(translationX: -ext.origin.x, y: -ext.origin.y))
                        }
                    }

                    // Sample ~1 frame/sec for local CoreML NSFW safety check (~2.9 ms overhead)
                    if frameIdx % nsfwCheckInterval == 0, engine.isNSFW(baseCI) {
                        ringLock.lock()
                        nsfwDetected = true
                        ringLock.unlock()
                        freeSlots.signal()
                        shouldBreak = true
                        return
                    }

                    if canUseFastGPUPath {
                        let (blendedCI, _) = engine.processCIImageFast(baseCI, config: config)
                        let finalCI: CIImage
                        if Int(blendedCI.extent.width) != outW || Int(blendedCI.extent.height) != outH {
                            let sx = CGFloat(outW) / max(1.0, blendedCI.extent.width)
                            let sy = CGFloat(outH) / max(1.0, blendedCI.extent.height)
                            finalCI = blendedCI.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
                        } else {
                            finalCI = blendedCI
                        }
                        outPB = self.renderCIImageToPixelBuffer(finalCI, pool: adaptor.pixelBufferPool, width: outW, height: outH, colorSpace: srgb)
                        if frameIdx % 18 == 0 {
                            let scale = min(1.0, 480.0 / max(1.0, blendedCI.extent.width))
                            let thumbCI = blendedCI.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                            previewFrame = self.ciContext.createCGImage(thumbCI, from: thumbCI.extent)
                        }
                    } else if let frameCG = self.ciContext.createCGImage(baseCI, from: baseCI.extent) {
                        let workingFrame: CGImage
                        if let headSession {
                            do {
                                workingFrame = try headSession.processFrame(frameCG, settings: config).image
                            } catch {
                                if !isCancelled() {
                                    ringLock.lock()
                                    producerError = error
                                    ringLock.unlock()
                                }
                                freeSlots.signal()
                                shouldBreak = true
                                return
                            }
                        } else if let fastHeadSession {
                            do {
                                workingFrame = try fastHeadSession.processFrame(frameCG, settings: config)
                            } catch {
                                if !isCancelled() {
                                    ringLock.lock()
                                    producerError = error
                                    ringLock.unlock()
                                }
                                freeSlots.signal()
                                shouldBreak = true
                                return
                            }
                        } else if let faceSession {
                            workingFrame = faceSession.processFrame(frameCG, settings: config)
                        } else {
                            workingFrame = frameCG
                        }

                        let audioTensor = melSpec.flatMap {
                            AudioMelExtractor.makeWav2LipAudioTensor(
                                melSpec: $0,
                                timeSeconds: CMTimeGetSeconds(pts),
                                weight: Float(effectiveConfig.lipSyncWeight)
                            )
                        }
                        let needsPostPipeline = (!isHeadSwap && faceSession == nil) ||
                            effectiveConfig.enhancerModel != .none ||
                            effectiveConfig.lipSyncEnabled ||
                            effectiveConfig.ageModifierEnabled ||
                            effectiveConfig.hasActiveFaceEditorOffsets ||
                            effectiveConfig.colorizerEnabled ||
                            effectiveConfig.bgRemoverModel != .none ||
                            effectiveConfig.frameEnhancerModel != .none ||
                            effectiveConfig.debuggerEnabled

                        let processed = needsPostPipeline
                            ? engine.processImage(workingFrame, config: effectiveConfig, audioMelTensor: audioTensor).image
                            : workingFrame
                        outPB = self.makePixelBuffer(from: processed, pool: adaptor.pixelBufferPool, width: outW, height: outH)
                        if isHeadSwap || frameIdx % 12 == 0 {
                            let pCI = CIImage(cgImage: processed)
                            let scale = min(1.0, 480.0 / max(1.0, pCI.extent.width))
                            let thumbCI = pCI.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                            previewFrame = self.ciContext.createCGImage(thumbCI, from: thumbCI.extent)
                        }
                    }

                    if let readyPB = outPB {
                        ringLock.lock()
                        ringBuffer.append((readyPB, pts))
                        ringLock.unlock()
                        readyFrames.signal()
                    } else {
                        freeSlots.signal()
                    }

                    frameIdx += 1
                    if frameIdx % 60 == 0 {
                        self.ciContext.clearCaches()
                        engine.clearIntermediateCaches()
                    }
                    let elapsed = max(0.01, CFAbsoluteTimeGetCurrent() - startTime)
                    let exportFps = Double(frameIdx) / elapsed
                    let prog = min(0.99, max(0.0, (CMTimeGetSeconds(pts) - trimStart) / durationSec))
                    let remainingFrames = max(0, estTotalFrames - frameIdx)
                    let etaSec = (exportFps > 0.1) ? Double(remainingFrames) / exportFps : 0
                    onProgress(prog, frameIdx, estTotalFrames, exportFps, etaSec, previewFrame)
                }
                if shouldBreak { break }
            }
        }

        // Consumer thread: VideoToolbox Hardware Encoder
        group.enter()
        let encodeQueue = DispatchQueue(label: "com.facefusionmac.videoencode", qos: .userInitiated)
        var consumerEnded = false
        videoWriterInput.requestMediaDataWhenReady(on: encodeQueue) {
            guard !consumerEnded else { return }
            while videoWriterInput.isReadyForMoreMediaData {
                if isCancelled() {
                    consumerEnded = true
                    videoWriterInput.markAsFinished()
                    freeSlots.signal()
                    group.leave()
                    return
                }
                // Timed wait so Cancel wakes up within 50ms and NEVER deadlocks!
                let waitRes = readyFrames.wait(timeout: .now() + 0.05)
                if isCancelled() {
                    consumerEnded = true
                    videoWriterInput.markAsFinished()
                    freeSlots.signal()
                    group.leave()
                    return
                }
                ringLock.lock()
                let item: (pb: CVPixelBuffer, pts: CMTime)? = ringBuffer.isEmpty ? nil : ringBuffer.removeFirst()
                let done = producerFinished && ringBuffer.isEmpty
                ringLock.unlock()

                if let item {
                    _ = autoreleasepool {
                        adaptor.append(item.pb, withPresentationTime: item.pts)
                    }
                    freeSlots.signal()
                } else if done {
                    consumerEnded = true
                    videoWriterInput.markAsFinished()
                    group.leave()
                    return
                } else if waitRes == .timedOut {
                    continue
                }
            }
        }

        group.wait()

        if isCancelled() || nsfwDetected || producerError != nil {
            reader.cancelReading()
            audioReader?.cancelReading()
            writer.cancelWriting()
            try? FileManager.default.removeItem(at: outputURL)
            if let producerError {
                throw producerError
            }
            if nsfwDetected {
                throw NSError(domain: "MediaProcessor", code: -5, userInfo: [
                    NSLocalizedDescriptionKey: "⚠️ 检测到违规/NSFW视频画面，已自动中止导出"
                ])
            }
            return
        }

        let finishSem = DispatchSemaphore(value: 0)
        writer.finishWriting { finishSem.signal() }
        finishSem.wait()

        if writer.status == .failed {
            throw writer.error ?? NSError(domain: "MediaProcessor", code: -4, userInfo: [NSLocalizedDescriptionKey: "视频写入失败"])
        }
        let totalElapsed = max(0.01, CFAbsoluteTimeGetCurrent() - startTime)
        onProgress(1.0, estTotalFrames, estTotalFrames, Double(estTotalFrames) / totalElapsed, 0, nil)
    }

    private static func orientation(from t: CGAffineTransform) -> CGImagePropertyOrientation? {
        let a = Int(round(t.a)), b = Int(round(t.b)), c = Int(round(t.c)), d = Int(round(t.d))
        switch (a, b, c, d) {
        case (1, 0, 0, 1): return .up
        case (0, 1, -1, 0): return .right
        case (0, -1, 1, 0): return .left
        case (-1, 0, 0, -1): return .down
        case (-1, 0, 0, 1): return .upMirrored
        case (1, 0, 0, -1): return .downMirrored
        case (0, 1, 1, 0): return .rightMirrored
        case (0, -1, -1, 0): return .leftMirrored
        default: return nil
        }
    }

    private func renderCIImageToPixelBuffer(
        _ ciImage: CIImage,
        pool: CVPixelBufferPool?,
        width: Int,
        height: Int,
        colorSpace: CGColorSpace
    ) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        if let pool {
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb)
        } else {
            CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &pb)
        }
        guard let pixelBuffer = pb else { return nil }
        let bounds = CGRect(x: 0, y: 0, width: width, height: height)
        ciContext.render(ciImage, to: pixelBuffer, bounds: bounds, colorSpace: colorSpace)
        return pixelBuffer
    }

    private func makePixelBuffer(from cgImage: CGImage, pool: CVPixelBufferPool?, width: Int, height: Int) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        if let pool {
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb)
        } else {
            CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &pb)
        }
        guard let pixelBuffer = pb else { return nil }
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: baseAddr, width: width, height: height, bitsPerComponent: 8, bytesPerRow: bytesPerRow,
            space: colorSpace, bitmapInfo: bitmapInfo
        ) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return pixelBuffer
    }
}
