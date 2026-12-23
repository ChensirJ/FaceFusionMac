import Accelerate
import AppKit
import CoreGraphics
import CoreImage
import CoreML
import Foundation
import Metal
import Vision

/// Unified Native Apple Silicon CoreML + Metal FaceFusion Engine.
/// Supports:
/// - 9 CoreML Face Swappers (lazy-loaded with .mlmodelc caching)
/// - Multi-source reference face embedding averaging
/// - Multi-face selection (largest / all / leftmost / rightmost)
/// - Reinhard skin-tone color transfer + customizable feathered oval mask + BiSeNet 19-class FaceParser region mask
/// - GFPGAN 1.4 512x512 Face Enhancer
/// - MODNet 512 (166 FPS) & RMBG 1.4 1024 Background Remover (blur / green / black / white / transparent)
/// - RealESRGAN 2x Tiled Full-Frame Super Resolution
/// - Face Debugger Overlay (bounding boxes + 5-point landmarks)
final class CoreMLSwapEngine {
    private let detector = FaceDetector()
    private let ciContext: CIContext
    private let stateLock = NSLock()
    private let inferenceLock = NSLock()

    private let modelDir: URL
    let nsfwGuard: NSFWGuard
    private var arcFaceModel: MLModel?
    private var swapModels: [SwapModelType: MLModel] = [:]
    private var crossFaceModels: [SwapModelFamily: MLModel] = [:]
    private var inSwapperEmap: [Float]?

    // Auxiliary processor models (all lazy-loaded by package name)
    private var auxModels: [String: MLModel] = [:]

    // Cached averaged source ArcFace raw 512-dim embedding + per-family derived embeddings
    private var rawSourceEmbedding: [Float]?
    private var sourceEmbeddings: [SwapModelFamily: MLMultiArray] = [:]
    // Optional target reference face embedding (L2-normalized) for FaceFusion `.reference` selector mode
    private var targetReferenceEmbedding: [Float]?

    // Preallocated input buffers & reusable zero-allocation RGBA scratch buffers
    private let targetInput256: MLMultiArray
    private let targetInput128: MLMultiArray
    private let targetInput512: MLMultiArray
    private var scratchCropRGBA256 = [UInt8](repeating: 0, count: 256 * 256 * 4)
    private var scratchCropRGBA128 = [UInt8](repeating: 0, count: 128 * 128 * 4)
    private var scratchOutRGBA256 = [UInt8](repeating: 255, count: 256 * 256 * 4)
    private var scratchOutRGBA128 = [UInt8](repeating: 255, count: 128 * 128 * 4)
    private var scratchChanR256 = [UInt8](repeating: 0, count: 256 * 256)
    private var scratchChanG256 = [UInt8](repeating: 0, count: 256 * 256)
    private var scratchChanB256 = [UInt8](repeating: 0, count: 256 * 256)
    private var scratchOutPlane256 = [Float](repeating: 0, count: 256 * 256)
    private let srgbColorSpace = CGColorSpaceCreateDeviceRGB()

    // Cached oval mask by quantized (size, scale, blur) & lower-face lip-sync mask
    private var cachedMaskKey: String = ""
    private var cachedMaskCI: CIImage?
    private lazy var cachedLowerFaceMask96: CIImage = Self.makeLowerFaceMask(size: 96)

    private(set) var isLoaded = false

    init() {
        if let device = MTLCreateSystemDefaultDevice() {
            self.ciContext = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
        } else {
            self.ciContext = CIContext(options: [.cacheIntermediates: false])
        }
        let resolvedDir = Self.resolveModelsDirectory()
        self.modelDir = resolvedDir
        self.nsfwGuard = NSFWGuard(modelDir: resolvedDir)
        self.targetInput256 = try! MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32)
        self.targetInput128 = try! MLMultiArray(shape: [1, 3, 128, 128], dataType: .float32)
        self.targetInput512 = try! MLMultiArray(shape: [1, 3, 512, 512], dataType: .float32)
    }

    // MARK: - Model Loading (Lazy + Disk-Cached .mlmodelc)

    var availableSwapModels: [SwapModelType] {
        SwapModelType.allCases.filter { type in
            guard hasModel(named: type.packageName) else { return false }
            switch type.family {
            case .hyperSwap: return true
            case .simSwap: return hasModel(named: "CrossFaceSimSwap")
            case .hifiFace: return hasModel(named: "CrossFaceHiFiFace")
            case .ghost: return hasModel(named: "CrossFaceGhost")
            case .inSwapper:
                return FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("inswapper_emap.bin").path)
            }
        }
    }

    private func hasModel(named name: String) -> Bool {
        ["mlmodelc", "mlpackage"].contains { ext in
            FileManager.default.fileExists(atPath: modelDir.appendingPathComponent(name + "." + ext).path)
        }
    }

    func loadInitialModels(defaultModel: SwapModelType = .hyperSwap1A) throws {
        let config = Self.makeConfig()
        let arcFace = try Self.compileAndLoad(named: "ArcFace", in: modelDir, config: config)
        stateLock.lock()
        self.arcFaceModel = arcFace
        self.isLoaded = true
        stateLock.unlock()

        try ensureSwapModelLoaded(defaultModel)
    }

    func ensurePipelineModelsLoaded(for config: PipelineConfig) throws {
        if config.swapEnabled {
            try ensureSwapModelLoaded(config.swapModel)
        }
        if config.useFaceParserMask {
            try ensureAuxModelLoaded("FaceParser")
        }
        if let enhPkg = config.enhancerModel.packageName {
            try ensureAuxModelLoaded(enhPkg)
        }
        if let bgPkg = config.bgRemoverModel.packageName {
            try ensureAuxModelLoaded(bgPkg)
        }
        if let upPkg = config.frameEnhancerModel.packageName {
            try ensureAuxModelLoaded(upPkg)
        }
        if config.lipSyncEnabled {
            try ensureAuxModelLoaded("Wav2Lip96")
        }
        if config.colorizerEnabled && hasModel(named: "DeOldify") {
            try ensureAuxModelLoaded("DeOldify")
        }
    }

    func ensureSwapModelLoaded(_ type: SwapModelType) throws {
        let config = Self.makeConfig()
        stateLock.lock()
        let hasSwapper = swapModels[type] != nil
        stateLock.unlock()

        if !hasSwapper {
            let model = try Self.compileAndLoad(named: type.packageName, in: modelDir, config: config)
            stateLock.lock()
            swapModels[type] = model
            stateLock.unlock()
        }

        switch type.family {
        case .hyperSwap:
            break
        case .simSwap:
            try ensureCrossFaceLoaded(family: .simSwap, packageName: "CrossFaceSimSwap", config: config)
        case .hifiFace:
            try ensureCrossFaceLoaded(family: .hifiFace, packageName: "CrossFaceHiFiFace", config: config)
        case .ghost:
            try ensureCrossFaceLoaded(family: .ghost, packageName: "CrossFaceGhost", config: config)
        case .inSwapper:
            try ensureInSwapperEmapLoaded()
        }

        try? ensureSourceEmbeddingReady(for: type.family)
    }

    func ensureAuxModelLoaded(_ packageName: String) throws {
        stateLock.lock()
        let exists = auxModels[packageName] != nil
        stateLock.unlock()
        if exists { return }

        let model = try Self.compileAndLoad(named: packageName, in: modelDir, config: Self.makeConfig())
        stateLock.lock()
        auxModels[packageName] = model
        stateLock.unlock()
    }

    private func getAuxModel(_ packageName: String) -> MLModel? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return auxModels[packageName]
    }

    private func ensureCrossFaceLoaded(family: SwapModelFamily, packageName: String, config: MLModelConfiguration) throws {
        stateLock.lock()
        let exists = crossFaceModels[family] != nil
        stateLock.unlock()
        if exists { return }
        let model = try Self.compileAndLoad(named: packageName, in: modelDir, config: config)
        stateLock.lock()
        crossFaceModels[family] = model
        stateLock.unlock()
    }

    private func ensureInSwapperEmapLoaded() throws {
        stateLock.lock()
        let exists = inSwapperEmap != nil
        stateLock.unlock()
        if exists { return }

        let url = modelDir.appendingPathComponent("inswapper_emap.bin")
        let data = try Data(contentsOf: url)
        let count = 512 * 512
        guard data.count >= count * MemoryLayout<Float>.size else {
            throw NSError(domain: "CoreMLSwapEngine", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "inswapper_emap.bin 大小异常"
            ])
        }
        var emap = [Float](repeating: 0, count: count)
        _ = emap.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        stateLock.lock()
        self.inSwapperEmap = emap
        stateLock.unlock()
    }

    private static func makeConfig() -> MLModelConfiguration {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        return config
    }

    func isNSFW(_ cgImage: CGImage) -> Bool {
        nsfwGuard.isNSFW(cgImage)
    }

    func isNSFW(_ ciImage: CIImage) -> Bool {
        nsfwGuard.isNSFW(ciImage, ciContext: ciContext)
    }

    private static func resolveModelsDirectory() -> URL {
        // 0. Explicit environment variable override
        if let envDir = ProcessInfo.processInfo.environment["FACEFUSION_MODELS_DIR"],
           !envDir.isEmpty,
           FileManager.default.fileExists(atPath: envDir) {
            return URL(fileURLWithPath: envDir)
        }
        // 1. Models included in the signed application bundle.
        if let resURL = Bundle.main.resourceURL?.appendingPathComponent("Models"),
           FileManager.default.fileExists(atPath: resURL.path) {
            return resURL
        }
        // 2. External models beside a standalone build.
        let siblingURL = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Models")
        if FileManager.default.fileExists(atPath: siblingURL.path) {
            return siblingURL
        }
        // 3. Relative to current working directory
        let cwdURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("Models")
        if FileManager.default.fileExists(atPath: cwdURL.path) {
            return cwdURL
        }
        return siblingURL
    }

    private static func compileAndLoad(named name: String, in dir: URL, config: MLModelConfiguration) throws -> MLModel {
        let compiledURL = dir.appendingPathComponent("\(name).mlmodelc")
        if FileManager.default.fileExists(atPath: compiledURL.path) {
            return try MLModel(contentsOf: compiledURL, configuration: config)
        }
        let packageURL = dir.appendingPathComponent("\(name).mlpackage")
        let tempCompiled = try MLModel.compileModel(at: packageURL)
        if shouldCacheCompiledModels(in: dir) {
            try? FileManager.default.copyItem(at: tempCompiled, to: compiledURL)
        }
        return try MLModel(contentsOf: tempCompiled, configuration: config)
    }

    static func shouldCacheCompiledModels(in directory: URL) -> Bool {
        let bundlePath = Bundle.main.bundleURL.resolvingSymlinksInPath().path
        let modelPath = directory.resolvingSymlinksInPath().path
        return !modelPath.hasPrefix(bundlePath + "/")
    }

    // MARK: - Multi-Source Reference Face Extraction (Averaged Identity)

    /// Extract ArcFace 512-dim embeddings from all provided source photos and average them.
    /// Returns the number of valid faces extracted.
    func setSourceImages(_ nsImages: [NSImage], activeModel: SwapModelType) -> Int {
        stateLock.lock()
        let arcFace = arcFaceModel
        stateLock.unlock()
        guard let arcFace else { return 0 }

        var sumVec = [Float](repeating: 0, count: 512)
        var validCount = 0

        for nsImage in nsImages {
            guard let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil),
                  let points = detector.detectPrimaryFace5Points(in: cgImage)
            else { continue }

            if let embedding = try? arcFaceEmbedding(for: cgImage, points: points, model: arcFace) {
                for i in 0..<512 { sumVec[i] += embedding[i] }
                validCount += 1
            }
        }

        if validCount == 0 {
            stateLock.lock()
            self.rawSourceEmbedding = nil
            self.sourceEmbeddings.removeAll()
            stateLock.unlock()
            return 0
        }

        let invCount = 1.0 / Float(validCount)
        for i in 0..<512 { sumVec[i] *= invCount }

        stateLock.lock()
        self.rawSourceEmbedding = sumVec
        self.sourceEmbeddings.removeAll()
        stateLock.unlock()

        try? ensureSourceEmbeddingReady(for: activeModel.family)
        return validCount
    }

    private func arcFaceEmbedding(for image: CGImage, points: [CGPoint], model: MLModel) throws -> [Float]? {
        let landmarks = WarpTemplate.scaled(WarpTemplate.arcface112v2, size: 112)
        let matrix = estimateSimilarityTransform(from: points, to: landmarks)
        guard let warped = warpCGImage(image, transform: matrix, outputSize: 112),
              let input = cgImageToArcFaceArray(warped, size: 112),
              let result = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["input": input]))
                  .featureValue(for: "output")?.multiArrayValue,
              result.count == 512 else { return nil }
        return (0..<512).map { result[$0].floatValue }
    }

    private func ensureSourceEmbeddingReady(for family: SwapModelFamily) throws {
        stateLock.lock()
        if sourceEmbeddings[family] != nil {
            stateLock.unlock()
            return
        }
        guard let rawVec = rawSourceEmbedding else {
            stateLock.unlock()
            return
        }
        let crossModel = crossFaceModels[family]
        let emap = inSwapperEmap
        stateLock.unlock()

        let derived: MLMultiArray
        switch family {
        case .hyperSwap:
            derived = try Self.makeL2NormalizedArray(from: rawVec)
        case .simSwap, .hifiFace:
            guard let crossModel else { return }
            let rawArr = try Self.makeMultiArray(from: rawVec)
            let out = try crossModel.prediction(from: MLDictionaryFeatureProvider(dictionary: ["input": rawArr]))
            guard let conv = out.featureValue(for: "output")?.multiArrayValue else { return }
            derived = try Self.l2Normalize(conv)
        case .ghost:
            guard let crossModel else { return }
            let rawArr = try Self.makeMultiArray(from: rawVec)
            let out = try crossModel.prediction(from: MLDictionaryFeatureProvider(dictionary: ["input": rawArr]))
            guard let conv = out.featureValue(for: "output")?.multiArrayValue else { return }
            derived = try Self.copyMultiArray512(conv)
        case .inSwapper:
            guard let emap else { return }
            var sumSq: Float = 0
            for i in 0..<512 { sumSq += rawVec[i] * rawVec[i] }
            let invNorm: Float = 1.0 / max(sqrt(sumSq), 1e-8)
            let out = try MLMultiArray(shape: [1, 512], dataType: .float32)
            let dstPtr = out.dataPointer.assumingMemoryBound(to: Float.self)
            for j in 0..<512 {
                var acc: Float = 0
                for i in 0..<512 { acc += rawVec[i] * emap[i * 512 + j] }
                dstPtr[j] = acc * invNorm
            }
            derived = out
        }

        stateLock.lock()
        sourceEmbeddings[family] = derived
        stateLock.unlock()
    }

    var hasSourceFace: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return rawSourceEmbedding != nil
    }

    var hasTargetReferenceFace: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return targetReferenceEmbedding != nil
    }

    /// Set the target reference face for FaceFusion's `.reference` face selector mode.
    func setTargetReferenceImage(_ nsImage: NSImage?) -> Bool {
        guard let nsImage,
              let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            stateLock.lock()
            targetReferenceEmbedding = nil
            stateLock.unlock()
            return false
        }
        stateLock.lock()
        let arcFace = arcFaceModel
        stateLock.unlock()
        guard let arcFace,
              let points = detector.detectPrimaryFace5Points(in: cgImage),
              let raw = try? arcFaceEmbedding(for: cgImage, points: points, model: arcFace) else {
            stateLock.lock()
            targetReferenceEmbedding = nil
            stateLock.unlock()
            return false
        }
        let norm = Self.l2NormalizedVector(raw)
        stateLock.lock()
        targetReferenceEmbedding = norm
        stateLock.unlock()
        return true
    }

    func clearTargetReferenceImage() {
        stateLock.lock()
        targetReferenceEmbedding = nil
        stateLock.unlock()
    }

    private static func l2NormalizedVector(_ v: [Float]) -> [Float] {
        var sumSq: Float = 0
        for x in v { sumSq += x * x }
        let inv = 1.0 / max(sqrt(sumSq), 1e-8)
        return v.map { $0 * inv }
    }

    private func selectFaces(in image: CGImage, config: PipelineConfig) -> [DetectedFace] {
        let candidates = detector.detectFaces(in: image, config: config)
        guard config.faceSelectorMode == .reference else { return candidates }
        stateLock.lock()
        let refEmb = targetReferenceEmbedding
        let arcFace = arcFaceModel
        stateLock.unlock()
        guard let refEmb, let arcFace else {
            return candidates.first.map { [$0] } ?? []
        }
        var matched: [DetectedFace] = []
        for face in candidates {
            guard let raw = try? arcFaceEmbedding(for: image, points: face.fivePoints, model: arcFace) else { continue }
            let emb = Self.l2NormalizedVector(raw)
            var dot: Float = 0
            for i in 0..<min(emb.count, refEmb.count) { dot += emb[i] * refEmb[i] }
            let dist = Double(1.0 - dot)
            if dist <= config.referenceFaceDistance {
                matched.append(face)
            }
        }
        return matched
    }

    // MARK: - Unified Frame & Image Pipeline

    func resetDetectorSmoothing() {
        detector.resetSmoothing()
    }

    func clearIntermediateCaches() {
        inferenceLock.lock()
        ciContext.clearCaches()
        inferenceLock.unlock()
    }

    /// Ultra-fast Zero-Copy GPU + Accelerate real-time webcam pipeline.
    func processFrameToCIImage(
        _ pixelBuffer: CVPixelBuffer,
        mirror: Bool,
        config: PipelineConfig
    ) -> (image: CIImage, inferenceMs: Double) {
        var baseCI = CIImage(cvPixelBuffer: pixelBuffer)
        if mirror {
            baseCI = baseCI.oriented(.upMirrored)
        }
        return processCIImageFast(baseCI, config: config)
    }

    /// Ultra-fast Zero-Copy GPU + Accelerate pipeline for any `CIImage` (webcam OR rotated/unrotated video frames).
    /// Zero full-res GPU->CPU readbacks, 320px Vision + EMA smoothing, vDSP SIMD tensor math.
    func processCIImageFast(
        _ baseCI: CIImage,
        config: PipelineConfig
    ) -> (image: CIImage, inferenceMs: Double) {
        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        let t0 = CFAbsoluteTimeGetCurrent()
        let extent = baseCI.extent
        let H = extent.height

        guard config.swapEnabled,
              let points = detector.detectPrimaryFaceFast(
                in: baseCI,
                ciContext: ciContext,
                minScore: config.faceDetectorScore,
                minSizeRatio: config.minFaceSizeRatio,
                temporalSmoothing: config.temporalSmoothing
              )
        else {
            return (baseCI, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        }

        stateLock.lock()
        let activeModel = swapModels[config.swapModel]
        let activeEmb = sourceEmbeddings[config.swapModel.family]
        stateLock.unlock()

        guard let activeModel, let activeEmb else {
            return (baseCI, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        }

        let modelType = config.swapModel
        let size = modelType.inputSize
        let sizeF = CGFloat(size)
        let plane = size * size

        // 1. GPU warp ONLY the tiny 256x256 (or 128x128) face crop with exact top-left orientation
        let dstPts = WarpTemplate.scaled(modelType.warpTemplate, size: sizeF)
        let M = estimateSimilarityTransform(from: points, to: dstPts)
        let flipSrc = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: H)
        let flipCrop = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: sizeF)
        let cropCITransform = flipSrc.concatenating(M).concatenating(flipCrop)
        let cropBounds = CGRect(x: 0, y: 0, width: size, height: size)
        let warpedCropCI = baseCI.transformed(by: cropCITransform).cropped(to: cropBounds)
        guard let cropCG = ciContext.createCGImage(warpedCropCI, from: cropBounds) else {
            return (baseCI, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        }

        let targetArray = (size == 128) ? targetInput128 : targetInput256
        if size == 256 {
            drawCGImageToRGBA(cropCG, into: &scratchCropRGBA256, size: 256)
            fillTargetInputAccelerated(
                rgba: scratchCropRGBA256,
                into: targetArray,
                plane: plane,
                mean: modelType.inputMean,
                std: modelType.inputStd
            )
        } else {
            drawCGImageToRGBA(cropCG, into: &scratchCropRGBA128, size: 128)
            fillTargetInputAccelerated(
                rgba: scratchCropRGBA128,
                into: targetArray,
                plane: plane,
                mean: modelType.inputMean,
                std: modelType.inputStd
            )
        }

        // 2. Run CoreML swapper inference
        guard let outFeature = try? activeModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "target": targetArray,
                "source": activeEmb
            ])
        ), let outArray = outFeature.featureValue(for: "output")?.multiArrayValue else {
            return (baseCI, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        }

        // 3. Vectorized Accelerate NCHW Float32 -> RGBA8 + optional in-place Reinhard color match
        let swappedBitmapData: Data
        let colorStrength = Float(min(max(config.colorTransferStrength, 0.0), 1.0))
        if size == 256 {
            fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA256, plane: plane, denorm: modelType.denormOutput)
            if config.colorTransferEnabled {
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA256, tgtRGBA: scratchCropRGBA256, size: 256, strength: colorStrength)
            }
            swappedBitmapData = Data(scratchOutRGBA256)
        } else {
            fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA128, plane: plane, denorm: modelType.denormOutput)
            if config.colorTransferEnabled {
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA128, tgtRGBA: scratchCropRGBA128, size: 128, strength: colorStrength)
            }
            swappedBitmapData = Data(scratchOutRGBA128)
        }

        guard let provider = CGDataProvider(data: swappedBitmapData as CFData),
              let swappedCG = CGImage(
                width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: srgbColorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              )
        else {
            return (baseCI, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        }
        let swappedCropCI = CIImage(cgImage: swappedCG)

        // 4. Build mask (oval / box / FaceParser region + padding) & GPU composite directly onto baseCI
        let maskCI = buildCompositeFaceMask(sourceCrop: cropCG, size: size, config: config)

        let invM = M.inverted()
        let ciTransform = flipCrop.concatenating(invM).concatenating(flipSrc)
        let warpedSwappedCI = swappedCropCI.transformed(by: ciTransform)
        let warpedMaskCI = maskCI.transformed(by: ciTransform)

        let blended = warpedSwappedCI.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: baseCI,
            kCIInputMaskImageKey: warpedMaskCI
        ]).cropped(to: extent)

        return (blended, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
    }

    /// Vectorized Accelerate (vDSP) RGBA8 -> NCHW Float32 normalization (5-10x faster than scalar Swift loops).
    private func fillTargetInputAccelerated(
        rgba: [UInt8],
        into arr: MLMultiArray,
        plane: Int,
        mean: (Float, Float, Float),
        std: (Float, Float, Float)
    ) {
        let dst = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let n = vDSP_Length(plane)

        // Deinterleave R, G, B bytes into scratch byte planes
        rgba.withUnsafeBufferPointer { srcBuf in
            let src = srcBuf.baseAddress!
            scratchChanR256.withUnsafeMutableBufferPointer { rBuf in
                scratchChanG256.withUnsafeMutableBufferPointer { gBuf in
                    scratchChanB256.withUnsafeMutableBufferPointer { bBuf in
                        let r = rBuf.baseAddress!
                        let g = gBuf.baseAddress!
                        let b = bBuf.baseAddress!
                        for i in 0..<plane {
                            let idx = i &* 4
                            r[i] = src[idx]
                            g[i] = src[idx &+ 1]
                            b[i] = src[idx &+ 2]
                        }
                        // Convert UInt8 -> Float32 and apply affine scale+bias: (x / 255 - mean) / std = x * s + b
                        var sR = 1.0 / (255.0 * std.0), bR = -mean.0 / std.0
                        var sG = 1.0 / (255.0 * std.1), bG = -mean.1 / std.1
                        var sB = 1.0 / (255.0 * std.2), bB = -mean.2 / std.2

                        vDSP_vfltu8(r, 1, dst, 1, n)
                        vDSP_vsmsa(dst, 1, &sR, &bR, dst, 1, n)

                        vDSP_vfltu8(g, 1, dst.advanced(by: plane), 1, n)
                        vDSP_vsmsa(dst.advanced(by: plane), 1, &sG, &bG, dst.advanced(by: plane), 1, n)

                        vDSP_vfltu8(b, 1, dst.advanced(by: 2 * plane), 1, n)
                        vDSP_vsmsa(dst.advanced(by: 2 * plane), 1, &sB, &bB, dst.advanced(by: 2 * plane), 1, n)
                    }
                }
            }
        }
    }

    /// Vectorized Accelerate (vDSP) NCHW Float32 -> RGBA8 conversion.
    private func fillRGBAFromMultiArrayAccelerated(
        _ arr: MLMultiArray,
        into rgba: inout [UInt8],
        plane: Int,
        denorm: Bool
    ) {
        let src = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let n = vDSP_Length(plane)
        var scale: Float = denorm ? 127.5 : 255.0
        var bias: Float = denorm ? 127.5 : 0.0
        var low: Float = 0.0
        var high: Float = 255.0

        scratchOutPlane256.withUnsafeMutableBufferPointer { tmpBuf in
            let tmp = tmpBuf.baseAddress!
            scratchChanR256.withUnsafeMutableBufferPointer { rBuf in
                scratchChanG256.withUnsafeMutableBufferPointer { gBuf in
                    scratchChanB256.withUnsafeMutableBufferPointer { bBuf in
                        let r = rBuf.baseAddress!
                        let g = gBuf.baseAddress!
                        let b = bBuf.baseAddress!

                        vDSP_vsmsa(src, 1, &scale, &bias, tmp, 1, n)
                        vDSP_vclip(tmp, 1, &low, &high, tmp, 1, n)
                        vDSP_vfixu8(tmp, 1, r, 1, n)

                        vDSP_vsmsa(src.advanced(by: plane), 1, &scale, &bias, tmp, 1, n)
                        vDSP_vclip(tmp, 1, &low, &high, tmp, 1, n)
                        vDSP_vfixu8(tmp, 1, g, 1, n)

                        vDSP_vsmsa(src.advanced(by: 2 * plane), 1, &scale, &bias, tmp, 1, n)
                        vDSP_vclip(tmp, 1, &low, &high, tmp, 1, n)
                        vDSP_vfixu8(tmp, 1, b, 1, n)

                        rgba.withUnsafeMutableBufferPointer { dstBuf in
                            let dst = dstBuf.baseAddress!
                            for i in 0..<plane {
                                let idx = i &* 4
                                dst[idx] = r[i]
                                dst[idx &+ 1] = g[i]
                                dst[idx &+ 2] = b[i]
                                dst[idx &+ 3] = 255
                            }
                        }
                    }
                }
            }
        }
    }

    /// Zero-allocation in-place Reinhard color transfer directly on RGBA8 scratch buffers.
    private func matchColorStatisticsInPlace(srcRGBA: inout [UInt8], tgtRGBA: [UInt8], size: Int, strength: Float = 0.65) {
        let plane = size * size
        let cx = Float(size) * 0.5
        let cy = Float(size) * 0.52
        let rx = Float(size) * 0.34
        let ry = Float(size) * 0.38
        var sMean: (Float, Float, Float) = (0, 0, 0)
        var tMean: (Float, Float, Float) = (0, 0, 0)
        var count: Float = 0

        // Subsample every 2nd pixel for stats (4x faster, identical mean/std!)
        for y in stride(from: 0, to: size, by: 2) {
            let dy = (Float(y) - cy) / ry
            let dy2 = dy * dy
            if dy2 > 1.0 { continue }
            for x in stride(from: 0, to: size, by: 2) {
                let dx = (Float(x) - cx) / rx
                if dx * dx + dy2 > 1.0 { continue }
                let idx = (y * size + x) &* 4
                sMean.0 += Float(srcRGBA[idx]);     sMean.1 += Float(srcRGBA[idx &+ 1]); sMean.2 += Float(srcRGBA[idx &+ 2])
                tMean.0 += Float(tgtRGBA[idx]);     tMean.1 += Float(tgtRGBA[idx &+ 1]); tMean.2 += Float(tgtRGBA[idx &+ 2])
                count += 1
            }
        }
        guard count > 10 else { return }
        sMean.0 /= count; sMean.1 /= count; sMean.2 /= count
        tMean.0 /= count; tMean.1 /= count; tMean.2 /= count

        var sVar: (Float, Float, Float) = (0, 0, 0)
        var tVar: (Float, Float, Float) = (0, 0, 0)
        for y in stride(from: 0, to: size, by: 2) {
            let dy = (Float(y) - cy) / ry
            let dy2 = dy * dy
            if dy2 > 1.0 { continue }
            for x in stride(from: 0, to: size, by: 2) {
                let dx = (Float(x) - cx) / rx
                if dx * dx + dy2 > 1.0 { continue }
                let idx = (y * size + x) &* 4
                let sr = Float(srcRGBA[idx]) - sMean.0;     let sg = Float(srcRGBA[idx &+ 1]) - sMean.1; let sb = Float(srcRGBA[idx &+ 2]) - sMean.2
                let tr = Float(tgtRGBA[idx]) - tMean.0;     let tg = Float(tgtRGBA[idx &+ 1]) - tMean.1; let tb = Float(tgtRGBA[idx &+ 2]) - tMean.2
                sVar.0 += sr * sr; sVar.1 += sg * sg; sVar.2 += sb * sb
                tVar.0 += tr * tr; tVar.1 += tg * tg; tVar.2 += tb * tb
            }
        }

        let scaleR = 1.0 + strength * (min(max(sqrt(tVar.0 / max(sVar.0, 1.0)), 0.7), 1.35) - 1.0)
        let scaleG = 1.0 + strength * (min(max(sqrt(tVar.1 / max(sVar.1, 1.0)), 0.7), 1.35) - 1.0)
        let scaleB = 1.0 + strength * (min(max(sqrt(tVar.2 / max(sVar.2, 1.0)), 0.7), 1.35) - 1.0)
        let shiftR = strength * (tMean.0 - sMean.0)
        let shiftG = strength * (tMean.1 - sMean.1)
        let shiftB = strength * (tMean.2 - sMean.2)

        // Precompute 256-entry LUT per channel (eliminates 65,536 * 3 float multiplies -> instant table lookup!)
        var lutR = [UInt8](repeating: 0, count: 256)
        var lutG = [UInt8](repeating: 0, count: 256)
        var lutB = [UInt8](repeating: 0, count: 256)
        for v in 0..<256 {
            let fv = Float(v)
            lutR[v] = UInt8(min(max((fv - sMean.0) * scaleR + sMean.0 + shiftR, 0), 255))
            lutG[v] = UInt8(min(max((fv - sMean.1) * scaleG + sMean.1 + shiftG, 0), 255))
            lutB[v] = UInt8(min(max((fv - sMean.2) * scaleB + sMean.2 + shiftB, 0), 255))
        }

        srcRGBA.withUnsafeMutableBufferPointer { buf in
            let p = buf.baseAddress!
            for i in 0..<plane {
                let idx = i &* 4
                p[idx]     = lutR[Int(p[idx])]
                p[idx &+ 1] = lutG[Int(p[idx &+ 1])]
                p[idx &+ 2] = lutB[Int(p[idx &+ 2])]
            }
        }
    }

    func processFrame(
        _ pixelBuffer: CVPixelBuffer,
        mirror: Bool,
        config: PipelineConfig
    ) -> (image: CGImage?, inferenceMs: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        var baseCI = CIImage(cvPixelBuffer: pixelBuffer)
        if mirror {
            baseCI = baseCI.oriented(.upMirrored)
        }
        guard let baseCG = ciContext.createCGImage(baseCI, from: baseCI.extent) else {
            return (nil, 0)
        }
        let result = processImage(baseCG, config: config)
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return (result.image, ms)
    }

    func processImage(
        _ inputCG: CGImage,
        config: PipelineConfig,
        audioMelTensor: MLMultiArray? = nil
    ) -> (image: CGImage, faceCount: Int, inferenceMs: Double) {
        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        let t0 = CFAbsoluteTimeGetCurrent()
        var currentCG = inputCG
        let needsFaces = config.swapEnabled || config.enhancerModel != .none ||
            config.lipSyncEnabled || config.ageModifierEnabled ||
            config.hasActiveFaceEditorOffsets || config.debuggerEnabled
        let faces = needsFaces ? selectFaces(in: currentCG, config: config) : []

        // Stage 1: Face Swapper (supports multiple faces)
        if config.swapEnabled, !faces.isEmpty {
            stateLock.lock()
            let activeModel = swapModels[config.swapModel]
            let activeEmb = sourceEmbeddings[config.swapModel.family]
            stateLock.unlock()

            if let activeModel, let activeEmb {
                for face in faces {
                    if let swapped = applyFaceSwap(
                        to: currentCG,
                        face: face,
                        model: activeModel,
                        embedding: activeEmb,
                        config: config
                    ) {
                        currentCG = swapped
                    }
                }
            }
        }

        // Stage 2: Lip Syncer (Wav2Lip 96 Native CoreML - 567 FPS)
        if config.lipSyncEnabled,
           !faces.isEmpty,
           let audioMelTensor,
           let wavModel = getAuxModel("Wav2Lip96") {
            for face in faces {
                if let synced = applyWav2Lip(
                    to: currentCG,
                    face: face,
                    audioTensor: audioMelTensor,
                    model: wavModel
                ) {
                    currentCG = synced
                }
            }
        }

        // Stage 3: Age Modifier (FRAN)
        if config.ageModifierEnabled, abs(config.ageDirection) > 1.0, !faces.isEmpty {
            let ptsPayload = faces.map { f in f.fivePoints.map { [Double($0.x), Double($0.y)] } }
            if let aged = ONNXBridgeClient.shared.run(op: "age", image: currentCG, extra: [
                "faces": ptsPayload,
                "direction": config.ageDirection
            ]) {
                currentCG = aged
            }
        }

        // Stage 4: Face Editor / Expression Control (LivePortrait 3D)
        if config.hasActiveFaceEditorOffsets, !faces.isEmpty {
            let ptsPayload = faces.map { f in f.fivePoints.map { [Double($0.x), Double($0.y)] } }
            if let edited = ONNXBridgeClient.shared.run(op: "face_edit", image: currentCG, extra: [
                "faces": ptsPayload,
                "params": [
                    "smile": config.editSmile,
                    "mouth_open": config.editMouthOpen,
                    "eyebrow": config.editEyebrow,
                    "gaze_h": config.editGazeH,
                    "gaze_v": config.editGazeV,
                    "head_pitch": config.editHeadPitch,
                    "head_yaw": config.editHeadYaw,
                    "head_roll": config.editHeadRoll
                ]
            ]) {
                currentCG = edited
            }
        }

        // Stage 5: Face Enhancer (GFPGAN 1.4 512x512)
        if let enhPkg = config.enhancerModel.packageName,
           !faces.isEmpty,
           let enhModel = getAuxModel(enhPkg) {
            for face in faces {
                if let enhanced = applyFaceEnhancer(
                    to: currentCG,
                    face: face,
                    model: enhModel,
                    blend: config.enhancerBlend
                ) {
                    currentCG = enhanced
                }
            }
        }

        // Stage 6: Frame Colorizer (Native CoreML DeOldify FP16, fallback to DDColor ONNX bridge)
        if config.colorizerEnabled {
            if let deoldifyModel = getAuxModel("DeOldify"),
               let colored = applyDeOldifyColorizer(to: currentCG, model: deoldifyModel, blend: config.colorizerBlend) {
                currentCG = colored
            } else if let colored = ONNXBridgeClient.shared.run(op: "colorize", image: currentCG, extra: [
                "blend": config.colorizerBlend
            ]) {
                currentCG = colored
            }
        }

        // Stage 7: Background Remover (MODNet 512 / RMBG 1.4 1024)
        if let bgPkg = config.bgRemoverModel.packageName,
           let bgModel = getAuxModel(bgPkg) {
            if let matted = applyBackgroundRemover(
                to: currentCG,
                model: bgModel,
                modelType: config.bgRemoverModel,
                fillStyle: config.bgFillStyle
            ) {
                currentCG = matted
            }
        }

        // Stage 8: Frame Enhancer (RealESRGAN 2x tiled super-resolution + configurable blend)
        if let upPkg = config.frameEnhancerModel.packageName,
           let upModel = getAuxModel(upPkg) {
            if let upscaled = applyFrameEnhancer(to: currentCG, model: upModel, blend: config.frameEnhancerBlend) {
                currentCG = upscaled
            }
        }

        // Stage 9: Face Debugger Overlay
        if config.debuggerEnabled, !faces.isEmpty {
            if let debugged = drawFaceDebuggerOverlay(on: currentCG, faces: faces, config: config) {
                currentCG = debugged
            }
        }

        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return (currentCG, faces.count, ms)
    }

    // MARK: - Stage 2: Native CoreML Wav2Lip 96 (567 FPS)

    private func applyWav2Lip(
        to baseCG: CGImage,
        face: DetectedFace,
        audioTensor: MLMultiArray,
        model: MLModel
    ) -> CGImage? {
        let size = 96
        let dstPts = WarpTemplate.scaled(WarpTemplate.ffhq512, size: CGFloat(size))
        let M = estimateSimilarityTransform(from: face.fivePoints, to: dstPts)
        guard let cropCG = warpCGImage(baseCG, transform: M, outputSize: size),
              let targetArr = try? MLMultiArray(shape: [1, 6, 96, 96], dataType: .float32)
        else { return nil }

        let plane = size * size
        var rgba = [UInt8](repeating: 0, count: plane * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        ctx.draw(cropCG, in: CGRect(x: 0, y: 0, width: size, height: size))

        // Wav2Lip expects BGR / 255.0: channels 0..2 = lower-half masked (y >= 48 -> 0), channels 3..5 = full crop
        let ptr = targetArr.dataPointer.assumingMemoryBound(to: Float.self)
        let inv255: Float = 1.0 / 255.0
        for y in 0..<size {
            let masked = (y >= size / 2)
            for x in 0..<size {
                let i = y * size + x
                let base = i * 4
                let r = Float(rgba[base]) * inv255
                let g = Float(rgba[base + 1]) * inv255
                let b = Float(rgba[base + 2]) * inv255
                // Masked half (BGR)
                ptr[i] = masked ? 0 : b
                ptr[plane + i] = masked ? 0 : g
                ptr[2 * plane + i] = masked ? 0 : r
                // Full crop (BGR)
                ptr[3 * plane + i] = b
                ptr[4 * plane + i] = g
                ptr[5 * plane + i] = r
            }
        }

        guard let outFeature = try? model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "source": audioTensor,
                "target": targetArr
            ])
        ), let outArr = outFeature.featureValue(for: "output")?.multiArrayValue else {
            return nil
        }

        // Convert BGR [1, 3, 96, 96] -> RGBA CGImage
        let outPtr = outArr.dataPointer.assumingMemoryBound(to: Float.self)
        var outRGBA = [UInt8](repeating: 255, count: plane * 4)
        for i in 0..<plane {
            let b = min(max(outPtr[i], 0), 1)
            let g = min(max(outPtr[plane + i], 0), 1)
            let r = min(max(outPtr[2 * plane + i], 0), 1)
            let base = i * 4
            outRGBA[base] = UInt8(r * 255.0)
            outRGBA[base + 1] = UInt8(g * 255.0)
            outRGBA[base + 2] = UInt8(b * 255.0)
            outRGBA[base + 3] = 255
        }
        guard let provider = CGDataProvider(data: Data(outRGBA) as CFData),
              let syncedCG = CGImage(
                width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return nil }

        // Lower-face feathered mask (cached 96x96; mouth & chin only, preserving eyes & nose untouched!)
        return compositeCropBack(swappedCG: syncedCG, maskCI: cachedLowerFaceMask96, onto: baseCG, transformM: M, cropSize: size)
    }

    private static func makeLowerFaceMask(size: Int) -> CIImage {
        var bytes = [UInt8](repeating: 0, count: size * size)
        let cx = Double(size) * 0.5
        let cy = Double(size) * 0.72
        let rx = Double(size) * 0.30
        let ry = Double(size) * 0.22
        for y in 0..<size {
            for x in 0..<size {
                let dx = (Double(x) - cx) / rx
                let dy = (Double(y) - cy) / ry
                let dist = sqrt(dx * dx + dy * dy)
                let a: Double
                if dist <= 0.6 { a = 1.0 }
                else if dist >= 1.0 { a = 0.0 }
                else {
                    let t = (dist - 0.6) / 0.4
                    a = 0.5 * (1.0 + cos(Double.pi * t))
                }
                bytes[y * size + x] = UInt8(a * 255.0)
            }
        }
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let cg = CGImage(
            width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 8,
            bytesPerRow: size, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )!
        return CIImage(cgImage: cg)
    }

    // MARK: - Stage 1: Face Swap

    func swapPhotoHead(in target: CGImage, using reference: CGImage, language: AppLanguage,
                       settings: PipelineConfig? = nil,
                       preset: HeadSwapQualityPreset = .balanced,
                       phaseChanged: ((String) -> Void)? = nil) throws -> CGImage {
        func failure(_ english: String, _ chinese: String) -> NSError {
            NSError(domain: "FaceFusionMac.PhotoHead", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: language.t(english, chinese)])
        }
        guard let sourceFace = detector.detectAllFaces(in: reference).first,
              let targetFace = detector.detectAllFaces(in: target).first,
              targetFace.contour.count == 17 else {
            throw failure("Use photos with two clear portraits.", "请使用两张清晰的人像照片。")
        }
        try ensureAuxModelLoaded("FaceParser")
        guard let parser = getAuxModel("FaceParser") else {
            throw failure("The head segmentation model is unavailable.", "头部分割模型不可用。")
        }
        let preparedReference: CGImage
        let referenceHasEyewear: Bool
        do {
            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            guard let matte = photoHeadMask(in: reference, face: sourceFace, parser: parser) else {
                throw failure("Could not isolate the reference head.", "无法分割参考图的头部。")
            }
            let refEyeTransform = estimateSimilarityTransform(
                from: sourceFace.fivePoints,
                to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: 512)
            )
            referenceHasEyewear = warpCGImage(reference, transform: refEyeTransform, outputSize: 512)
                .flatMap { runFaceParserMask(on: $0, model: parser, outputSize: 512, blurRadius: 0, selection: .eyewear) }
                .map { maskHasEyewear($0) } ?? false
            let input = CIImage(cgImage: reference)
            let neutral = CIImage(color: CIColor(red: 0.49, green: 0.49, blue: 0.49))
                .cropped(to: input.extent)
            let isolated = input.applyingFilter("CIBlendWithMask", parameters: [
                kCIInputBackgroundImageKey: neutral, kCIInputMaskImageKey: matte
            ])
            guard let image = ciContext.createCGImage(isolated, from: input.extent) else {
                throw failure("Could not prepare the reference head.", "无法准备参考图的头部。")
            }
            preparedReference = image
        }
        phaseChanged?(language.t("Loading the local model and generating the head…", "正在加载本地模型并生成头部…"))
        let generated = try HeadGeneration.render(
            target: target,
            reference: preparedReference,
            language: language,
            removeTargetEyewear: !referenceHasEyewear,
            preset: preset
        )
        phaseChanged?(language.t("Blending hair and face edges…", "正在融合头发和脸部边缘…"))
        guard let generatedFace = detector.detectAllFaces(in: generated).first else {
            throw failure("The generated image has no identifiable face.", "换头结果未检测到人脸。")
        }

        let composited: CGImage
        do {
            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            let background = CIImage(cgImage: target)
            let bounds = background.extent
            let generatedImage = CIImage(cgImage: generated)
            let scale = CGAffineTransform(scaleX: bounds.width / generatedImage.extent.width,
                                          y: bounds.height / generatedImage.extent.height)
            guard let matte = buildHeadCompositeMatte(
                target: target,
                targetFace: targetFace,
                generated: generated,
                generatedFace: generatedFace,
                parser: parser
            ) else {
                throw failure("Could not isolate the replacement head.", "无法从生成结果中分割头部。")
            }
            let result = generatedImage.transformed(by: scale)
                .applyingFilter("CIBlendWithMask", parameters: [
                    kCIInputBackgroundImageKey: background, kCIInputMaskImageKey: matte
                ])
            guard let image = ciContext.createCGImage(result, from: bounds, format: .RGBA8,
                                                     colorSpace: target.colorSpace ?? srgbColorSpace) else {
                throw failure("Could not blend the head into the photo.", "无法融合换头结果。")
            }
            composited = image
        }

        return (try? swapPhotoFace(in: composited, using: reference, language: language, settings: settings))
            ?? composited
    }

    /// High-quality video face-swap session matching Photo Studio fidelity:
    /// caches reference ArcFace embedding, contour, and eyewear detection once,
    /// then applies 512px FaceParser semantic masking, eyewear-aware replacement,
    /// adaptive face contour reshaping, and temporal landmark/mask stabilization per frame.
    final class VideoFaceSwapSession {
        private let engine: CoreMLSwapEngine
        private let referenceContour: [CGPoint]
        private let embedding: MLMultiArray
        private let swapper: MLModel
        private let parser: MLModel
        private let includeEyewear: Bool
        private let swapConfig: PipelineConfig

        private var smoothedFivePoints: [CGPoint]?
        private var smoothedContour: [CGPoint]?

        fileprivate init(
            engine: CoreMLSwapEngine,
            referenceContour: [CGPoint],
            embedding: MLMultiArray,
            swapper: MLModel,
            parser: MLModel,
            includeEyewear: Bool,
            swapConfig: PipelineConfig
        ) {
            self.engine = engine
            self.referenceContour = referenceContour
            self.embedding = embedding
            self.swapper = swapper
            self.parser = parser
            self.includeEyewear = includeEyewear
            self.swapConfig = swapConfig
        }

        private func resetSmoothing() {
            smoothedFivePoints = nil
            smoothedContour = nil
        }

        private func smoothPoints(_ raw: [CGPoint], previous: [CGPoint]?, faceWidth: CGFloat, smoothing: Double) -> [CGPoint] {
            let s = min(max(smoothing, 0.0), 0.90)
            guard s > 0.01, let prev = previous, prev.count == raw.count else { return raw }
            var maxDelta: CGFloat = 0
            for i in 0..<raw.count {
                let d = hypot(raw[i].x - prev[i].x, raw[i].y - prev[i].y)
                if d > maxDelta { maxDelta = d }
            }
            // Snap immediately on scene cut or fast head turn to avoid lag
            let baseAlpha = CGFloat(max(0.10, 1.0 - s))
            let alpha: CGFloat = (maxDelta > faceWidth * 0.12) ? 1.0 : ((maxDelta > faceWidth * 0.04) ? max(baseAlpha, 0.88) : baseAlpha)
            return zip(prev, raw).map { p, r in
                CGPoint(x: p.x * (1 - alpha) + r.x * alpha, y: p.y * (1 - alpha) + r.y * alpha)
            }
        }

        func processFrame(_ target: CGImage, settings: PipelineConfig) -> CGImage {
            guard let rawFace = engine.detector.detectAllFaces(
                    in: target,
                    minScore: settings.faceDetectorScore,
                    minSizeRatio: settings.minFaceSizeRatio
                  ).first,
                  rawFace.contour.count == 17 else {
                resetSmoothing()
                return target
            }

            let faceWidth = max(rawFace.boundingBox.width, 1.0)
            let fivePoints = smoothPoints(rawFace.fivePoints, previous: smoothedFivePoints, faceWidth: faceWidth, smoothing: settings.temporalSmoothing)
            let contour = smoothPoints(rawFace.contour, previous: smoothedContour, faceWidth: faceWidth, smoothing: settings.temporalSmoothing)
            smoothedFivePoints = fivePoints
            smoothedContour = contour

            let targetFace = DetectedFace(
                boundingBox: rawFace.boundingBox,
                fivePoints: fivePoints,
                contour: contour
            )

            let extent = CGRect(x: 0, y: 0, width: target.width, height: target.height)
            let box = targetFace.boundingBox
            let region = box.insetBy(dx: -box.width * 0.23, dy: -box.height * 0.23).integral.intersection(extent)
            let size = 512
            let transform = estimateSimilarityTransform(
                from: targetFace.fivePoints,
                to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: CGFloat(size))
            )

            engine.inferenceLock.lock()
            defer { engine.inferenceLock.unlock() }

            var frameSwapConfig = swapConfig
            frameSwapConfig.colorTransferEnabled = settings.colorTransferEnabled
            frameSwapConfig.colorTransferStrength = settings.colorTransferStrength
            frameSwapConfig.swapPixelBoost = settings.swapPixelBoost

            guard !region.isEmpty,
                  let crop = engine.warpCGImage(target, transform: transform, outputSize: size),
                  let faceMask = engine.runFaceParserMask(
                    on: crop,
                    model: parser,
                    outputSize: size,
                    blurRadius: 0,
                    selection: (includeEyewear && !settings.useFaceParserMask) ? .faceAndEyewear : .face,
                    customRegions: settings.useFaceParserMask ? settings.maskRegions : nil
                  ),
                  let patch = engine.renderFaceSwapCrop(
                    from: target,
                    face: targetFace,
                    model: swapper,
                    embedding: embedding,
                    config: frameSwapConfig
                  ) else {
                return target
            }

            let inset = 9 / max(settings.maskScale, 0.75)
            let feather = 11 * settings.maskBlur / 0.28
            let blend = settings.swapBlend
            let softMask = faceMask
                .applyingFilter("CIMorphologyMinimum", parameters: [kCIInputRadiusKey: inset])
                .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: feather])
                .applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: faceMask])
                .applyingFilter("CIColorMatrix", parameters: [
                    "inputRVector": CIVector(x: blend, y: 0, z: 0, w: 0),
                    "inputGVector": CIVector(x: 0, y: blend, z: 0, w: 0),
                    "inputBVector": CIVector(x: 0, y: 0, z: blend, w: 0)
                ])

            let cropFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: CGFloat(size))
            let photoFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: extent.height)
            let placement = cropFlip.concatenating(transform.inverted()).concatenating(photoFlip)
            let renderRegion = CGRect(
                x: region.minX,
                y: extent.height - region.maxY,
                width: region.width,
                height: region.height
            )
            let black = CIImage(color: .black).cropped(to: renderRegion)
            let patchImage = CIImage(cgImage: patch.result)
            let patchFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: patchImage.extent.height)
            let patchPlacement = patchFlip.concatenating(patch.transform.inverted()).concatenating(photoFlip)
            let support = CIImage(color: .white).cropped(to: patchImage.extent.insetBy(dx: 3, dy: 3))
                .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 2])
                .cropped(to: patchImage.extent)
                .transformed(by: patchPlacement).composited(over: black)
            let mask = softMask.transformed(by: placement).composited(over: black)
                .applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: support])
            let placedPatch = patchImage.transformed(by: patchPlacement)
            let softenedPatch = patchImage.clampedToExtent()
                .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 4])
                .cropped(to: patchImage.extent).transformed(by: patchPlacement)

            guard let replacement = engine.ciContext.createCGImage(placedPatch, from: renderRegion),
                  let softened = engine.ciContext.createCGImage(softenedPatch, from: renderRegion),
                  let alpha = engine.ciContext.createCGImage(mask, from: renderRegion),
                  let output = PhotoFaceContour.composite(
                    original: target,
                    replacement: replacement,
                    softened: softened,
                    mask: alpha,
                    region: region,
                    referenceContour: referenceContour,
                    targetContour: targetFace.contour
                  ) else {
                return target
            }
            return output
        }
    }

    func makeVideoFaceSwapSession(
        using reference: CGImage,
        config: PipelineConfig,
        language: AppLanguage
    ) throws -> VideoFaceSwapSession {
        func failure(_ english: String, _ chinese: String) -> NSError {
            NSError(domain: "FaceFusionMac.VideoFaceSwap", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: language.t(english, chinese)])
        }
        guard let referenceFace = detector.detectAllFaces(in: reference).first,
              referenceFace.contour.count == 17 else {
            throw failure("Use a clear reference portrait with a visible face outline.",
                          "请选择一张清晰可见脸部轮廓的参考肖像。")
        }
        var swapCfg = config
        swapCfg.swapEnabled = true
        try ensurePipelineModelsLoaded(for: swapCfg)
        try ensureAuxModelLoaded("FaceParser")
        stateLock.lock()
        let encoder = arcFaceModel
        let swapper = swapModels[swapCfg.swapModel]
        stateLock.unlock()
        guard let encoder, let swapper, let parser = getAuxModel("FaceParser"),
              let features = try arcFaceEmbedding(for: reference, points: referenceFace.fivePoints, model: encoder) else {
            throw failure("Could not extract the reference face.", "无法提取参考人脸特征。")
        }
        let embedding = try Self.makeL2NormalizedArray(from: features)

        let size = 512
        let referenceTransform = estimateSimilarityTransform(
            from: referenceFace.fivePoints,
            to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: CGFloat(size))
        )
        let includeEyewear: Bool
        do {
            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            includeEyewear = warpCGImage(reference, transform: referenceTransform, outputSize: size)
                .flatMap { runFaceParserMask(on: $0, model: parser, outputSize: size, blurRadius: 0, selection: .eyewear) }
                .map { !maskHasEyewear($0) } ?? false
        }

        return VideoFaceSwapSession(
            engine: self,
            referenceContour: referenceFace.contour,
            embedding: embedding,
            swapper: swapper,
            parser: parser,
            includeEyewear: includeEyewear,
            swapConfig: swapCfg
        )
    }

    /// Long-lived video head-swap session that keeps FLUX.2 loaded across frames
    /// and applies motion-gated temporal smoothing on both the head matte and
    /// replaced head region to reduce inter-frame flicker without ghosting.
    final class VideoHeadSwapSession {
        private let engine: CoreMLSwapEngine
        private let reference: CGImage
        private let parser: MLModel
        private let headSession: HeadGenerationSession
        private let language: AppLanguage
        private let temporalSmoothing: Double
        private let removeTargetEyewear: Bool
        private let preset: HeadSwapQualityPreset

        private var prevFaceCenter: CGPoint?
        private var prevFaceWidth: CGFloat?
        private var prevMatteCG: CGImage?
        private var prevResultCG: CGImage?
        private var frameCounter = 0

        var isPersistentWorker: Bool { headSession.isPersistentMode }

        fileprivate init(
            engine: CoreMLSwapEngine,
            reference: CGImage,
            parser: MLModel,
            headSession: HeadGenerationSession,
            language: AppLanguage,
            temporalSmoothing: Double,
            removeTargetEyewear: Bool,
            preset: HeadSwapQualityPreset
        ) {
            self.engine = engine
            self.reference = reference
            self.parser = parser
            self.headSession = headSession
            self.language = language
            self.temporalSmoothing = min(max(temporalSmoothing, 0.0), 0.85)
            self.removeTargetEyewear = removeTargetEyewear
            self.preset = preset
        }

        func cancel() {
            headSession.cancel()
        }

        func close() {
            headSession.close()
        }

        private func resetTemporalState() {
            prevFaceCenter = nil
            prevFaceWidth = nil
            prevMatteCG = nil
            prevResultCG = nil
        }

        func processFrame(_ target: CGImage, settings: PipelineConfig) throws -> (image: CGImage, swapped: Bool) {
            frameCounter += 1
            guard let targetFace = engine.detector.detectAllFaces(in: target).first,
                  targetFace.contour.count == 17 else {
                resetTemporalState()
                return (target, false)
            }

            let generated = try headSession.renderFrame(
                target: target,
                seed: 42,
                steps: preset.steps,
                maxEdge: preset.maxEdge,
                removeTargetEyewear: removeTargetEyewear
            )
            guard let generatedFace = engine.detector.detectAllFaces(in: generated).first else {
                resetTemporalState()
                return (target, false)
            }

            let faceCenter = Self.faceCenter(of: targetFace)
            let faceWidth = max(targetFace.boundingBox.width, 1.0)
            let motion = computeMotionParams(currentCenter: faceCenter, currentWidth: faceWidth)

            let composited: CGImage
            let effectiveMatteCG: CGImage?
            do {
                engine.inferenceLock.lock()
                defer { engine.inferenceLock.unlock() }

                let background = CIImage(cgImage: target)
                let bounds = background.extent
                let generatedImage = CIImage(cgImage: generated)
                let scale = CGAffineTransform(
                    scaleX: bounds.width / generatedImage.extent.width,
                    y: bounds.height / generatedImage.extent.height
                )

                guard let rawMatte = engine.buildHeadCompositeMatte(
                    target: target,
                    targetFace: targetFace,
                    generated: generated,
                    generatedFace: generatedFace,
                    parser: parser
                ) else {
                    resetTemporalState()
                    return (target, false)
                }

                // 1. Temporal smoothing on the head segmentation matte (motion-gated EMA)
                var effectiveMatte = rawMatte
                if let motion, let prevMatteCG, motion.maskWeight > 0.01 {
                    let prevMatteCI = CIImage(cgImage: prevMatteCG)
                        .transformed(by: CGAffineTransform(translationX: motion.dx, y: motion.dy))
                        .composited(over: CIImage(color: .black).cropped(to: bounds))
                        .cropped(to: bounds)
                    effectiveMatte = Self.linearBlend(
                        current: rawMatte,
                        previous: prevMatteCI,
                        previousWeight: motion.maskWeight,
                        bounds: bounds
                    )
                }

                effectiveMatteCG = engine.ciContext.createCGImage(
                    effectiveMatte,
                    from: bounds,
                    format: .L8,
                    colorSpace: CGColorSpaceCreateDeviceGray()
                )

                let blended = generatedImage.transformed(by: scale)
                    .applyingFilter("CIBlendWithMask", parameters: [
                        kCIInputBackgroundImageKey: background,
                        kCIInputMaskImageKey: effectiveMatte
                    ])
                guard let image = engine.ciContext.createCGImage(
                    blended,
                    from: bounds,
                    format: .RGBA8,
                    colorSpace: target.colorSpace ?? engine.srgbColorSpace
                ) else {
                    resetTemporalState()
                    return (target, false)
                }
                composited = image
            }

            let refined = (try? engine.swapPhotoFace(
                in: composited,
                using: reference,
                language: language,
                settings: settings
            )) ?? composited

            // 2. Mild motion-gated temporal stabilization inside the head matte only
            let finalImage: CGImage
            if let motion, let prevResultCG, let effectiveMatteCG, motion.pixelWeight > 0.01 {
                engine.inferenceLock.lock()
                defer { engine.inferenceLock.unlock() }
                let curCI = CIImage(cgImage: refined)
                let bounds = curCI.extent
                let alignedPrevCI = CIImage(cgImage: prevResultCG)
                    .transformed(by: CGAffineTransform(translationX: motion.dx, y: motion.dy))
                    .composited(over: curCI)
                    .cropped(to: bounds)
                let stabilized = Self.linearBlend(
                    current: curCI,
                    previous: alignedPrevCI,
                    previousWeight: motion.pixelWeight,
                    bounds: bounds
                )
                let headMaskCI = CIImage(cgImage: effectiveMatteCG)
                let headOnly = stabilized.applyingFilter("CIBlendWithMask", parameters: [
                    kCIInputBackgroundImageKey: curCI,
                    kCIInputMaskImageKey: headMaskCI
                ]).cropped(to: bounds)
                finalImage = engine.ciContext.createCGImage(
                    headOnly,
                    from: bounds,
                    format: .RGBA8,
                    colorSpace: target.colorSpace ?? engine.srgbColorSpace
                ) ?? refined
            } else {
                finalImage = refined
            }

            prevFaceCenter = faceCenter
            prevFaceWidth = faceWidth
            prevMatteCG = effectiveMatteCG
            prevResultCG = finalImage
            return (finalImage, true)
        }

        private struct MotionParams {
            let dx: CGFloat
            let dy: CGFloat
            let maskWeight: Double
            let pixelWeight: Double
        }

        private func computeMotionParams(currentCenter: CGPoint, currentWidth: CGFloat) -> MotionParams? {
            guard temporalSmoothing > 0.01,
                  let prevCenter = prevFaceCenter,
                  let prevWidth = prevFaceWidth else {
                return nil
            }
            let widthRatioDiff = abs(currentWidth - prevWidth) / max(prevWidth, 1.0)
            if widthRatioDiff > 0.25 {
                return nil
            }
            let dxTopLeft = currentCenter.x - prevCenter.x
            let dyTopLeft = currentCenter.y - prevCenter.y
            let dist = hypot(dxTopLeft, dyTopLeft)
            let maxShift = currentWidth * 0.28
            if dist >= maxShift {
                return nil
            }
            let decay = max(0.0, 1.0 - Double(dist / maxShift))
            let maskWeight = min(0.75, temporalSmoothing * (0.45 + 0.55 * decay))
            let pixelWeight = min(0.42, temporalSmoothing * 0.48 * decay * decay)
            // DetectedFace points are top-left origin; CIImage is bottom-left origin.
            return MotionParams(dx: dxTopLeft, dy: -dyTopLeft, maskWeight: maskWeight, pixelWeight: pixelWeight)
        }

        private static func faceCenter(of face: DetectedFace) -> CGPoint {
            guard !face.fivePoints.isEmpty else {
                return CGPoint(x: face.boundingBox.midX, y: face.boundingBox.midY)
            }
            var sx: CGFloat = 0
            var sy: CGFloat = 0
            for pt in face.fivePoints {
                sx += pt.x
                sy += pt.y
            }
            let count = CGFloat(face.fivePoints.count)
            return CGPoint(x: sx / count, y: sy / count)
        }

        private static func linearBlend(
            current: CIImage,
            previous: CIImage,
            previousWeight: Double,
            bounds: CGRect
        ) -> CIImage {
            let wPrev = CGFloat(min(max(previousWeight, 0.0), 1.0))
            let wCur = 1.0 - wPrev
            let scaledCur = current.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: wCur, y: 0, z: 0, w: 0),
                "inputGVector": CIVector(x: 0, y: wCur, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: wCur, w: 0),
                "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 1)
            ])
            let scaledPrev = previous.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: wPrev, y: 0, z: 0, w: 0),
                "inputGVector": CIVector(x: 0, y: wPrev, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: wPrev, w: 0),
                "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0)
            ])
            return scaledCur
                .applyingFilter("CIAdditionCompositing", parameters: [
                    kCIInputBackgroundImageKey: scaledPrev
                ])
                .applyingFilter("CIColorClamp")
                .cropped(to: bounds)
        }
    }

    func makeVideoHeadSwapSession(
        using reference: CGImage,
        language: AppLanguage,
        temporalSmoothing: Double,
        preset: HeadSwapQualityPreset = .balanced,
        phaseChanged: ((String) -> Void)? = nil
    ) throws -> VideoHeadSwapSession {
        func failure(_ english: String, _ chinese: String) -> NSError {
            NSError(domain: "FaceFusionMac.VideoHead", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: language.t(english, chinese)])
        }
        guard let sourceFace = detector.detectAllFaces(in: reference).first else {
            throw failure("Use a clear reference portrait with one visible face.", "请选择一张清晰可见的人像作为参考图。")
        }
        try ensureAuxModelLoaded("FaceParser")
        guard let parser = getAuxModel("FaceParser") else {
            throw failure("The head segmentation model is unavailable.", "头部分割模型不可用。")
        }

        phaseChanged?(language.t("Isolating reference head…", "正在分割参考图头部…"))
        let preparedReference: CGImage
        let referenceHasEyewear: Bool
        do {
            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            guard let matte = photoHeadMask(in: reference, face: sourceFace, parser: parser) else {
                throw failure("Could not isolate the reference head.", "无法分割参考图的头部。")
            }
            let refEyeTransform = estimateSimilarityTransform(
                from: sourceFace.fivePoints,
                to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: 512)
            )
            referenceHasEyewear = warpCGImage(reference, transform: refEyeTransform, outputSize: 512)
                .flatMap { runFaceParserMask(on: $0, model: parser, outputSize: 512, blurRadius: 0, selection: .eyewear) }
                .map { maskHasEyewear($0) } ?? false
            let input = CIImage(cgImage: reference)
            let neutral = CIImage(color: CIColor(red: 0.49, green: 0.49, blue: 0.49))
                .cropped(to: input.extent)
            let isolated = input.applyingFilter("CIBlendWithMask", parameters: [
                kCIInputBackgroundImageKey: neutral, kCIInputMaskImageKey: matte
            ])
            guard let image = ciContext.createCGImage(isolated, from: input.extent) else {
                throw failure("Could not prepare the reference head.", "无法准备参考图的头部。")
            }
            preparedReference = image
        }

        phaseChanged?(language.t("Loading local FLUX.2 head-swap worker…", "正在加载本地换头模型（常驻进程）…"))
        let headSession = try HeadGenerationSession(reference: preparedReference, language: language)
        return VideoHeadSwapSession(
            engine: self,
            reference: reference,
            parser: parser,
            headSession: headSession,
            language: language,
            temporalSmoothing: temporalSmoothing,
            removeTargetEyewear: !referenceHasEyewear,
            preset: preset
        )
    }

    /// Neural LivePortrait-driven video head-swap session:
    /// 1. Runs FLUX.2 head generation ONCE on the first clear face frame to produce an eyeglass-free,
    ///    full-hair anchor head matching the video's exact lighting and clothing.
    /// 2. Releases FLUX.2 unified memory and drives eyes, eyebrows, lips, and 3D head pose on every
    ///    subsequent frame at 512x512 via LivePortrait ONNX (no 96px mouth blur, no 2D ghosting).
    final class FastDrivenHeadSwapSession {
        private let engine: CoreMLSwapEngine
        private let reference: CGImage
        private let preparedReference: CGImage
        private let parser: MLModel
        private let language: AppLanguage
        private let removeTargetEyewear: Bool
        private let preset: HeadSwapQualityPreset
        private let phaseChanged: ((String) -> Void)?

        private var driver: LivePortraitDriverSession?
        private var isInitialized = false
        private var prevThumbRGB: [UInt8]?
        private var anchorFaceWidth: CGFloat = 0
        private var anchorFaceCenter: CGPoint = .zero
        private var smoothedFaceBox: CGRect?
        private var framesSinceLastAnchor: Int = 0
        private var consecutiveNoFaceFrames: Int = 0
        private var pendingReanchor: Bool = false
        private var shotIndex: Int = 0

        fileprivate init(
            engine: CoreMLSwapEngine,
            reference: CGImage,
            preparedReference: CGImage,
            parser: MLModel,
            language: AppLanguage,
            removeTargetEyewear: Bool,
            preset: HeadSwapQualityPreset,
            phaseChanged: ((String) -> Void)?
        ) {
            self.engine = engine
            self.reference = reference
            self.preparedReference = preparedReference
            self.parser = parser
            self.language = language
            self.removeTargetEyewear = removeTargetEyewear
            self.preset = preset
            self.phaseChanged = phaseChanged
        }

        func cancel() {
            driver?.cancel()
        }

        func close() {
            driver?.close()
            driver = nil
            HeadGeneration.releaseSharedSessionIfIdle()
        }

        private static func thumbnailRGB(of image: CGImage) -> [UInt8]? {
            let w = 32
            let h = 18
            var rgba = [UInt8](repeating: 0, count: w * h * 4)
            let cs = CGColorSpaceCreateDeviceRGB()
            guard let ctx = CGContext(
                data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else { return nil }
            ctx.interpolationQuality = .low
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            var rgb = [UInt8](repeating: 0, count: w * h * 3)
            for i in 0..<(w * h) {
                rgb[i * 3] = rgba[i * 4]
                rgb[i * 3 + 1] = rgba[i * 4 + 1]
                rgb[i * 3 + 2] = rgba[i * 4 + 2]
            }
            return rgb
        }

        private static func meanAbsDiff(_ a: [UInt8], _ b: [UInt8]) -> Double {
            guard a.count == b.count, !a.isEmpty else { return 0 }
            var sum: Int = 0
            for i in 0..<a.count {
                sum += abs(Int(a[i]) - Int(b[i]))
            }
            return Double(sum) / (Double(a.count) * 255.0)
        }

        private func buildAnchor(from frame: CGImage, targetFace: DetectedFace, settings: PipelineConfig) throws -> CGImage {
            if driver == nil {
                _ = try LivePortraitDriverSession.resolveModelDirectory(language: language)
            }
            shotIndex += 1
            let isFirst = (shotIndex == 1)
            phaseChanged?(isFirst
                ? language.t("Generating anchor head for Shot #1…", "正在生成第 1 个镜头的 FLUX.2 换头锚点…")
                : language.t("Scene cut detected · Re-anchoring head for Shot #\(shotIndex)…", "检测到转场/切镜 · 正在为第 \(shotIndex) 个镜头重建换头锚点…")
            )

            // Only bump to 6-step HD quality when the TARGET frame actually wears eyeglasses!
            // Saves ~45% FLUX.2 anchor generation time on non-glasses shots with zero quality loss.
            let targetHasEyewear: Bool
            if removeTargetEyewear {
                engine.inferenceLock.lock()
                let tgtTransform = estimateSimilarityTransform(
                    from: targetFace.fivePoints,
                    to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: 512)
                )
                targetHasEyewear = engine.warpCGImage(frame, transform: tgtTransform, outputSize: 512)
                    .flatMap { engine.runFaceParserMask(on: $0, model: parser, outputSize: 512, blurRadius: 0, selection: .eyewear) }
                    .map { engine.maskHasEyewear($0) } ?? false
                engine.inferenceLock.unlock()
            } else {
                targetHasEyewear = false
            }
            let effectiveRemoveEyewear = removeTargetEyewear && targetHasEyewear
            let anchorPreset: HeadSwapQualityPreset = effectiveRemoveEyewear ? .quality : preset
            let generated = try HeadGeneration.render(
                target: frame,
                reference: preparedReference,
                language: language,
                removeTargetEyewear: effectiveRemoveEyewear,
                preset: anchorPreset
            )
            guard let generatedFace = engine.detector.detectAllFaces(in: generated).first else {
                throw NSError(domain: "FaceFusionMac.FastDrivenHead", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: language.t("No face detected in generated anchor head.", "镜头换头锚点结果未检测到人脸。")
                ])
            }

            let composited: CGImage
            do {
                engine.inferenceLock.lock()
                defer { engine.inferenceLock.unlock() }
                let background = CIImage(cgImage: frame)
                let bounds = background.extent
                let generatedImage = CIImage(cgImage: generated)
                let scale = CGAffineTransform(
                    scaleX: bounds.width / generatedImage.extent.width,
                    y: bounds.height / generatedImage.extent.height
                )
                guard let matte = engine.buildHeadCompositeMatte(
                    target: frame,
                    targetFace: targetFace,
                    generated: generated,
                    generatedFace: generatedFace,
                    parser: parser
                ) else {
                    throw NSError(domain: "FaceFusionMac.FastDrivenHead", code: 2, userInfo: [
                        NSLocalizedDescriptionKey: language.t("Could not segment anchor replacement head.", "无法分割换头锚点头部。")
                    ])
                }
                let blended = generatedImage.transformed(by: scale)
                    .applyingFilter("CIBlendWithMask", parameters: [
                        kCIInputBackgroundImageKey: background,
                        kCIInputMaskImageKey: matte
                    ])
                guard let compImg = engine.ciContext.createCGImage(
                    blended, from: bounds, format: .RGBA8,
                    colorSpace: frame.colorSpace ?? engine.srgbColorSpace
                ) else {
                    throw NSError(domain: "FaceFusionMac.FastDrivenHead", code: 3, userInfo: [
                        NSLocalizedDescriptionKey: language.t("Could not rasterize anchor head.", "无法光栅化换头锚点结果。")
                    ])
                }
                composited = compImg
            }

            let refined = (try? engine.swapPhotoFace(
                in: composited, using: reference, language: language, settings: settings
            )) ?? composited

            // Only release FLUX.2 immediately if auto re-anchor is disabled; otherwise keep it warm for instant scene cuts!
            if !settings.headSwapAutoReanchorOnCut {
                HeadGeneration.releaseSharedSessionIfIdle()
            }

            let lp: LivePortraitDriverSession
            if let existing = self.driver {
                lp = existing
            } else {
                phaseChanged?(language.t(
                    "Initializing LivePortrait 3D neural driver…",
                    "首帧换头完成 · 正在启动 LivePortrait 3D 神经驱动…"
                ))
                lp = try LivePortraitDriverSession(language: language)
                self.driver = lp
            }

            try lp.setAnchor(sourceHead: refined, drivingAnchor: frame, faceBox: targetFace.boundingBox)
            self.isInitialized = true
            self.anchorFaceWidth = max(targetFace.boundingBox.width, 1.0)
            self.anchorFaceCenter = CGPoint(x: targetFace.boundingBox.midX, y: targetFace.boundingBox.midY)
            self.smoothedFaceBox = targetFace.boundingBox
            self.framesSinceLastAnchor = 0
            self.pendingReanchor = false

            phaseChanged?(language.t(
                "LivePortrait driving active (Shot #\(shotIndex) · dynamic tracking)…",
                "LivePortrait 驱动运行中（镜头 #\(shotIndex) · 动态追踪原视频背景）…"
            ))
            return refined
        }

        private func smoothBox(_ raw: CGRect, smoothing: Double) -> CGRect {
            guard let prev = smoothedFaceBox else { return raw }
            let s = min(max(smoothing, 0.0), 0.85)
            guard s > 0.01 else { return raw }
            let dx = hypot(raw.midX - prev.midX, raw.midY - prev.midY)
            let baseAlpha = CGFloat(max(0.15, 1.0 - s))
            let alpha: CGFloat = (dx > raw.width * 0.12) ? max(baseAlpha, 0.85) : baseAlpha
            return CGRect(
                x: prev.origin.x * (1 - alpha) + raw.origin.x * alpha,
                y: prev.origin.y * (1 - alpha) + raw.origin.y * alpha,
                width: prev.width * (1 - alpha) + raw.width * alpha,
                height: prev.height * (1 - alpha) + raw.height * alpha
            )
        }

        private func compositeDrivenPatch(_ patch256: CGImage, cropRect: CGRect, onto target: CGImage) -> CGImage {
            engine.inferenceLock.lock()
            defer { engine.inferenceLock.unlock() }

            let imgW = CGFloat(target.width)
            let imgH = CGFloat(target.height)
            let bounds = CGRect(x: 0, y: 0, width: imgW, height: imgH)
            let bgCI = CIImage(cgImage: target)

            // Build head segmentation mask on the 256×256 driven patch (head+hair+face) intersected with soft border fade,
            // so the live moving background outside the head is 100% preserved!
            let mask256: CIImage
            if let headMask = engine.runFaceParserMask(
                on: patch256,
                model: parser,
                outputSize: 256,
                blurRadius: 6.0,
                selection: .head
            ) {
                let borderFade = engine.makeFeatheredBoxMask(
                    size: 256, blur: 0.16, topPct: 4, rightPct: 4, bottomPct: 4, leftPct: 4, maxAlpha: 1.0
                )
                mask256 = headMask.applyingFilter("CIMultiplyCompositing", parameters: [
                    kCIInputBackgroundImageKey: borderFade
                ])
            } else {
                mask256 = engine.getOvalMask(size: 256, scale: 1.05, blur: 0.30, alpha: 1.0)
            }

            // Map 256×256 patch & mask from top-left cropRect into CoreImage bottom-left coordinates
            let sx = cropRect.width / 256.0
            let sy = cropRect.height / 256.0
            let ciOriginX = cropRect.minX
            let ciOriginY = imgH - cropRect.maxY
            let placement = CGAffineTransform(scaleX: sx, y: sy)
                .concatenating(CGAffineTransform(translationX: ciOriginX, y: ciOriginY))

            let placedPatch = CIImage(cgImage: patch256).transformed(by: placement)
            let placedMask = mask256.transformed(by: placement)
                .composited(over: CIImage(color: .black).cropped(to: bounds))
                .cropped(to: bounds)

            let blended = placedPatch.applyingFilter("CIBlendWithMask", parameters: [
                kCIInputBackgroundImageKey: bgCI,
                kCIInputMaskImageKey: placedMask
            ]).cropped(to: bounds)

            return engine.ciContext.createCGImage(
                blended,
                from: bounds,
                format: .RGBA8,
                colorSpace: target.colorSpace ?? engine.srgbColorSpace
            ) ?? target
        }

        func processFrame(_ target: CGImage, settings: PipelineConfig) throws -> CGImage {
            // 1. Instant scene-cut detection via 32×18 RGB thumbnail MAD (<0.1ms)
            if let thumb = Self.thumbnailRGB(of: target) {
                if let prev = prevThumbRGB, isInitialized, settings.headSwapAutoReanchorOnCut {
                    let mad = Self.meanAbsDiff(prev, thumb)
                    if mad >= settings.headSwapSceneCutThreshold {
                        pendingReanchor = true
                        smoothedFaceBox = nil
                    }
                }
                prevThumbRGB = thumb
            }

            // 2. Detect face on current frame (respects detector score & min size settings)
            guard let targetFace = engine.detector.detectAllFaces(
                in: target,
                minScore: settings.faceDetectorScore,
                minSizeRatio: settings.minFaceSizeRatio
            ).first else {
                consecutiveNoFaceFrames += 1
                smoothedFaceBox = nil
                return target
            }

            let curWidth = max(targetFace.boundingBox.width, 1.0)
            let curCenter = CGPoint(x: targetFace.boundingBox.midX, y: targetFace.boundingBox.midY)
            let wasAbsentLong = (consecutiveNoFaceFrames >= 8)
            consecutiveNoFaceFrames = 0

            // 3. Decide whether to build or rebuild FLUX.2 head anchor for this shot
            var needsAnchor = !isInitialized
            if !needsAnchor && settings.headSwapAutoReanchorOnCut && framesSinceLastAnchor >= 12 {
                let scaleJump = anchorFaceWidth > 1.0 && abs(curWidth - anchorFaceWidth) / anchorFaceWidth > 0.38
                let returnShift = wasAbsentLong && anchorFaceWidth > 1.0 && (
                    abs(curWidth - anchorFaceWidth) / anchorFaceWidth > 0.22 ||
                    hypot(curCenter.x - anchorFaceCenter.x, curCenter.y - anchorFaceCenter.y) > CGFloat(target.width) * 0.28
                )
                if pendingReanchor || scaleJump || returnShift {
                    needsAnchor = true
                }
            }

            if needsAnchor {
                do {
                    return try buildAnchor(from: target, targetFace: targetFace, settings: settings)
                } catch {
                    // If a mid-transition blurry frame fails re-anchor, keep pending and fall back cleanly to original frame
                    if isInitialized {
                        pendingReanchor = true
                        return target
                    }
                    throw error
                }
            }

            framesSinceLastAnchor += 1
            guard let driver else { return target }

            let trackedBox = smoothBox(targetFace.boundingBox, smoothing: settings.temporalSmoothing)
            smoothedFaceBox = trackedBox

            guard let driven = try driver.driveFramePatch(target, faceBox: trackedBox) else {
                return target
            }
            return compositeDrivenPatch(driven.patch, cropRect: driven.cropRect, onto: target)
        }
    }

    func makeFastDrivenHeadSwapSession(
        using reference: CGImage,
        language: AppLanguage,
        preset: HeadSwapQualityPreset = .balanced,
        phaseChanged: ((String) -> Void)? = nil
    ) throws -> FastDrivenHeadSwapSession {
        func failure(_ english: String, _ chinese: String) -> NSError {
            NSError(domain: "FaceFusionMac.FastDrivenHead", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: language.t(english, chinese)])
        }
        guard let sourceFace = detector.detectAllFaces(in: reference).first else {
            throw failure("Use a clear reference portrait with one visible face.", "请选择一张清晰可见的人像作为参考图。")
        }
        try ensureAuxModelLoaded("FaceParser")
        guard let parser = getAuxModel("FaceParser") else {
            throw failure("The head segmentation model is unavailable.", "头部分割模型不可用。")
        }

        phaseChanged?(language.t("Isolating reference head…", "正在分割参考图头部…"))
        let preparedReference: CGImage
        let referenceHasEyewear: Bool
        do {
            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            guard let matte = photoHeadMask(in: reference, face: sourceFace, parser: parser) else {
                throw failure("Could not isolate the reference head.", "无法分割参考图的头部。")
            }
            let refEyeTransform = estimateSimilarityTransform(
                from: sourceFace.fivePoints,
                to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: 512)
            )
            referenceHasEyewear = warpCGImage(reference, transform: refEyeTransform, outputSize: 512)
                .flatMap { runFaceParserMask(on: $0, model: parser, outputSize: 512, blurRadius: 0, selection: .eyewear) }
                .map { maskHasEyewear($0) } ?? false
            let input = CIImage(cgImage: reference)
            let neutral = CIImage(color: CIColor(red: 0.49, green: 0.49, blue: 0.49))
                .cropped(to: input.extent)
            let isolated = input.applyingFilter("CIBlendWithMask", parameters: [
                kCIInputBackgroundImageKey: neutral, kCIInputMaskImageKey: matte
            ])
            guard let image = ciContext.createCGImage(isolated, from: input.extent) else {
                throw failure("Could not prepare the reference head.", "无法准备参考图的头部。")
            }
            preparedReference = image
        }

        return FastDrivenHeadSwapSession(
            engine: self,
            reference: reference,
            preparedReference: preparedReference,
            parser: parser,
            language: language,
            removeTargetEyewear: !referenceHasEyewear,
            preset: preset,
            phaseChanged: phaseChanged
        )
    }

    private func buildHeadCompositeMatte(
        target: CGImage,
        targetFace: DetectedFace,
        generated: CGImage,
        generatedFace: DetectedFace,
        parser: MLModel
    ) -> CIImage? {
        let bounds = CGRect(x: 0, y: 0, width: target.width, height: target.height)
        let scale = CGAffineTransform(
            scaleX: bounds.width / CGFloat(max(1, generated.width)),
            y: bounds.height / CGFloat(max(1, generated.height))
        )
        guard let oldHead = photoHeadMask(in: target, face: targetFace, parser: parser),
              let newHead = photoHeadMask(in: generated, face: generatedFace, parser: parser) else {
            return nil
        }

        let union = oldHead.applyingFilter("CIMaximumCompositing", parameters: [
            kCIInputBackgroundImageKey: newHead.transformed(by: scale)
        ]).cropped(to: bounds)
        let feather = min(max(targetFace.boundingBox.width * 0.012, 1.5), 5)
        let replacement = newHead.transformed(by: scale)
            .applyingFilter("CIMorphologyMinimum", parameters: [kCIInputRadiusKey: feather / 2])
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: feather])
        let cleanupRadius = min(max(targetFace.boundingBox.width * 0.045, 2), 12)
        let expandedOldHead = oldHead
            .applyingFilter("CIMorphologyMaximum", parameters: [kCIInputRadiusKey: cleanupRadius])
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: cleanupRadius * 0.28])
            .cropped(to: bounds)
        let removalSupport = oldHead.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: expandedOldHead,
            kCIInputMaskImageKey: newHead.transformed(by: scale)
        ])
        let removal = removalSupport.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 1.5, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: 1.5, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: 1.5, w: 0)
        ]).applyingFilter("CIColorClamp")
        return replacement.applyingFilter("CIMultiplyCompositing", parameters: [
            kCIInputBackgroundImageKey: union
        ]).applyingFilter("CIMaximumCompositing", parameters: [
            kCIInputBackgroundImageKey: removal
        ]).cropped(to: bounds)
    }

    private func photoHeadMask(in image: CGImage, face: DetectedFace, parser: MLModel) -> CIImage? {
        func maskAt(scale: CGFloat, centerY: CGFloat) -> CIImage? {
            let size = 512
            let landmarks = WarpTemplate.ffhq512.map {
                CGPoint(x: ($0.x - 0.5) * scale + 256, y: ($0.y - 0.60) * scale + centerY)
            }
            let matrix = estimateSimilarityTransform(from: face.fivePoints, to: landmarks)
            guard let aligned = warpCGImage(image, transform: matrix, outputSize: size),
                  let mask = runFaceParserMask(on: aligned, model: parser, outputSize: size, blurRadius: 1,
                                               selection: .head, headSeed: face.fivePoints[2].applying(matrix))
            else { return nil }
            let cropFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: CGFloat(size))
            let imageFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: CGFloat(image.height))
            let bounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
            return mask.transformed(by: cropFlip.concatenating(matrix.inverted()).concatenating(imageFlip))
                .composited(over: CIImage(color: .black).cropped(to: bounds)).cropped(to: bounds)
        }

        // Standard scale (205) matches FaceParser's training distribution for rock-solid face/head segmentation;
        // wider scale (150) extends coverage for long hair draping onto the shoulders.
        let standard = maskAt(scale: 205, centerY: 175)
        let wide = maskAt(scale: 150, centerY: 162)
        switch (standard, wide) {
        case let (s?, w?):
            let bounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
            return s.applyingFilter("CIMaximumCompositing", parameters: [
                kCIInputBackgroundImageKey: w
            ]).cropped(to: bounds)
        case let (s?, nil):
            return s
        case let (nil, w?):
            return w
        case (nil, nil):
            return nil
        }
    }

    func swapPhotoFace(in target: CGImage, using reference: CGImage, language: AppLanguage,
                       settings: PipelineConfig? = nil) throws -> CGImage {
        func failure(_ english: String, _ chinese: String) -> NSError {
            NSError(domain: "FaceFusionMac.PhotoFaceSwap", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: language.t(english, chinese)])
        }

        guard let referenceFace = detector.detectAllFaces(in: reference).first,
              let targetFace = detector.detectAllFaces(in: target).first,
              referenceFace.contour.count == 17, targetFace.contour.count == 17 else {
            throw failure("Use two photos with a clearly visible face outline.",
                          "请使用两张脸部轮廓清晰可见的照片。")
        }

        var config = settings ?? PipelineConfig(colorTransferEnabled: true)
        if settings == nil {
            config.colorTransferEnabled = true
        }
        try ensurePipelineModelsLoaded(for: config)
        try ensureAuxModelLoaded("FaceParser")
        stateLock.lock()
        let encoder = arcFaceModel
        let swapper = swapModels[config.swapModel]
        stateLock.unlock()
        guard let encoder, let swapper, let parser = getAuxModel("FaceParser"),
              let features = try arcFaceEmbedding(for: reference, points: referenceFace.fivePoints, model: encoder) else {
            throw failure("Could not extract the reference face.", "无法提取参考人脸特征。")
        }
        let embedding = try Self.makeL2NormalizedArray(from: features)
        let extent = CGRect(x: 0, y: 0, width: target.width, height: target.height)
        let box = targetFace.boundingBox
        let region = box.insetBy(dx: -box.width * 0.23, dy: -box.height * 0.23).integral.intersection(extent)
        let size = 512
        let transform = estimateSimilarityTransform(from: targetFace.fivePoints,
            to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: CGFloat(size)))

        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        let referenceTransform = estimateSimilarityTransform(from: referenceFace.fivePoints,
            to: WarpTemplate.scaled(WarpTemplate.ffhq512, size: CGFloat(size)))
        let includeEyewear = warpCGImage(reference, transform: referenceTransform, outputSize: size)
            .flatMap { runFaceParserMask(on: $0, model: parser, outputSize: size,
                                       blurRadius: 0, selection: .eyewear) }
            .map { !maskHasEyewear($0) } ?? false
        guard !region.isEmpty,
              let crop = warpCGImage(target, transform: transform, outputSize: size),
              let faceMask = runFaceParserMask(
                on: crop, model: parser, outputSize: size, blurRadius: 0,
                selection: includeEyewear && settings?.useFaceParserMask != true ? .faceAndEyewear : .face,
                customRegions: (settings?.useFaceParserMask == true) ? settings?.maskRegions : nil
              ),
              let patch = renderFaceSwapCrop(from: target, face: targetFace, model: swapper,
                                             embedding: embedding, config: config) else {
            throw failure("Could not swap this face.", "这张照片中的人脸无法完成替换。")
        }

        // Feather inward in aligned face coordinates. The hard semantic mask
        // still excludes hair, ears, and the neck after the blur.
        let inset = 9 / max(settings?.maskScale ?? 1, 0.75)
        let feather = 11 * (settings?.maskBlur ?? 0.28) / 0.28
        let blend = settings?.swapBlend ?? 1
        let softMask = faceMask.applyingFilter("CIMorphologyMinimum", parameters: [kCIInputRadiusKey: inset])
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: feather])
            .applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: faceMask])
            .applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: blend, y: 0, z: 0, w: 0),
                "inputGVector": CIVector(x: 0, y: blend, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: blend, w: 0)
            ])
        let cropFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: CGFloat(size))
        let photoFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: extent.height)
        let placement = cropFlip.concatenating(transform.inverted()).concatenating(photoFlip)
        let renderRegion = CGRect(x: region.minX, y: extent.height - region.maxY,
                                  width: region.width, height: region.height)
        let black = CIImage(color: .black).cropped(to: renderRegion)
        let patchImage = CIImage(cgImage: patch.result)
        let patchFlip = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: patchImage.extent.height)
        let patchPlacement = patchFlip.concatenating(patch.transform.inverted()).concatenating(photoFlip)
        // The photo pass uses a single semantic blend. Keep the replacement
        // within the actual model crop without the extra oval fade on the cheek.
        let support = CIImage(color: .white).cropped(to: patchImage.extent.insetBy(dx: 3, dy: 3))
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 2])
            .cropped(to: patchImage.extent)
            .transformed(by: patchPlacement).composited(over: black)
        let mask = softMask.transformed(by: placement).composited(over: black)
            .applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: support])
        let placedPatch = patchImage.transformed(by: patchPlacement)
        let softenedPatch = patchImage.clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 4])
            .cropped(to: patchImage.extent).transformed(by: patchPlacement)
        guard let replacement = ciContext.createCGImage(placedPatch, from: renderRegion),
              let softened = ciContext.createCGImage(softenedPatch, from: renderRegion),
              let alpha = ciContext.createCGImage(mask, from: renderRegion),
              let output = PhotoFaceContour.composite(
                original: target, replacement: replacement, softened: softened, mask: alpha, region: region,
                referenceContour: referenceFace.contour, targetContour: targetFace.contour
              ) else {
            throw failure("Could not render the face contour.", "无法渲染脸部轮廓。")
        }
        return output
    }

    private func applyFaceSwap(
        to baseCG: CGImage,
        face: DetectedFace,
        model: MLModel,
        embedding: MLMultiArray,
        config: PipelineConfig
    ) -> CGImage? {
        guard let patch = renderFaceSwapCrop(from: baseCG, face: face, model: model,
                                             embedding: embedding, config: config) else { return nil }
        let size = patch.result.width
        let maskCI = buildCompositeFaceMask(sourceCrop: patch.source, size: size, config: config)
        return compositeCropBack(swappedCG: patch.result, maskCI: maskCI, onto: baseCG,
                                 transformM: patch.transform, cropSize: size)
    }

    private func buildCompositeFaceMask(sourceCrop: CGImage, size: Int, config: PipelineConfig) -> CIImage {
        let activeTypes: Set<FaceMaskType> = config.maskTypes.isEmpty ? [.oval] : config.maskTypes
        let hasPadding = config.hasCustomMaskPadding
        var combined: CIImage? = nil

        if activeTypes.contains(.oval) {
            combined = getOvalMask(size: size, scale: config.maskScale, blur: config.maskBlur, alpha: config.swapBlend)
        }
        if activeTypes.contains(.box) || hasPadding {
            let boxAlpha = (combined == nil) ? config.swapBlend : 1.0
            let boxCI = makeFeatheredBoxMask(
                size: size,
                blur: config.maskBlur,
                topPct: config.maskPaddingTop,
                rightPct: config.maskPaddingRight,
                bottomPct: config.maskPaddingBottom,
                leftPct: config.maskPaddingLeft,
                maxAlpha: boxAlpha
            )
            if let existing = combined {
                combined = existing.applyingFilter("CIMultiplyCompositing", parameters: [
                    kCIInputBackgroundImageKey: boxCI
                ])
            } else {
                combined = boxCI
            }
        }
        if activeTypes.contains(.region), let parserModel = getAuxModel("FaceParser"),
           let regionMaskCI = runFaceParserMask(
            on: sourceCrop,
            model: parserModel,
            outputSize: size,
            blurRadius: max(1.0, config.maskBlur * 14.0),
            selection: .face,
            customRegions: config.maskRegions
           ) {
            if let existing = combined {
                combined = existing.applyingFilter("CIMultiplyCompositing", parameters: [
                    kCIInputBackgroundImageKey: regionMaskCI
                ])
            } else {
                let blend = config.swapBlend
                combined = regionMaskCI.applyingFilter("CIColorMatrix", parameters: [
                    "inputRVector": CIVector(x: blend, y: 0, z: 0, w: 0),
                    "inputGVector": CIVector(x: 0, y: blend, z: 0, w: 0),
                    "inputBVector": CIVector(x: 0, y: 0, z: blend, w: 0)
                ])
            }
        }
        return combined ?? getOvalMask(size: size, scale: config.maskScale, blur: config.maskBlur, alpha: config.swapBlend)
    }

    private func makeFeatheredBoxMask(
        size: Int,
        blur: Double,
        topPct: Int,
        rightPct: Int,
        bottomPct: Int,
        leftPct: Int,
        maxAlpha: Double
    ) -> CIImage {
        let s = Double(size)
        let padTop = s * min(max(Double(topPct) / 100.0, 0.0), 0.45)
        let padBottom = s * min(max(Double(bottomPct) / 100.0, 0.0), 0.45)
        let padLeft = s * min(max(Double(leftPct) / 100.0, 0.0), 0.45)
        let padRight = s * min(max(Double(rightPct) / 100.0, 0.0), 0.45)
        let blurPx = max(2.0, s * 0.5 * min(max(blur, 0.02), 0.8))
        let clampedMax = min(max(maxAlpha, 0.0), 1.0)

        let x0 = padLeft
        let x1 = s - padRight
        let y0 = padTop
        let y1 = s - padBottom

        var bytes = [UInt8](repeating: 0, count: size * size)
        for y in 0..<size {
            let fy = Double(y)
            let dy = min(fy - y0, y1 - fy)
            if dy <= 0 { continue }
            let ay = dy >= blurPx ? 1.0 : 0.5 * (1.0 - cos(Double.pi * (dy / blurPx)))
            for x in 0..<size {
                let fx = Double(x)
                let dx = min(fx - x0, x1 - fx)
                if dx <= 0 { continue }
                let ax = dx >= blurPx ? 1.0 : 0.5 * (1.0 - cos(Double.pi * (dx / blurPx)))
                bytes[y * size + x] = UInt8(clampedMax * min(ax, ay) * 255.0)
            }
        }
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let cg = CGImage(
            width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 8,
            bytesPerRow: size, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )!
        return CIImage(cgImage: cg)
    }

    private func renderFaceSwapCrop(
        from baseCG: CGImage, face: DetectedFace, model: MLModel,
        embedding: MLMultiArray, config: PipelineConfig
    ) -> (source: CGImage, result: CGImage, transform: CGAffineTransform)? {
        let modelType = config.swapModel
        let modelSize = modelType.inputSize
        let colorStrength = Float(min(max(config.colorTransferStrength, 0.0), 1.0))

        // FaceFusion Pixel Boost (2x2 pixel-unshuffle -> 4x swapper inference -> pixel-shuffle back to 512x512)
        if config.swapPixelBoost == .x512 && modelSize == 256 {
            let boostSize = 512
            let dstPts = WarpTemplate.scaled(modelType.warpTemplate, size: CGFloat(boostSize))
            let M = estimateSimilarityTransform(from: face.fivePoints, to: dstPts)
            guard let crop512 = warpCGImage(baseCG, transform: M, outputSize: boostSize) else { return nil }

            var fullRGBA = [UInt8](repeating: 0, count: boostSize * boostSize * 4)
            drawCGImageToRGBA(crop512, into: &fullRGBA, size: boostSize)
            var outFullRGBA = [UInt8](repeating: 255, count: boostSize * boostSize * 4)

            let plane = modelSize * modelSize
            for dy in 0..<2 {
                for dx in 0..<2 {
                    // Implode (pixel-unshuffle) stride-2 sub-image into scratchCropRGBA256
                    for y in 0..<modelSize {
                        let sy = y * 2 + dy
                        for x in 0..<modelSize {
                            let sx = x * 2 + dx
                            let sIdx = (sy * boostSize + sx) * 4
                            let dIdx = (y * modelSize + x) * 4
                            scratchCropRGBA256[dIdx]     = fullRGBA[sIdx]
                            scratchCropRGBA256[dIdx + 1] = fullRGBA[sIdx + 1]
                            scratchCropRGBA256[dIdx + 2] = fullRGBA[sIdx + 2]
                            scratchCropRGBA256[dIdx + 3] = 255
                        }
                    }
                    fillTargetInputAccelerated(
                        rgba: scratchCropRGBA256,
                        into: targetInput256,
                        plane: plane,
                        mean: modelType.inputMean,
                        std: modelType.inputStd
                    )
                    guard let outFeature = try? model.prediction(
                        from: MLDictionaryFeatureProvider(dictionary: [
                            "target": targetInput256,
                            "source": embedding
                        ])
                    ), let outArray = outFeature.featureValue(for: "output")?.multiArrayValue else {
                        return nil
                    }
                    fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA256, plane: plane, denorm: modelType.denormOutput)
                    if config.colorTransferEnabled {
                        matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA256, tgtRGBA: scratchCropRGBA256, size: modelSize, strength: colorStrength)
                    }
                    // Explode (pixel-shuffle) back into 512x512 output
                    for y in 0..<modelSize {
                        let sy = y * 2 + dy
                        for x in 0..<modelSize {
                            let sx = x * 2 + dx
                            let sIdx = (y * modelSize + x) * 4
                            let dIdx = (sy * boostSize + sx) * 4
                            outFullRGBA[dIdx]     = scratchOutRGBA256[sIdx]
                            outFullRGBA[dIdx + 1] = scratchOutRGBA256[sIdx + 1]
                            outFullRGBA[dIdx + 2] = scratchOutRGBA256[sIdx + 2]
                            outFullRGBA[dIdx + 3] = 255
                        }
                    }
                }
            }
            guard let provider = CGDataProvider(data: Data(outFullRGBA) as CFData),
                  let swapped512 = CGImage(
                    width: boostSize, height: boostSize, bitsPerComponent: 8, bitsPerPixel: 32,
                    bytesPerRow: boostSize * 4, space: srgbColorSpace,
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                    provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
                  ) else { return nil }
            return (source: crop512, result: swapped512, transform: M)
        }

        let size = modelSize
        let sizeF = CGFloat(size)

        let dstPts = WarpTemplate.scaled(modelType.warpTemplate, size: sizeF)
        let M = estimateSimilarityTransform(from: face.fivePoints, to: dstPts)
        guard let cropCG = warpCGImage(baseCG, transform: M, outputSize: size) else { return nil }

        // 2. Fill preallocated target MultiArray via Accelerate vDSP SIMD & run CoreML prediction
        let targetArray = (size == 128) ? targetInput128 : targetInput256
        let plane = size * size
        if size == 256 {
            drawCGImageToRGBA(cropCG, into: &scratchCropRGBA256, size: 256)
            fillTargetInputAccelerated(rgba: scratchCropRGBA256, into: targetArray, plane: plane, mean: modelType.inputMean, std: modelType.inputStd)
        } else {
            drawCGImageToRGBA(cropCG, into: &scratchCropRGBA128, size: 128)
            fillTargetInputAccelerated(rgba: scratchCropRGBA128, into: targetArray, plane: plane, mean: modelType.inputMean, std: modelType.inputStd)
        }

        guard let outFeature = try? model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: [
                "target": targetArray,
                "source": embedding
            ])
        ), let outArray = outFeature.featureValue(for: "output")?.multiArrayValue
        else { return nil }

        // 3. Vectorized Accelerate output conversion + fast LUT Reinhard color transfer
        let swappedData: Data
        if size == 256 {
            fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA256, plane: plane, denorm: modelType.denormOutput)
            if config.colorTransferEnabled {
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA256, tgtRGBA: scratchCropRGBA256, size: 256, strength: colorStrength)
            }
            swappedData = Data(scratchOutRGBA256)
        } else {
            fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA128, plane: plane, denorm: modelType.denormOutput)
            if config.colorTransferEnabled {
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA128, tgtRGBA: scratchCropRGBA128, size: 128, strength: colorStrength)
            }
            swappedData = Data(scratchOutRGBA128)
        }

        guard let provider = CGDataProvider(data: swappedData as CFData),
              let swappedCG = CGImage(
                width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: srgbColorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              )
        else { return nil }

        return (source: cropCG, result: swappedCG, transform: M)
    }

    // MARK: - Stage 2: Face Enhancer (GFPGAN 1.4 512x512)

    private func applyFaceEnhancer(
        to baseCG: CGImage,
        face: DetectedFace,
        model: MLModel,
        blend: Double
    ) -> CGImage? {
        let size = 512
        let dstPts = WarpTemplate.scaled(WarpTemplate.ffhq512, size: CGFloat(size))
        let M = estimateSimilarityTransform(from: face.fivePoints, to: dstPts)
        guard let cropCG = warpCGImage(baseCG, transform: M, outputSize: size) else { return nil }

        fillTargetInput(from: cropCG, into: targetInput512, size: size, mean: (0.5, 0.5, 0.5), std: (0.5, 0.5, 0.5))
        guard let outFeature = try? model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: ["input": targetInput512])
        ), let outArray = outFeature.featureValue(for: "output")?.multiArrayValue,
              let enhancedCG = multiArrayToCGImage(outArray, size: size, denorm: true)
        else { return nil }

        let maskCI = getOvalMask(size: size, scale: 1.05, blur: 0.25, alpha: blend)
        return compositeCropBack(swappedCG: enhancedCG, maskCI: maskCI, onto: baseCG, transformM: M, cropSize: size)
    }

    // MARK: - Smart FaceParser Mask (BiSeNet ResNet34 512x512)

    private enum FaceMaskSelection {
        case face, faceAndEyewear, eyewear, head
    }

    private func maskHasEyewear(_ mask: CIImage) -> Bool {
        let average = mask.applyingFilter("CIAreaAverage", parameters: [kCIInputExtentKey: CIVector(cgRect: mask.extent)])
        var rgba = [Float](repeating: 0, count: 4)
        ciContext.render(average, toBitmap: &rgba, rowBytes: 16, bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
                         format: .RGBAf, colorSpace: CGColorSpace(name: CGColorSpace.linearSRGB))
        return rgba[0] > 0.002
    }

    private func runFaceParserMask(
        on cropCG: CGImage, model: MLModel, outputSize: Int,
        blurRadius: Double = 4, selection: FaceMaskSelection = .face, headSeed: CGPoint? = nil,
        customRegions: Set<FaceMaskRegion>? = nil
    ) -> CIImage? {
        let pSize = 512
        guard let resized = resizeCGImage(cropCG, width: pSize, height: pSize) else { return nil }
        fillTargetInput(
            from: resized,
            into: targetInput512,
            size: pSize,
            mean: (0.485, 0.456, 0.406),
            std: (0.229, 0.224, 0.225)
        )
        guard let outFeature = try? model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: ["input": targetInput512])
        ), let logits = outFeature.featureValue(for: "output")?.multiArrayValue else {
            return nil
        }

        // logits shape: [1, 19, 512, 512]
        let plane = pSize * pSize
        let ptr = logits.dataPointer.assumingMemoryBound(to: Float.self)
        var maskBytes = [UInt8](repeating: 0, count: plane)

        var allowedClasses = [Bool](repeating: false, count: 19)
        if let customRegions, !customRegions.isEmpty {
            for r in customRegions {
                let idx = r.classIndex
                if idx >= 0 && idx < 19 { allowedClasses[idx] = true }
            }
        }

        // Face classes: 1=skin, 2,3=brows, 4,5=eyes, 6=glasses, 10=nose, 11,12,13=mouth/lips, 14=neck, 17=hair
        for i in 0..<plane {
            var bestClass = 0
            var bestVal = ptr[i]
            for c in 1..<19 {
                let v = ptr[c * plane + i]
                if v > bestVal {
                    bestVal = v
                    bestClass = c
                }
            }
            let selected: Bool
            if customRegions != nil && !(customRegions?.isEmpty ?? true) {
                selected = allowedClasses[bestClass]
            } else {
                let skinAndFeatures = (1...5).contains(bestClass) || (10...13).contains(bestClass)
                let eyewear = bestClass == 6
                switch selection {
                case .face: selected = skinAndFeatures
                case .faceAndEyewear: selected = skinAndFeatures || eyewear
                case .eyewear: selected = eyewear
                case .head: selected = (1...13).contains(bestClass) || bestClass == 17 || bestClass == 18
                }
            }
            if selected {
                maskBytes[i] = 255
            }
        }

        if let headSeed {
            let x = Int(headSeed.x.rounded()), y = Int(headSeed.y.rounded())
            guard (8..<(pSize - 8)).contains(x), (8..<(pSize - 8)).contains(y) else { return nil }
            var seed: Int?
            for row in (y - 8)...(y + 8) {
                if let column = ((x - 8)...(x + 8)).first(where: { maskBytes[row * pSize + $0] != 0 }) {
                    seed = row * pSize + column
                    break
                }
            }
            guard let seed else { return nil }
            var pending = [seed]
            var connected = [UInt8](repeating: 0, count: plane)
            connected[seed] = 255
            maskBytes[seed] = 0
            var next = 0
            while next < pending.count {
                let index = pending[next]
                next += 1
                let x = index % pSize, y = index / pSize
                for row in max(0, y - 1)...min(pSize - 1, y + 1) {
                    for column in max(0, x - 1)...min(pSize - 1, x + 1) {
                        let index = row * pSize + column
                        guard maskBytes[index] != 0 else { continue }
                        maskBytes[index] = 0
                        connected[index] = 255
                        pending.append(index)
                    }
                }
            }
            maskBytes = connected
        }
        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let provider = CGDataProvider(data: Data(maskBytes) as CFData),
              let cgMask = CGImage(
                width: pSize,
                height: pSize,
                bitsPerComponent: 8,
                bitsPerPixel: 8,
                bytesPerRow: pSize,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else { return nil }

        let scale = CGFloat(outputSize) / CGFloat(pSize)
        let ci = CIImage(cgImage: cgMask)
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: blurRadius])
            .cropped(to: CGRect(x: 0, y: 0, width: outputSize, height: outputSize))
        return ci
    }

    // MARK: - Stage 6: Native CoreML DeOldify Frame Colorizer (FP16 ANE)

    private func applyDeOldifyColorizer(to baseCG: CGImage, model: MLModel, blend: Double) -> CGImage? {
        let size = 256
        let plane = size * size
        guard let resized = resizeCGImage(baseCG, width: size, height: size) else { return nil }
        drawCGImageToRGBA(resized, into: &scratchCropRGBA256, size: size)

        // DeOldify Artistic takes RGB [0, 255] grayscale-replicated NCHW Float32
        let dst = targetInput256.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<plane {
            let idx = i * 4
            let gray = 0.299 * Float(scratchCropRGBA256[idx])
                + 0.587 * Float(scratchCropRGBA256[idx + 1])
                + 0.114 * Float(scratchCropRGBA256[idx + 2])
            dst[i] = gray
            dst[plane + i] = gray
            dst[2 * plane + i] = gray
        }

        guard let outFeature = try? model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: ["input": targetInput256])
        ), let outArr = outFeature.featureValue(for: "output")?.multiArrayValue else {
            return nil
        }

        let ptr = outArr.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<plane {
            let idx = i * 4
            scratchOutRGBA256[idx] = UInt8(min(max(ptr[i], 0), 255))
            scratchOutRGBA256[idx + 1] = UInt8(min(max(ptr[plane + i], 0), 255))
            scratchOutRGBA256[idx + 2] = UInt8(min(max(ptr[2 * plane + i], 0), 255))
            scratchOutRGBA256[idx + 3] = 255
        }
        guard let provider = CGDataProvider(data: Data(scratchOutRGBA256) as CFData),
              let color256 = CGImage(
                width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: srgbColorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return nil }

        // Upscale predicted color to full resolution and merge original sharp luminance (Y) with predicted Cb/Cr!
        let origW = baseCG.width
        let origH = baseCG.height
        guard let scaledColor = resizeCGImage(color256, width: origW, height: origH) else { return nil }

        let total = origW * origH
        var origRGBA = [UInt8](repeating: 0, count: total * 4)
        var colRGBA = [UInt8](repeating: 0, count: total * 4)
        guard let oCtx = CGContext(
            data: &origRGBA, width: origW, height: origH, bitsPerComponent: 8, bytesPerRow: origW * 4,
            space: srgbColorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ), let cCtx = CGContext(
            data: &colRGBA, width: origW, height: origH, bitsPerComponent: 8, bytesPerRow: origW * 4,
            space: srgbColorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        let fullRect = CGRect(x: 0, y: 0, width: origW, height: origH)
        oCtx.draw(baseCG, in: fullRect)
        cCtx.draw(scaledColor, in: fullRect)

        let alpha = Float(min(max(blend, 0.0), 1.0))
        let invAlpha = 1.0 - alpha
        for i in 0..<total {
            let idx = i * 4
            let r0 = Float(origRGBA[idx])
            let g0 = Float(origRGBA[idx + 1])
            let b0 = Float(origRGBA[idx + 2])

            let rc = Float(colRGBA[idx])
            let gc = Float(colRGBA[idx + 1])
            let bc = Float(colRGBA[idx + 2])

            let yOrig = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
            let cb = -0.168736 * rc - 0.331264 * gc + 0.5 * bc
            let cr = 0.5 * rc - 0.418688 * gc - 0.081312 * bc

            let rm = min(max(yOrig + 1.402 * cr, 0), 255)
            let gm = min(max(yOrig - 0.344136 * cb - 0.714136 * cr, 0), 255)
            let bm = min(max(yOrig + 1.772 * cb, 0), 255)

            origRGBA[idx] = UInt8(min(max(rm * alpha + r0 * invAlpha, 0), 255))
            origRGBA[idx + 1] = UInt8(min(max(gm * alpha + g0 * invAlpha, 0), 255))
            origRGBA[idx + 2] = UInt8(min(max(bm * alpha + b0 * invAlpha, 0), 255))
            origRGBA[idx + 3] = 255
        }
        guard let outProv = CGDataProvider(data: Data(origRGBA) as CFData) else { return nil }
        return CGImage(
            width: origW, height: origH, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: origW * 4, space: srgbColorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: outProv, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    // MARK: - Stage 3: Background Remover (MODNet / RMBG 1.4)

    private func applyBackgroundRemover(
        to baseCG: CGImage,
        model: MLModel,
        modelType: BackgroundRemoverModel,
        fillStyle: BackgroundFillStyle
    ) -> CGImage? {
        let size = modelType.inputSize
        guard let resized = resizeCGImage(baseCG, width: size, height: size) else { return nil }

        let inputArr: MLMultiArray
        if size == 512 {
            inputArr = targetInput512
        } else {
            guard let arr = try? MLMultiArray(shape: [1, 3, NSNumber(value: size), NSNumber(value: size)], dataType: .float32) else {
                return nil
            }
            inputArr = arr
        }

        let mean: (Float, Float, Float) = (0.5, 0.5, 0.5)
        let std: (Float, Float, Float) = (modelType == .modnet) ? (0.5, 0.5, 0.5) : (1.0, 1.0, 1.0)
        fillTargetInput(from: resized, into: inputArr, size: size, mean: mean, std: std)

        guard let outFeature = try? model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: ["input": inputArr])
        ), let outArray = outFeature.featureValue(for: "output")?.multiArrayValue else {
            return nil
        }

        // Convert [1, 1, size, size] float alpha -> grayscale CGImage
        let plane = size * size
        let ptr = outArray.dataPointer.assumingMemoryBound(to: Float.self)
        var maskBytes = [UInt8](repeating: 0, count: plane)
        for i in 0..<plane {
            let v = min(max(ptr[i], 0.0), 1.0)
            maskBytes[i] = UInt8(v * 255.0)
        }

        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let provider = CGDataProvider(data: Data(maskBytes) as CFData),
              let cgMask = CGImage(
                width: size,
                height: size,
                bitsPerComponent: 8,
                bitsPerPixel: 8,
                bytesPerRow: size,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else { return nil }

        let baseCI = CIImage(cgImage: baseCG)
        let extent = baseCI.extent
        let scaleX = extent.width / CGFloat(size)
        let scaleY = extent.height / CGFloat(size)
        let maskCI = CIImage(cgImage: cgMask).transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))

        let bgCI: CIImage
        switch fillStyle {
        case .blur:
            bgCI = baseCI
                .clampedToExtent()
                .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 18.0])
                .cropped(to: extent)
        case .greenScreen:
            bgCI = CIImage(color: CIColor(red: 0.0, green: 0.78, blue: 0.25, alpha: 1.0)).cropped(to: extent)
        case .solidDark:
            bgCI = CIImage(color: CIColor(red: 0.07, green: 0.07, blue: 0.09, alpha: 1.0)).cropped(to: extent)
        case .solidWhite:
            bgCI = CIImage(color: CIColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)).cropped(to: extent)
        case .transparent:
            bgCI = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 0)).cropped(to: extent)
        }

        let composited = baseCI.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: bgCI,
            kCIInputMaskImageKey: maskCI
        ]).cropped(to: extent)

        return ciContext.createCGImage(composited, from: extent)
    }

    // MARK: - Stage 4: Frame Enhancer (RealESRGAN 2x Tiled Super-Resolution)

    private func applyFrameEnhancer(to baseCG: CGImage, model: MLModel, blend: Double = 1.0) -> CGImage? {
        let tile = 256
        let scale = 2
        let outTile = tile * scale
        let srcW = baseCG.width
        let srcH = baseCG.height
        let dstW = srcW * scale
        let dstH = srcH * scale

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let outCtx = CGContext(
            data: nil,
            width: dstW,
            height: dstH,
            bitsPerComponent: 8,
            bytesPerRow: dstW * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        let cols = (srcW + tile - 1) / tile
        let rows = (srcH + tile - 1) / tile

        for r in 0..<rows {
            for c in 0..<cols {
                let x = min(c * tile, max(0, srcW - tile))
                let y = min(r * tile, max(0, srcH - tile))
                let w = min(tile, srcW - x)
                let h = min(tile, srcH - y)
                guard let cropped = baseCG.cropping(to: CGRect(x: x, y: y, width: w, height: h)) else { continue }

                // Pad into 256x256 if image < 256
                let tileCG: CGImage
                if w == tile && h == tile {
                    tileCG = cropped
                } else {
                    guard let padded = resizeCGImage(cropped, width: tile, height: tile) else { continue }
                    tileCG = padded
                }

                fillTargetInput(from: tileCG, into: targetInput256, size: tile, mean: (0, 0, 0), std: (1, 1, 1))
                guard let outFeature = try? model.prediction(
                    from: MLDictionaryFeatureProvider(dictionary: ["input": targetInput256])
                ), let outArray = outFeature.featureValue(for: "output")?.multiArrayValue,
                      let upTile = multiArrayToCGImage(outArray, size: outTile, denorm: false)
                else { continue }

                // CGContext origin is bottom-left
                let dstRect = CGRect(
                    x: x * scale,
                    y: dstH - (y + h) * scale,
                    width: w * scale,
                    height: h * scale
                )
                outCtx.draw(upTile, in: dstRect)
            }
        }
        guard let upscaled = outCtx.makeImage() else { return nil }
        let clampedBlend = min(max(blend, 0.0), 1.0)
        if clampedBlend >= 0.99 { return upscaled }

        let baseScaled = CIImage(cgImage: baseCG)
            .transformed(by: CGAffineTransform(scaleX: CGFloat(scale), y: CGFloat(scale)))
        let upCI = CIImage(cgImage: upscaled)
        let dissolved = baseScaled.applyingFilter("CIDissolveTransition", parameters: [
            kCIInputTargetImageKey: upCI,
            kCIInputTimeKey: clampedBlend
        ]).cropped(to: upCI.extent)
        return ciContext.createCGImage(dissolved, from: upCI.extent) ?? upscaled
    }

    // MARK: - Stage 5: Face Debugger Overlay

    private func drawFaceDebuggerOverlay(on baseCG: CGImage, faces: [DetectedFace], config: PipelineConfig) -> CGImage? {
        let items = config.debuggerItems.isEmpty ? FaceDebuggerItem.defaultItems : config.debuggerItems
        let w = baseCG.width
        let h = baseCG.height
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        ctx.draw(baseCG, in: CGRect(x: 0, y: 0, width: w, height: h))
        let hF = CGFloat(h)
        let lineWidth = max(2.0, CGFloat(w) / 400.0)
        let dotR = max(3.5, CGFloat(w) / 220.0)

        for (idx, face) in faces.enumerated() {
            let bb = face.boundingBox
            let cgRect = CGRect(x: bb.origin.x, y: hF - bb.origin.y - bb.height, width: bb.width, height: bb.height)

            if items.contains(.faceMask) {
                ctx.setFillColor(CGColor(red: 0.95, green: 0.2, blue: 0.75, alpha: 0.22))
                ctx.setStrokeColor(CGColor(red: 0.95, green: 0.2, blue: 0.75, alpha: 0.85))
                ctx.setLineWidth(lineWidth * 0.8)
                if config.maskTypes.contains(.box) || config.hasCustomMaskPadding {
                    let padT = cgRect.height * CGFloat(config.maskPaddingTop) / 100.0
                    let padB = cgRect.height * CGFloat(config.maskPaddingBottom) / 100.0
                    let padL = cgRect.width * CGFloat(config.maskPaddingLeft) / 100.0
                    let padR = cgRect.width * CGFloat(config.maskPaddingRight) / 100.0
                    let maskRect = CGRect(
                        x: cgRect.minX + padL,
                        y: cgRect.minY + padB,
                        width: max(4, cgRect.width - padL - padR),
                        height: max(4, cgRect.height - padT - padB)
                    )
                    ctx.fill(maskRect)
                    ctx.stroke(maskRect)
                } else {
                    ctx.fillEllipse(in: cgRect)
                    ctx.strokeEllipse(in: cgRect)
                }
            }

            if items.contains(.boundingBox) {
                ctx.setStrokeColor(CGColor(red: 0.1, green: 0.95, blue: 0.45, alpha: 0.95))
                ctx.setLineWidth(lineWidth)
                ctx.stroke(cgRect)
            }

            if items.contains(.contour), face.contour.count >= 2 {
                ctx.setStrokeColor(CGColor(red: 1.0, green: 0.65, blue: 0.1, alpha: 0.95))
                ctx.setLineWidth(lineWidth * 0.9)
                ctx.beginPath()
                ctx.move(to: CGPoint(x: face.contour[0].x, y: hF - face.contour[0].y))
                for pt in face.contour.dropFirst() {
                    ctx.addLine(to: CGPoint(x: pt.x, y: hF - pt.y))
                }
                ctx.strokePath()
            }

            if items.contains(.landmarks5) {
                ctx.setFillColor(CGColor(red: 0.0, green: 0.9, blue: 1.0, alpha: 1.0))
                for pt in face.fivePoints {
                    let py = hF - pt.y
                    ctx.fillEllipse(in: CGRect(x: pt.x - dotR, y: py - dotR, width: dotR * 2, height: dotR * 2))
                }
            }

            if items.contains(.faceScore) {
                let label = String(format: "#%d %.0f%%", idx + 1, face.confidence * 100)
                let fontSize = max(12.0, CGFloat(w) / 70.0)
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.monospacedSystemFont(ofSize: fontSize, weight: .bold),
                    .foregroundColor: NSColor(calibratedRed: 0.1, green: 0.98, blue: 0.5, alpha: 1.0),
                    .backgroundColor: NSColor.black.withAlphaComponent(0.65)
                ]
                NSGraphicsContext.saveGraphicsState()
                NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: false)
                let textY = min(hF - fontSize - 4, cgRect.maxY + 4)
                (label as NSString).draw(at: CGPoint(x: cgRect.minX, y: textY), withAttributes: attrs)
                NSGraphicsContext.restoreGraphicsState()
            }
        }
        return ctx.makeImage()
    }

    // MARK: - Reinhard Skin-Tone Color Transfer

    private func matchColorStatistics(source: CGImage, target: CGImage, size: Int, strength: Float = 0.65) -> CGImage? {
        let plane = size * size
        var srcRGBA = [UInt8](repeating: 0, count: plane * 4)
        var tgtRGBA = [UInt8](repeating: 0, count: plane * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        guard let sCtx = CGContext(data: &srcRGBA, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4, space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
              let tCtx = CGContext(data: &tgtRGBA, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4, space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { return nil }

        sCtx.draw(source, in: CGRect(x: 0, y: 0, width: size, height: size))
        tCtx.draw(target, in: CGRect(x: 0, y: 0, width: size, height: size))

        // Compute mean & std inside the central face oval (exclude corners/background)
        let cx = Float(size) * 0.5
        let cy = Float(size) * 0.52
        let rx = Float(size) * 0.34
        let ry = Float(size) * 0.38
        var sMean: (Float, Float, Float) = (0, 0, 0)
        var tMean: (Float, Float, Float) = (0, 0, 0)
        var count: Float = 0

        for y in 0..<size {
            let dy = (Float(y) - cy) / ry
            let dy2 = dy * dy
            if dy2 > 1.0 { continue }
            for x in 0..<size {
                let dx = (Float(x) - cx) / rx
                if dx * dx + dy2 > 1.0 { continue }
                let idx = (y * size + x) * 4
                sMean.0 += Float(srcRGBA[idx]);     sMean.1 += Float(srcRGBA[idx + 1]); sMean.2 += Float(srcRGBA[idx + 2])
                tMean.0 += Float(tgtRGBA[idx]);     tMean.1 += Float(tgtRGBA[idx + 1]); tMean.2 += Float(tgtRGBA[idx + 2])
                count += 1
            }
        }
        guard count > 10 else { return source }
        sMean.0 /= count; sMean.1 /= count; sMean.2 /= count
        tMean.0 /= count; tMean.1 /= count; tMean.2 /= count

        var sVar: (Float, Float, Float) = (0, 0, 0)
        var tVar: (Float, Float, Float) = (0, 0, 0)
        for y in 0..<size {
            let dy = (Float(y) - cy) / ry
            let dy2 = dy * dy
            if dy2 > 1.0 { continue }
            for x in 0..<size {
                let dx = (Float(x) - cx) / rx
                if dx * dx + dy2 > 1.0 { continue }
                let idx = (y * size + x) * 4
                let sr = Float(srcRGBA[idx]) - sMean.0;     let sg = Float(srcRGBA[idx + 1]) - sMean.1; let sb = Float(srcRGBA[idx + 2]) - sMean.2
                let tr = Float(tgtRGBA[idx]) - tMean.0;     let tg = Float(tgtRGBA[idx + 1]) - tMean.1; let tb = Float(tgtRGBA[idx + 2]) - tMean.2
                sVar.0 += sr * sr; sVar.1 += sg * sg; sVar.2 += sb * sb
                tVar.0 += tr * tr; tVar.1 += tg * tg; tVar.2 += tb * tb
            }
        }

        // Gentle 65% color transfer to preserve identity while matching lighting
        let scaleR = 1.0 + strength * (min(max(sqrt(tVar.0 / max(sVar.0, 1.0)), 0.7), 1.35) - 1.0)
        let scaleG = 1.0 + strength * (min(max(sqrt(tVar.1 / max(sVar.1, 1.0)), 0.7), 1.35) - 1.0)
        let scaleB = 1.0 + strength * (min(max(sqrt(tVar.2 / max(sVar.2, 1.0)), 0.7), 1.35) - 1.0)
        let shiftR = strength * (tMean.0 - sMean.0)
        let shiftG = strength * (tMean.1 - sMean.1)
        let shiftB = strength * (tMean.2 - sMean.2)

        for i in 0..<plane {
            let idx = i * 4
            let nr = (Float(srcRGBA[idx]) - sMean.0) * scaleR + sMean.0 + shiftR
            let ng = (Float(srcRGBA[idx + 1]) - sMean.1) * scaleG + sMean.1 + shiftG
            let nb = (Float(srcRGBA[idx + 2]) - sMean.2) * scaleB + sMean.2 + shiftB
            srcRGBA[idx]     = UInt8(min(max(nr, 0), 255))
            srcRGBA[idx + 1] = UInt8(min(max(ng, 0), 255))
            srcRGBA[idx + 2] = UInt8(min(max(nb, 0), 255))
        }

        guard let provider = CGDataProvider(data: Data(srcRGBA) as CFData) else { return source }
        return CGImage(
            width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: size * 4, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    // MARK: - CoreImage GPU Compositing & Masks

    private func compositeCropBack(
        swappedCG: CGImage,
        maskCI: CIImage,
        onto baseCG: CGImage,
        transformM M: CGAffineTransform,
        cropSize: Int
    ) -> CGImage? {
        let baseCI = CIImage(cgImage: baseCG)
        let extent = baseCI.extent
        let H = extent.height
        let sizeF = CGFloat(cropSize)

        let invM = M.inverted()
        let flipCrop = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: sizeF)
        let flipSrc = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: H)
        let ciTransform = flipCrop.concatenating(invM).concatenating(flipSrc)

        let swappedCI = CIImage(cgImage: swappedCG).transformed(by: ciTransform)
        let warpedMaskCI = maskCI.transformed(by: ciTransform)

        let blended = swappedCI.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: baseCI,
            kCIInputMaskImageKey: warpedMaskCI
        ]).cropped(to: extent)

        return ciContext.createCGImage(blended, from: extent)
    }

    private func getOvalMask(size: Int, scale: Double, blur: Double, alpha: Double) -> CIImage {
        let key = "\(size)-\(Int(scale * 100))-\(Int(blur * 100))-\(Int(alpha * 100))"
        if key == cachedMaskKey, let cached = cachedMaskCI {
            return cached
        }
        let ci = Self.makeFeatheredOvalMask(size: size, scale: scale, blur: blur, maxAlpha: alpha)
        cachedMaskKey = key
        cachedMaskCI = ci
        return ci
    }

    private static func makeFeatheredOvalMask(size: Int, scale: Double, blur: Double, maxAlpha: Double) -> CIImage {
        var bytes = [UInt8](repeating: 0, count: size * size)
        let cx = Double(size) * 0.5
        let cy = Double(size) * 0.52
        let rx = Double(size) * 0.39 * scale
        let ry = Double(size) * 0.44 * scale
        let inner = max(0.2, 1.0 - max(0.05, blur))
        let denom = max(0.05, 1.0 - inner)
        let clampedMax = min(max(maxAlpha, 0.0), 1.0)

        for y in 0..<size {
            for x in 0..<size {
                let dx = (Double(x) - cx) / rx
                let dy = (Double(y) - cy) / ry
                let dist = sqrt(dx * dx + dy * dy)
                let a: Double
                if dist <= inner {
                    a = clampedMax
                } else if dist >= 1.0 {
                    a = 0.0
                } else {
                    let t = (dist - inner) / denom
                    a = clampedMax * 0.5 * (1.0 + cos(Double.pi * t))
                }
                bytes[y * size + x] = UInt8(a * 255.0)
            }
        }
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let cg = CGImage(
            width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 8,
            bytesPerRow: size, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )!
        return CIImage(cgImage: cg)
    }

    // MARK: - Low-Level Tensor & Image Helpers

    private static func makeMultiArray(from vec: [Float]) throws -> MLMultiArray {
        let out = try MLMultiArray(shape: [1, 512], dataType: .float32)
        let dstPtr = out.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<512 { dstPtr[i] = vec[i] }
        return out
    }

    private static func makeL2NormalizedArray(from vec: [Float]) throws -> MLMultiArray {
        let out = try MLMultiArray(shape: [1, 512], dataType: .float32)
        let dstPtr = out.dataPointer.assumingMemoryBound(to: Float.self)
        var sumSq: Float = 0
        for i in 0..<512 { sumSq += vec[i] * vec[i] }
        let invNorm: Float = 1.0 / max(sqrt(sumSq), 1e-8)
        for i in 0..<512 { dstPtr[i] = vec[i] * invNorm }
        return out
    }

    private static func l2Normalize(_ input: MLMultiArray) throws -> MLMultiArray {
        let out = try MLMultiArray(shape: [1, 512], dataType: .float32)
        let srcPtr = input.dataPointer.assumingMemoryBound(to: Float.self)
        let dstPtr = out.dataPointer.assumingMemoryBound(to: Float.self)
        var sumSq: Float = 0
        for i in 0..<512 {
            let v = srcPtr[i]
            sumSq += v * v
        }
        let invNorm: Float = 1.0 / max(sqrt(sumSq), 1e-8)
        for i in 0..<512 { dstPtr[i] = srcPtr[i] * invNorm }
        return out
    }

    private static func copyMultiArray512(_ input: MLMultiArray) throws -> MLMultiArray {
        let out = try MLMultiArray(shape: [1, 512], dataType: .float32)
        let srcPtr = input.dataPointer.assumingMemoryBound(to: Float.self)
        let dstPtr = out.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<512 { dstPtr[i] = srcPtr[i] }
        return out
    }

    private func resizeCGImage(_ cgImage: CGImage, width: Int, height: Int) -> CGImage? {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return ctx.makeImage()
    }

    private func warpCGImage(_ cgImage: CGImage, transform M: CGAffineTransform, outputSize size: Int) -> CGImage? {
        let s = CGFloat(size)
        let H = CGFloat(cgImage.height)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        ctx.interpolationQuality = .high
        ctx.translateBy(x: 0, y: s)
        ctx.scaleBy(x: 1, y: -1)
        ctx.concatenate(M)
        ctx.translateBy(x: 0, y: H)
        ctx.scaleBy(x: 1, y: -1)
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height))
        return ctx.makeImage()
    }

    private func cgImageToArcFaceArray(_ cgImage: CGImage, size: Int) -> MLMultiArray? {
        guard let arr = try? MLMultiArray(shape: [1, 3, NSNumber(value: size), NSNumber(value: size)], dataType: .float32) else {
            return nil
        }
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))

        let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let plane = size * size
        for i in 0..<plane {
            let base = i * 4
            ptr[i] = Float(rgba[base]) / 127.5 - 1.0
            ptr[plane + i] = Float(rgba[base + 1]) / 127.5 - 1.0
            ptr[2 * plane + i] = Float(rgba[base + 2]) / 127.5 - 1.0
        }
        return arr
    }

    private func drawCGImageToRGBA(_ cgImage: CGImage, into rgba: inout [UInt8], size: Int) {
        guard let ctx = CGContext(
            data: &rgba, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
            space: srgbColorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))
    }

    private func fillTargetInput(
        from cgImage: CGImage,
        into arr: MLMultiArray,
        size: Int,
        mean: (Float, Float, Float),
        std: (Float, Float, Float)
    ) {
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))

        let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let plane = size * size
        let inv255: Float = 1.0 / 255.0
        let invStd0 = 1.0 / std.0
        let invStd1 = 1.0 / std.1
        let invStd2 = 1.0 / std.2

        for i in 0..<plane {
            let base = i * 4
            ptr[i] = (Float(rgba[base]) * inv255 - mean.0) * invStd0
            ptr[plane + i] = (Float(rgba[base + 1]) * inv255 - mean.1) * invStd1
            ptr[2 * plane + i] = (Float(rgba[base + 2]) * inv255 - mean.2) * invStd2
        }
    }

    private func multiArrayToCGImage(_ arr: MLMultiArray, size: Int, denorm: Bool) -> CGImage? {
        let plane = size * size
        var rgba = [UInt8](repeating: 255, count: plane * 4)
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)

        for i in 0..<plane {
            var r = ptr[i]
            var g = ptr[plane + i]
            var b = ptr[2 * plane + i]
            if denorm {
                r = r * 0.5 + 0.5
                g = g * 0.5 + 0.5
                b = b * 0.5 + 0.5
            }
            let base = i * 4
            rgba[base] = UInt8(min(max(r, 0.0), 1.0) * 255.0)
            rgba[base + 1] = UInt8(min(max(g, 0.0), 1.0) * 255.0)
            rgba[base + 2] = UInt8(min(max(b, 0.0), 1.0) * 255.0)
            rgba[base + 3] = 255
        }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(
            width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: size * 4, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }
}
