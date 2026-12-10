import Accelerate
import AppKit
import CoreGraphics
import CoreImage
import CoreML
import Foundation
import Metal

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

            let dstPts = WarpTemplate.scaled(WarpTemplate.arcface112v2, size: 112)
            let matrix = estimateSimilarityTransform(from: points, to: dstPts)
            guard let warped = warpCGImage(cgImage, transform: matrix, outputSize: 112),
                  let inputArray = cgImageToArcFaceArray(warped, size: 112)
            else { continue }

            if let arcOut = try? arcFace.prediction(from: MLDictionaryFeatureProvider(dictionary: ["input": inputArray])),
               let rawEmbArray = arcOut.featureValue(for: "output")?.multiArrayValue {
                let srcPtr = rawEmbArray.dataPointer.assumingMemoryBound(to: Float.self)
                for i in 0..<512 { sumVec[i] += srcPtr[i] }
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

    // MARK: - Unified Frame & Image Pipeline

    func resetDetectorSmoothing() {
        detector.resetSmoothing()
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
              let points = detector.detectPrimaryFaceFast(in: baseCI, ciContext: ciContext)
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
        if size == 256 {
            fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA256, plane: plane, denorm: modelType.denormOutput)
            if config.colorTransferEnabled {
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA256, tgtRGBA: scratchCropRGBA256, size: 256)
            }
            swappedBitmapData = Data(scratchOutRGBA256)
        } else {
            fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA128, plane: plane, denorm: modelType.denormOutput)
            if config.colorTransferEnabled {
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA128, tgtRGBA: scratchCropRGBA128, size: 128)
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

        // 4. Build mask (+ optional FaceParser smart region mask) & GPU composite directly onto baseCI
        var maskCI = getOvalMask(size: size, scale: config.maskScale, blur: config.maskBlur, alpha: config.swapBlend)
        if config.useFaceParserMask, let parserModel = getAuxModel("FaceParser"),
           let regionMaskCI = runFaceParserMask(on: cropCG, model: parserModel, outputSize: size) {
            maskCI = maskCI.applyingFilter("CIMultiplyCompositing", parameters: [
                kCIInputBackgroundImageKey: regionMaskCI
            ])
        }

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
    private func matchColorStatisticsInPlace(srcRGBA: inout [UInt8], tgtRGBA: [UInt8], size: Int) {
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

        let strength: Float = 0.65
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
        let faces = needsFaces ? detector.detectFaces(in: currentCG, mode: config.faceSelector) : []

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

        // Stage 6: Frame Colorizer (DDColor)
        if config.colorizerEnabled {
            if let colored = ONNXBridgeClient.shared.run(op: "colorize", image: currentCG, extra: [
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

        // Stage 8: Frame Enhancer (RealESRGAN 2x tiled super-resolution)
        if let upPkg = config.frameEnhancerModel.packageName,
           let upModel = getAuxModel(upPkg) {
            if let upscaled = applyFrameEnhancer(to: currentCG, model: upModel) {
                currentCG = upscaled
            }
        }

        // Stage 9: Face Debugger Overlay
        if config.debuggerEnabled, !faces.isEmpty {
            if let debugged = drawFaceDebuggerOverlay(on: currentCG, faces: faces) {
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

    private func applyFaceSwap(
        to baseCG: CGImage,
        face: DetectedFace,
        model: MLModel,
        embedding: MLMultiArray,
        config: PipelineConfig
    ) -> CGImage? {
        let modelType = config.swapModel
        let size = modelType.inputSize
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
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA256, tgtRGBA: scratchCropRGBA256, size: 256)
            }
            swappedData = Data(scratchOutRGBA256)
        } else {
            fillRGBAFromMultiArrayAccelerated(outArray, into: &scratchOutRGBA128, plane: plane, denorm: modelType.denormOutput)
            if config.colorTransferEnabled {
                matchColorStatisticsInPlace(srcRGBA: &scratchOutRGBA128, tgtRGBA: scratchCropRGBA128, size: 128)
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

        // Build blending mask: feathered oval (+ optional BiSeNet FaceParser region mask)
        var maskCI = getOvalMask(size: size, scale: config.maskScale, blur: config.maskBlur, alpha: config.swapBlend)
        if config.useFaceParserMask, let parserModel = getAuxModel("FaceParser"),
           let regionMaskCI = runFaceParserMask(on: cropCG, model: parserModel, outputSize: size) {
            maskCI = maskCI.applyingFilter("CIMultiplyCompositing", parameters: [
                kCIInputBackgroundImageKey: regionMaskCI
            ])
        }

        return compositeCropBack(swappedCG: swappedCG, maskCI: maskCI, onto: baseCG, transformM: M, cropSize: size)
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

    private func runFaceParserMask(on cropCG: CGImage, model: MLModel, outputSize: Int) -> CIImage? {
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

        // Face classes: 1=skin, 2,3=brows, 4,5=eyes, 10=nose, 11,12,13=mouth/lips (exclude 0=bg, 6=glasses, 17=hair!)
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
            if (bestClass >= 1 && bestClass <= 5) || (bestClass >= 10 && bestClass <= 13) {
                maskBytes[i] = 255
            }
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
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 4.0])
            .cropped(to: CGRect(x: 0, y: 0, width: outputSize, height: outputSize))
        return ci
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

    private func applyFrameEnhancer(to baseCG: CGImage, model: MLModel) -> CGImage? {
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
        return outCtx.makeImage()
    }

    // MARK: - Stage 5: Face Debugger Overlay

    private func drawFaceDebuggerOverlay(on baseCG: CGImage, faces: [DetectedFace]) -> CGImage? {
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

        for face in faces {
            // Convert top-left bbox to CGContext bottom-left
            let bb = face.boundingBox
            let cgRect = CGRect(x: bb.origin.x, y: hF - bb.origin.y - bb.height, width: bb.width, height: bb.height)
            ctx.setStrokeColor(CGColor(red: 0.1, green: 0.95, blue: 0.45, alpha: 0.95))
            ctx.setLineWidth(lineWidth)
            ctx.stroke(cgRect)

            // Draw 5 keypoints in bright cyan
            ctx.setFillColor(CGColor(red: 0.0, green: 0.9, blue: 1.0, alpha: 1.0))
            for pt in face.fivePoints {
                let py = hF - pt.y
                ctx.fillEllipse(in: CGRect(x: pt.x - dotR, y: py - dotR, width: dotR * 2, height: dotR * 2))
            }
        }
        return ctx.makeImage()
    }

    // MARK: - Reinhard Skin-Tone Color Transfer

    private func matchColorStatistics(source: CGImage, target: CGImage, size: Int) -> CGImage? {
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
        let strength: Float = 0.65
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
