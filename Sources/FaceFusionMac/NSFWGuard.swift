import Accelerate
import CoreGraphics
import CoreImage
import CoreML
import Foundation

/// Local on-device NSFW safety guard powered by Marqo `nsfw_2` (Apache-2.0)
/// converted to native Apple Silicon CoreML FP16 (`NSFWGuard.mlpackage`, ~2.9 ms / frame).
/// Completely offline; gracefully returns `false` if `NSFWGuard.mlpackage` is not installed.
final class NSFWGuard {
    private let modelDir: URL
    private let lock = NSLock()
    private var model: MLModel?
    private var loadAttempted = false

    private let inputSize = 384
    private let inputArray: MLMultiArray
    private var rgbaBuf: [UInt8]
    private var chanR: [UInt8]
    private var chanG: [UInt8]
    private var chanB: [UInt8]
    private let colorSpace = CGColorSpaceCreateDeviceRGB()

    /// Tuned to high-confidence explicit nudity only (logit[0] - logit[1] > 2.2 -> P(NSFW) > 90%),
    /// avoiding false positives on clothed portraits, swimwear, bare shoulders, or fitness photos.
    private let nsfwThreshold: Float = 2.2

    init(modelDir: URL) {
        self.modelDir = modelDir
        let plane = inputSize * inputSize
        self.inputArray = try! MLMultiArray(shape: [1, 3, 384, 384], dataType: .float32)
        self.rgbaBuf = [UInt8](repeating: 0, count: plane * 4)
        self.chanR = [UInt8](repeating: 0, count: plane)
        self.chanG = [UInt8](repeating: 0, count: plane)
        self.chanB = [UInt8](repeating: 0, count: plane)
    }

    private func ensureLoadedLocked() -> MLModel? {
        if let model { return model }
        if loadAttempted { return nil }
        loadAttempted = true

        let config = MLModelConfiguration()
        config.computeUnits = .all

        let compiledURL = modelDir.appendingPathComponent("NSFWGuard.mlmodelc")
        if FileManager.default.fileExists(atPath: compiledURL.path),
           let loaded = try? MLModel(contentsOf: compiledURL, configuration: config) {
            self.model = loaded
            return loaded
        }

        let packageURL = modelDir.appendingPathComponent("NSFWGuard.mlpackage")
        guard FileManager.default.fileExists(atPath: packageURL.path),
              let tempCompiled = try? MLModel.compileModel(at: packageURL)
        else { return nil }

        if CoreMLSwapEngine.shouldCacheCompiledModels(in: modelDir) {
            try? FileManager.default.copyItem(at: tempCompiled, to: compiledURL)
        }
        if let loaded = try? MLModel(contentsOf: tempCompiled, configuration: config) {
            self.model = loaded
            return loaded
        }
        return nil
    }

    /// Returns `true` if the image is flagged as NSFW.
    func isNSFW(_ cgImage: CGImage) -> Bool {
        lock.lock()
        defer { lock.unlock() }

        guard let activeModel = ensureLoadedLocked() else { return false }

        let size = inputSize
        let plane = size * size
        rgbaBuf.withUnsafeMutableBytes { raw in
            memset(raw.baseAddress, 0, raw.count)
        }

        // Fit-contain letterbox onto 384x384 black canvas
        let srcW = CGFloat(max(1, cgImage.width))
        let srcH = CGFloat(max(1, cgImage.height))
        let scale = min(CGFloat(size) / srcW, CGFloat(size) / srcH)
        let drawW = max(1, (srcW * scale).rounded())
        let drawH = max(1, (srcH * scale).rounded())
        let dx = ((CGFloat(size) - drawW) * 0.5).rounded()
        let dy = ((CGFloat(size) - drawH) * 0.5).rounded()

        let drawn: Bool = rgbaBuf.withUnsafeMutableBufferPointer { buf in
            guard let ctx = CGContext(
                data: buf.baseAddress,
                width: size,
                height: size,
                bitsPerComponent: 8,
                bytesPerRow: size * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else { return false }
            ctx.interpolationQuality = .medium
            ctx.draw(cgImage, in: CGRect(x: dx, y: dy, width: drawW, height: drawH))
            return true
        }
        guard drawn else { return false }

        // Vectorized RGBA8 -> NCHW Float32 normalized with mean=0.5, std=0.5 -> x / 127.5 - 1.0
        let dst = inputArray.dataPointer.assumingMemoryBound(to: Float.self)
        let n = vDSP_Length(plane)
        var s: Float = 1.0 / 127.5
        var b: Float = -1.0

        rgbaBuf.withUnsafeBufferPointer { srcBuf in
            let src = srcBuf.baseAddress!
            chanR.withUnsafeMutableBufferPointer { rBuf in
                chanG.withUnsafeMutableBufferPointer { gBuf in
                    chanB.withUnsafeMutableBufferPointer { bBuf in
                        let r = rBuf.baseAddress!
                        let g = gBuf.baseAddress!
                        let bl = bBuf.baseAddress!
                        for i in 0..<plane {
                            let idx = i &* 4
                            r[i] = src[idx]
                            g[i] = src[idx &+ 1]
                            bl[i] = src[idx &+ 2]
                        }
                        vDSP_vfltu8(r, 1, dst, 1, n)
                        vDSP_vsmsa(dst, 1, &s, &b, dst, 1, n)

                        vDSP_vfltu8(g, 1, dst.advanced(by: plane), 1, n)
                        vDSP_vsmsa(dst.advanced(by: plane), 1, &s, &b, dst.advanced(by: plane), 1, n)

                        vDSP_vfltu8(bl, 1, dst.advanced(by: 2 * plane), 1, n)
                        vDSP_vsmsa(dst.advanced(by: 2 * plane), 1, &s, &b, dst.advanced(by: 2 * plane), 1, n)
                    }
                }
            }
        }

        guard let outFeature = try? activeModel.prediction(
            from: MLDictionaryFeatureProvider(dictionary: ["input": inputArray])
        ), let outArr = outFeature.featureValue(for: "output")?.multiArrayValue,
              outArr.count >= 2
        else { return false }

        let ptr = outArr.dataPointer.assumingMemoryBound(to: Float.self)
        let score = ptr[0] - ptr[1]
        return score > nsfwThreshold
    }

    /// Convenience helper for CIImage frames (downscales to <= 384px on GPU first).
    func isNSFW(_ ciImage: CIImage, ciContext: CIContext) -> Bool {
        let ext = ciImage.extent
        guard ext.width > 0, ext.height > 0 else { return false }
        let scale = min(1.0, CGFloat(inputSize) / max(ext.width, ext.height))
        let thumb = ciImage
            .transformed(by: CGAffineTransform(translationX: -ext.origin.x, y: -ext.origin.y))
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let cg = ciContext.createCGImage(thumb, from: thumb.extent) else { return false }
        return isNSFW(cg)
    }
}
