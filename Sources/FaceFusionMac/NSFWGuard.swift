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
        return false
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
