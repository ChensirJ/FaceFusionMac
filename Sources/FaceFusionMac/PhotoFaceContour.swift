import CoreGraphics
import Foundation

enum PhotoFaceContour {
    private struct Axis {
        let center: CGPoint
        let right: CGVector
        let width: CGFloat

        init(_ points: [CGPoint]) {
            let first = points[0]
            let last = points[16]
            center = CGPoint(x: (first.x + last.x) / 2, y: (first.y + last.y) / 2)
            width = hypot(first.x - last.x, first.y - last.y)
            right = CGVector(dx: (first.x - last.x) / max(width, 1), dy: (first.y - last.y) / max(width, 1))
        }

        func local(_ point: CGPoint) -> CGPoint {
            let x = point.x - center.x
            let y = point.y - center.y
            return CGPoint(x: x * right.dx + y * right.dy, y: y * right.dx - x * right.dy)
        }

        func globalOffset(x: CGFloat, y: CGFloat) -> CGVector {
            CGVector(dx: right.dx * x - right.dy * y, dy: right.dy * x + right.dx * y)
        }
    }

    static func composite(
        original: CGImage, replacement: CGImage, softened: CGImage, mask: CGImage, region: CGRect,
        referenceContour: [CGPoint], targetContour: [CGPoint]
    ) -> CGImage? {
        let referenceAxis = Axis(referenceContour)
        let targetAxis = Axis(targetContour)
        guard referenceAxis.width > 1, targetAxis.width > 1,
              replacement.width == mask.width, replacement.height == mask.height else { return nil }
        let reference = referenceContour.map(referenceAxis.local)
        let target = targetContour.map(targetAxis.local)
        let scale = targetAxis.width / referenceAxis.width
        let limit = targetAxis.width * 0.06
        let radius = max(3, targetAxis.width * 0.15)

        // Transfer the reference's cheek fullness and jaw curve while keeping
        // the midpoint of each contour pair in the target's side-view position.
        let controls = (3...13).map { index in
            let other = 16 - index
            let side: CGFloat = index < 8 ? 1 : index > 8 ? -1 : 0
            let referenceWidth = abs(reference[index].x - reference[other].x) * scale / 2
            let targetWidth = abs(target[index].x - target[other].x) / 2
            let horizontal = min(max(referenceWidth - targetWidth, -limit), limit) * side
            let referenceDepth = (reference[index].y + reference[other].y) * scale / 2
            let targetDepth = (target[index].y + target[other].y) / 2
            let vertical = min(max(referenceDepth - targetDepth, -limit), limit)
            let point = targetContour[index]
            let cheek = (3...5).contains(index) || (11...13).contains(index)
            let inset = side * targetAxis.width * 0.047
            let texturePoint = CGPoint(x: point.x - targetAxis.right.dx * inset,
                                       y: point.y - targetAxis.right.dy * inset)
            return (point: point, shift: targetAxis.globalOffset(x: horizontal, y: vertical),
                    cheek: cheek, texturePoint: texturePoint)
        }

        let colorSpace = original.colorSpace.flatMap { $0.model == .rgb ? $0 : nil }
            ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let layout = CGImageAlphaInfo.premultipliedLast.rawValue
        func pixels(_ image: CGImage, space: CGColorSpace) -> [UInt8]? {
            let rowBytes = image.width * 4
            var bytes = [UInt8](repeating: 0, count: rowBytes * image.height)
            return bytes.withUnsafeMutableBytes { storage in
                guard let context = CGContext(data: storage.baseAddress, width: image.width, height: image.height,
                    bitsPerComponent: 8, bytesPerRow: rowBytes, space: space, bitmapInfo: layout) else { return false }
                context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
                return true
            } ? bytes : nil
        }

        guard var result = pixels(original, space: colorSpace),
              let swapped = pixels(replacement, space: colorSpace),
              let lowFrequency = pixels(softened, space: colorSpace),
              let matte = pixels(mask, space: CGColorSpace(name: CGColorSpace.sRGB)!) else { return nil }
        let originX = Int(region.minX)
        let originY = Int(region.minY)
        let width = replacement.width
        let height = replacement.height
        guard originX >= 0, originY >= 0,
              width > 0, height > 0,
              originX + width <= original.width,
              originY + height <= original.height else { return nil }
        let stride = width + 1
        let toneRadius = max(2, Int((targetAxis.width * 0.029).rounded()))
        var toneIntegral = [SIMD4<Float>](repeating: .zero, count: stride * (height + 1))
        for y in 0..<height {
            var row = SIMD4<Float>.zero
            for x in 0..<width {
                let pixel = (y * width + x) * 4
                let originalPixel = ((y + originY) * original.width + x + originX) * 4
                let weight = Float(matte[pixel]) / 255
                // Use only mask-supported skin when estimating tone changes.
                // The bright ear and dark collar must not enter this average.
                row += SIMD4(
                    Float(result[originalPixel]) - Float(swapped[pixel]),
                    Float(result[originalPixel + 1]) - Float(swapped[pixel + 1]),
                    Float(result[originalPixel + 2]) - Float(swapped[pixel + 2]), 1
                ) * weight
                toneIntegral[(y + 1) * stride + x + 1] = row + toneIntegral[y * stride + x + 1]
            }
        }

        var hasFacePixels = false
        for y in 0..<height {
            for x in 0..<width {
                let pixel = (y * width + x) * 4
                let maskValue = CGFloat(matte[pixel]) / 255
                let alpha = Int((maskValue * maskValue * (3 - 2 * maskValue) * 255).rounded())
                guard alpha > 0 else { continue }
                hasFacePixels = true
                let photoX = x + originX
                let photoY = y + originY
                var shift = CGVector.zero
                var weightSum: CGFloat = 0
                var strongest: CGFloat = 0
                var cheekBlend: CGFloat = 0
                for control in controls {
                    let distance = hypot(CGFloat(photoX) - control.point.x, CGFloat(photoY) - control.point.y)
                    let influence = max(0, 1 - distance / radius)
                    let weight = influence * influence
                    shift.dx += control.shift.dx * weight
                    shift.dy += control.shift.dy * weight
                    weightSum += weight
                    strongest = max(strongest, influence)
                    if control.cheek {
                        let textureDistance = hypot(CGFloat(photoX) - control.texturePoint.x,
                                                    CGFloat(photoY) - control.texturePoint.y)
                        let falloff = max(0, 1 - textureDistance / radius)
                        cheekBlend = max(cheekBlend, falloff * falloff * 0.65)
                    }
                }
                var sampleX = CGFloat(x)
                var sampleY = CGFloat(y)
                if weightSum > 0 {
                    // Fade the displacement at both ends so a warped sample
                    // approaching the cheek boundary cannot snap to a new pixel.
                    let strength = strongest * CGFloat(alpha) / (255 * weightSum)
                    let probeX = min(max(sampleX - shift.dx * strength, 0), CGFloat(width - 1))
                    let probeY = min(max(sampleY - shift.dy * strength, 0), CGFloat(height - 1))
                    let left = Int(probeX)
                    let top = Int(probeY)
                    let right = min(left + 1, width - 1)
                    let bottom = min(top + 1, height - 1)
                    let fx = probeX - CGFloat(left)
                    let fy = probeY - CGFloat(top)
                    let upper = CGFloat(matte[(top * width + left) * 4]) * (1 - fx)
                        + CGFloat(matte[(top * width + right) * 4]) * fx
                    let lower = CGFloat(matte[(bottom * width + left) * 4]) * (1 - fx)
                        + CGFloat(matte[(bottom * width + right) * 4]) * fx
                    let confidence = (upper * (1 - fy) + lower * fy) / 255
                    sampleX += (probeX - sampleX) * confidence
                    sampleY += (probeY - sampleY) * confidence
                }

                let left = Int(sampleX)
                let top = Int(sampleY)
                let right = min(left + 1, width - 1)
                let bottom = min(top + 1, height - 1)
                let fx = sampleX - CGFloat(left)
                let fy = sampleY - CGFloat(top)
                let destination = (photoY * original.width + photoX) * 4
                var toneCorrection = SIMD4<Float>.zero
                if cheekBlend > 0 {
                    let minX = max(0, x - toneRadius)
                    let maxX = min(width, x + toneRadius + 1)
                    let minY = max(0, y - toneRadius)
                    let maxY = min(height, y + toneRadius + 1)
                    let sum = toneIntegral[maxY * stride + maxX] - toneIntegral[minY * stride + maxX]
                        - toneIntegral[maxY * stride + minX] + toneIntegral[minY * stride + minX]
                    if sum.w > 1 {
                        toneCorrection = (sum / sum.w) * min(Float(cheekBlend) * 1.35, 0.88)
                    }
                }
                for channel in 0..<4 {
                    let upper = CGFloat(swapped[(top * width + left) * 4 + channel]) * (1 - fx)
                        + CGFloat(swapped[(top * width + right) * 4 + channel]) * fx
                    let lower = CGFloat(swapped[(bottom * width + left) * 4 + channel]) * (1 - fx)
                        + CGFloat(swapped[(bottom * width + right) * 4 + channel]) * fx
                    let sample = upper * (1 - fy) + lower * fy
                    // Attenuate the texture jump only at the outer cheeks.
                    // Eye, lip, and nose detail still comes from the full patch.
                    let correction = channel < 3 ? CGFloat(toneCorrection[channel]) : 0
                    let value = Int((sample * (1 - cheekBlend)
                        + CGFloat(lowFrequency[pixel + channel]) * cheekBlend + correction).rounded())
                    let index = destination + channel
                    result[index] = UInt8((Int(result[index]) * (255 - alpha) + min(max(value, 0), 255) * alpha + 127) / 255)
                }
            }
        }

        guard hasFacePixels, let provider = CGDataProvider(data: Data(result) as CFData) else { return nil }
        return CGImage(width: original.width, height: original.height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: original.width * 4, space: colorSpace, bitmapInfo: CGBitmapInfo(rawValue: layout),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
