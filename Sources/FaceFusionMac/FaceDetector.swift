import CoreGraphics
import CoreImage
import Foundation
import Vision

struct DetectedFace {
    /// Bounding box in top-left pixel coordinates
    let boundingBox: CGRect
    /// 5 alignment keypoints in top-left pixel coordinates: [leftEye, rightEye, noseTip, leftMouth, rightMouth]
    let fivePoints: [CGPoint]
    /// Face outline in top-left pixel coordinates, ordered from cheek to cheek.
    let contour: [CGPoint]
    /// Vision detector confidence score (0.0 ... 1.0)
    let confidence: Float

    init(boundingBox: CGRect, fivePoints: [CGPoint], contour: [CGPoint], confidence: Float = 1.0) {
        self.boundingBox = boundingBox
        self.fivePoints = fivePoints
        self.contour = contour
        self.confidence = confidence
    }

    var area: CGFloat { boundingBox.width * boundingBox.height }
    var centerX: CGFloat { boundingBox.midX }
    var centerY: CGFloat { boundingBox.midY }
}

/// Uses Apple's hardware-accelerated Vision framework (Apple Neural Engine)
/// to detect faces and extract bounding boxes + 5 standard alignment keypoints in top-left pixel coordinates.
final class FaceDetector {
    /// Detect all faces in **top-left pixel coordinates**, filtered by confidence score & min size, sorted by area descending.
    func detectAllFaces(
        in cgImage: CGImage,
        minScore: Double = 0.0,
        minSizeRatio: Double = 0.0
    ) -> [DetectedFace] {
        let width = CGFloat(cgImage.width)
        let height = CGFloat(cgImage.height)
        guard width > 0, height > 0 else { return [] }
        let request = VNDetectFaceLandmarksRequest()
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return []
        }
        guard let results = request.results, !results.isEmpty else { return [] }

        var detected: [DetectedFace] = []
        detected.reserveCapacity(results.count)
        for face in results {
            if Double(face.confidence) < minScore { continue }
            let bb = face.boundingBox
            if minSizeRatio > 0.001, max(Double(bb.size.width), Double(bb.size.height)) < minSizeRatio {
                continue
            }
            guard let lm = face.landmarks,
                  let pts = extract5Points(from: face, landmarks: lm, imageWidth: width, imageHeight: height)
            else { continue }
            let topLeftRect = CGRect(
                x: bb.origin.x * width,
                y: (1.0 - bb.origin.y - bb.size.height) * height,
                width: bb.size.width * width,
                height: bb.size.height * height
            )
            let contour = lm.faceContour?.pointsInImage(imageSize: CGSize(width: width, height: height))
                .map { CGPoint(x: $0.x, y: height - $0.y) } ?? []
            detected.append(DetectedFace(
                boundingBox: topLeftRect,
                fivePoints: pts,
                contour: contour,
                confidence: face.confidence
            ))
        }
        return detected.sorted { $0.area > $1.area }
    }

    func sortFaces(_ faces: [DetectedFace], order: FaceSelectorOrder) -> [DetectedFace] {
        switch order {
        case .largeSmall: return faces.sorted { $0.area > $1.area }
        case .smallLarge: return faces.sorted { $0.area < $1.area }
        case .leftRight: return faces.sorted { $0.centerX < $1.centerX }
        case .rightLeft: return faces.sorted { $0.centerX > $1.centerX }
        case .topBottom: return faces.sorted { $0.centerY < $1.centerY }
        case .bottomTop: return faces.sorted { $0.centerY > $1.centerY }
        case .bestWorst: return faces.sorted { $0.confidence > $1.confidence }
        case .worstBest: return faces.sorted { $0.confidence < $1.confidence }
        }
    }

    /// Filter & order detected faces according to the full `PipelineConfig` detector & selector settings.
    /// Note: `.reference` mode returns all ordered candidates so `CoreMLSwapEngine` can filter by ArcFace distance.
    func detectFaces(in cgImage: CGImage, config: PipelineConfig) -> [DetectedFace] {
        let filtered = detectAllFaces(
            in: cgImage,
            minScore: config.faceDetectorScore,
            minSizeRatio: config.minFaceSizeRatio
        )
        guard !filtered.isEmpty else { return [] }
        let ordered = sortFaces(filtered, order: config.faceSelectorOrder)
        switch config.faceSelectorMode {
        case .one:
            let idx = max(0, config.faceSelectorIndex)
            guard idx < ordered.count else { return [] }
            return [ordered[idx]]
        case .many, .reference:
            return ordered
        }
    }

    /// Convenience helper for source reference photo extraction.
    func detectPrimaryFace5Points(in cgImage: CGImage) -> [CGPoint]? {
        detectAllFaces(in: cgImage).first?.fivePoints
    }

    // MARK: - Fast Real-Time Detection (320px Downscaled + EMA Landmark Smoothing)

    private var smoothedPoints: [CGPoint]?
    private var missedFrames = 0

    func resetSmoothing() {
        smoothedPoints = nil
        missedFrames = 0
    }

    /// Ultra-fast webcam/video face detection:
    /// Runs Vision on a ~320px GPU-downscaled image (3-4x faster than 720p), maps normalized landmarks
    /// back to full-resolution top-left coordinates, and applies configurable EMA smoothing.
    func detectPrimaryFaceFast(
        in baseCI: CIImage,
        ciContext: CIContext,
        minScore: Double = 0.25,
        minSizeRatio: Double = 0.0,
        temporalSmoothing: Double = 0.35
    ) -> [CGPoint]? {
        let fullW = baseCI.extent.width
        let fullH = baseCI.extent.height
        guard fullW > 0, fullH > 0 else { return nil }

        let targetW: CGFloat = 320.0
        let scale = min(1.0, targetW / fullW)
        let smallCI = (scale < 0.99)
            ? baseCI.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            : baseCI
        guard let smallCG = ciContext.createCGImage(smallCI, from: smallCI.extent) else {
            return nil
        }

        let request = VNDetectFaceLandmarksRequest()
        let handler = VNImageRequestHandler(cgImage: smallCG, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }
        guard let results = request.results, !results.isEmpty else {
            missedFrames += 1
            if missedFrames > 4 { smoothedPoints = nil }
            return nil
        }

        let validResults = results.filter { obs in
            Double(obs.confidence) >= minScore &&
            (minSizeRatio <= 0.001 || max(Double(obs.boundingBox.width), Double(obs.boundingBox.height)) >= minSizeRatio)
        }
        guard let face = validResults.max(by: {
                  ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height)
              }),
              let lm = face.landmarks,
              let rawPts = extract5Points(from: face, landmarks: lm, imageWidth: fullW, imageHeight: fullH)
        else {
            missedFrames += 1
            if missedFrames > 4 { smoothedPoints = nil }
            return nil
        }

        missedFrames = 0
        let smooth = min(max(temporalSmoothing, 0.0), 0.90)
        if smooth > 0.01, let prev = smoothedPoints, prev.count == 5 {
            var maxDelta: CGFloat = 0
            for i in 0..<5 {
                let d = hypot(rawPts[i].x - prev[i].x, rawPts[i].y - prev[i].y)
                if d > maxDelta { maxDelta = d }
            }
            let baseAlpha = CGFloat(max(0.10, 1.0 - smooth))
            let alpha: CGFloat = (maxDelta > fullW * 0.04) ? max(baseAlpha, 0.92) : baseAlpha
            var blended: [CGPoint] = []
            blended.reserveCapacity(5)
            for i in 0..<5 {
                blended.append(CGPoint(
                    x: prev[i].x * (1.0 - alpha) + rawPts[i].x * alpha,
                    y: prev[i].y * (1.0 - alpha) + rawPts[i].y * alpha
                ))
            }
            smoothedPoints = blended
            return blended
        } else {
            smoothedPoints = rawPts
            return rawPts
        }
    }

    private func extract5Points(
        from face: VNFaceObservation,
        landmarks: VNFaceLandmarks2D,
        imageWidth: CGFloat,
        imageHeight: CGFloat
    ) -> [CGPoint]? {
        let bbox = face.boundingBox

        func toTopLeftPixel(_ normalizedInFace: CGPoint) -> CGPoint {
            let imgX = (bbox.origin.x + normalizedInFace.x * bbox.size.width) * imageWidth
            let imgYBottom = (bbox.origin.y + normalizedInFace.y * bbox.size.height) * imageHeight
            return CGPoint(x: imgX, y: imageHeight - imgYBottom)
        }

        func centroid(of region: VNFaceLandmarkRegion2D?) -> CGPoint? {
            guard let pts = region?.normalizedPoints, !pts.isEmpty else { return nil }
            var sx: CGFloat = 0
            var sy: CGFloat = 0
            for p in pts {
                sx += p.x
                sy += p.y
            }
            return toTopLeftPixel(CGPoint(x: sx / CGFloat(pts.count), y: sy / CGFloat(pts.count)))
        }

        guard let leftEye = centroid(of: landmarks.leftPupil) ?? centroid(of: landmarks.leftEye),
              let rightEye = centroid(of: landmarks.rightPupil) ?? centroid(of: landmarks.rightEye)
        else { return nil }

        let noseTip: CGPoint
        if let nosePts = landmarks.noseCrest?.normalizedPoints, let last = nosePts.last {
            noseTip = toTopLeftPixel(last)
        } else if let n = centroid(of: landmarks.nose) {
            noseTip = n
        } else {
            return nil
        }

        guard let lipPts = landmarks.outerLips?.normalizedPoints, !lipPts.isEmpty else { return nil }
        let pixelLips = lipPts.map(toTopLeftPixel)
        guard let leftMouth = pixelLips.min(by: { $0.x < $1.x }),
              let rightMouth = pixelLips.max(by: { $0.x < $1.x })
        else { return nil }

        let e1 = leftEye.x <= rightEye.x ? leftEye : rightEye
        let e2 = leftEye.x <= rightEye.x ? rightEye : leftEye
        return [e1, e2, noseTip, leftMouth, rightMouth]
    }
}
