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

    var area: CGFloat { boundingBox.width * boundingBox.height }
    var centerX: CGFloat { boundingBox.midX }
}

/// Uses Apple's hardware-accelerated Vision framework (Apple Neural Engine)
/// to detect faces and extract bounding boxes + 5 standard alignment keypoints in top-left pixel coordinates.
final class FaceDetector {
    /// Detect all faces in **top-left pixel coordinates**, sorted by area descending.
    func detectAllFaces(in cgImage: CGImage) -> [DetectedFace] {
        let width = CGFloat(cgImage.width)
        let height = CGFloat(cgImage.height)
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
            guard let lm = face.landmarks,
                  let pts = extract5Points(from: face, landmarks: lm, imageWidth: width, imageHeight: height)
            else { continue }
            let bb = face.boundingBox
            let topLeftRect = CGRect(
                x: bb.origin.x * width,
                y: (1.0 - bb.origin.y - bb.size.height) * height,
                width: bb.size.width * width,
                height: bb.size.height * height
            )
            let contour = lm.faceContour?.pointsInImage(imageSize: CGSize(width: width, height: height))
                .map { CGPoint(x: $0.x, y: height - $0.y) } ?? []
            detected.append(DetectedFace(boundingBox: topLeftRect, fivePoints: pts, contour: contour))
        }
        return detected.sorted { $0.area > $1.area }
    }

    /// Filter detected faces according to the selected `FaceSelectorMode`.
    func detectFaces(in cgImage: CGImage, mode: FaceSelectorMode) -> [DetectedFace] {
        let all = detectAllFaces(in: cgImage)
        guard !all.isEmpty else { return [] }
        switch mode {
        case .largest:
            return [all[0]]
        case .all:
            return all
        case .leftmost:
            if let f = all.min(by: { $0.centerX < $1.centerX }) { return [f] }
            return [all[0]]
        case .rightmost:
            if let f = all.max(by: { $0.centerX < $1.centerX }) { return [f] }
            return [all[0]]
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

    /// Ultra-fast webcam face detection:
    /// Runs Vision on a ~320px GPU-downscaled image (3-4x faster than 720p), maps normalized landmarks
    /// back to full-resolution top-left coordinates, and applies EMA smoothing to remove micro-jitter.
    func detectPrimaryFaceFast(in baseCI: CIImage, ciContext: CIContext) -> [CGPoint]? {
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
        guard let results = request.results, !results.isEmpty,
              let face = results.max(by: {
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
        if let prev = smoothedPoints, prev.count == 5 {
            // Check movement magnitude (if user moved rapidly, snap immediately without lag)
            var maxDelta: CGFloat = 0
            for i in 0..<5 {
                let d = hypot(rawPts[i].x - prev[i].x, rawPts[i].y - prev[i].y)
                if d > maxDelta { maxDelta = d }
            }
            let alpha: CGFloat = (maxDelta > fullW * 0.04) ? 0.92 : 0.65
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
