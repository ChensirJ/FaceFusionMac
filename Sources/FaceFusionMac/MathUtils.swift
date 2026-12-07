import CoreGraphics
import Foundation

enum WarpTemplate {
    /// FaceFusion `arcface_112_v2` (used by ArcFace 112x112)
    static let arcface112v2: [CGPoint] = [
        CGPoint(x: 0.34191607, y: 0.46157411),
        CGPoint(x: 0.65653393, y: 0.45983393),
        CGPoint(x: 0.50022500, y: 0.64050536),
        CGPoint(x: 0.37097589, y: 0.82469196),
        CGPoint(x: 0.63151696, y: 0.82325089),
    ]

    /// FaceFusion `arcface_112_v1` (used by SimSwap 256x256)
    static let arcface112v1: [CGPoint] = [
        CGPoint(x: 0.35473214, y: 0.45658929),
        CGPoint(x: 0.64526786, y: 0.45658929),
        CGPoint(x: 0.50000000, y: 0.61154464),
        CGPoint(x: 0.37913393, y: 0.77687500),
        CGPoint(x: 0.62086607, y: 0.77687500),
    ]

    /// FaceFusion `arcface_128` (used by HyperSwap 1A/1B/1C & InSwapper 128)
    static let arcface128: [CGPoint] = [
        CGPoint(x: 0.36167656, y: 0.40387734),
        CGPoint(x: 0.63696719, y: 0.40235469),
        CGPoint(x: 0.50019687, y: 0.56044219),
        CGPoint(x: 0.38710391, y: 0.72160547),
        CGPoint(x: 0.61507734, y: 0.72034453),
    ]

    /// FaceFusion `mtcnn_512` (used by HiFiFace 256)
    static let mtcnn512: [CGPoint] = [
        CGPoint(x: 0.36562865, y: 0.46733799),
        CGPoint(x: 0.63305391, y: 0.46585885),
        CGPoint(x: 0.50019127, y: 0.61942959),
        CGPoint(x: 0.39032951, y: 0.77598822),
        CGPoint(x: 0.61178945, y: 0.77476328),
    ]

    /// FaceFusion `ffhq_512` (used by GFPGAN 1.4, CodeFormer, FaceParser, FRAN)
    static let ffhq512: [CGPoint] = [
        CGPoint(x: 0.37691676, y: 0.46864664),
        CGPoint(x: 0.62285697, y: 0.46912813),
        CGPoint(x: 0.50123859, y: 0.61331904),
        CGPoint(x: 0.39308822, y: 0.72541100),
        CGPoint(x: 0.61150205, y: 0.72490465),
    ]

    static func scaled(_ template: [CGPoint], size: CGFloat) -> [CGPoint] {
        template.map { CGPoint(x: $0.x * size, y: $0.y * size) }
    }
}

/// Closed-form least-squares 2D similarity transform (rotation + uniform scale + translation)
/// mapping `src` points -> `dst` points in the SAME coordinate system.
/// Matches `cv2.estimateAffinePartial2D`.
func estimateSimilarityTransform(from src: [CGPoint], to dst: [CGPoint]) -> CGAffineTransform {
    guard src.count == dst.count, src.count >= 2 else { return .identity }
    let n = Double(src.count)

    var meanSrcX = 0.0, meanSrcY = 0.0
    var meanDstX = 0.0, meanDstY = 0.0
    for i in 0..<src.count {
        meanSrcX += Double(src[i].x)
        meanSrcY += Double(src[i].y)
        meanDstX += Double(dst[i].x)
        meanDstY += Double(dst[i].y)
    }
    meanSrcX /= n; meanSrcY /= n
    meanDstX /= n; meanDstY /= n

    var denom = 0.0
    var numA = 0.0
    var numB = 0.0
    for i in 0..<src.count {
        let sx = Double(src[i].x) - meanSrcX
        let sy = Double(src[i].y) - meanSrcY
        let dx = Double(dst[i].x) - meanDstX
        let dy = Double(dst[i].y) - meanDstY
        denom += sx * sx + sy * sy
        numA += sx * dx + sy * dy
        numB += sx * dy - sy * dx
    }
    guard denom > 1e-9 else { return .identity }

    let a = numA / denom
    let b = numB / denom
    let tx = meanDstX - (a * meanSrcX - b * meanSrcY)
    let ty = meanDstY - (b * meanSrcX + a * meanSrcY)

    // CGAffineTransform applies: x' = a*x + c*y + tx, y' = b*x + d*y + ty
    // For similarity: c = -b, d = a
    return CGAffineTransform(a: a, b: b, c: -b, d: a, tx: tx, ty: ty)
}
