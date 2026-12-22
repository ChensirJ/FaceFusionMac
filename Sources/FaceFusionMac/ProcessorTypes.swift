import AVFoundation
import CoreGraphics
import Foundation

enum AppLanguage: String, CaseIterable, Identifiable, Codable {
    case en = "en"
    case zh = "zh"
    var id: String { rawValue }
    var switchButtonLabel: String { self == .en ? "中文" : "EN" }
    func t(_ en: String, _ zh: String) -> String { self == .en ? en : zh }
}

enum WorkspaceMode: String, CaseIterable, Identifiable, Codable {
    case photo = "Photo Studio"
    case video = "Video Studio"
    var id: String { rawValue }
    var icon: String {
        switch self {
        case .photo: return "photo.fill"
        case .video: return "film.fill"
        }
    }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .photo: return lang.t("Photo Studio", "图片工坊")
        case .video: return lang.t("Video Studio", "视频工坊")
        }
    }
}

enum VideoProcessingMode: String, CaseIterable, Identifiable, Codable {
    case faceSwap = "Face Swap"
    case headSwap = "Head Swap"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .faceSwap: return lang.t("Face Swap", "视频换脸")
        case .headSwap: return lang.t("Head Swap", "视频换头")
        }
    }
}

enum HeadSwapQualityPreset: String, CaseIterable, Identifiable, Codable {
    case fast = "Fast (448px · 4 Steps)"
    case balanced = "Balanced (512px · 4 Steps)"
    case quality = "HD (608px · 6 Steps)"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .fast: return lang.t("Fast (448px · 4s)", "极速 (448px · 4步)")
        case .balanced: return lang.t("Balanced (512px · 4s)", "均衡 (512px · 4步)")
        case .quality: return lang.t("HD (608px · 6s)", "高清 (608px · 6步)")
        }
    }

    var maxEdge: Double {
        switch self {
        case .fast: return 448.0
        case .balanced: return 512.0
        case .quality: return 608.0
        }
    }

    var steps: Int {
        switch self {
        case .fast: return 4
        case .balanced: return 4
        case .quality: return 6
        }
    }
}

enum VideoHeadSwapEngineMode: String, CaseIterable, Identifiable, Codable {
    case fastDriven = "Fast Driven"
    case perFrame = "Per-Frame Diffusion"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .fastDriven: return lang.t("LivePortrait Driven (Auto Scene Cut)", "LivePortrait 驱动 (转场自动重锚)")
        case .perFrame: return lang.t("Per-Frame FLUX.2 (Short Clip)", "逐帧生成 (短视频精修)")
        }
    }
}

enum VideoExportCodec: String, CaseIterable, Identifiable, Codable {
    case h264 = "H.264 (Fast & Compatible)"
    case hevc = "HEVC / H.265 (High Efficiency)"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .h264: return lang.t("H.264 (Fast & Compatible)", "H.264 (极速兼容)")
        case .hevc: return lang.t("HEVC / H.265 (High Efficiency)", "HEVC / H.265 (小体积高画质)")
        }
    }
    var avCodec: AVVideoCodecType {
        switch self {
        case .h264: return .h264
        case .hevc: return .hevc
        }
    }
}

enum OutputResolutionLimit: String, CaseIterable, Identifiable, Codable {
    case original = "original"
    case p1080 = "1080p"
    case p720 = "720p"
    case p480 = "480p"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .original: return lang.t("Original (100%)", "保持原分辨率")
        case .p1080: return lang.t("1080p Max", "限制 1080p")
        case .p720: return lang.t("720p Max", "限制 720p")
        case .p480: return lang.t("480p Fast", "480p 极速预览")
        }
    }

    var maxLongEdge: Int? {
        switch self {
        case .original: return nil
        case .p1080: return 1920
        case .p720: return 1280
        case .p480: return 854
        }
    }
}

enum PhotoExportFormat: String, CaseIterable, Identifiable, Codable {
    case png = "png"
    case jpeg = "jpeg"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .png: return lang.t("PNG (Lossless)", "PNG (无损)")
        case .jpeg: return lang.t("JPEG (Compact)", "JPEG (高压缩)")
        }
    }
}

// MARK: - FaceFusion Face Selector & Detector

enum FaceSelectorMode: String, CaseIterable, Identifiable, Codable {
    case one = "one"
    case many = "many"
    case reference = "reference"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .one: return lang.t("One (Ordered)", "单人 (按排序)")
        case .many: return lang.t("Many (All Faces)", "全部人脸")
        case .reference: return lang.t("Reference Match", "指定目标人脸")
        }
    }
}

enum FaceSelectorOrder: String, CaseIterable, Identifiable, Codable {
    case largeSmall = "large-small"
    case smallLarge = "small-large"
    case leftRight = "left-right"
    case rightLeft = "right-left"
    case topBottom = "top-bottom"
    case bottomTop = "bottom-top"
    case bestWorst = "best-worst"
    case worstBest = "worst-best"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .largeSmall: return lang.t("Large → Small", "从大到小")
        case .smallLarge: return lang.t("Small → Large", "从小到大")
        case .leftRight: return lang.t("Left → Right", "从左到右")
        case .rightLeft: return lang.t("Right → Left", "从右到左")
        case .topBottom: return lang.t("Top → Bottom", "从上到下")
        case .bottomTop: return lang.t("Bottom → Top", "从下到上")
        case .bestWorst: return lang.t("Best → Worst Score", "置信度高→低")
        case .worstBest: return lang.t("Worst → Best Score", "置信度低→高")
        }
    }
}

// MARK: - FaceFusion Face Swapper Pixel Boost

enum SwapPixelBoost: String, CaseIterable, Identifiable, Codable {
    case x256 = "256x256"
    case x512 = "512x512"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .x256: return lang.t("256×256 (1× Fast)", "256×256 (标准极速)")
        case .x512: return lang.t("512×512 (2× Pixel Boost)", "512×512 (2× 像素增强)")
        }
    }

    var factor: Int {
        switch self {
        case .x256: return 1
        case .x512: return 2
        }
    }
}

// MARK: - FaceFusion Face Masker Types & BiSeNet Regions

enum FaceMaskType: String, CaseIterable, Identifiable, Codable, Hashable {
    case oval = "oval"
    case box = "box"
    case region = "region"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .oval: return lang.t("Oval", "椭圆")
        case .box: return lang.t("Box", "矩形")
        case .region: return lang.t("Region (FaceParser)", "语义区域")
        }
    }
}

enum FaceMaskRegion: String, CaseIterable, Identifiable, Codable, Hashable {
    case skin = "skin"
    case leftEyebrow = "left-eyebrow"
    case rightEyebrow = "right-eyebrow"
    case leftEye = "left-eye"
    case rightEye = "right-eye"
    case glasses = "glasses"
    case nose = "nose"
    case mouth = "mouth"
    case upperLip = "upper-lip"
    case lowerLip = "lower-lip"
    case neck = "neck"
    case hair = "hair"
    var id: String { rawValue }

    /// BiSeNet 19-class index
    var classIndex: Int {
        switch self {
        case .skin: return 1
        case .leftEyebrow: return 2
        case .rightEyebrow: return 3
        case .leftEye: return 4
        case .rightEye: return 5
        case .glasses: return 6
        case .nose: return 10
        case .mouth: return 11
        case .upperLip: return 12
        case .lowerLip: return 13
        case .neck: return 14
        case .hair: return 17
        }
    }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .skin: return lang.t("Skin", "皮肤")
        case .leftEyebrow: return lang.t("L-Brow", "左眉")
        case .rightEyebrow: return lang.t("R-Brow", "右眉")
        case .leftEye: return lang.t("L-Eye", "左眼")
        case .rightEye: return lang.t("R-Eye", "右眼")
        case .glasses: return lang.t("Glasses", "眼镜")
        case .nose: return lang.t("Nose", "鼻子")
        case .mouth: return lang.t("Mouth", "口腔")
        case .upperLip: return lang.t("Upper Lip", "上唇")
        case .lowerLip: return lang.t("Lower Lip", "下唇")
        case .neck: return lang.t("Neck", "颈部")
        case .hair: return lang.t("Hair", "头发")
        }
    }

    static let defaultFaceRegions: Set<FaceMaskRegion> = [
        .skin, .leftEyebrow, .rightEyebrow, .leftEye, .rightEye,
        .nose, .mouth, .upperLip, .lowerLip
    ]
}

// MARK: - FaceFusion Face Debugger Items

enum FaceDebuggerItem: String, CaseIterable, Identifiable, Codable, Hashable {
    case boundingBox = "bounding-box"
    case landmarks5 = "face-landmark-5"
    case contour = "face-contour"
    case faceMask = "face-mask"
    case faceScore = "face-score"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .boundingBox: return lang.t("Bounding Box", "人脸框")
        case .landmarks5: return lang.t("5-Pt Landmarks", "5点关键点")
        case .contour: return lang.t("Face Contour", "脸部轮廓")
        case .faceMask: return lang.t("Face Mask", "遮罩范围")
        case .faceScore: return lang.t("Score & Index", "置信度/序号")
        }
    }

    static let defaultItems: Set<FaceDebuggerItem> = [.boundingBox, .landmarks5, .faceScore]
}

// MARK: - Models

enum SwapModelFamily: Hashable {
    case hyperSwap
    case simSwap
    case hifiFace
    case ghost
    case inSwapper
}

enum SwapModelType: String, CaseIterable, Identifiable, Codable {
    case hyperSwap1A = "HyperSwap 1A 256 (旗舰画质)"
    case hyperSwap1B = "HyperSwap 1B 256 (均衡旗舰)"
    case hyperSwap1C = "HyperSwap 1C 256 (柔和细节)"
    case hifiFace256 = "HiFiFace 256 (高保真极速)"
    case simSwap256 = "SimSwap 256 (极致流畅)"
    case ghost1 = "Ghost 1 256 (电影质感)"
    case ghost2 = "Ghost 2 256 (高相似度)"
    case ghost3 = "Ghost 3 256 (锐利还原)"
    case inSwapper128 = "InSwapper 128 (Classic)"

    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .hyperSwap1A: return lang.t("HyperSwap 1A 256 (Flagship)", "HyperSwap 1A 256 (旗舰画质)")
        case .hyperSwap1B: return lang.t("HyperSwap 1B 256 (Balanced)", "HyperSwap 1B 256 (均衡旗舰)")
        case .hyperSwap1C: return lang.t("HyperSwap 1C 256 (Soft Detail)", "HyperSwap 1C 256 (柔和细节)")
        case .hifiFace256: return lang.t("HiFiFace 256 (Fast Fidelity)", "HiFiFace 256 (高保真极速)")
        case .simSwap256: return lang.t("SimSwap 256 (Ultra Smooth)", "SimSwap 256 (极致流畅)")
        case .ghost1: return lang.t("Ghost 1 256 (Cinematic)", "Ghost 1 256 (电影质感)")
        case .ghost2: return lang.t("Ghost 2 256 (High Likeness)", "Ghost 2 256 (高相似度)")
        case .ghost3: return lang.t("Ghost 3 256 (Sharp Restore)", "Ghost 3 256 (锐利还原)")
        case .inSwapper128: return lang.t("InSwapper 128 (Classic)", "InSwapper 128 (经典换脸)")
        }
    }

    var shortName: String {
        switch self {
        case .hyperSwap1A: return "HyperSwap 1A"
        case .hyperSwap1B: return "HyperSwap 1B"
        case .hyperSwap1C: return "HyperSwap 1C"
        case .hifiFace256: return "HiFiFace 256"
        case .simSwap256: return "SimSwap 256"
        case .ghost1: return "Ghost 1"
        case .ghost2: return "Ghost 2"
        case .ghost3: return "Ghost 3"
        case .inSwapper128: return "InSwapper 128"
        }
    }

    var packageName: String {
        switch self {
        case .hyperSwap1A: return "HyperSwap1A256"
        case .hyperSwap1B: return "HyperSwap1B256"
        case .hyperSwap1C: return "HyperSwap1C256"
        case .hifiFace256: return "HiFiFace256"
        case .simSwap256: return "SimSwap256"
        case .ghost1: return "Ghost1_256"
        case .ghost2: return "Ghost2_256"
        case .ghost3: return "Ghost3_256"
        case .inSwapper128: return "InSwapper128"
        }
    }

    var family: SwapModelFamily {
        switch self {
        case .hyperSwap1A, .hyperSwap1B, .hyperSwap1C: return .hyperSwap
        case .simSwap256: return .simSwap
        case .hifiFace256: return .hifiFace
        case .ghost1, .ghost2, .ghost3: return .ghost
        case .inSwapper128: return .inSwapper
        }
    }

    var inputSize: Int {
        switch self {
        case .inSwapper128: return 128
        default: return 256
        }
    }

    var warpTemplate: [CGPoint] {
        switch self {
        case .hyperSwap1A, .hyperSwap1B, .hyperSwap1C, .inSwapper128:
            return WarpTemplate.arcface128
        case .simSwap256, .ghost1, .ghost2, .ghost3:
            return WarpTemplate.arcface112v1
        case .hifiFace256:
            return WarpTemplate.mtcnn512
        }
    }

    var inputMean: (Float, Float, Float) {
        switch self {
        case .simSwap256: return (0.485, 0.456, 0.406)
        case .inSwapper128: return (0.0, 0.0, 0.0)
        default: return (0.5, 0.5, 0.5)
        }
    }

    var inputStd: (Float, Float, Float) {
        switch self {
        case .simSwap256: return (0.229, 0.224, 0.225)
        case .inSwapper128: return (1.0, 1.0, 1.0)
        default: return (0.5, 0.5, 0.5)
        }
    }

    var denormOutput: Bool {
        switch self {
        case .hyperSwap1A, .hyperSwap1B, .hyperSwap1C, .hifiFace256, .ghost1, .ghost2, .ghost3:
            return true
        case .simSwap256, .inSwapper128:
            return false
        }
    }
}

enum FaceEnhancerModel: String, CaseIterable, Identifiable, Codable {
    case none = "Off"
    case gfpgan14 = "GFPGAN 1.4 (512 HD Restore)"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .none: return lang.t("Off", "关闭")
        case .gfpgan14: return lang.t("GFPGAN 1.4 (512 HD Restore)", "GFPGAN 1.4 (512 高清修复)")
        }
    }

    var packageName: String? {
        switch self {
        case .none: return nil
        case .gfpgan14: return "GFPGAN14"
        }
    }
}

enum BackgroundRemoverModel: String, CaseIterable, Identifiable, Codable {
    case none = "Off"
    case modnet = "MODNet 512 (Real-time Portrait)"
    case rmbg14 = "RMBG 1.4 (High Precision)"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .none: return lang.t("Off", "关闭")
        case .modnet: return lang.t("MODNet 512 (Real-time Portrait)", "MODNet 512 (实时人像)")
        case .rmbg14: return lang.t("RMBG 1.4 (High Precision)", "RMBG 1.4 (高精度抠图)")
        }
    }

    var packageName: String? {
        switch self {
        case .none: return nil
        case .modnet: return "MODNet"
        case .rmbg14: return "RMBG14"
        }
    }

    var inputSize: Int {
        switch self {
        case .modnet: return 512
        case .rmbg14: return 1024
        case .none: return 512
        }
    }
}

enum BackgroundFillStyle: String, CaseIterable, Identifiable, Codable {
    case blur = "Blur Background"
    case greenScreen = "Green Screen"
    case solidDark = "Solid Black"
    case solidWhite = "Solid White"
    case transparent = "Transparent (PNG)"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .blur: return lang.t("Blur Background", "背景虚化")
        case .greenScreen: return lang.t("Green Screen", "绿幕抠像")
        case .solidDark: return lang.t("Solid Black", "纯黑背景")
        case .solidWhite: return lang.t("Solid White", "纯白背景")
        case .transparent: return lang.t("Transparent (PNG)", "透明背景 (PNG)")
        }
    }
}

enum FrameColorizerModel: String, CaseIterable, Identifiable, Codable {
    case none = "Off"
    case deOldify = "DeOldify"
    var id: String { rawValue }

    var packageName: String? {
        switch self {
        case .none: return nil
        case .deOldify: return "DeOldify"
        }
    }
}

enum FrameEnhancerModel: String, CaseIterable, Identifiable, Codable {
    case none = "Off"
    case realESRGANx2 = "RealESRGAN 2× (Super-Res)"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .none: return lang.t("Off", "关闭")
        case .realESRGANx2: return lang.t("RealESRGAN 2× (Super-Res)", "RealESRGAN 2× (全画面超分)")
        }
    }

    var packageName: String? {
        switch self {
        case .none: return nil
        case .realESRGANx2: return "RealESRGANx2"
        }
    }
}

/// Thread-safe, Codable snapshot of all FaceFusion native processor, detector, masker, and output settings.
struct PipelineConfig: Equatable, Codable {
    // 1. Face Swapper
    var swapEnabled: Bool = true
    var swapModel: SwapModelType = .hyperSwap1A
    var swapPixelBoost: SwapPixelBoost = .x256
    var swapBlend: Double = 1.0                // 0.0 ... 1.0
    var colorTransferEnabled: Bool = false
    var colorTransferStrength: Double = 0.65   // 0.1 ... 1.0

    // 2. Face Masker (FaceFusion face_masker)
    var maskTypes: Set<FaceMaskType> = [.oval]
    var maskBlur: Double = 0.28                // 0.0 ... 1.0
    var maskScale: Double = 1.0                // 0.75 ... 1.25
    var maskPaddingTop: Int = 0                // 0 ... 100 (%)
    var maskPaddingRight: Int = 0              // 0 ... 100 (%)
    var maskPaddingBottom: Int = 0             // 0 ... 100 (%)
    var maskPaddingLeft: Int = 0               // 0 ... 100 (%)
    var maskRegions: Set<FaceMaskRegion> = FaceMaskRegion.defaultFaceRegions

    // 3. Face Detector & Face Selector (FaceFusion face_detector & face_selector)
    var faceDetectorScore: Double = 0.25       // 0.05 ... 0.95
    var minFaceSizeRatio: Double = 0.0         // 0.0 ... 0.30
    var faceSelectorMode: FaceSelectorMode = .one
    var faceSelectorOrder: FaceSelectorOrder = .largeSmall
    var faceSelectorIndex: Int = 0             // 0 ... 7
    var referenceFaceDistance: Double = 0.60   // 0.10 ... 1.50
    var temporalSmoothing: Double = 0.35       // 0.0 ... 0.90

    // 4. Face Enhancer
    var enhancerModel: FaceEnhancerModel = .none
    var enhancerBlend: Double = 0.8

    // 5. Background Remover
    var bgRemoverModel: BackgroundRemoverModel = .none
    var bgFillStyle: BackgroundFillStyle = .blur

    // 6. Frame Enhancer (Photo/Video recommended)
    var frameEnhancerModel: FrameEnhancerModel = .none
    var frameEnhancerBlend: Double = 1.0       // 0.1 ... 1.0

    // 7. Lip Syncer (Wav2Lip 96 Native CoreML - 567 FPS)
    var lipSyncEnabled: Bool = false
    var lipSyncWeight: Double = 0.5

    // 8. Frame Colorizer (DDColor)
    var colorizerEnabled: Bool = false
    var colorizerBlend: Double = 1.0

    // 9. Age Modifier (FRAN: -100 younger .. +100 older)
    var ageModifierEnabled: Bool = false
    var ageDirection: Double = 0.0

    // 10. Face Editor (LivePortrait 3D neural editing)
    var faceEditorEnabled: Bool = false
    var editSmile: Double = 0.0
    var editMouthOpen: Double = 0.0
    var editEyebrow: Double = 0.0
    var editGazeH: Double = 0.0
    var editGazeV: Double = 0.0
    var editHeadPitch: Double = 0.0
    var editHeadYaw: Double = 0.0
    var editHeadRoll: Double = 0.0

    // 11. Face Debugger Overlay
    var debuggerEnabled: Bool = false
    var debuggerItems: Set<FaceDebuggerItem> = FaceDebuggerItem.defaultItems

    // 12. Output Creation & Video Trim (FaceFusion output_creation & trim_frame)
    var videoCodec: VideoExportCodec = .h264
    var videoQuality: Int = 80                 // 10 ... 100
    var outputResolutionLimit: OutputResolutionLimit = .original
    var keepAudio: Bool = true
    var trimEnabled: Bool = false
    var trimStartSec: Double = 0.0
    var trimEndSec: Double = 0.0               // 0 = full duration
    var photoExportFormat: PhotoExportFormat = .png
    var photoExportQuality: Int = 94           // 50 ... 100

    // 13. Video & Photo Head Swap Settings (persisted in presets too)
    var videoProcessingMode: VideoProcessingMode = .faceSwap
    var videoHeadSwapEngineMode: VideoHeadSwapEngineMode = .fastDriven
    var headSwapQualityPreset: HeadSwapQualityPreset = .balanced
    var videoHeadTemporalSmoothingEnabled: Bool = true
    var videoHeadTemporalSmoothing: Double = 0.35
    var headSwapAutoReanchorOnCut: Bool = true
    var headSwapSceneCutThreshold: Double = 0.15

    var useFaceParserMask: Bool {
        get { maskTypes.contains(.region) }
        set {
            if newValue {
                maskTypes.insert(.region)
            } else {
                maskTypes.remove(.region)
            }
        }
    }

    var usesSinglePrimaryFace: Bool {
        faceSelectorMode == .one && faceSelectorOrder == .largeSmall && faceSelectorIndex == 0
    }

    var hasActiveFaceEditorOffsets: Bool {
        faceEditorEnabled && (
            abs(editSmile) > 0.01 || abs(editMouthOpen) > 0.01 ||
            abs(editEyebrow) > 0.01 || abs(editGazeH) > 0.01 ||
            abs(editGazeV) > 0.01 || abs(editHeadPitch) > 0.01 ||
            abs(editHeadYaw) > 0.01 || abs(editHeadRoll) > 0.01
        )
    }

    var hasCustomMaskPadding: Bool {
        maskPaddingTop > 0 || maskPaddingRight > 0 || maskPaddingBottom > 0 || maskPaddingLeft > 0
    }

    var activeSummaryTags: [String] {
        var tags: [String] = []
        if swapEnabled {
            tags.append(swapPixelBoost == .x512 ? "\(swapModel.shortName) 2×" : swapModel.shortName)
        }
        if useFaceParserMask { tags.append("语义遮罩") }
        if maskTypes.contains(.box) { tags.append("矩形遮罩") }
        if enhancerModel != .none { tags.append("GFPGAN") }
        if lipSyncEnabled { tags.append("口型同步") }
        if faceEditorEnabled { tags.append("表情微调") }
        if ageModifierEnabled { tags.append("年龄修改") }
        if colorizerEnabled { tags.append("智能上色") }
        if bgRemoverModel != .none { tags.append(bgRemoverModel == .modnet ? "MODNet" : "RMBG") }
        if frameEnhancerModel != .none { tags.append("2×超分") }
        if debuggerEnabled { tags.append("调试") }
        return tags
    }

    init() {}

    init(colorTransferEnabled: Bool) {
        self.colorTransferEnabled = colorTransferEnabled
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = PipelineConfig()
        swapEnabled = try c.decodeIfPresent(Bool.self, forKey: .swapEnabled) ?? d.swapEnabled
        swapModel = try c.decodeIfPresent(SwapModelType.self, forKey: .swapModel) ?? d.swapModel
        swapPixelBoost = try c.decodeIfPresent(SwapPixelBoost.self, forKey: .swapPixelBoost) ?? d.swapPixelBoost
        swapBlend = try c.decodeIfPresent(Double.self, forKey: .swapBlend) ?? d.swapBlend
        colorTransferEnabled = try c.decodeIfPresent(Bool.self, forKey: .colorTransferEnabled) ?? d.colorTransferEnabled
        colorTransferStrength = try c.decodeIfPresent(Double.self, forKey: .colorTransferStrength) ?? d.colorTransferStrength

        maskTypes = try c.decodeIfPresent(Set<FaceMaskType>.self, forKey: .maskTypes) ?? d.maskTypes
        maskBlur = try c.decodeIfPresent(Double.self, forKey: .maskBlur) ?? d.maskBlur
        maskScale = try c.decodeIfPresent(Double.self, forKey: .maskScale) ?? d.maskScale
        maskPaddingTop = try c.decodeIfPresent(Int.self, forKey: .maskPaddingTop) ?? d.maskPaddingTop
        maskPaddingRight = try c.decodeIfPresent(Int.self, forKey: .maskPaddingRight) ?? d.maskPaddingRight
        maskPaddingBottom = try c.decodeIfPresent(Int.self, forKey: .maskPaddingBottom) ?? d.maskPaddingBottom
        maskPaddingLeft = try c.decodeIfPresent(Int.self, forKey: .maskPaddingLeft) ?? d.maskPaddingLeft
        maskRegions = try c.decodeIfPresent(Set<FaceMaskRegion>.self, forKey: .maskRegions) ?? d.maskRegions

        faceDetectorScore = try c.decodeIfPresent(Double.self, forKey: .faceDetectorScore) ?? d.faceDetectorScore
        minFaceSizeRatio = try c.decodeIfPresent(Double.self, forKey: .minFaceSizeRatio) ?? d.minFaceSizeRatio
        faceSelectorMode = try c.decodeIfPresent(FaceSelectorMode.self, forKey: .faceSelectorMode) ?? d.faceSelectorMode
        faceSelectorOrder = try c.decodeIfPresent(FaceSelectorOrder.self, forKey: .faceSelectorOrder) ?? d.faceSelectorOrder
        faceSelectorIndex = try c.decodeIfPresent(Int.self, forKey: .faceSelectorIndex) ?? d.faceSelectorIndex
        referenceFaceDistance = try c.decodeIfPresent(Double.self, forKey: .referenceFaceDistance) ?? d.referenceFaceDistance
        temporalSmoothing = try c.decodeIfPresent(Double.self, forKey: .temporalSmoothing) ?? d.temporalSmoothing

        enhancerModel = try c.decodeIfPresent(FaceEnhancerModel.self, forKey: .enhancerModel) ?? d.enhancerModel
        enhancerBlend = try c.decodeIfPresent(Double.self, forKey: .enhancerBlend) ?? d.enhancerBlend

        bgRemoverModel = try c.decodeIfPresent(BackgroundRemoverModel.self, forKey: .bgRemoverModel) ?? d.bgRemoverModel
        bgFillStyle = try c.decodeIfPresent(BackgroundFillStyle.self, forKey: .bgFillStyle) ?? d.bgFillStyle

        frameEnhancerModel = try c.decodeIfPresent(FrameEnhancerModel.self, forKey: .frameEnhancerModel) ?? d.frameEnhancerModel
        frameEnhancerBlend = try c.decodeIfPresent(Double.self, forKey: .frameEnhancerBlend) ?? d.frameEnhancerBlend

        lipSyncEnabled = try c.decodeIfPresent(Bool.self, forKey: .lipSyncEnabled) ?? d.lipSyncEnabled
        lipSyncWeight = try c.decodeIfPresent(Double.self, forKey: .lipSyncWeight) ?? d.lipSyncWeight

        colorizerEnabled = try c.decodeIfPresent(Bool.self, forKey: .colorizerEnabled) ?? d.colorizerEnabled
        colorizerBlend = try c.decodeIfPresent(Double.self, forKey: .colorizerBlend) ?? d.colorizerBlend

        ageModifierEnabled = try c.decodeIfPresent(Bool.self, forKey: .ageModifierEnabled) ?? d.ageModifierEnabled
        ageDirection = try c.decodeIfPresent(Double.self, forKey: .ageDirection) ?? d.ageDirection

        faceEditorEnabled = try c.decodeIfPresent(Bool.self, forKey: .faceEditorEnabled) ?? d.faceEditorEnabled
        editSmile = try c.decodeIfPresent(Double.self, forKey: .editSmile) ?? d.editSmile
        editMouthOpen = try c.decodeIfPresent(Double.self, forKey: .editMouthOpen) ?? d.editMouthOpen
        editEyebrow = try c.decodeIfPresent(Double.self, forKey: .editEyebrow) ?? d.editEyebrow
        editGazeH = try c.decodeIfPresent(Double.self, forKey: .editGazeH) ?? d.editGazeH
        editGazeV = try c.decodeIfPresent(Double.self, forKey: .editGazeV) ?? d.editGazeV
        editHeadPitch = try c.decodeIfPresent(Double.self, forKey: .editHeadPitch) ?? d.editHeadPitch
        editHeadYaw = try c.decodeIfPresent(Double.self, forKey: .editHeadYaw) ?? d.editHeadYaw
        editHeadRoll = try c.decodeIfPresent(Double.self, forKey: .editHeadRoll) ?? d.editHeadRoll

        debuggerEnabled = try c.decodeIfPresent(Bool.self, forKey: .debuggerEnabled) ?? d.debuggerEnabled
        debuggerItems = try c.decodeIfPresent(Set<FaceDebuggerItem>.self, forKey: .debuggerItems) ?? d.debuggerItems

        videoCodec = try c.decodeIfPresent(VideoExportCodec.self, forKey: .videoCodec) ?? d.videoCodec
        videoQuality = try c.decodeIfPresent(Int.self, forKey: .videoQuality) ?? d.videoQuality
        outputResolutionLimit = try c.decodeIfPresent(OutputResolutionLimit.self, forKey: .outputResolutionLimit) ?? d.outputResolutionLimit
        keepAudio = try c.decodeIfPresent(Bool.self, forKey: .keepAudio) ?? d.keepAudio
        trimEnabled = try c.decodeIfPresent(Bool.self, forKey: .trimEnabled) ?? d.trimEnabled
        trimStartSec = try c.decodeIfPresent(Double.self, forKey: .trimStartSec) ?? d.trimStartSec
        trimEndSec = try c.decodeIfPresent(Double.self, forKey: .trimEndSec) ?? d.trimEndSec
        photoExportFormat = try c.decodeIfPresent(PhotoExportFormat.self, forKey: .photoExportFormat) ?? d.photoExportFormat
        photoExportQuality = try c.decodeIfPresent(Int.self, forKey: .photoExportQuality) ?? d.photoExportQuality

        videoProcessingMode = try c.decodeIfPresent(VideoProcessingMode.self, forKey: .videoProcessingMode) ?? d.videoProcessingMode
        videoHeadSwapEngineMode = try c.decodeIfPresent(VideoHeadSwapEngineMode.self, forKey: .videoHeadSwapEngineMode) ?? d.videoHeadSwapEngineMode
        headSwapQualityPreset = try c.decodeIfPresent(HeadSwapQualityPreset.self, forKey: .headSwapQualityPreset) ?? d.headSwapQualityPreset
        videoHeadTemporalSmoothingEnabled = try c.decodeIfPresent(Bool.self, forKey: .videoHeadTemporalSmoothingEnabled) ?? d.videoHeadTemporalSmoothingEnabled
        videoHeadTemporalSmoothing = try c.decodeIfPresent(Double.self, forKey: .videoHeadTemporalSmoothing) ?? d.videoHeadTemporalSmoothing
        headSwapAutoReanchorOnCut = try c.decodeIfPresent(Bool.self, forKey: .headSwapAutoReanchorOnCut) ?? d.headSwapAutoReanchorOnCut
        headSwapSceneCutThreshold = try c.decodeIfPresent(Double.self, forKey: .headSwapSceneCutThreshold) ?? d.headSwapSceneCutThreshold
    }
}
