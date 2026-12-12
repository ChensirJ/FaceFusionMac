import CoreGraphics
import Foundation

enum AppLanguage: String, CaseIterable, Identifiable {
    case en = "en"
    case zh = "zh"
    var id: String { rawValue }
    var switchButtonLabel: String { self == .en ? "中文" : "EN" }
    func t(_ en: String, _ zh: String) -> String { self == .en ? en : zh }
}

enum WorkspaceMode: String, CaseIterable, Identifiable {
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

enum VideoProcessingMode: String, CaseIterable, Identifiable {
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

enum HeadSwapQualityPreset: String, CaseIterable, Identifiable {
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

enum VideoHeadSwapEngineMode: String, CaseIterable, Identifiable {
    case fastDriven = "Fast Driven"
    case perFrame = "Per-Frame Diffusion"
    var id: String { rawValue }

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .fastDriven: return lang.t("LivePortrait Driven (1st Frame)", "LivePortrait 驱动 (首帧换头)")
        case .perFrame: return lang.t("Per-Frame FLUX.2 (Short Clip)", "逐帧生成 (短视频精修)")
        }
    }
}

enum FaceSelectorMode: String, CaseIterable, Identifiable {
    case largest = "Largest Face"
    case all = "All Faces"
    case leftmost = "Leftmost"
    case rightmost = "Rightmost"
    var id: String { rawValue }
    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .largest: return lang.t("Largest Face", "最大人脸")
        case .all: return lang.t("All Faces", "全部人脸")
        case .leftmost: return lang.t("Leftmost", "最左人脸")
        case .rightmost: return lang.t("Rightmost", "最右人脸")
        }
    }
}

enum SwapModelFamily: Hashable {
    case hyperSwap
    case simSwap
    case hifiFace
    case ghost
    case inSwapper
}

enum SwapModelType: String, CaseIterable, Identifiable {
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

enum FaceEnhancerModel: String, CaseIterable, Identifiable {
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

enum BackgroundRemoverModel: String, CaseIterable, Identifiable {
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

enum BackgroundFillStyle: String, CaseIterable, Identifiable {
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

enum FrameColorizerModel: String, CaseIterable, Identifiable {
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

enum FrameEnhancerModel: String, CaseIterable, Identifiable {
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

/// Thread-safe snapshot of all active native processor settings.
struct PipelineConfig: Equatable {
    // 1. Face Swapper
    var swapEnabled: Bool = true
    var swapModel: SwapModelType = .hyperSwap1A
    var swapBlend: Double = 1.0          // 0.0 ... 1.0
    var colorTransferEnabled: Bool = false
    var maskBlur: Double = 0.28          // 0.05 ... 0.60
    var maskScale: Double = 1.0          // 0.75 ... 1.20
    var useFaceParserMask: Bool = false
    var faceSelector: FaceSelectorMode = .largest

    // 2. Face Enhancer
    var enhancerModel: FaceEnhancerModel = .none
    var enhancerBlend: Double = 0.8

    // 3. Background Remover
    var bgRemoverModel: BackgroundRemoverModel = .none
    var bgFillStyle: BackgroundFillStyle = .blur

    // 4. Frame Enhancer (Photo/Video recommended)
    var frameEnhancerModel: FrameEnhancerModel = .none

    // 5. Lip Syncer (Wav2Lip 96 Native CoreML - 567 FPS)
    var lipSyncEnabled: Bool = false
    var lipSyncWeight: Double = 0.5

    // 6. Frame Colorizer (DDColor)
    var colorizerEnabled: Bool = false
    var colorizerBlend: Double = 1.0

    // 7. Age Modifier (FRAN: -100 younger .. +100 older)
    var ageModifierEnabled: Bool = false
    var ageDirection: Double = 0.0

    // 8. Face Editor (LivePortrait 3D neural editing)
    var faceEditorEnabled: Bool = false
    var editSmile: Double = 0.0
    var editMouthOpen: Double = 0.0
    var editEyebrow: Double = 0.0
    var editGazeH: Double = 0.0
    var editGazeV: Double = 0.0
    var editHeadPitch: Double = 0.0
    var editHeadYaw: Double = 0.0
    var editHeadRoll: Double = 0.0

    // 9. Face Debugger Overlay
    var debuggerEnabled: Bool = false

    var hasActiveFaceEditorOffsets: Bool {
        faceEditorEnabled && (
            abs(editSmile) > 0.01 || abs(editMouthOpen) > 0.01 ||
            abs(editEyebrow) > 0.01 || abs(editGazeH) > 0.01 ||
            abs(editGazeV) > 0.01 || abs(editHeadPitch) > 0.01 ||
            abs(editHeadYaw) > 0.01 || abs(editHeadRoll) > 0.01
        )
    }

    var activeSummaryTags: [String] {
        var tags: [String] = []
        if swapEnabled { tags.append(swapModel.shortName) }
        if useFaceParserMask { tags.append("智能遮罩") }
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
}
