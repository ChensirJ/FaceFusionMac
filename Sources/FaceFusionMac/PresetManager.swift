import Foundation

enum PresetScope: String, Codable, CaseIterable {
    case photo = "photo"
    case video = "video"

    func title(_ lang: AppLanguage) -> String {
        switch self {
        case .photo: return lang.t("Photo", "图片")
        case .video: return lang.t("Video", "视频")
        }
    }
}

/// A saved scenario preset bundling all FaceFusion pipeline, detector, masker, and output settings.
struct ScenarioPreset: Identifiable, Codable, Equatable {
    let id: String
    var nameEn: String
    var nameZh: String
    var noteEn: String
    var noteZh: String
    var scope: PresetScope
    var isBuiltIn: Bool
    var config: PipelineConfig

    init(
        id: String,
        nameEn: String,
        nameZh: String,
        noteEn: String,
        noteZh: String,
        scope: PresetScope = .photo,
        isBuiltIn: Bool,
        config: PipelineConfig
    ) {
        self.id = id
        self.nameEn = nameEn
        self.nameZh = nameZh
        self.noteEn = noteEn
        self.noteZh = noteZh
        self.scope = scope
        self.isBuiltIn = isBuiltIn
        self.config = config
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        nameEn = try c.decode(String.self, forKey: .nameEn)
        nameZh = try c.decode(String.self, forKey: .nameZh)
        noteEn = try c.decodeIfPresent(String.self, forKey: .noteEn) ?? ""
        noteZh = try c.decodeIfPresent(String.self, forKey: .noteZh) ?? ""
        scope = try c.decodeIfPresent(PresetScope.self, forKey: .scope) ?? .photo
        isBuiltIn = try c.decodeIfPresent(Bool.self, forKey: .isBuiltIn) ?? false
        config = try c.decode(PipelineConfig.self, forKey: .config)
    }

    func displayName(_ lang: AppLanguage) -> String {
        lang == .en ? nameEn : nameZh
    }

    func displayNote(_ lang: AppLanguage) -> String {
        lang == .en ? noteEn : noteZh
    }
}

/// Manages built-in Photo & Video scenario presets and user-created custom presets persisted to Application Support.
final class PresetManager {
    private let storageURL: URL

    init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        let dir = appSupport.appendingPathComponent("FaceFusionMac", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        self.storageURL = dir.appendingPathComponent("presets.json")
    }

    static var builtInPresets: [ScenarioPreset] {
        // ==================== PHOTO PRESETS ====================
        let photoStandard = PipelineConfig()

        var photoPortrait = PipelineConfig()
        photoPortrait.swapBlend = 0.96
        photoPortrait.colorTransferEnabled = true
        photoPortrait.colorTransferStrength = 0.65
        photoPortrait.maskTypes = [.oval, .region]
        photoPortrait.maskBlur = 0.34
        photoPortrait.enhancerModel = .gfpgan14
        photoPortrait.enhancerBlend = 0.65

        var photoColorize = PipelineConfig()
        photoColorize.swapEnabled = false
        photoColorize.colorizerEnabled = true
        photoColorize.colorizerBlend = 1.0

        var photoBoost = PipelineConfig()
        photoBoost.swapPixelBoost = .x512
        photoBoost.colorTransferEnabled = true
        photoBoost.colorTransferStrength = 0.65
        photoBoost.maskTypes = [.oval, .region]
        photoBoost.maskBlur = 0.32
        photoBoost.enhancerModel = .gfpgan14
        photoBoost.enhancerBlend = 0.75

        var photoOcclusion = PipelineConfig()
        photoOcclusion.colorTransferEnabled = true
        photoOcclusion.colorTransferStrength = 0.60
        photoOcclusion.maskTypes = [.oval, .box, .region]
        photoOcclusion.maskBlur = 0.26
        photoOcclusion.maskPaddingTop = 8
        photoOcclusion.maskPaddingBottom = 6
        photoOcclusion.maskRegions = FaceMaskRegion.defaultFaceRegions

        var photoGroup = PipelineConfig()
        photoGroup.faceSelectorMode = .many
        photoGroup.faceDetectorScore = 0.20
        photoGroup.minFaceSizeRatio = 0.04
        photoGroup.colorTransferEnabled = true
        photoGroup.colorTransferStrength = 0.55

        var photoLowLight = PipelineConfig()
        photoLowLight.swapBlend = 0.92
        photoLowLight.colorTransferEnabled = true
        photoLowLight.colorTransferStrength = 0.85
        photoLowLight.maskTypes = [.oval, .region]
        photoLowLight.maskBlur = 0.42
        photoLowLight.enhancerModel = .gfpgan14
        photoLowLight.enhancerBlend = 0.75

        var photoMaster = PipelineConfig()
        photoMaster.swapPixelBoost = .x512
        photoMaster.colorTransferEnabled = true
        photoMaster.colorTransferStrength = 0.70
        photoMaster.maskTypes = [.oval, .region]
        photoMaster.enhancerModel = .gfpgan14
        photoMaster.enhancerBlend = 0.85
        photoMaster.frameEnhancerModel = .realESRGANx2
        photoMaster.frameEnhancerBlend = 0.85

        // ==================== VIDEO PRESETS ====================
        let videoStandard = PipelineConfig()

        var videoTurns = PipelineConfig()
        videoTurns.colorTransferEnabled = true
        videoTurns.colorTransferStrength = 0.65
        videoTurns.maskTypes = [.oval]
        videoTurns.maskBlur = 0.34
        videoTurns.maskScale = 0.96
        videoTurns.faceDetectorScore = 0.20
        videoTurns.temporalSmoothing = 0.15

        var videoPortrait = PipelineConfig()
        videoPortrait.swapBlend = 0.96
        videoPortrait.colorTransferEnabled = true
        videoPortrait.colorTransferStrength = 0.65
        videoPortrait.maskTypes = [.oval, .region]
        videoPortrait.maskBlur = 0.34
        videoPortrait.enhancerModel = .gfpgan14
        videoPortrait.enhancerBlend = 0.65
        videoPortrait.videoCodec = .hevc
        videoPortrait.videoQuality = 90

        var videoVlogHead = PipelineConfig()
        videoVlogHead.videoProcessingMode = .headSwap
        videoVlogHead.videoHeadSwapEngineMode = .fastDriven
        videoVlogHead.headSwapQualityPreset = .balanced
        videoVlogHead.headSwapAutoReanchorOnCut = true
        videoVlogHead.headSwapSceneCutThreshold = 0.14
        videoVlogHead.colorTransferEnabled = true
        videoVlogHead.colorTransferStrength = 0.60
        videoVlogHead.maskTypes = [.oval, .region]

        var videoOcclusion = PipelineConfig()
        videoOcclusion.colorTransferEnabled = true
        videoOcclusion.colorTransferStrength = 0.60
        videoOcclusion.maskTypes = [.oval, .box, .region]
        videoOcclusion.maskBlur = 0.26
        videoOcclusion.maskPaddingTop = 8
        videoOcclusion.maskPaddingBottom = 6
        videoOcclusion.maskRegions = FaceMaskRegion.defaultFaceRegions

        var videoMultiPerson = PipelineConfig()
        videoMultiPerson.faceSelectorMode = .many
        videoMultiPerson.faceDetectorScore = 0.20
        videoMultiPerson.minFaceSizeRatio = 0.04
        videoMultiPerson.colorTransferEnabled = true
        videoMultiPerson.colorTransferStrength = 0.55

        var videoLowLight = PipelineConfig()
        videoLowLight.swapBlend = 0.92
        videoLowLight.colorTransferEnabled = true
        videoLowLight.colorTransferStrength = 0.85
        videoLowLight.maskTypes = [.oval, .region]
        videoLowLight.maskBlur = 0.42
        videoLowLight.enhancerModel = .gfpgan14
        videoLowLight.enhancerBlend = 0.75
        videoLowLight.temporalSmoothing = 0.50

        var videoFast = PipelineConfig()
        videoFast.swapPixelBoost = .x256
        videoFast.colorTransferEnabled = false
        videoFast.videoCodec = .h264
        videoFast.videoQuality = 75
        videoFast.outputResolutionLimit = .p720

        var videoColorize = PipelineConfig()
        videoColorize.swapEnabled = false
        videoColorize.colorizerEnabled = true
        videoColorize.colorizerBlend = 1.0

        return [
            // Photo Presets
            ScenarioPreset(
                id: "builtin.photo.standard",
                nameEn: "Standard Balanced",
                nameZh: "默认均衡",
                noteEn: "Fast single-face photo swap with clean feathering.",
                noteZh: "通用单人图片换脸，速度与画质均衡。",
                scope: .photo,
                isBuiltIn: true,
                config: photoStandard
            ),
            ScenarioPreset(
                id: "builtin.photo.portrait",
                nameEn: "Natural Close-up Portrait",
                nameZh: "自然特写精修",
                noteEn: "Skin tone match + FaceParser occlusion mask + GFPGAN 65%.",
                noteZh: "肤色匹配 + 语义防遮罩 + GFPGAN 65% 细节修复。",
                scope: .photo,
                isBuiltIn: true,
                config: photoPortrait
            ),
            ScenarioPreset(
                id: "builtin.photo.colorize",
                nameEn: "Old Photo Colorizer",
                nameZh: "老照片智能上色",
                noteEn: "Native CoreML DeOldify colorization with sharp luminance preservation (no reference face needed).",
                noteZh: "原生 CoreML DeOldify 黑白/泛黄老照片一键上色（无需参考人脸，保留高清细节）。",
                scope: .photo,
                isBuiltIn: true,
                config: photoColorize
            ),
            ScenarioPreset(
                id: "builtin.photo.boost",
                nameEn: "HD 512 Pixel Boost",
                nameZh: "高清 512 像素增强",
                noteEn: "2× Pixel Boost + FaceParser + GFPGAN 75% for sharp close-ups.",
                noteZh: "2× 像素反洗牌增强 + 语义遮罩 + GFPGAN 75%。",
                scope: .photo,
                isBuiltIn: true,
                config: photoBoost
            ),
            ScenarioPreset(
                id: "builtin.photo.occlusion",
                nameEn: "Glasses & Bangs Safe",
                nameZh: "眼镜 / 刘海防遮挡",
                noteEn: "Excludes glasses & hair via FaceParser with top/bottom padding.",
                noteZh: "语义遮罩保留原眼镜与刘海，配合上下边距裁剪。",
                scope: .photo,
                isBuiltIn: true,
                config: photoOcclusion
            ),
            ScenarioPreset(
                id: "builtin.photo.group",
                nameEn: "Group Photo (All Faces)",
                nameZh: "多人合影",
                noteEn: "Swaps all faces above 4% frame size with balanced color transfer.",
                noteZh: "替换合照全部人脸，自动过滤远景极小人脸。",
                scope: .photo,
                isBuiltIn: true,
                config: photoGroup
            ),
            ScenarioPreset(
                id: "builtin.photo.lowlight",
                nameEn: "Low-Light Portrait",
                nameZh: "暗光人像",
                noteEn: "Strong Reinhard lighting transfer (85%) + soft feathering + GFPGAN.",
                noteZh: "强力光影肤色迁移 (85%) + 柔和羽化 + GFPGAN。",
                scope: .photo,
                isBuiltIn: true,
                config: photoLowLight
            ),
            ScenarioPreset(
                id: "builtin.photo.master",
                nameEn: "Cinema 2× Super-Res",
                nameZh: "影视高清 2× 超分",
                noteEn: "512 Pixel Boost + GFPGAN + RealESRGAN 2× full-frame super-res.",
                noteZh: "512 像素增强 + GFPGAN + RealESRGAN 2× 全图超分。",
                scope: .photo,
                isBuiltIn: true,
                config: photoMaster
            ),

            // Video Presets
            ScenarioPreset(
                id: "builtin.video.standard",
                nameEn: "Standard Balanced",
                nameZh: "默认均衡",
                noteEn: "Fast single-face video swap with clean feathering.",
                noteZh: "通用单人视频换脸，速度与画质均衡。",
                scope: .video,
                isBuiltIn: true,
                config: videoStandard
            ),
            ScenarioPreset(
                id: "builtin.video.turns",
                nameEn: "Fast Cuts & Head Turns",
                nameZh: "转场 / 频繁转头",
                noteEn: "Low detection threshold for side profiles + instant snap + lighting match.",
                noteZh: "低阈值保侧脸不断帧 + 低延迟跟手防抖 + 切镜肤色光影匹配。",
                scope: .video,
                isBuiltIn: true,
                config: videoTurns
            ),
            ScenarioPreset(
                id: "builtin.video.portrait",
                nameEn: "HD Talking-Head",
                nameZh: "高清口播特写",
                noteEn: "FaceParser + GFPGAN 65% + HEVC Q90 for crisp talking-head videos.",
                noteZh: "语义遮罩 + GFPGAN 65% + HEVC 高码率，适合口播特写。",
                scope: .video,
                isBuiltIn: true,
                config: videoPortrait
            ),
            ScenarioPreset(
                id: "builtin.video.vloghead",
                nameEn: "Multi-Cut Vlog Head Swap",
                nameZh: "多转场 Vlog 视频换头",
                noteEn: "LivePortrait driven head swap with automatic FLUX.2 re-anchor on every scene cut.",
                noteZh: "自动检测切镜/转场/景别变化并重建换头锚点，保留原视频动态背景。",
                scope: .video,
                isBuiltIn: true,
                config: videoVlogHead
            ),
            ScenarioPreset(
                id: "builtin.video.occlusion",
                nameEn: "Glasses & Bangs Safe",
                nameZh: "眼镜 / 刘海防遮挡",
                noteEn: "Excludes glasses & hair via FaceParser with top/bottom padding.",
                noteZh: "语义遮罩保留原眼镜与刘海，减少视频眼镜闪烁。",
                scope: .video,
                isBuiltIn: true,
                config: videoOcclusion
            ),
            ScenarioPreset(
                id: "builtin.video.multiperson",
                nameEn: "Multi-Person Video",
                nameZh: "多人同框视频",
                noteEn: "Swaps all faces above 4% frame size with balanced color transfer.",
                noteZh: "全部人脸模式，自动过滤远景极小人脸并平衡肤色。",
                scope: .video,
                isBuiltIn: true,
                config: videoMultiPerson
            ),
            ScenarioPreset(
                id: "builtin.video.lowlight",
                nameEn: "Low-Light / Complex Lighting",
                nameZh: "暗光 / 复杂光影",
                noteEn: "Strong Reinhard lighting transfer (85%), soft feathering & smoothing.",
                noteZh: "强力光影肤色迁移 (85%) + 柔和羽化 + 加强防抖。",
                scope: .video,
                isBuiltIn: true,
                config: videoLowLight
            ),
            ScenarioPreset(
                id: "builtin.video.fast",
                nameEn: "Fast Long Video (720p)",
                nameZh: "长视频极速处理 (720p)",
                noteEn: "Zero-copy GPU fast path, H.264, 720p cap for rapid rendering.",
                noteZh: "零拷贝 GPU 极速路径，限制 720p 快速导出长视频。",
                scope: .video,
                isBuiltIn: true,
                config: videoFast
            ),
            ScenarioPreset(
                id: "builtin.video.colorize",
                nameEn: "Old Video Colorizer",
                nameZh: "老视频智能上色",
                noteEn: "Native CoreML DeOldify frame-by-frame video colorization (no reference face needed).",
                noteZh: "原生 CoreML DeOldify 黑白老视频逐帧一键上色（无需参考人脸）。",
                scope: .video,
                isBuiltIn: true,
                config: videoColorize
            )
        ]
    }

    func loadUserPresets() -> [ScenarioPreset] {
        guard let data = try? Data(contentsOf: storageURL),
              let decoded = try? JSONDecoder().decode([ScenarioPreset].self, from: data) else {
            return []
        }
        return decoded
    }

    func saveUserPresets(_ presets: [ScenarioPreset]) {
        let userOnly = presets.filter { !$0.isBuiltIn }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(userOnly) {
            try? data.write(to: storageURL, options: .atomic)
        }
    }

    func exportPreset(_ preset: ScenarioPreset, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(preset)
        try data.write(to: url, options: .atomic)
    }

    func importPreset(from url: URL, fallbackScope: PresetScope) throws -> ScenarioPreset {
        let data = try Data(contentsOf: url)
        let decoded = try JSONDecoder().decode(ScenarioPreset.self, from: data)
        return ScenarioPreset(
            id: "user.\(UUID().uuidString)",
            nameEn: decoded.nameEn,
            nameZh: decoded.nameZh,
            noteEn: decoded.noteEn,
            noteZh: decoded.noteZh,
            scope: decoded.scope,
            isBuiltIn: false,
            config: decoded.config
        )
    }
}
