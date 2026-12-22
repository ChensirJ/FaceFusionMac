import Foundation

/// A saved scenario preset bundling all FaceFusion pipeline, detector, masker, and output settings.
struct ScenarioPreset: Identifiable, Codable, Equatable {
    let id: String
    var nameEn: String
    var nameZh: String
    var noteEn: String
    var noteZh: String
    var isBuiltIn: Bool
    var config: PipelineConfig

    func displayName(_ lang: AppLanguage) -> String {
        lang == .en ? nameEn : nameZh
    }

    func displayNote(_ lang: AppLanguage) -> String {
        lang == .en ? noteEn : noteZh
    }
}

/// Manages built-in scenario presets and user-created custom presets persisted to Application Support.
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
        var standard = PipelineConfig()
        standard.swapEnabled = true
        standard.maskTypes = [.oval]
        standard.maskBlur = 0.28
        standard.colorTransferEnabled = false

        var portrait = PipelineConfig()
        portrait.swapEnabled = true
        portrait.swapBlend = 0.96
        portrait.colorTransferEnabled = true
        portrait.colorTransferStrength = 0.65
        portrait.maskTypes = [.oval, .region]
        portrait.maskBlur = 0.34
        portrait.enhancerModel = .gfpgan14
        portrait.enhancerBlend = 0.65

        var occlusion = PipelineConfig()
        occlusion.swapEnabled = true
        occlusion.colorTransferEnabled = true
        occlusion.colorTransferStrength = 0.60
        occlusion.maskTypes = [.oval, .box, .region]
        occlusion.maskBlur = 0.26
        occlusion.maskPaddingTop = 8
        occlusion.maskPaddingBottom = 6
        occlusion.maskRegions = FaceMaskRegion.defaultFaceRegions // excludes glasses & hair

        var multiPerson = PipelineConfig()
        multiPerson.swapEnabled = true
        multiPerson.faceSelectorMode = .many
        multiPerson.faceSelectorOrder = .largeSmall
        multiPerson.faceDetectorScore = 0.20
        multiPerson.minFaceSizeRatio = 0.04
        multiPerson.colorTransferEnabled = true
        multiPerson.colorTransferStrength = 0.55
        multiPerson.maskTypes = [.oval]
        multiPerson.maskBlur = 0.30

        var lowLight = PipelineConfig()
        lowLight.swapEnabled = true
        lowLight.swapBlend = 0.92
        lowLight.colorTransferEnabled = true
        lowLight.colorTransferStrength = 0.85
        lowLight.maskTypes = [.oval, .region]
        lowLight.maskBlur = 0.42
        lowLight.enhancerModel = .gfpgan14
        lowLight.enhancerBlend = 0.75
        lowLight.temporalSmoothing = 0.50

        var cinemaHD = PipelineConfig()
        cinemaHD.swapEnabled = true
        cinemaHD.swapPixelBoost = .x512
        cinemaHD.colorTransferEnabled = true
        cinemaHD.colorTransferStrength = 0.70
        cinemaHD.maskTypes = [.oval, .region]
        cinemaHD.maskBlur = 0.32
        cinemaHD.enhancerModel = .gfpgan14
        cinemaHD.enhancerBlend = 0.85
        cinemaHD.frameEnhancerModel = .realESRGANx2
        cinemaHD.frameEnhancerBlend = 0.85
        cinemaHD.videoCodec = .hevc
        cinemaHD.videoQuality = 95

        var fastBatch = PipelineConfig()
        fastBatch.swapEnabled = true
        fastBatch.swapPixelBoost = .x256
        fastBatch.colorTransferEnabled = false
        fastBatch.maskTypes = [.oval]
        fastBatch.maskBlur = 0.28
        fastBatch.enhancerModel = .none
        fastBatch.frameEnhancerModel = .none
        fastBatch.videoCodec = .h264
        fastBatch.videoQuality = 75
        fastBatch.outputResolutionLimit = .p720

        var vlogHeadSwap = PipelineConfig()
        vlogHeadSwap.videoProcessingMode = .headSwap
        vlogHeadSwap.videoHeadSwapEngineMode = .fastDriven
        vlogHeadSwap.headSwapQualityPreset = .balanced
        vlogHeadSwap.headSwapAutoReanchorOnCut = true
        vlogHeadSwap.headSwapSceneCutThreshold = 0.14
        vlogHeadSwap.colorTransferEnabled = true
        vlogHeadSwap.colorTransferStrength = 0.60
        vlogHeadSwap.maskTypes = [.oval, .region]

        return [
            ScenarioPreset(
                id: "builtin.standard",
                nameEn: "Standard Balanced",
                nameZh: "默认均衡",
                noteEn: "Fast single-face swap with clean oval feathering.",
                noteZh: "通用单人换脸，速度与画质均衡。",
                isBuiltIn: true,
                config: standard
            ),
            ScenarioPreset(
                id: "builtin.portrait",
                nameEn: "Natural Close-up Portrait",
                nameZh: "自然特写精修",
                noteEn: "Skin tone match + FaceParser occlusion mask + GFPGAN 65%.",
                noteZh: "肤色匹配 + 语义防遮罩 + GFPGAN 65% 细节修复。",
                isBuiltIn: true,
                config: portrait
            ),
            ScenarioPreset(
                id: "builtin.occlusion",
                nameEn: "Glasses & Bangs Safe",
                nameZh: "眼镜 / 刘海防遮挡",
                noteEn: "Excludes glasses & hair via FaceParser with top/bottom box padding.",
                noteZh: "通过语义遮罩保留原眼镜与刘海，配合上下边距裁剪。",
                isBuiltIn: true,
                config: occlusion
            ),
            ScenarioPreset(
                id: "builtin.multiperson",
                nameEn: "Multi-Person / Group Video",
                nameZh: "多人同框场景",
                noteEn: "Swaps all faces above 4% frame size with balanced color transfer.",
                noteZh: "全部人脸模式，自动过滤远景极小人脸并平衡肤色。",
                isBuiltIn: true,
                config: multiPerson
            ),
            ScenarioPreset(
                id: "builtin.lowlight",
                nameEn: "Low-Light / Complex Lighting",
                nameZh: "暗光 / 复杂光影",
                noteEn: "Strong Reinhard lighting transfer (85%), soft feathering & temporal smoothing.",
                noteZh: "强力光影肤色迁移 (85%) + 柔和羽化 + 防抖平滑。",
                isBuiltIn: true,
                config: lowLight
            ),
            ScenarioPreset(
                id: "builtin.cinema",
                nameEn: "Cinema HD Master (2× Boost)",
                nameZh: "影视高清精修 (2×增强)",
                noteEn: "512px Pixel Boost + GFPGAN + RealESRGAN 2× + HEVC Q95.",
                noteZh: "512 像素增强 + GFPGAN + 2×超分 + HEVC 高码率。",
                isBuiltIn: true,
                config: cinemaHD
            ),
            ScenarioPreset(
                id: "builtin.fast",
                nameEn: "Fast Long Video (720p)",
                nameZh: "长视频极速处理 (720p)",
                noteEn: "Zero-copy GPU fast path, H.264, 720p cap for rapid rendering.",
                noteZh: "零拷贝 GPU 极速路径，限制 720p 快速导出长视频。",
                isBuiltIn: true,
                config: fastBatch
            ),
            ScenarioPreset(
                id: "builtin.vloghead",
                nameEn: "Multi-Cut Vlog Head Swap",
                nameZh: "多转场 Vlog 视频换头",
                noteEn: "LivePortrait driven head swap with automatic FLUX.2 re-anchor on every scene cut.",
                noteZh: "自动检测切镜/转场/景别变化并重建换头锚点，同时保留原视频动态背景。",
                isBuiltIn: true,
                config: vlogHeadSwap
            )
        ]
    }

    func loadUserPresets() -> [ScenarioPreset] {
        guard let data = try? Data(contentsOf: storageURL),
              let decoded = try? JSONDecoder().decode([ScenarioPreset].self, from: data) else {
            var vlogHeadSwap = PipelineConfig()
        vlogHeadSwap.videoProcessingMode = .headSwap
        vlogHeadSwap.videoHeadSwapEngineMode = .fastDriven
        vlogHeadSwap.headSwapQualityPreset = .balanced
        vlogHeadSwap.headSwapAutoReanchorOnCut = true
        vlogHeadSwap.headSwapSceneCutThreshold = 0.14
        vlogHeadSwap.colorTransferEnabled = true
        vlogHeadSwap.colorTransferStrength = 0.60
        vlogHeadSwap.maskTypes = [.oval, .region]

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

    func importPreset(from url: URL) throws -> ScenarioPreset {
        let data = try Data(contentsOf: url)
        var preset = try JSONDecoder().decode(ScenarioPreset.self, from: data)
        preset = ScenarioPreset(
            id: "user.\(UUID().uuidString)",
            nameEn: preset.nameEn,
            nameZh: preset.nameZh,
            noteEn: preset.noteEn,
            noteZh: preset.noteZh,
            isBuiltIn: false,
            config: preset.config
        )
        return preset
    }
}
