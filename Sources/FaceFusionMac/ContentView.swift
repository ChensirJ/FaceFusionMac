import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var studio = CameraController()

    private var lang: AppLanguage { studio.language }

    var body: some View {
        VStack(spacing: 0) {
            topToolbar
            Divider()
            HSplitView {
                sidebar
                    .frame(minWidth: 320, idealWidth: 350, maxWidth: 400)
                mainStage
                    .frame(minWidth: 620, maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear {
            if let outDir = ProcessInfo.processInfo.environment["FACEFUSION_CAPTURE_DIR"], !outDir.isEmpty {
                captureAllModeScreenshots(to: outDir)
            }
        }
        .onDisappear {
            ONNXBridgeClient.shared.shutdown()
        }
    }

    private func captureAllModeScreenshots(to dir: String) {
        let dirURL = URL(fileURLWithPath: dir)
        try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
        let prefix = ProcessInfo.processInfo.environment["FACEFUSION_CAPTURE_PREFIX"] ?? "screenshot"

        func snapshot(_ filename: String) {
            guard let win = NSApp.windows.first(where: { $0.isVisible && $0.frame.width > 400 }),
                  let rootView = win.contentView?.superview ?? win.contentView
            else { return }
            rootView.layoutSubtreeIfNeeded()
            let bounds = rootView.bounds
            guard let rep = rootView.bitmapImageRepForCachingDisplay(in: bounds) else { return }
            rootView.cacheDisplay(in: bounds, to: rep)
            if let png = rep.representation(using: .png, properties: [:]) {
                try? png.write(to: dirURL.appendingPathComponent(filename))
            }
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
            snapshot("\(prefix)_photo.png")
            studio.switchWorkspace(to: .video)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
                snapshot("\(prefix)_video.png")
                NSApp.terminate(nil)
            }
        }
    }

    // MARK: - Top Studio Mode Toolbar

    private var topToolbar: some View {
        HStack(spacing: 16) {
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(LinearGradient(colors: [.indigo, .purple], startPoint: .topLeading, endPoint: .bottomTrailing))
                        .frame(width: 30, height: 30)
                    Image(systemName: "face.smiling.inverse")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.white)
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text("FaceFusion Mac Studio")
                        .font(.subheadline.bold())
                    Text(lang.t("Native Apple Silicon CoreML + Metal", "纯原生 Apple Silicon CoreML + Metal"))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }

            Spacer()

            Picker("", selection: Binding(
                get: { studio.workspaceMode },
                set: { studio.switchWorkspace(to: $0) }
            )) {
                ForEach(WorkspaceMode.allCases) { mode in
                    Label(mode.title(lang), systemImage: mode.icon).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .frame(width: 360)

            Spacer()

            HStack(spacing: 10) {
                Button(action: { studio.toggleLanguage() }) {
                    HStack(spacing: 4) {
                        Image(systemName: "globe")
                            .font(.system(size: 11))
                        Text(lang.switchButtonLabel)
                            .font(.caption.weight(.medium))
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.secondary.opacity(0.14))
                    .clipShape(Capsule())
                }
                .buttonStyle(.plain)
                .help(lang.t("Switch to Chinese (中文)", "切换为英文 (English)"))

                if studio.isLoadingModel {
                    ProgressView().controlSize(.small)
                }
                Circle()
                    .fill(studio.modelsReady ? (studio.isRunning ? .green : .indigo) : .orange)
                    .frame(width: 8, height: 8)
                Text(studio.modelsReady ? lang.t("Ready", "引擎就绪") : lang.t("Loading", "加载中"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.6))
    }

    // MARK: - Left Inspector Sidebar

    private var sidebar: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    sourceFacesCard
                    faceSwapperCard
                    faceEnhancerCard
                    lipSyncerCard
                    faceEditorCard
                    ageModifierCard
                    colorizerCard
                    backgroundRemoverCard
                    extraToolsCard
                }
                .padding(14)
            }

            Divider()

            HStack(spacing: 8) {
                Circle()
                    .fill(studio.modelsReady ? .green : .orange)
                    .frame(width: 7, height: 7)
                Text(studio.statusText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(nsColor: .controlBackgroundColor).opacity(0.5))
        }
    }

    // MARK: - Card 1: Multi-Source Reference Faces

    private var sourceFacesCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(studio.workspaceMode == .photo ? lang.t("Reference Face", "参考人脸")
                      : lang.t("Reference Faces (Multi-Source)", "参考人脸（支持多图融合）"),
                      systemImage: "person.2.crop.square.stack")
                    .font(.subheadline.bold())
                Spacer()
                if !studio.sourceFaces.isEmpty {
                    Button(lang.t("Clear", "清空")) { studio.clearSourceFaces() }
                        .buttonStyle(.plain)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Button(action: { studio.pickSourceImages() }) {
                    Label(lang.t("Add", "添加"), systemImage: "plus")
                        .font(.caption)
                }
                .controlSize(.small)
            }

            ZStack {
                RoundedRectangle(cornerRadius: 10)
                    .fill(studio.isSourceDropTargeted ? Color.indigo.opacity(0.12) : Color(nsColor: .windowBackgroundColor))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .strokeBorder(
                                studio.isSourceDropTargeted ? Color.indigo : Color.secondary.opacity(0.22),
                                style: StrokeStyle(lineWidth: 1.2, dash: studio.sourceFaces.isEmpty ? [5] : [])
                            )
                    )

                if studio.sourceFaces.isEmpty {
                    VStack(spacing: 6) {
                        Image(systemName: "photo.badge.plus")
                            .font(.system(size: 24))
                            .foregroundStyle(.indigo)
                        Text(studio.workspaceMode == .photo
                             ? lang.t("Add one reference portrait", "添加一张参考肖像")
                             : lang.t("Click or drop one or more reference faces", "点击或拖入一张/多张参考人脸"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 24)
                } else {
                    VStack(alignment: .leading, spacing: 8) {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                ForEach(studio.sourceFaces) { item in
                                    ZStack(alignment: .topTrailing) {
                                        Image(nsImage: item.image)
                                            .resizable()
                                            .scaledToFill()
                                            .frame(width: 64, height: 64)
                                            .clipShape(RoundedRectangle(cornerRadius: 8))
                                        Button(action: { studio.removeSourceFace(id: item.id) }) {
                                            Image(systemName: "xmark.circle.fill")
                                                .font(.system(size: 14))
                                                .foregroundStyle(.white, .black.opacity(0.65))
                                        }
                                        .buttonStyle(.plain)
                                        .offset(x: 4, y: -4)
                                    }
                                }
                            }
                            .padding(.vertical, 4)
                            .padding(.horizontal, 2)
                        }

                        Label(
                            studio.validSourceFaceCount > 0
                                ? lang.t("Blended \(studio.validSourceFaceCount) face embedding(s)", "已融合 \(studio.validSourceFaceCount) 张人脸特征")
                                : lang.t("No clear face detected", "未检测到清晰人脸"),
                            systemImage: studio.validSourceFaceCount > 0 ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                        )
                        .font(.caption2.bold())
                        .foregroundStyle(studio.validSourceFaceCount > 0 ? .green : .orange)
                    }
                    .padding(10)
                }
            }
            .contentShape(Rectangle())
            .onTapGesture {
                if studio.sourceFaces.isEmpty { studio.pickSourceImages() }
            }
            .onDrop(of: [.fileURL], isTargeted: $studio.isSourceDropTargeted) { providers in
                for provider in providers {
                    _ = provider.loadObject(ofClass: URL.self) { url, _ in
                        if let url {
                            DispatchQueue.main.async { studio.addSourceImages(urls: [url]) }
                        }
                    }
                }
                return true
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Full Studio Cards (Photo & Video)

    private var faceSwapperCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(lang.t("Face Swapper", "人脸替换 (Face Swapper)"), systemImage: "face.smiling")
                    .font(.subheadline.bold())
                Spacer()
                Toggle("", isOn: Binding(
                    get: { studio.config.swapEnabled },
                    set: { v in studio.updateConfig { $0.swapEnabled = v } }
                ))
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.small)
            }

            if studio.config.swapEnabled {
                VStack(alignment: .leading, spacing: 4) {
                    Text(lang.t("Face Swap Model", "换脸模型"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("", selection: Binding(
                        get: { studio.config.swapModel },
                        set: { m in studio.updateConfig { $0.swapModel = m } }
                    )) {
                        ForEach(studio.availableSwapModels) { model in
                            Text(model.title(lang)).tag(model)
                        }
                    }
                    .labelsHidden()
                    .disabled(!studio.modelsReady)
                }

                HStack {
                    Text(lang.t("Target Face", "目标人脸选择"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: Binding(
                        get: { studio.config.faceSelector },
                        set: { s in studio.updateConfig { $0.faceSelector = s } }
                    )) {
                        ForEach(FaceSelectorMode.allCases) { mode in
                            Text(mode.title(lang)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 125)
                }

                sliderRow(title: lang.t("Swap Blend Strength", "换脸融合强度"), valueText: "\(Int(studio.config.swapBlend * 100))%", value: Binding(get: { studio.config.swapBlend }, set: { v in studio.updateConfig { $0.swapBlend = v } }), range: 0.1...1.0)
                sliderRow(title: lang.t("Mask Feather Blur", "遮罩羽化边缘"), valueText: "\(Int(studio.config.maskBlur * 100))%", value: Binding(get: { studio.config.maskBlur }, set: { v in studio.updateConfig { $0.maskBlur = v } }), range: 0.08...0.60)
                sliderRow(title: lang.t("Mask Coverage Scale", "遮罩覆盖范围"), valueText: String(format: "%.2f×", studio.config.maskScale), value: Binding(get: { studio.config.maskScale }, set: { v in studio.updateConfig { $0.maskScale = v } }), range: 0.80...1.18)

                toggleRow(lang.t("Color & Lighting Transfer (Reinhard)", "肤色与光影匹配 (Reinhard)"), isOn: Binding(get: { studio.config.colorTransferEnabled }, set: { v in studio.updateConfig { $0.colorTransferEnabled = v } }))
                toggleRow(lang.t("Smart Occlusion Mask (FaceParser)", "智能防头发/眼镜遮罩 (FaceParser)"), isOn: Binding(get: { studio.config.useFaceParserMask }, set: { v in studio.updateConfig { $0.useFaceParserMask = v } }))
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var faceEnhancerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(lang.t("Face Enhancer", "人脸高清修复 (Face Enhancer)"), systemImage: "sparkles")
                .font(.subheadline.bold())

            Picker("", selection: Binding(
                get: { studio.config.enhancerModel },
                set: { m in studio.updateConfig { $0.enhancerModel = m } }
            )) {
                ForEach(FaceEnhancerModel.allCases) { m in
                    Text(m.title(lang)).tag(m)
                }
            }
            .labelsHidden()
            .disabled(!studio.modelsReady)

            if studio.config.enhancerModel != .none {
                sliderRow(title: lang.t("Enhancer Blend", "高清修复融合度"), valueText: "\(Int(studio.config.enhancerBlend * 100))%", value: Binding(get: { studio.config.enhancerBlend }, set: { v in studio.updateConfig { $0.enhancerBlend = v } }), range: 0.1...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var lipSyncerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(lang.t("Lip Syncer (Wav2Lip 96)", "口型同步 (Wav2Lip 96)"), systemImage: "waveform")
                    .font(.subheadline.bold())
                Spacer()
                Toggle("", isOn: Binding(get: { studio.config.lipSyncEnabled }, set: { v in studio.updateConfig { $0.lipSyncEnabled = v } }))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }

            if studio.config.lipSyncEnabled {
                HStack(spacing: 8) {
                    Button(action: { studio.pickLipSyncAudio() }) {
                        Label(lang.t("Select Audio", "选择驱动音频"), systemImage: "music.note")
                            .font(.caption)
                    }
                    .controlSize(.small)

                    Text(studio.lipSyncAudioURL?.lastPathComponent ?? lang.t("Default: original video audio", "默认使用视频原音轨"))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                sliderRow(title: lang.t("Lip Motion Weight", "口型驱动幅度"), valueText: "\(Int(studio.config.lipSyncWeight * 100))%", value: Binding(get: { studio.config.lipSyncWeight }, set: { v in studio.updateConfig { $0.lipSyncWeight = v } }), range: 0.2...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var faceEditorCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(lang.t("Face Editor (LivePortrait)", "表情与姿态微调 (LivePortrait)"), systemImage: "theatermasks")
                    .font(.subheadline.bold())
                Spacer()
                if studio.config.faceEditorEnabled {
                    Button(lang.t("Reset", "重置")) { studio.resetFaceEditor() }
                        .buttonStyle(.plain)
                        .font(.caption)
                        .foregroundStyle(.indigo)
                }
                Toggle("", isOn: Binding(get: { studio.config.faceEditorEnabled }, set: { v in studio.updateConfig { $0.faceEditorEnabled = v } }))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }

            if studio.config.faceEditorEnabled {
                sliderRow(title: lang.t("Smile", "微笑幅度"), valueText: String(format: "%+.2f", studio.config.editSmile), value: Binding(get: { studio.config.editSmile }, set: { v in studio.updateConfig { $0.editSmile = v } }), range: -1.0...1.0)
                sliderRow(title: lang.t("Mouth Open", "张嘴幅度"), valueText: String(format: "%+.2f", studio.config.editMouthOpen), value: Binding(get: { studio.config.editMouthOpen }, set: { v in studio.updateConfig { $0.editMouthOpen = v } }), range: -1.0...1.0)
                sliderRow(title: lang.t("Eyebrow Raise", "眉毛扬起"), valueText: String(format: "%+.2f", studio.config.editEyebrow), value: Binding(get: { studio.config.editEyebrow }, set: { v in studio.updateConfig { $0.editEyebrow = v } }), range: -1.0...1.0)
                sliderRow(title: lang.t("Gaze Horizontal", "视线左右"), valueText: String(format: "%+.2f", studio.config.editGazeH), value: Binding(get: { studio.config.editGazeH }, set: { v in studio.updateConfig { $0.editGazeH = v } }), range: -1.0...1.0)
                sliderRow(title: lang.t("Head Pitch", "抬头 / 低头 (Pitch)"), valueText: String(format: "%+.2f", studio.config.editHeadPitch), value: Binding(get: { studio.config.editHeadPitch }, set: { v in studio.updateConfig { $0.editHeadPitch = v } }), range: -1.0...1.0)
                sliderRow(title: lang.t("Head Yaw", "左右转头 (Yaw)"), valueText: String(format: "%+.2f", studio.config.editHeadYaw), value: Binding(get: { studio.config.editHeadYaw }, set: { v in studio.updateConfig { $0.editHeadYaw = v } }), range: -1.0...1.0)
                sliderRow(title: lang.t("Head Roll", "左右歪头 (Roll)"), valueText: String(format: "%+.2f", studio.config.editHeadRoll), value: Binding(get: { studio.config.editHeadRoll }, set: { v in studio.updateConfig { $0.editHeadRoll = v } }), range: -1.0...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var ageModifierCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(lang.t("Age Modifier (FRAN)", "年龄修改 (FRAN)"), systemImage: "clock.arrow.circlepath")
                    .font(.subheadline.bold())
                Spacer()
                Toggle("", isOn: Binding(get: { studio.config.ageModifierEnabled }, set: { v in studio.updateConfig { $0.ageModifierEnabled = v } }))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }

            if studio.config.ageModifierEnabled {
                sliderRow(title: lang.t("Younger ← 0 → Older", "年轻化 ← 0 → 衰老"), valueText: String(format: "%+.0f", studio.config.ageDirection), value: Binding(get: { studio.config.ageDirection }, set: { v in studio.updateConfig { $0.ageDirection = v } }), range: -100.0...100.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var colorizerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(lang.t("Frame Colorizer (DDColor)", "老照片智能上色 (DDColor)"), systemImage: "paintpalette")
                    .font(.subheadline.bold())
                Spacer()
                Toggle("", isOn: Binding(get: { studio.config.colorizerEnabled }, set: { v in studio.updateConfig { $0.colorizerEnabled = v } }))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }

            if studio.config.colorizerEnabled {
                sliderRow(title: lang.t("Colorize Blend", "上色饱和融合度"), valueText: "\(Int(studio.config.colorizerBlend * 100))%", value: Binding(get: { studio.config.colorizerBlend }, set: { v in studio.updateConfig { $0.colorizerBlend = v } }), range: 0.1...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var backgroundRemoverCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(lang.t("Background Remover", "人像抠图与背景替换"), systemImage: "person.crop.rectangle")
                .font(.subheadline.bold())

            Picker("", selection: Binding(get: { studio.config.bgRemoverModel }, set: { m in studio.updateConfig { $0.bgRemoverModel = m } })) {
                ForEach(BackgroundRemoverModel.allCases) { m in
                    Text(m.title(lang)).tag(m)
                }
            }
            .labelsHidden()
            .disabled(!studio.modelsReady)

            if studio.config.bgRemoverModel != .none {
                HStack {
                    Text(lang.t("Background", "背景风格"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: Binding(get: { studio.config.bgFillStyle }, set: { s in studio.updateConfig { $0.bgFillStyle = s } })) {
                        ForEach(BackgroundFillStyle.allCases) { style in
                            Text(style.title(lang)).tag(style)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 150)
                }
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var extraToolsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(lang.t("Upscaler & Debug Tools", "画质增强与调试工具"), systemImage: "wand.and.stars")
                .font(.subheadline.bold())

            HStack {
                Text(lang.t("Super-Res", "全画面超分"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Picker("", selection: Binding(get: { studio.config.frameEnhancerModel }, set: { m in studio.updateConfig { $0.frameEnhancerModel = m } })) {
                    ForEach(FrameEnhancerModel.allCases) { m in
                        Text(m.title(lang)).tag(m)
                    }
                }
                .labelsHidden()
                .frame(width: 185)
                .disabled(!studio.modelsReady)
            }

            toggleRow(lang.t("Face Box & 5-Point Landmark Overlay", "人脸框与 5 点关键点调试叠加"), isOn: Binding(get: { studio.config.debuggerEnabled }, set: { v in studio.updateConfig { $0.debuggerEnabled = v } }))
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Right Main Stage

    @ViewBuilder
    private var mainStage: some View {
        switch studio.workspaceMode {
        case .photo:
            photoStage
        case .video:
            videoStage
        }
    }

    private var photoStage: some View {
        VStack(spacing: 12) {
            ZStack {
                Color.black.opacity(0.92)

                if let displayCG = (studio.photoCompareOriginal ? studio.photoOriginal : (studio.photoProcessed ?? studio.photoOriginal)) {
                    Image(decorative: displayCG, scale: 1.0, orientation: .up)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    VStack(spacing: 12) {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.system(size: 46))
                            .foregroundStyle(.white.opacity(0.35))
                        Text(lang.t("Click \"Open Photo\" below or drag & drop an image here", "点击下方「选择目标图片」或直接拖入照片"))
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.65))
                    }
                }

                if studio.isProcessingPhoto {
                    VStack(spacing: 10) {
                        ProgressView().scaleEffect(1.2)
                        Text(lang.t("Processing via CoreML...", "CoreML 管线处理中..."))
                            .font(.caption.bold())
                            .foregroundStyle(.white)
                    }
                    .padding(20)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                }
            }
            .overlay(alignment: .topLeading) {
                if studio.photoProcessed != nil {
                    Text(studio.photoCompareOriginal ? lang.t("Original", "原图") : lang.t("Result", "处理结果"))
                        .font(.caption.bold())
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(.ultraThinMaterial)
                        .clipShape(Capsule())
                        .padding(14)
                }
            }
            .overlay(
                RoundedRectangle(cornerRadius: 14)
                    .strokeBorder(studio.isPhotoDropTargeted ? Color.indigo : Color.clear, lineWidth: 3)
            )
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .onDrop(of: [.fileURL], isTargeted: $studio.isPhotoDropTargeted) { providers in
                guard let p = providers.first else { return false }
                _ = p.loadObject(ofClass: URL.self) { url, _ in
                    if let url { DispatchQueue.main.async { studio.loadTargetPhoto(from: url) } }
                }
                return true
            }

            HStack(spacing: 12) {
                Button(action: { studio.pickTargetPhoto() }) {
                    Label(lang.t("Open Photo", "选择目标图片"), systemImage: "folder")
                }

                if studio.photoProcessed != nil {
                    Toggle(lang.t("Compare Original", "对比原图"), isOn: $studio.photoCompareOriginal)
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }

                Spacer()

                Picker("", selection: $studio.headSwapQualityPreset) {
                    ForEach(HeadSwapQualityPreset.allCases) { preset in
                        Text(preset.title(lang)).tag(preset)
                    }
                }
                .labelsHidden()
                .frame(width: 145)
                .disabled(studio.isProcessingPhoto)

                Button(action: { studio.runPhotoProcessing(replaceHead: true) }) {
                    Label(lang.t("Swap Head", "换头"), systemImage: "person.crop.circle.fill")
                        .fontWeight(.semibold)
                }
                .buttonStyle(.bordered)
                .disabled(studio.photoOriginal == nil || studio.sourceFaces.count != 1
                          || studio.isProcessingPhoto || !studio.modelsReady)

                Button(action: { studio.runPhotoProcessing() }) {
                    Label(lang.t("Swap Face", "换脸"), systemImage: "person.crop.circle")
                        .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
                .disabled(studio.photoOriginal == nil || studio.sourceFaces.count != 1
                          || studio.isProcessingPhoto || !studio.modelsReady)

                Button(action: { studio.exportProcessedPhoto() }) {
                    Label(lang.t("Export", "导出图片"), systemImage: "square.and.arrow.down")
                }
                .disabled(studio.photoProcessed == nil)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 12))
        }
        .padding(14)
    }

    private var videoStage: some View {
        VStack(spacing: 12) {
            ZStack {
                Color.black.opacity(0.92)

                if let frame = studio.videoPreviewFrame {
                    Image(decorative: frame, scale: 1.0, orientation: .up)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    VStack(spacing: 12) {
                        Image(systemName: "film")
                            .font(.system(size: 46))
                            .foregroundStyle(.white.opacity(0.35))
                        Text(lang.t("Click \"Open Video\" below or drag & drop an MP4 / MOV file", "点击下方「选择目标视频」或拖入 MP4 / MOV 文件"))
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.65))
                        Text(lang.t("Apple VideoToolbox Async Pipeline · Preserves Original or Lip-Sync Audio", "Apple VideoToolbox 异步流水线硬件编码 · 自动保留原视频或口型配音音轨"))
                            .font(.caption)
                            .foregroundStyle(.white.opacity(0.4))
                    }
                }
            }
            .overlay(alignment: .bottom) {
                if studio.isProcessingVideo || studio.videoProgress > 0 {
                    VStack(spacing: 6) {
                        ProgressView(value: studio.videoProgress)
                            .progressViewStyle(.linear)
                            .tint(.indigo)
                        HStack {
                            Text(studio.videoFrameText)
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.white)
                            Spacer()
                            if studio.isProcessingVideo {
                                Button(lang.t("Cancel", "取消")) { studio.cancelVideoProcessing() }
                                    .controlSize(.small)
                            }
                        }
                    }
                    .padding(12)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .padding(14)
                }
            }
            .overlay(
                RoundedRectangle(cornerRadius: 14)
                    .strokeBorder(studio.isVideoDropTargeted ? Color.indigo : Color.clear, lineWidth: 3)
            )
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .onDrop(of: [.fileURL], isTargeted: $studio.isVideoDropTargeted) { providers in
                guard let p = providers.first else { return false }
                _ = p.loadObject(ofClass: URL.self) { url, _ in
                    if let url { DispatchQueue.main.async { studio.loadTargetVideo(from: url) } }
                }
                return true
            }

            if studio.videoProcessingMode == .headSwap {
                HStack(spacing: 12) {
                    Picker("", selection: $studio.videoHeadSwapEngineMode) {
                        ForEach(VideoHeadSwapEngineMode.allCases) { mode in
                            Text(mode.title(lang)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 185)
                    .disabled(studio.isProcessingVideo)

                    Picker("", selection: $studio.headSwapQualityPreset) {
                        ForEach(HeadSwapQualityPreset.allCases) { preset in
                            Text(preset.title(lang)).tag(preset)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 140)
                    .disabled(studio.isProcessingVideo)

                    if studio.videoHeadSwapEngineMode == .perFrame {
                        Toggle(isOn: $studio.videoHeadTemporalSmoothingEnabled) {
                            Label(
                                lang.t("Smooth", "平滑"),
                                systemImage: "waveform.path"
                            )
                            .font(.caption.weight(.medium))
                        }
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        .disabled(studio.isProcessingVideo)

                        if studio.videoHeadTemporalSmoothingEnabled {
                            Slider(value: $studio.videoHeadTemporalSmoothing, in: 0.05...0.75)
                                .controlSize(.small)
                                .frame(width: 75)
                                .disabled(studio.isProcessingVideo)
                            Text("\(Int(studio.videoHeadTemporalSmoothing * 100))%")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .frame(width: 30, alignment: .trailing)
                        }
                    }

                    Spacer()

                    if studio.headRuntimePath != nil {
                        HStack(spacing: 6) {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(.green)
                                .font(.caption)
                            Text(
                                studio.sourceFaces.count == 1
                                ? lang.t("HeadRuntime ready", "换头环境已就绪")
                                : lang.t("Select 1 reference portrait on the left", "请在左侧保留 1 张参考肖像")
                            )
                            .font(.caption)
                            .foregroundStyle(studio.sourceFaces.count == 1 ? Color.secondary : Color.orange)
                            Button(lang.t("Change…", "更改…")) {
                                studio.pickHeadRuntimeFolder()
                            }
                            .controlSize(.mini)
                            .disabled(studio.isProcessingVideo)
                        }
                    } else {
                        HStack(spacing: 6) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(.orange)
                                .font(.caption)
                            Text(lang.t("HeadRuntime not configured", "未配置本地换头环境"))
                                .font(.caption)
                                .foregroundStyle(.orange)
                            Button(lang.t("Select HeadRuntime…", "选择换头环境…")) {
                                studio.pickHeadRuntimeFolder()
                            }
                            .controlSize(.mini)
                            .disabled(studio.isProcessingVideo)
                        }
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }

            HStack(spacing: 12) {
                Button(action: { studio.pickTargetVideo() }) {
                    Label(lang.t("Open Video", "选择目标视频"), systemImage: "film.stack")
                }
                .disabled(studio.isProcessingVideo)

                Picker("", selection: $studio.videoProcessingMode) {
                    ForEach(VideoProcessingMode.allCases) { mode in
                        Text(mode.title(lang)).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 170)
                .disabled(studio.isProcessingVideo)

                if !studio.videoInfoText.isEmpty {
                    Text(studio.videoInfoText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer()

                Picker("", selection: $studio.videoCodec) {
                    ForEach(VideoExportCodec.allCases) { codec in
                        Text(codec.title(lang)).tag(codec)
                    }
                }
                .labelsHidden()
                .frame(width: 195)
                .disabled(studio.isProcessingVideo)

                if studio.videoOutputURL != nil {
                    Button(action: { studio.revealExportedVideo() }) {
                        Label(lang.t("Show in Finder", "在访达中显示"), systemImage: "folder.badge.gearshape")
                    }
                }

                Button(action: { studio.startVideoProcessing() }) {
                    Label(
                        studio.videoProcessingMode == .headSwap
                            ? lang.t("Swap Head & Export MP4", "开始换头并导出 MP4")
                            : lang.t("Process & Export MP4", "开始处理并导出 MP4"),
                        systemImage: studio.videoProcessingMode == .headSwap ? "person.crop.circle.fill" : "play.fill"
                    )
                    .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
                .disabled(
                    studio.videoInputURL == nil ||
                    studio.isProcessingVideo ||
                    !studio.modelsReady ||
                    (studio.videoProcessingMode == .headSwap && studio.sourceFaces.count != 1)
                )
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 12))
        }
        .padding(14)
    }

    // MARK: - Reusable Clean Inspector Rows

    private func toggleRow(_ title: String, isOn: Binding<Bool>) -> some View {
        HStack {
            Text(title)
                .font(.caption)
            Spacer()
            Toggle("", isOn: isOn)
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.small)
        }
    }

    private func sliderRow(
        title: String,
        valueText: String,
        value: Binding<Double>,
        range: ClosedRange<Double>
    ) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(valueText)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
                .controlSize(.small)
        }
    }
}
