import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var studio = CameraController()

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
        .onDisappear {
            studio.stopCamera()
            ONNXBridgeClient.shared.shutdown()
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
                    Text("纯原生 Apple Silicon CoreML + Metal")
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
                    Label(mode.rawValue, systemImage: mode.icon).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .frame(width: 340)

            Spacer()

            HStack(spacing: 8) {
                if studio.isLoadingModel {
                    ProgressView().controlSize(.small)
                }
                Circle()
                    .fill(studio.modelsReady ? (studio.isRunning ? .green : .indigo) : .orange)
                    .frame(width: 8, height: 8)
                Text(studio.modelsReady ? "引擎就绪" : "加载中")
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
                    if studio.workspaceMode == .webcam {
                        webcamQuickCard
                    } else {
                        faceSwapperCard
                        faceEnhancerCard
                        lipSyncerCard
                        faceEditorCard
                        ageModifierCard
                        colorizerCard
                        backgroundRemoverCard
                        extraToolsCard
                    }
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
                Label("参考人脸（支持多图融合）", systemImage: "person.2.crop.square.stack")
                    .font(.subheadline.bold())
                Spacer()
                if !studio.sourceFaces.isEmpty {
                    Button("清空") { studio.clearSourceFaces() }
                        .buttonStyle(.plain)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Button(action: { studio.pickSourceImages() }) {
                    Label("添加", systemImage: "plus")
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
                        Text("点击或拖入一张/多张参考人脸")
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
                                ? "已融合 \(studio.validSourceFaceCount) 张人脸特征"
                                : "未检测到清晰人脸",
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

    // MARK: - Minimalist Webcam Quick Card

    private var webcamQuickCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("实时换脸设置", systemImage: "video.badge.checkmark")
                .font(.subheadline.bold())

            toggleRow("开启实时换脸", isOn: Binding(
                get: { studio.config.swapEnabled },
                set: { v in studio.updateConfig { $0.swapEnabled = v } }
            ))

            VStack(alignment: .leading, spacing: 4) {
                Text("换脸模型（可实时切换）")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("", selection: Binding(
                    get: { studio.config.swapModel },
                    set: { m in studio.updateConfig { $0.swapModel = m } }
                )) {
                    ForEach(SwapModelType.allCases) { model in
                        Text(model.rawValue).tag(model)
                    }
                }
                .labelsHidden()
                .disabled(!studio.modelsReady)
            }

            toggleRow("肤色光影自动匹配", isOn: Binding(
                get: { studio.config.colorTransferEnabled },
                set: { v in studio.updateConfig { $0.colorTransferEnabled = v } }
            ))

            toggleRow("防头发/眼镜遮挡 (FaceParser)", isOn: Binding(
                get: { studio.config.useFaceParserMask },
                set: { v in studio.updateConfig { $0.useFaceParserMask = v } }
            ))
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Full Studio Cards (Photo & Video)

    private var faceSwapperCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("人脸替换 (Face Swapper)", systemImage: "face.smiling")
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
                    Text("换脸模型（9 款原生 CoreML）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("", selection: Binding(
                        get: { studio.config.swapModel },
                        set: { m in studio.updateConfig { $0.swapModel = m } }
                    )) {
                        ForEach(SwapModelType.allCases) { model in
                            Text(model.rawValue).tag(model)
                        }
                    }
                    .labelsHidden()
                    .disabled(!studio.modelsReady)
                }

                HStack {
                    Text("目标人脸选择")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: Binding(
                        get: { studio.config.faceSelector },
                        set: { s in studio.updateConfig { $0.faceSelector = s } }
                    )) {
                        ForEach(FaceSelectorMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 120)
                }

                sliderRow(title: "换脸融合强度", valueText: "\(Int(studio.config.swapBlend * 100))%", value: Binding(get: { studio.config.swapBlend }, set: { v in studio.updateConfig { $0.swapBlend = v } }), range: 0.1...1.0)
                sliderRow(title: "遮罩羽化边缘", valueText: "\(Int(studio.config.maskBlur * 100))%", value: Binding(get: { studio.config.maskBlur }, set: { v in studio.updateConfig { $0.maskBlur = v } }), range: 0.08...0.60)
                sliderRow(title: "遮罩覆盖范围", valueText: String(format: "%.2f×", studio.config.maskScale), value: Binding(get: { studio.config.maskScale }, set: { v in studio.updateConfig { $0.maskScale = v } }), range: 0.80...1.18)

                toggleRow("肤色与光影匹配 (Reinhard)", isOn: Binding(get: { studio.config.colorTransferEnabled }, set: { v in studio.updateConfig { $0.colorTransferEnabled = v } }))
                toggleRow("智能防头发/眼镜遮罩 (FaceParser)", isOn: Binding(get: { studio.config.useFaceParserMask }, set: { v in studio.updateConfig { $0.useFaceParserMask = v } }))
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var faceEnhancerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("人脸高清修复 (Face Enhancer)", systemImage: "sparkles")
                .font(.subheadline.bold())

            Picker("", selection: Binding(
                get: { studio.config.enhancerModel },
                set: { m in studio.updateConfig { $0.enhancerModel = m } }
            )) {
                ForEach(FaceEnhancerModel.allCases) { m in
                    Text(m.rawValue).tag(m)
                }
            }
            .labelsHidden()
            .disabled(!studio.modelsReady)

            if studio.config.enhancerModel != .none {
                sliderRow(title: "高清修复融合度", valueText: "\(Int(studio.config.enhancerBlend * 100))%", value: Binding(get: { studio.config.enhancerBlend }, set: { v in studio.updateConfig { $0.enhancerBlend = v } }), range: 0.1...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var lipSyncerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("口型同步 (Wav2Lip 96)", systemImage: "waveform")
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
                        Label("选择驱动音频", systemImage: "music.note")
                            .font(.caption)
                    }
                    .controlSize(.small)

                    Text(studio.lipSyncAudioURL?.lastPathComponent ?? "默认使用视频原音轨")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                sliderRow(title: "口型驱动幅度", valueText: "\(Int(studio.config.lipSyncWeight * 100))%", value: Binding(get: { studio.config.lipSyncWeight }, set: { v in studio.updateConfig { $0.lipSyncWeight = v } }), range: 0.2...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var faceEditorCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("表情与姿态微调 (LivePortrait)", systemImage: "theatermasks")
                    .font(.subheadline.bold())
                Spacer()
                if studio.config.faceEditorEnabled {
                    Button("重置") { studio.resetFaceEditor() }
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
                sliderRow(title: "微笑幅度", valueText: String(format: "%+.2f", studio.config.editSmile), value: Binding(get: { studio.config.editSmile }, set: { v in studio.updateConfig { $0.editSmile = v } }), range: -1.0...1.0)
                sliderRow(title: "张嘴幅度", valueText: String(format: "%+.2f", studio.config.editMouthOpen), value: Binding(get: { studio.config.editMouthOpen }, set: { v in studio.updateConfig { $0.editMouthOpen = v } }), range: -1.0...1.0)
                sliderRow(title: "眉毛扬起", valueText: String(format: "%+.2f", studio.config.editEyebrow), value: Binding(get: { studio.config.editEyebrow }, set: { v in studio.updateConfig { $0.editEyebrow = v } }), range: -1.0...1.0)
                sliderRow(title: "视线左右", valueText: String(format: "%+.2f", studio.config.editGazeH), value: Binding(get: { studio.config.editGazeH }, set: { v in studio.updateConfig { $0.editGazeH = v } }), range: -1.0...1.0)
                sliderRow(title: "抬头 / 低头 (Pitch)", valueText: String(format: "%+.2f", studio.config.editHeadPitch), value: Binding(get: { studio.config.editHeadPitch }, set: { v in studio.updateConfig { $0.editHeadPitch = v } }), range: -1.0...1.0)
                sliderRow(title: "左右转头 (Yaw)", valueText: String(format: "%+.2f", studio.config.editHeadYaw), value: Binding(get: { studio.config.editHeadYaw }, set: { v in studio.updateConfig { $0.editHeadYaw = v } }), range: -1.0...1.0)
                sliderRow(title: "左右歪头 (Roll)", valueText: String(format: "%+.2f", studio.config.editHeadRoll), value: Binding(get: { studio.config.editHeadRoll }, set: { v in studio.updateConfig { $0.editHeadRoll = v } }), range: -1.0...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var ageModifierCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("年龄修改 (FRAN)", systemImage: "clock.arrow.circlepath")
                    .font(.subheadline.bold())
                Spacer()
                Toggle("", isOn: Binding(get: { studio.config.ageModifierEnabled }, set: { v in studio.updateConfig { $0.ageModifierEnabled = v } }))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }

            if studio.config.ageModifierEnabled {
                sliderRow(title: "年轻化 ← 0 → 衰老", valueText: String(format: "%+.0f", studio.config.ageDirection), value: Binding(get: { studio.config.ageDirection }, set: { v in studio.updateConfig { $0.ageDirection = v } }), range: -100.0...100.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var colorizerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("老照片智能上色 (DDColor)", systemImage: "paintpalette")
                    .font(.subheadline.bold())
                Spacer()
                Toggle("", isOn: Binding(get: { studio.config.colorizerEnabled }, set: { v in studio.updateConfig { $0.colorizerEnabled = v } }))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }

            if studio.config.colorizerEnabled {
                sliderRow(title: "上色饱和融合度", valueText: "\(Int(studio.config.colorizerBlend * 100))%", value: Binding(get: { studio.config.colorizerBlend }, set: { v in studio.updateConfig { $0.colorizerBlend = v } }), range: 0.1...1.0)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var backgroundRemoverCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("人像抠图与背景替换", systemImage: "person.crop.rectangle")
                .font(.subheadline.bold())

            Picker("", selection: Binding(get: { studio.config.bgRemoverModel }, set: { m in studio.updateConfig { $0.bgRemoverModel = m } })) {
                ForEach(BackgroundRemoverModel.allCases) { m in
                    Text(m.rawValue).tag(m)
                }
            }
            .labelsHidden()
            .disabled(!studio.modelsReady)

            if studio.config.bgRemoverModel != .none {
                HStack {
                    Text("背景风格")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: Binding(get: { studio.config.bgFillStyle }, set: { s in studio.updateConfig { $0.bgFillStyle = s } })) {
                        ForEach(BackgroundFillStyle.allCases) { style in
                            Text(style.rawValue).tag(style)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 145)
                }
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var extraToolsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("画质增强与调试工具", systemImage: "wand.and.stars")
                .font(.subheadline.bold())

            HStack {
                Text("全画面超分")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Picker("", selection: Binding(get: { studio.config.frameEnhancerModel }, set: { m in studio.updateConfig { $0.frameEnhancerModel = m } })) {
                    ForEach(FrameEnhancerModel.allCases) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .labelsHidden()
                .frame(width: 185)
                .disabled(!studio.modelsReady)
            }

            toggleRow("人脸框与 5 点关键点调试叠加", isOn: Binding(get: { studio.config.debuggerEnabled }, set: { v in studio.updateConfig { $0.debuggerEnabled = v } }))
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Right Main Stage

    @ViewBuilder
    private var mainStage: some View {
        switch studio.workspaceMode {
        case .webcam:
            webcamStage
        case .photo:
            photoStage
        case .video:
            videoStage
        }
    }

    private var webcamStage: some View {
        VStack(spacing: 12) {
            ZStack {
                Color.black.opacity(0.92)

                if studio.isRunning {
                    MetalPreviewView(sink: studio.metalSink)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    VStack(spacing: 12) {
                        Image(systemName: "video.slash")
                            .font(.system(size: 44))
                            .foregroundStyle(.white.opacity(0.35))
                        Text("上传参考人脸并点击下方「开启实时换脸」")
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.6))
                    }
                }
            }
            .overlay(alignment: .topTrailing) {
                if studio.isRunning {
                    HStack(spacing: 10) {
                        Text(studio.config.swapEnabled ? studio.config.swapModel.shortName : "原画预览")
                            .font(.caption.bold())
                            .foregroundStyle(.indigo)
                        Text(String(format: "%.1f FPS", studio.fps))
                            .font(.system(.caption, design: .monospaced).bold())
                            .foregroundStyle(.green)
                        Text(String(format: "%.1f ms", studio.inferenceMs))
                            .font(.system(.caption, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.85))
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(.ultraThinMaterial)
                    .clipShape(Capsule())
                    .padding(14)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 14))

            HStack(spacing: 16) {
                HStack(spacing: 8) {
                    Text("分辨率")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize()
                    Picker("", selection: $studio.resolutionPreset) {
                        ForEach(CameraController.ResolutionPreset.allCases) { preset in
                            Text(preset.rawValue).tag(preset)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 145)
                    .disabled(studio.isRunning)
                }

                Toggle("镜像反转", isOn: Binding(get: { studio.isMirrored }, set: { studio.updateMirror($0) }))
                    .toggleStyle(.switch)
                    .controlSize(.small)

                Spacer()

                Button(action: { studio.toggleCamera() }) {
                    HStack(spacing: 6) {
                        Image(systemName: studio.isRunning ? "stop.fill" : "video.fill")
                        Text(studio.isRunning ? "停止摄像头" : "开启实时换脸")
                            .fontWeight(.semibold)
                    }
                    .padding(.horizontal, 18)
                    .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(studio.isRunning ? .red : .indigo)
                .disabled(!studio.modelsReady)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 12))
        }
        .padding(14)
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
                        Text("点击下方「选择目标图片」或直接拖入照片")
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.65))
                    }
                }

                if studio.isProcessingPhoto {
                    VStack(spacing: 10) {
                        ProgressView().scaleEffect(1.2)
                        Text("CoreML 管线处理中...")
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
                    Text(studio.photoCompareOriginal ? "原图" : "处理结果")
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
                    Label("选择目标图片", systemImage: "folder")
                }

                if studio.photoProcessed != nil {
                    Toggle("对比原图", isOn: $studio.photoCompareOriginal)
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }

                Spacer()

                Button(action: { studio.runPhotoProcessing() }) {
                    Label("一键生成处理", systemImage: "sparkles")
                        .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
                .disabled(studio.photoOriginal == nil || studio.isProcessingPhoto || !studio.modelsReady)

                Button(action: { studio.exportProcessedPhoto() }) {
                    Label("导出图片", systemImage: "square.and.arrow.down")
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
                        Text("点击下方「选择目标视频」或拖入 MP4 / MOV 文件")
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.65))
                        Text("Apple VideoToolbox 异步流水线硬件编码 · 自动保留原视频音轨")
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
                                Button("取消") { studio.cancelVideoProcessing() }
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

            HStack(spacing: 12) {
                Button(action: { studio.pickTargetVideo() }) {
                    Label("选择目标视频", systemImage: "film.stack")
                }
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
                        Text(codec.rawValue).tag(codec)
                    }
                }
                .labelsHidden()
                .frame(width: 175)
                .disabled(studio.isProcessingVideo)

                if studio.videoOutputURL != nil {
                    Button(action: { studio.revealExportedVideo() }) {
                        Label("在访达中显示", systemImage: "folder.badge.gearshape")
                    }
                }

                Button(action: { studio.startVideoProcessing() }) {
                    Label("开始处理并导出 MP4", systemImage: "play.fill")
                        .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
                .disabled(studio.videoInputURL == nil || studio.isProcessingVideo || !studio.modelsReady)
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
