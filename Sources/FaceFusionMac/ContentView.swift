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
                    .frame(minWidth: 340, idealWidth: 375, maxWidth: 440)
                mainStage
                    .frame(minWidth: 620, maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .sheet(isPresented: $studio.showSavePresetSheet) {
            savePresetSheet
        }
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
                VStack(alignment: .leading, spacing: 12) {
                    scenarioPresetsCard
                    sourceFacesCard
                    faceSwapperCard
                    faceMaskerCard
                    faceSelectorCard
                    faceEnhancerCard
                    lipSyncerCard
                    faceEditorCard
                    ageModifierCard
                    colorizerCard
                    backgroundRemoverCard
                    extraToolsCard
                    outputSettingsCard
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

    // MARK: - Card 0: Scenario Presets Manager

    private var scenarioPresetsCard: some View {
        let isCustomSelected = (studio.selectedPreset?.isBuiltIn == false)
        let scopeTitle = studio.activePresetScope.title(lang)
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label(
                    lang.t("\(scopeTitle) Presets", "\(scopeTitle)场景预设"),
                    systemImage: "slider.horizontal.below.square.filled.and.square"
                )
                    .font(.subheadline.bold())
                Spacer()
                Menu {
                    Button(lang.t("Save Current as New Preset…", "另存为新预设…")) {
                        studio.newPresetName = ""
                        studio.newPresetNote = ""
                        studio.showSavePresetSheet = true
                    }
                    if isCustomSelected {
                        Button(lang.t("Overwrite Selected Preset", "覆盖更新当前预设")) {
                            studio.updateSelectedPreset()
                        }
                        Button(lang.t("Delete Selected Preset", "删除当前预设"), role: .destructive) {
                            studio.deletePreset(id: studio.selectedPresetId)
                        }
                    }
                    Divider()
                    Button(lang.t("Import Preset JSON…", "导入预设 (JSON)…")) {
                        studio.importPresetFromDisk()
                    }
                    Button(lang.t("Export Current Preset JSON…", "导出当前预设 (JSON)…")) {
                        studio.exportSelectedPreset()
                    }
                    Divider()
                    Button(lang.t("Reset All Settings to Default", "重置所有设置为默认")) {
                        studio.resetAllSettings()
                    }
                } label: {
                    Image(systemName: "ellipsis.circle")
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                }
                .menuStyle(.borderlessButton)
                .frame(width: 22)
            }

            HStack(spacing: 6) {
                Picker("", selection: Binding(
                    get: { studio.selectedPresetId },
                    set: { id in
                        if let preset = studio.activePresets.first(where: { $0.id == id }) {
                            studio.applyPreset(preset)
                        }
                    }
                )) {
                    Section(lang.t("Built-in \(scopeTitle) Scenarios", "内置\(scopeTitle)预设")) {
                        ForEach(studio.activePresets.filter(\.isBuiltIn)) { p in
                            Text(p.displayName(lang)).tag(p.id)
                        }
                    }
                    let userPresets = studio.activePresets.filter { !$0.isBuiltIn }
                    if !userPresets.isEmpty {
                        Section(lang.t("My Saved \(scopeTitle) Presets", "我的\(scopeTitle)预设")) {
                            ForEach(userPresets) { p in
                                Text("★ " + p.displayName(lang)).tag(p.id)
                            }
                        }
                    }
                }
                .labelsHidden()

                Button(action: {
                    studio.newPresetName = ""
                    studio.newPresetNote = ""
                    studio.showSavePresetSheet = true
                }) {
                    Image(systemName: "plus.rectangle.on.folder")
                        .font(.system(size: 11))
                }
                .controlSize(.small)
                .help(lang.t("Save current settings as a new preset", "将当前所有参数保存为新场景预设"))

                if isCustomSelected {
                    Button(action: { studio.updateSelectedPreset() }) {
                        Image(systemName: "square.and.arrow.down")
                            .font(.system(size: 11))
                    }
                    .controlSize(.small)
                    .help(lang.t("Update selected custom preset", "覆盖保存当前自定义预设"))

                    Button(action: { studio.deletePreset(id: studio.selectedPresetId) }) {
                        Image(systemName: "trash")
                            .font(.system(size: 11))
                            .foregroundStyle(.red)
                    }
                    .controlSize(.small)
                    .help(lang.t("Delete selected custom preset", "删除当前自定义预设"))
                }
            }

            if let note = studio.selectedPreset?.displayNote(lang), !note.isEmpty {
                Text(note)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var savePresetSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(lang.t("Save Scenario Preset", "保存自定义场景预设"))
                .font(.headline)
            Text(lang.t(
                "Saves all FaceFusion settings (model, masker, regions, detector, selector, enhancers, face editor, trim & export codec).",
                "将保存当前全部 FaceFusion 参数（模型、遮罩与语义区域、检测与筛选、修复超分、表情微调及视频导出设置）。"
            ))
            .font(.caption)
            .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 4) {
                Text(lang.t("Preset Name", "预设名称"))
                    .font(.caption.bold())
                TextField(lang.t("e.g. Studio Interview HD", "例如：暗光采访精修 / 竖屏口播"), text: $studio.newPresetName)
                    .textFieldStyle(.roundedBorder)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(lang.t("Notes (Optional)", "场景说明（可选）"))
                    .font(.caption.bold())
                TextField(lang.t("When to use this preset…", "适用场景备注…"), text: $studio.newPresetNote)
                    .textFieldStyle(.roundedBorder)
            }

            HStack {
                Spacer()
                Button(lang.t("Cancel", "取消")) {
                    studio.showSavePresetSheet = false
                }
                .keyboardShortcut(.cancelAction)
                Button(lang.t("Save Preset", "保存预设")) {
                    studio.saveNewPreset(name: studio.newPresetName, note: studio.newPresetNote)
                    studio.showSavePresetSheet = false
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
                .disabled(studio.newPresetName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 380)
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
                    Text(lang.t("Pixel Boost", "像素增强 (Pixel Boost)"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: Binding(
                        get: { studio.config.swapPixelBoost },
                        set: { b in studio.updateConfig { $0.swapPixelBoost = b } }
                    )) {
                        ForEach(SwapPixelBoost.allCases) { boost in
                            Text(boost.title(lang)).tag(boost)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 165)
                }

                sliderRow(title: lang.t("Swap Blend Strength", "换脸融合强度"), valueText: "\(Int(studio.config.swapBlend * 100))%", value: Binding(get: { studio.config.swapBlend }, set: { v in studio.updateConfig { $0.swapBlend = v } }), range: 0.05...1.0)

                toggleRow(lang.t("Color & Lighting Transfer (Reinhard)", "肤色与光影匹配 (Reinhard)"), isOn: Binding(get: { studio.config.colorTransferEnabled }, set: { v in studio.updateConfig { $0.colorTransferEnabled = v } }))

                if studio.config.colorTransferEnabled {
                    sliderRow(title: lang.t("Color Transfer Strength", "肤色迁移强度"), valueText: "\(Int(studio.config.colorTransferStrength * 100))%", value: Binding(get: { studio.config.colorTransferStrength }, set: { v in studio.updateConfig { $0.colorTransferStrength = v } }), range: 0.1...1.0)
                }

                if studio.workspaceMode == .video {
                    sliderRow(title: lang.t("Temporal Smoothing (Anti-Jitter)", "视频关键点防抖平滑"), valueText: "\(Int(studio.config.temporalSmoothing * 100))%", value: Binding(get: { studio.config.temporalSmoothing }, set: { v in studio.updateConfig { $0.temporalSmoothing = v } }), range: 0.0...0.85)
                }
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Face Masker Card (FaceFusion face_masker)

    private var faceMaskerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button(action: { withAnimation(.easeInOut(duration: 0.15)) { studio.expandMasker.toggle() } }) {
                HStack {
                    Label(lang.t("Face Masker", "人脸遮罩 (Face Masker)"), systemImage: "circle.dashed.inset.filled")
                        .font(.subheadline.bold())
                    Spacer()
                    Text(studio.config.maskTypes.map { $0.title(lang) }.sorted().joined(separator: " + "))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    Image(systemName: studio.expandMasker ? "chevron.down" : "chevron.right")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if studio.expandMasker {
                VStack(alignment: .leading, spacing: 6) {
                    Text(lang.t("Mask Types (Combinable)", "遮罩类型（可多选组合）"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack(spacing: 6) {
                        ForEach(FaceMaskType.allCases) { mType in
                            let selected = studio.config.maskTypes.contains(mType)
                            Button(action: {
                                studio.updateConfig { cfg in
                                    if cfg.maskTypes.contains(mType) {
                                        if cfg.maskTypes.count > 1 { cfg.maskTypes.remove(mType) }
                                    } else {
                                        cfg.maskTypes.insert(mType)
                                    }
                                }
                            }) {
                                Text(mType.title(lang))
                                    .font(.caption2.weight(selected ? .semibold : .regular))
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4)
                                    .background(selected ? Color.indigo.opacity(0.22) : Color.secondary.opacity(0.10))
                                    .foregroundStyle(selected ? .indigo : .primary)
                                    .clipShape(Capsule())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }

                sliderRow(title: lang.t("Mask Blur / Feather", "遮罩羽化边缘"), valueText: "\(Int(studio.config.maskBlur * 100))%", value: Binding(get: { studio.config.maskBlur }, set: { v in studio.updateConfig { $0.maskBlur = v } }), range: 0.02...0.80)
                sliderRow(title: lang.t("Oval Coverage Scale", "椭圆遮罩覆盖范围"), valueText: String(format: "%.2f×", studio.config.maskScale), value: Binding(get: { studio.config.maskScale }, set: { v in studio.updateConfig { $0.maskScale = v } }), range: 0.75...1.25)

                Divider()
                Text(lang.t("Mask Padding (Top / Right / Bottom / Left)", "遮罩四边裁剪 (上 / 右 / 下 / 左)"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                sliderRow(title: lang.t("Padding Top (Bangs)", "上边距（避开刘海）"), valueText: "\(studio.config.maskPaddingTop)%", value: Binding(get: { Double(studio.config.maskPaddingTop) }, set: { v in studio.updateConfig { $0.maskPaddingTop = Int(v.rounded()) } }), range: 0...45)
                sliderRow(title: lang.t("Padding Bottom (Chin/Collar)", "下边距（避开衣领/胡须）"), valueText: "\(studio.config.maskPaddingBottom)%", value: Binding(get: { Double(studio.config.maskPaddingBottom) }, set: { v in studio.updateConfig { $0.maskPaddingBottom = Int(v.rounded()) } }), range: 0...45)
                HStack(spacing: 10) {
                    sliderRow(title: lang.t("Left", "左边距"), valueText: "\(studio.config.maskPaddingLeft)%", value: Binding(get: { Double(studio.config.maskPaddingLeft) }, set: { v in studio.updateConfig { $0.maskPaddingLeft = Int(v.rounded()) } }), range: 0...45)
                    sliderRow(title: lang.t("Right", "右边距"), valueText: "\(studio.config.maskPaddingRight)%", value: Binding(get: { Double(studio.config.maskPaddingRight) }, set: { v in studio.updateConfig { $0.maskPaddingRight = Int(v.rounded()) } }), range: 0...45)
                }

                if studio.config.maskTypes.contains(.region) {
                    Divider()
                    HStack {
                        Text(lang.t("FaceParser Semantic Regions", "语义遮罩区域 (BiSeNet)"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button(lang.t("Default", "默认")) {
                            studio.updateConfig { $0.maskRegions = FaceMaskRegion.defaultFaceRegions }
                        }
                        .buttonStyle(.plain)
                        .font(.caption2)
                        .foregroundStyle(.indigo)
                    }
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 56), spacing: 5)], spacing: 5) {
                        ForEach(FaceMaskRegion.allCases) { region in
                            let on = studio.config.maskRegions.contains(region)
                            Button(action: {
                                studio.updateConfig { cfg in
                                    if cfg.maskRegions.contains(region) {
                                        cfg.maskRegions.remove(region)
                                    } else {
                                        cfg.maskRegions.insert(region)
                                    }
                                }
                            }) {
                                Text(region.title(lang))
                                    .font(.caption2.weight(on ? .semibold : .regular))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 3)
                                    .background(on ? Color.indigo.opacity(0.22) : Color.secondary.opacity(0.10))
                                    .foregroundStyle(on ? .indigo : .secondary)
                                    .clipShape(RoundedRectangle(cornerRadius: 6))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Face Detector & Face Selector Card (FaceFusion face_detector & face_selector)

    private var faceSelectorCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button(action: { withAnimation(.easeInOut(duration: 0.15)) { studio.expandSelector.toggle() } }) {
                HStack {
                    Label(lang.t("Face Detector & Selector", "人脸检测与筛选 (Selector)"), systemImage: "viewfinder.rectangular")
                        .font(.subheadline.bold())
                    Spacer()
                    Text(studio.config.faceSelectorMode.title(lang))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Image(systemName: studio.expandSelector ? "chevron.down" : "chevron.right")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if studio.expandSelector {
                HStack {
                    Text(lang.t("Selector Mode", "筛选模式"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: Binding(
                        get: { studio.config.faceSelectorMode },
                        set: { m in studio.updateConfig { $0.faceSelectorMode = m } }
                    )) {
                        ForEach(FaceSelectorMode.allCases) { mode in
                            Text(mode.title(lang)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 155)
                }

                HStack {
                    Text(lang.t("Face Order", "人脸排序规则"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: Binding(
                        get: { studio.config.faceSelectorOrder },
                        set: { o in studio.updateConfig { $0.faceSelectorOrder = o } }
                    )) {
                        ForEach(FaceSelectorOrder.allCases) { order in
                            Text(order.title(lang)).tag(order)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 155)
                }

                if studio.config.faceSelectorMode == .one {
                    HStack {
                        Text(lang.t("Target Face Index", "目标人脸序号"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Stepper(
                            "#\(studio.config.faceSelectorIndex + 1)",
                            value: Binding(
                                get: { studio.config.faceSelectorIndex },
                                set: { v in studio.updateConfig { $0.faceSelectorIndex = max(0, min(7, v)) } }
                            ),
                            in: 0...7
                        )
                        .font(.caption.monospacedDigit())
                        .controlSize(.small)
                    }
                }

                if studio.config.faceSelectorMode == .reference {
                    HStack(spacing: 8) {
                        if let refImg = studio.targetReferenceImage {
                            Image(nsImage: refImg)
                                .resizable()
                                .scaledToFill()
                                .frame(width: 34, height: 34)
                                .clipShape(RoundedRectangle(cornerRadius: 6))
                        }
                        Button(action: { studio.pickTargetReferenceFace() }) {
                            Label(lang.t("Pick Target Face", "选择目标人物照"), systemImage: "person.crop.rectangle.badge.plus")
                                .font(.caption)
                        }
                        .controlSize(.small)
                        if studio.targetReferenceImage != nil {
                            Button(lang.t("Clear", "清除")) { studio.clearTargetReferenceFace() }
                                .buttonStyle(.plain)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                    sliderRow(title: lang.t("Reference Face Distance", "目标匹配距离阈值"), valueText: String(format: "%.2f", studio.config.referenceFaceDistance), value: Binding(get: { studio.config.referenceFaceDistance }, set: { v in studio.updateConfig { $0.referenceFaceDistance = v } }), range: 0.15...1.40)
                }

                Divider()
                sliderRow(title: lang.t("Detector Score Threshold", "人脸检测置信度阈值"), valueText: String(format: "%.2f", studio.config.faceDetectorScore), value: Binding(get: { studio.config.faceDetectorScore }, set: { v in studio.updateConfig { $0.faceDetectorScore = v } }), range: 0.05...0.95)
                sliderRow(title: lang.t("Min Face Size Filter", "最小人脸尺寸过滤"), valueText: "\(Int(studio.config.minFaceSizeRatio * 100))%", value: Binding(get: { studio.config.minFaceSizeRatio }, set: { v in studio.updateConfig { $0.minFaceSizeRatio = v } }), range: 0.0...0.25)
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
                sliderRow(title: lang.t("Gaze Vertical", "视线上下"), valueText: String(format: "%+.2f", studio.config.editGazeV), value: Binding(get: { studio.config.editGazeV }, set: { v in studio.updateConfig { $0.editGazeV = v } }), range: -1.0...1.0)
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
                Label(lang.t("Frame Colorizer (DeOldify CoreML)", "老照片智能上色 (DeOldify CoreML)"), systemImage: "paintpalette")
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
            Label(lang.t("Frame Enhancer & Debugger", "全画面超分与调试工具"), systemImage: "wand.and.stars")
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

            if studio.config.frameEnhancerModel != .none {
                sliderRow(title: lang.t("Frame Enhancer Blend", "超分融合强度"), valueText: "\(Int(studio.config.frameEnhancerBlend * 100))%", value: Binding(get: { studio.config.frameEnhancerBlend }, set: { v in studio.updateConfig { $0.frameEnhancerBlend = v } }), range: 0.1...1.0)
            }

            toggleRow(lang.t("Face Debugger Overlay", "人脸调试叠加 (Face Debugger)"), isOn: Binding(get: { studio.config.debuggerEnabled }, set: { v in studio.updateConfig { $0.debuggerEnabled = v } }))

            if studio.config.debuggerEnabled {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 85), spacing: 5)], spacing: 5) {
                    ForEach(FaceDebuggerItem.allCases) { item in
                        let on = studio.config.debuggerItems.contains(item)
                        Button(action: {
                            studio.updateConfig { cfg in
                                if cfg.debuggerItems.contains(item) {
                                    if cfg.debuggerItems.count > 1 { cfg.debuggerItems.remove(item) }
                                } else {
                                    cfg.debuggerItems.insert(item)
                                }
                            }
                        }) {
                            Text(item.title(lang))
                                .font(.caption2.weight(on ? .semibold : .regular))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 3)
                                .background(on ? Color.indigo.opacity(0.22) : Color.secondary.opacity(0.10))
                                .foregroundStyle(on ? .indigo : .secondary)
                                .clipShape(RoundedRectangle(cornerRadius: 6))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Output Creation & Video Trim Card (FaceFusion output_creation & trim_frame)

    private var outputSettingsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button(action: { withAnimation(.easeInOut(duration: 0.15)) { studio.expandOutput.toggle() } }) {
                HStack {
                    Label(lang.t("Output & Video Trim", "导出参数与片段裁剪"), systemImage: "film.circle")
                        .font(.subheadline.bold())
                    Spacer()
                    Text("Q\(studio.config.videoQuality) · \(studio.config.outputResolutionLimit.rawValue)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Image(systemName: studio.expandOutput ? "chevron.down" : "chevron.right")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if studio.expandOutput {
                if studio.workspaceMode == .video {
                    sliderRow(title: lang.t("Output Video Quality", "视频导出画质 (码率)"), valueText: "\(studio.config.videoQuality)%", value: Binding(get: { Double(studio.config.videoQuality) }, set: { v in studio.updateConfig { $0.videoQuality = Int(v.rounded()) } }), range: 10...100)

                    HStack {
                        Text(lang.t("Resolution Limit", "导出分辨率上限"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Picker("", selection: Binding(
                            get: { studio.config.outputResolutionLimit },
                            set: { r in studio.updateConfig { $0.outputResolutionLimit = r } }
                        )) {
                            ForEach(OutputResolutionLimit.allCases) { r in
                                Text(r.title(lang)).tag(r)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 145)
                    }

                    toggleRow(lang.t("Keep Original Audio", "保留视频原音轨"), isOn: Binding(get: { studio.config.keepAudio }, set: { v in studio.updateConfig { $0.keepAudio = v } }))

                    Divider()

                    toggleRow(lang.t("Trim Video Time Range", "仅处理指定时间段 (Trim)"), isOn: Binding(get: { studio.config.trimEnabled }, set: { v in studio.updateConfig { $0.trimEnabled = v } }))

                    if studio.config.trimEnabled {
                        let maxDur = max(studio.videoDurationSec, 10.0)
                        sliderRow(
                            title: lang.t("Trim Start (sec)", "开始时间（秒）"),
                            valueText: String(format: "%.1fs", studio.config.trimStartSec),
                            value: Binding(
                                get: { min(studio.config.trimStartSec, maxDur) },
                                set: { v in
                                    studio.updateConfig { cfg in
                                        cfg.trimStartSec = v
                                        if cfg.trimEndSec > 0 && cfg.trimEndSec <= v + 0.1 {
                                            cfg.trimEndSec = min(maxDur, v + 1.0)
                                        }
                                    }
                                }
                            ),
                            range: 0.0...max(0.5, maxDur - 0.5)
                        )
                        sliderRow(
                            title: lang.t("Trim End (sec, 0=Full)", "结束时间（秒，0=到结尾）"),
                            valueText: studio.config.trimEndSec <= 0.05
                                ? lang.t("End", "结尾")
                                : String(format: "%.1fs", studio.config.trimEndSec),
                            value: Binding(
                                get: { min(studio.config.trimEndSec, maxDur) },
                                set: { v in studio.updateConfig { $0.trimEndSec = v } }
                            ),
                            range: 0.0...maxDur
                        )
                    }
                } else {
                    HStack {
                        Text(lang.t("Photo Format", "图片导出格式"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Picker("", selection: Binding(
                            get: { studio.config.photoExportFormat },
                            set: { f in studio.updateConfig { $0.photoExportFormat = f } }
                        )) {
                            ForEach(PhotoExportFormat.allCases) { f in
                                Text(f.title(lang)).tag(f)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 145)
                    }

                    if studio.config.photoExportFormat == .jpeg {
                        sliderRow(title: lang.t("JPEG Quality", "JPEG 压缩质量"), valueText: "\(studio.config.photoExportQuality)%", value: Binding(get: { Double(studio.config.photoExportQuality) }, set: { v in studio.updateConfig { $0.photoExportQuality = Int(v.rounded()) } }), range: 50...100)
                    }
                }
            }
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
                    Label(
                        (!studio.config.swapEnabled && studio.config.colorizerEnabled)
                            ? lang.t("Colorize", "开始上色")
                            : (studio.config.swapEnabled && studio.config.colorizerEnabled
                               ? lang.t("Swap & Colorize", "换脸 + 上色")
                               : lang.t("Swap Face", "换脸")),
                        systemImage: (!studio.config.swapEnabled && studio.config.colorizerEnabled) ? "paintpalette.fill" : "person.crop.circle"
                    )
                    .fontWeight(.semibold)
                }
                .buttonStyle(.borderedProminent)
                .tint(.indigo)
                .disabled(
                    studio.photoOriginal == nil ||
                    studio.isProcessingPhoto ||
                    !studio.modelsReady ||
                    (studio.config.swapEnabled && studio.sourceFaces.count != 1) ||
                    (!studio.config.swapEnabled && !studio.config.colorizerEnabled && studio.config.enhancerModel == .none && studio.config.bgRemoverModel == .none && studio.config.frameEnhancerModel == .none)
                )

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

                    if studio.videoHeadSwapEngineMode == .fastDriven {
                        Toggle(isOn: Binding(
                            get: { studio.config.headSwapAutoReanchorOnCut },
                            set: { v in studio.updateConfig { $0.headSwapAutoReanchorOnCut = v } }
                        )) {
                            Label(
                                lang.t("Scene Cut Re-Anchor", "转场自动重锚"),
                                systemImage: "film.stack"
                            )
                            .font(.caption.weight(.medium))
                        }
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        .disabled(studio.isProcessingVideo)

                        if studio.config.headSwapAutoReanchorOnCut {
                            Slider(
                                value: Binding(
                                    get: { studio.config.headSwapSceneCutThreshold },
                                    set: { v in studio.updateConfig { $0.headSwapSceneCutThreshold = v } }
                                ),
                                in: 0.08...0.32
                            )
                            .controlSize(.small)
                            .frame(width: 72)
                            .disabled(studio.isProcessingVideo)
                            .help(lang.t("Lower = more sensitive to subtle cuts/transitions", "数值越低对转场/切镜越敏感（默认 0.15）"))
                            Text(String(format: "%.2f", studio.config.headSwapSceneCutThreshold))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .frame(width: 30, alignment: .trailing)
                        }
                    }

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
