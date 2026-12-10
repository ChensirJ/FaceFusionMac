# FaceFusionMac Studio

<p align="center">
  <strong>简体中文</strong> | <a href="README.en.md">English</a>
</p>

> **专为 Apple Silicon 打造的纯原生 macOS 换脸 / 换头与 AI 影像工作台**，基于开源项目 [FaceFusion](https://github.com/facefusion/facefusion) 二次开发，采用 **SwiftUI + CoreML (ANE FP16) + Metal + Accelerate** 构建。
>
> 零 WebUI、零云端上传、100% 本地离线运行，内置 **本地离线 NSFW 安全拦截**，支持界面右上角一键切换 **中文 / English**。

---

## 📦 下载与小白安装指南（v1.0.9 Beta）

[下载 v1.0.9 Beta（轻量版 DMG）](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.9-beta) · [下载稳定版](https://github.com/ChensirJ/FaceFusionMac/releases/latest)

### 第一步：安装轻量版 DMG（开箱即可玩「换脸」，无需配环境）

> **系统要求**：macOS 14.0 或更新版本 + Apple Silicon（M1 / M2 / M3 / M4 / M5 芯片 Mac）。

1. 前往 Releases 下载 `FaceFusionMac-v1.0.9-beta-macos-arm64.dmg`（可选：顺手下载同名 `.sha256` 文件放在同一文件夹，在终端运行 `shasum -a 256 -c FaceFusionMac-v1.0.9-beta-macos-arm64.dmg.sha256` 校验完整性）。
2. 双击打开 DMG，把 **FaceFusionMac Beta** 拖进右侧的「应用程序（Applications）」文件夹，然后推出磁盘映像。（如果之前装过旧版，请先退出旧版再替换）
3. **首次打开若提示“无法验证开发者 / 已损坏”**（因开源应用采用本地临时签名、未购买 Apple 公证证书），只需在「终端」执行下面一行命令放行即可：
   ```bash
   xattr -cr "/Applications/FaceFusionMac Beta.app"
   ```
   然后双击打开 App！
4. **立刻上手「换脸」**：
   - 在左侧「参考人脸」拖入一张清晰的正面照片；
   - 在右侧「图片工坊」拖入目标照片；
   - 点击 **「换脸」**（本测试版默认内置 **HyperSwap 1A 256**），用 **「对比原图」** 查看效果，满意后点击 **「导出」**。

> **轻量版 DMG 已内置 9 个原生 CoreML 组件**：`ArcFace`、`FaceParser`、`HyperSwap 1A 256`、`GFPGAN 1.4`、`MODNet`、`RMBG 1.4`、`RealESRGAN 2×`、`Wav2Lip 96`、`NSFW Guard`。**只用「换脸」完全不需要配置任何 Python 环境！**

---

### 🤔「换脸」和「换头」有什么区别？

| 功能 | 替换范围 | 速度与门槛 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **✨ 换脸（Face Swap）** | 替换**五官 + 脸颊/下颌轮廓**（v1.0.9 新增轮廓自适应），保留原图发型、耳朵、衣服与背景 | **秒出 · 开箱即用**（轻量 DMG 直接支持） | 原图发型与脸型本身比较搭，追求高清快速 |
| **🤯 换头（Head Swap）** | 替换**整颗头（五官 + 脸型 + 发型 + 发际线）**，只保留原图脖子以下身体、衣服、姿势与光线 | **稍慢 · 需配置本地环境**（约 6 GB） | 脸型差异大、长短发切换、想连发型一起换 |

---

### 第二步（可选）：小白一步步配置轻量包的本地「换头」环境

如果你只用「换脸」，可以直接跳过本节。如果想在轻量版里开启 **「换头（FLUX.2 Klein 4B）」**，按下面 5 步照抄命令就能配好：

#### 1. 安装 Python 3.12
前往 [python.org](https://www.python.org/downloads/macos/) 下载并安装 **macOS 版 Python 3.12**（已测版本 `Python 3.12.10`）。安装完成后在终端确认：
```bash
python3.12 --version
```

#### 2. 创建 `HeadRuntime` 目录并安装 `mflux`
打开 macOS「终端」，逐行复制执行（建议把环境放在固定目录，比如 `~/FaceFusionHeadRuntime`）：
```bash
mkdir -p ~/FaceFusionHeadRuntime
cd ~/FaceFusionHeadRuntime

# 创建虚拟环境并安装 mflux 0.24.0（自动包含 mlx）
python3.12 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install "mflux==0.24.0"
```

#### 3. 放入本地模型权重文件
轻量包不会自动联网下载大模型，请将你准备好的 **FLUX.2 Klein 4B 4-bit** 权重文件夹和 **换头 LoRA 适配器** 放入 `~/FaceFusionHeadRuntime/`，确保最终目录结构与下面**完全一致**：

```text
~/FaceFusionHeadRuntime/
├── venv/
│   └── bin/
│       ├── python                      # 必须可执行
│       └── mflux-generate-flux2-edit   # pip 安装 mflux 后自动生成
├── klein-4b-4bit/                      # 本地 FLUX.2 Klein 4B 4-bit 模型目录（含权重分片与 config）
└── head-swap.safetensors               # 换头 LoRA 权重文件
```

#### 4. 一键自检环境是否完整
在终端运行下面这段检查命令，如果输出 `✅ 环境检查通过` 就说明万事俱备：
```bash
RT="$HOME/FaceFusionHeadRuntime"
test -x "$RT/venv/bin/python" && \
test -f "$RT/venv/bin/mflux-generate-flux2-edit" && \
test -d "$RT/klein-4b-4bit" && \
test -f "$RT/head-swap.safetensors" && \
"$RT/venv/bin/python" -c "import mlx.core, mflux; print('✅ 环境检查通过, mlx =', mlx.core.__version__)" \
|| echo "❌ 缺少文件，请对照上面的目录结构核对"
```

#### 5. 启动 App 使用「换头」
先退出正在运行的 App，再在终端运行以下命令启动（注意把路径里的 `$HOME` 保持原样即可自动展开为绝对路径）：
```bash
FACEFUSION_HEAD_RUNTIME="$HOME/FaceFusionHeadRuntime" \
  "/Applications/FaceFusionMac Beta.app/Contents/MacOS/FaceFusionMac"
```
> **小技巧（以后双击图标也能直接用换头）**：如果你不想每次都在终端启动，可以执行下面这行命令把路径永久写进 App 配置：
> ```bash
> defaults write "/Applications/FaceFusionMac Beta.app/Contents/Info.plist" FaceFusionHeadRuntime "$HOME/FaceFusionHeadRuntime"
> ```

**常见问题排查：**
- **提示「本地换头运行环境不完整」**：检查第 3 步里的 4 个路径名称是否完全一致（大小写敏感），以及 `venv/bin/python` 是否有可执行权限。
- **加载后生成失败**：运行第 4 步自检命令，确认 `mlx.core` 和 `mflux` 能正常导入，且 `klein-4b-4bit/` 内的模型分片未损坏。
- **已知限制**：「换头」需要本地跑多轮扩散生成，速度比「换脸」慢；v1.0.9 Beta 已大幅减少耳侧与下颌残边，但复杂长发与发际线处仍可能有轻微痕迹。

---

## 🖼️ 界面预览

### 实时摄像头（稳定版 · Live Webcam Studio）
![实时摄像头](docs/ui_zh_webcam.png)

### 图片工坊 & 视频工坊
| 图片工坊（Photo Studio） | 视频工坊（Video Studio） |
| :---: | :---: |
| ![图片工坊](docs/ui_zh_photo.png) | ![视频工坊](docs/ui_zh_video.png) |

---

## ✨ 核心特性

- **🖼️ 图片工坊（Photo Studio）**
  - 多参考人脸自动融合（Multi-Source ArcFace 512 维特征均值融合）
  - v1.0.9 新增面部轮廓自适应迁移（`PhotoFaceContour`），自然融合脸颊与下颌线
  - 支持可选本地 **FLUX.2 Klein 4B 换头**，连发型与脸型轮廓整颗替换
  - 自动 EXIF 方向矫正（完美支持 iPhone 竖拍照片）
  - 可串联：**GFPGAN 1.4 高清人脸修复**、**MODNet / RMBG 1.4 抠图换背景**、**RealESRGAN 2× 超分**

- **🎬 视频工坊（Video Studio）**
  - 3 帧有界异步流水线（CoreML ANE 推理与 VideoToolbox H.264/HEVC 硬件编码并行）
  - 自动矫正手机竖屏旋转视频；内置原生 CoreML **Wav2Lip 96** 口型同步（支持外部音轨混流与 AAC 自动转码）

- **🎥 实时摄像头（稳定版）**
  - 原生 `AVCaptureSession` + `MTKView` Metal 零拷贝渲染，320px Vision 关键点检测 + EMA 防抖平滑

- **🛡️ 内置本地离线 NSFW 安全防护**
  - 内置 Marqo `nsfw_2`（Apache-2.0）转制的原生 CoreML FP16 模型（`NSFWGuard.mlpackage`，实测 **~2.9 ms / 帧**）
  - 上传参考图、载入目标图、视频导出均在本地自动拦截违规内容，**不上传任何图片到云端**

---

## 🛠️ 开发者从源码编译

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
swift build -c release
bash scripts/bundle_app.sh
open FaceFusionMac.app
```

> 如需自行从 ONNX 转换 CoreML `.mlpackage` 模型，可参考 `scripts/convert_*.py`，通过 `FACEFUSION_MODELS_SRC` 指定源目录即可。

---

## ⚠️ 合规声明与开源协议

- 本项目源码采用 [MIT License](LICENSE) 开源；所转换的第三方预训练权重归原作者所有并受其各自协议约束，本仓库源码不包含第三方权重文件。
- **请务必遵守法律法规！本项目仅限本人自拍娱乐、技术学习与合法授权的创意用途，严禁用于任何未经他人授权的肖像处理、恶搞、造谣、低俗或违法用途。**

---

## ☕ 请作者喝杯咖啡

如果这个免费开源的原生 Mac 工具帮到了你，欢迎扫码赞赏支持持续更新和维护，感谢各位大佬！

<p align="center">
  <img src="docs/sponsor.jpg" width="260" alt="赞赏码" />
</p>
