# FaceFusionMac Studio

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

> **专为 Apple Silicon 打造的纯原生 macOS 实时换脸与 AI 影像工作台**，基于 **SwiftUI + CoreML (ANE FP16) + Metal (`MTKView`) + Accelerate (`vDSP`)** 构建。
>
> 零 WebUI、零云端上传、100% 本地离线运行，充分发挥 M1 / M2 / M3 / M4 / M5 芯片的神经网络引擎与统一内存性能，并支持界面右上角一键切换 **English / 简体中文**。

---

## v1.0.9 Beta（Apple Silicon）

FaceFusionMac 基于开源项目 [FaceFusion](https://github.com/facefusion/facefusion) 二次开发。

[下载 v1.0.9 Beta](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.9-beta) · [下载稳定版](https://github.com/ChensirJ/FaceFusionMac/releases/latest)

### 安装和测试轻量版

1. 在运行 macOS 14 或更新版本的 Apple Silicon Mac 上，从测试版 Release 下载 `FaceFusionMac-v1.0.9-beta-macos-arm64.dmg`。把同名 `.sha256` 文件放到同一目录，并在该目录运行 `shasum -a 256 -c FaceFusionMac-v1.0.9-beta-macos-arm64.dmg.sha256` 校验。
2. 打开 DMG，将 **FaceFusionMac Beta** 拖入「应用程序」，然后推出磁盘映像。替换前先退出正在运行的旧版。应用采用临时签名，未经过 Apple 公证。
3. 在「图片工坊」添加参考照片，再选择目标照片。建议先点「换脸」，用「对比原图」检查，再导出图片。本测试版请先用随包的 **HyperSwap 1A 256**，旧界面中的其他模型选项可能需要额外文件。测试版没有实时摄像头入口，下方截图和功能列表对应稳定版。

DMG 随包提供 **9 个 Core ML 组件**：ArcFace、FaceParser、HyperSwap 1A 256、GFPGAN 1.4、MODNet、RMBG 1.4、RealESRGAN 2×、Wav2Lip 96、NSFW Guard。这**不是 9 个换脸模型**。「换脸」可用随包模型，不需要另配 Python 换头环境。

### 可选：用已有的本地环境启用「换头」

```text
HeadRuntime/
├── venv/bin/python
├── venv/bin/mflux-generate-flux2-edit
├── klein-4b-4bit/
└── head-swap.safetensors
```

已测环境使用 Python 3.12 和 mflux 0.24.0，还需要兼容的本地 FLUX.2 Klein 4B 4-bit 权重和换头适配器。轻量 DMG 不包含这些文件，也不会自动下载。配置后先退出 App，再从终端用运行环境的绝对路径启动：

```bash
FACEFUSION_HEAD_RUNTIME="/绝对路径/HeadRuntime" \
  "/Applications/FaceFusionMac Beta.app/Contents/MacOS/FaceFusionMac"
```

如果提示「本地换头运行环境不完整」，检查上面的四个路径，并确认 `venv/bin/python` 可执行。如果加载后生成失败，检查本地环境能否导入 `mlx.core` 和 `mflux`，以及模型分片是否齐全。不配置这些文件也可以继续用「换脸」。

**已知限制：**「换头」要跑多轮本地生成，比「换脸」慢。v1.0.9 Beta 减少了耳侧和下颌的残边，但发际线和复杂长发仍可能有痕迹。后续发丝抠图和背景修补实验不在这个包里。

---

## 🖼️ 界面预览

### 实时摄像头（Live Webcam Studio）
![实时摄像头](docs/ui_zh_webcam.png)

### 图片工坊 & 视频工坊
| 图片工坊（Photo Studio） | 视频工坊（Video Studio） |
| :---: | :---: |
| ![图片工坊](docs/ui_zh_photo.png) | ![视频工坊](docs/ui_zh_video.png) |

---

## ✨ 核心特性

- **🎥 实时摄像头换脸（Live Webcam Studio）**
  - 原生 `AVCaptureSession` + `MTKView` Metal 零拷贝 GPU 渲染管线
  - 320px Apple Vision 人脸关键点检测 + EMA 防抖平滑 + `vDSP` SIMD 向量化张量预处理
  - 支持 9 款原生 CoreML FP16 换脸模型热切换（HyperSwap 1A/1B/1C、SimSwap 256、InSwapper 128、Ghost 1/2/3、Blendswap）
  - 支持 Reinhard 肤色自适应迁移 + BiSeNet-34 智能人脸遮罩（自动避开眼镜、刘海、手部遮挡）

- **🖼️ 图片工坊（Photo Studio）**
  - 多参考人脸自动融合（Multi-Source ArcFace 512 维特征均值融合）
  - 自动 EXIF 方向矫正（完美支持 iPhone 竖拍照片）
  - 支持多脸选择策略（最大脸 / 全部人脸 / 最左 / 最右）
  - 可自由串联：**GFPGAN 1.4 512×512 高清人脸修复**、**MODNet / RMBG 1.4 抠图换背景**、**RealESRGAN 2× 分块超分**，以及通过本地桥接支持 **DDColor 上色**、**FRAN 年龄变换**、**LivePortrait 3D 表情微调**

- **🎬 视频工坊（Video Studio）**
  - 3 帧有界异步生产-消费流水线（CoreML ANE 推理与 Apple VideoToolbox H.264/HEVC 硬件编码并行执行）
  - 自动矫正 iPhone 等手机拍摄的竖屏旋转视频（`preferredTransform` → `CGImagePropertyOrientation`）
  - 原生 CoreML **Wav2Lip 96** 口型同步（支持导入外部 MP3/WAV/M4A 音频并自动混流进导出 MP4，非原生编码自动转码 192kbps AAC）

- **🛡️ 内置本地离线 NSFW 安全防护（Built-in Local NSFW Guard）**
  - 内置 Marqo `nsfw_2`（Apache-2.0）转制的原生 CoreML FP16 模型（`NSFWGuard.mlpackage`，Apple Silicon 实测 **2.9 ms / 帧**）
  - 全链路离线拦截：参考人脸上传、目标图片载入、视频导出（每秒抽检 1 帧）及实时摄像头预览均内置本地安全审核，**不上传任何图片到云端**

---

## 📋 运行环境

- **macOS 14.0+**（推荐 Apple Silicon M1 / M2 / M3 / M4 / M5）
- **Swift 5.9+ / Command Line Tools**（或 Xcode 15+）
- **Python 3.10–3.12**（仅用于首次将 ONNX 模型转换为原生 CoreML `.mlpackage`）

---

## 🛠️ 快速开始

使用 Apple Silicon Mac 时，可以从 [GitHub Releases](https://github.com/ChensirJ/FaceFusionMac/releases/latest) 下载完整 DMG。打开后，将 **FaceFusionMac** 拖入「应用程序」，模型会随应用一起安装。应用采用临时签名，尚未经过 Apple 公证。

如需从源码构建，请按以下步骤操作。

### 1. 克隆仓库

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
```

### 2. 转换原生 CoreML 模型（仅首次需要）

本仓库不包含大型第三方模型权重（`Models/` 已在 `.gitignore` 中忽略）。请先准备好 ONNX 权重目录，然后运行 `scripts/` 下的转换脚本：

```bash
python3 -m venv .converter_venv
source .converter_venv/bin/activate
pip install torch onnx onnx2torch coremltools numpy

# 指定你的 ONNX 模型源目录
export FACEFUSION_MODELS_SRC="/path/to/facefusion/.assets/models"

# 转换核心换脸模型 + ArcFace + 增强/抠图/口型/NSFW 安全模型
python scripts/convert_models.py
python scripts/convert_all_swappers.py
python scripts/convert_enhancers.py
python scripts/convert_nsfw.py
```

转换完成后，`Models/` 目录下会生成对应的 `.mlpackage` 文件。App 首次加载时会自动编译缓存 `.mlmodelc`，后续启动秒开（< 0.3 秒）。

> **可选环境变量**：
> - `FACEFUSION_MODELS_DIR`：自定义 `Models/` 目录路径；
> - `FACEFUSION_PYTHON`：指定包含 `onnxruntime` 的 Python 解释器（用于 DDColor / FRAN / LivePortrait 本地桥接）。

### 3. 编译并打包 `.app`

```bash
swift build -c release
bash scripts/bundle_app.sh
open FaceFusionMac.app
```

---

## 📁 项目结构

```text
FaceFusionMac/
├── Package.swift                      # SwiftPM 工程配置
├── Sources/FaceFusionMac/
│   ├── FaceFusionMacApp.swift         # macOS 应用入口与退出生命周期清理
│   ├── ContentView.swift              # 3 模式原生 SwiftUI 工作台
│   ├── CameraController.swift         # 摄像头 / 图片 / 视频状态控制与管线调度
│   ├── CoreMLSwapEngine.swift         # 核心 CoreML + Accelerate + Metal 推理引擎
│   ├── FaceDetector.swift             # Apple Vision 320px 快速检测 + EMA 平滑
│   ├── MediaProcessor.swift           # 异步流水线视频读写、音轨混流与硬件编码
│   ├── MetalPreviewView.swift         # 零拷贝 MTKView 60 FPS GPU 预览视图
│   ├── AudioMelExtractor.swift        # vDSP FFT 80-band 梅尔频谱提取（Wav2Lip）
│   ├── NSFWGuard.swift                # 本地 CoreML FP16 NSFW 安全检测模块
│   ├── ONNXBridgeClient.swift         # 可选本地 Python 桥接（DDColor/FRAN/LivePortrait）
│   ├── ProcessorTypes.swift           # 9 款换脸模型与处理器配置定义
│   └── MathUtils.swift                # 5 点 Umeyama 相似变换与标准对齐模板
└── scripts/
    ├── bundle_app.sh                  # 轻量 .app 打包与本地签名脚本
    ├── convert_models.py              # ArcFace / CrossFace / SimSwap CoreML 转换
    ├── convert_all_swappers.py        # 全部 9 款换脸模型 CoreML 转换
    ├── convert_enhancers.py           # GFPGAN / FaceParser / MODNet / RMBG / ESRGAN 转换
    ├── convert_nsfw.py                # Marqo nsfw_2 -> CoreML NSFWGuard 转换
    └── native_onnx_bridge.py          # 本地后台推理桥接脚本
```

---

## ⚠️ 合规声明与开源协议

- 本项目源码采用 [MIT License](LICENSE) 开源。
- 第三方预训练模型权重（InsightFace、GFPGAN、RealESRGAN、Wav2Lip、Marqo NSFW 等）适用各自的许可。权重随完整 DMG 提供，Git 源码树不包含权重文件。
- **请勿将本项目用于任何违法、侵权、造谣、诈骗或未经授权的他人肖像处理用途**。使用本软件即表示你同意自行承担全部法律与合规责任。
