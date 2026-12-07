# FaceFusionMac Studio

> **Native Apple Silicon macOS Face Swap & AI Media Studio** built with **SwiftUI + CoreML (ANE FP16) + Metal (`MTKView`) + Accelerate (`vDSP`)**.
>
> 专为 Apple Silicon（M1 / M2 / M3 / M4 / M5）打造的纯原生 macOS 实时换脸与 AI 影像工作台，零 WebUI、零云端上传、100% 本地离线运行。

---

## ✨ Core Features / 核心特性

- **🎥 实时摄像头换脸（Live Webcam Studio）**
  - 原生 `AVCaptureSession` + `MTKView` Metal 零拷贝渲染管线
  - 320px Vision 人脸关键点检测 + EMA 防抖平滑 + `vDSP` SIMD 向量化张量预处理
  - 支持 9 款原生 CoreML FP16 换脸模型热切换（HyperSwap 1A/1B/1C、SimSwap 256、InSwapper 128、Ghost 1/2/3、Blendswap）
  - 支持 Reinhard 肤色自适应迁移 + BiSeNet-34 智能人脸遮罩（避开眼镜、刘海、手部遮挡）

- **🖼️ 图片工坊（Photo Studio）**
  - 多参考人脸自动融合（Multi-Source ArcFace Embedding Averaging）
  - 自动 EXIF 方向矫正（完美支持 iPhone 竖拍照片）
  - 支持多脸选择策略（最大脸 / 全部人脸 / 最左 / 最右）
  - 可选串联：**GFPGAN 1.4 512×512 高清人脸修复**、**MODNet / RMBG 1.4 抠图换背景**、**RealESRGAN 2× 分块超分**，以及通过本地桥接支持 **DDColor 上色**、**FRAN 年龄变换**、**LivePortrait 3D 表情微调**

- **🎬 视频工坊（Video Studio）**
  - 3 帧有界异步生产-消费流水线（CoreML ANE 推理与 Apple VideoToolbox H.264/HEVC 硬件编码并行）
  - 自动处理 iPhone 竖屏旋转视频（`preferredTransform` → `CGImagePropertyOrientation`）
  - 原生 CoreML **Wav2Lip 96** 口型同步（支持导入外部 MP3/WAV/M4A 音频并自动混流进导出 MP4，非原生编码自动转码 192kbps AAC）

- **🛡️ 本地离线 NSFW 安全防护（Built-in Local NSFW Guard）**
  - 内置 Marqo `nsfw_2`（Apache-2.0）转制的原生 CoreML FP16 模型（`NSFWGuard.mlpackage`，Apple Silicon 实测 **2.9 ms / 帧**）
  - 全链路离线拦截：参考人脸上传、目标图片载入、视频导出（每秒抽帧校验）及实时摄像头预览均内置本地安全审核，拦截违规内容且**不上传任何图片到云端**

---

## 📋 Requirements / 运行环境

- **macOS 14.0+**（Apple Silicon M1 / M2 / M3 / M4 / M5 推荐）
- **Swift 5.9+ / Command Line Tools**（或 Xcode 15+）
- **Python 3.10–3.12**（仅用于首次将 ONNX 模型转换为原生 CoreML `.mlpackage`）

---

## 🛠️ Quick Start / 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
```

### 2. 转换原生 CoreML 模型（仅首次需要）

本仓库不包含大型第三方模型权重（`Models/` 已在 `.gitignore` 中忽略）。请先准备 FaceFusion 的 ONNX 权重目录，然后运行 `scripts/` 下的转换脚本：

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

> **提示**：你也可以通过环境变量 `FACEFUSION_MODELS_DIR` 自定义模型目录路径；若需使用 DDColor / FRAN / LivePortrait 桥接，可设置 `FACEFUSION_PYTHON` 指向包含 `onnxruntime` 的 Python 解释器。

### 3. 编译并打包 `.app`

```bash
swift build -c release
bash scripts/bundle_app.sh
open FaceFusionMac.app
```

---

## 📁 Project Structure / 项目结构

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
│   └── PipelineModels.swift           # 9 款换脸模型与处理器配置定义
└── scripts/
    ├── bundle_app.sh                  # 轻量 .app 打包与本地签名脚本
    ├── convert_models.py              # ArcFace / CrossFace / SimSwap CoreML 转换
    ├── convert_all_swappers.py        # 全部 9 款换脸模型 CoreML 转换
    ├── convert_enhancers.py           # GFPGAN / FaceParser / MODNet / RMBG / ESRGAN 转换
    ├── convert_nsfw.py                # Marqo nsfw_2 -> CoreML NSFWGuard 转换
    └── native_onnx_bridge.py          # 本地后台推理桥接脚本
```

---

## ⚠️ Ethical Use & License / 合规声明与开源协议

- 本项目源码采用 [MIT License](LICENSE) 开源。
- 所转换的第三方预训练模型权重（如 InsightFace、GFPGAN、RealESRGAN、Wav2Lip、Marqo NSFW 等）归原作者所有并受其各自开源协议约束，本仓库不直接分发任何第三方权重文件。
- **请勿将本项目用于任何违法、侵权、造谣、诈骗或未经授权的他人肖像处理用途**。使用本软件即表示你同意自行承担全部法律与合规责任。
