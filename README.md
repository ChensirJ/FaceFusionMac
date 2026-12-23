# FaceFusionMac Studio

<p align="center">
  <strong>简体中文</strong> | <a href="README.en.md">English</a>
</p>

> **专为 Apple Silicon（M1–M5）打造的纯原生 macOS 换脸 / 换头与 AI 影像工作台**，基于 [FaceFusion](https://github.com/facefusion/facefusion) 使用 **SwiftUI + CoreML (ANE FP16) + Metal + Accelerate** 构建。100% 本地离线运行，内置 **NSFW 安全拦截**，支持一键切换 **中文 / English**。

## 🖼️ 界面预览（v1.0.12）

| 图片工坊（Photo Studio） | 视频工坊（Video Studio） |
| :---: | :---: |
| ![图片工坊](docs/ui_zh_photo.png) | ![视频工坊](docs/ui_zh_video.png) |

---

## 📦 下载与安装（v1.0.12）

[下载 v1.0.12 DMG](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.12) · [全部 Releases](https://github.com/ChensirJ/FaceFusionMac/releases)

> **系统要求**：macOS 14.0+ · Apple Silicon Mac。DMG 已内置 10 个原生 CoreML 模型（含 **DeOldify 老照片上色**），**图片/视频换脸与老照片上色均开箱即用，无需配置 Python**。

1. 下载 `FaceFusionMac-v1.0.12-macos-arm64.dmg`，双击将 **FaceFusionMac.app** 拖入「应用程序（Applications）」。
2. 首次打开若提示「无法验证开发者 / 已损坏」，在终端执行放行：
   ```bash
   xattr -cr "/Applications/FaceFusionMac.app"
   ```
3. 拖入参考人脸与目标图片/视频即可开始处理。

---

## ✨ 核心特性

- **🎛️ 完整 FaceFusion 参数与场景预设（Presets）**
  - **图片 / 视频独立场景预设**：按工作区自动切换专属预设（图片内置 8 套、视频内置 9 套，含「转场/频繁转头」「老照片/老视频上色」「多转场 Vlog 换头」等），支持自定义**另存、覆盖、删除、重置**及 **JSON 导入/导出**。
  - **原生 CoreML 老照片/老视频上色（DeOldify FP16）**：零 Python 依赖开箱即用，保留原图 100% 高清亮度细节，支持**无需参考人脸单独一键上色**，也可与换脸串联。
  - **Face Swapper & Masker**：支持 **Pixel Boost（256 / 512 2× 像素增强）**、Reinhard 肤色迁移强度、视频防抖平滑、`Oval / Box / Region` 多选遮罩、四边裁剪边距与 BiSeNet 12 类语义区域开关。
  - **Face Detector & Selector**：支持 `One（按排序选第 N 张脸）`、`Many（全部人脸）`、`Reference Match（目标人物照 + ArcFace 距离匹配）`、8 种排序规则、置信度与最小人脸尺寸过滤。
  - **导出与裁剪**：支持视频时间段裁剪（Trim）、码率画质、分辨率上限、音轨开关、PNG/JPEG 质量与 Face Debugger 5 项调试叠加。
- **🖼️ 图片工坊 & 🎬 视频工坊**
  - 多参考人脸 ArcFace 特征均值融合 + 512px `FaceParser` 语义遮罩 + 面部轮廓自适应。
  - 可串联 **GFPGAN 1.4 高清修复**、**Wav2Lip 96 口型同步**、**LivePortrait 3D 表情/姿态微调**、**MODNet / RMBG 1.4 抠图换背景**、**RealESRGAN 2× 超分**。
  - VideoToolbox H.264 / HEVC 异步硬件编码流水线，自动矫正手机竖屏旋转视频并保留原音轨。
- **🤯 本地换头与多转场自适应（可选）**
  - **图片换头**：本地 FLUX.2 Klein 4B 常驻进程，3 档画质/速度（448px / 512px / 608px），目标帧戴眼镜时自动去镜。
  - **视频换头**：支持 **LivePortrait 3D 驱动（转场自动重锚 + 动态追踪原视频实时背景 + CoreML/ANE 加速 + 无压缩原始帧传输）** 与 **逐帧扩散精修**。
- **🛡️ 离线 NSFW 安全防护**
  - 内置 Marqo `nsfw_2` CoreML FP16 模型（~2.9 ms/帧），所有图片与视频检测均在本地完成。

---

## 🧩 可选：配置本地换头环境（`HeadRuntime`）

仅使用「换脸」可跳过此步。如需开启 **图片/视频换头**，准备 Python 3.12 并执行：

```bash
mkdir -p ~/FaceFusionHeadRuntime/live_portrait && cd ~/FaceFusionHeadRuntime
python3.12 -m venv venv
./venv/bin/python -m pip install -U pip "mflux==0.24.0" onnxruntime opencv-python-headless

# 下载 LivePortrait 4 个 ONNX 驱动模型（约 340 MB）
for f in live_portrait_feature_extractor.onnx live_portrait_motion_extractor.onnx live_portrait_generator.onnx live_portrait_stitcher.onnx; do
  curl -fL "https://huggingface.co/facefusion/models-3.0.0/resolve/main/$f" -o live_portrait/$f
done
```

再将 `klein-4b-4bit/` 与 `head-swap.safetensors` 放入 `~/FaceFusionHeadRuntime/`，App 启动后会自动识别（也可在视频换头栏点击「选择换头环境…」手动指定）。

---

## 🛠️ 从源码编译

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
swift build -c release
bash scripts/bundle_app.sh --with-models
```

---

## ⚠️ 开源协议与合规声明

- 本项目源码采用 [MIT License](LICENSE) 开源，不包含第三方模型权重。
- **请严格遵守法律法规，仅限本人自拍娱乐、技术学习与合法授权用途，严禁用于未经授权的肖像处理或违法用途。**

## ☕ 赞赏支持

<p align="center">
  <img src="docs/sponsor.jpg" width="240" alt="赞赏码" />
</p>
