# FaceFusionMac Studio

<p align="center">
  <strong>简体中文</strong> | <a href="README.en.md">English</a>
</p>

> **专为 Apple Silicon 打造的纯原生 macOS 换脸 / 换头与 AI 影像工作台**，基于开源项目 [FaceFusion](https://github.com/facefusion/facefusion) 二次开发，采用 **SwiftUI + CoreML (ANE FP16) + Metal + Accelerate** 构建。
>
> 零 WebUI、零云端上传、100% 本地离线运行，内置 **本地离线 NSFW 安全拦截**，支持界面右上角一键切换 **中文 / English**。

---

## 📦 下载与小白安装指南（v1.0.11）

[下载 v1.0.11（轻量版 DMG）](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.11) · [查看全部 Releases](https://github.com/ChensirJ/FaceFusionMac/releases)

### 第一步：安装轻量版 DMG（开箱即可玩「图片/视频换脸」，无需配环境）

> **系统要求**：macOS 14.0 或更新版本 + Apple Silicon（M1 / M2 / M3 / M4 / M5 芯片 Mac）。

1. 前往 Releases 下载 `FaceFusionMac-v1.0.11-macos-arm64.dmg`（可选：下载同名 `.sha256` 文件放在同一文件夹，在终端运行 `shasum -a 256 -c FaceFusionMac-v1.0.11-macos-arm64.dmg.sha256` 校验完整性）。
2. 双击打开 DMG，把 **FaceFusionMac.app** 拖进右侧的「应用程序（Applications）」文件夹，然后推出磁盘映像。（如果之前装过旧版，请先退出旧版再替换）
3. **首次打开若提示“无法验证开发者 / 已损坏”**（因开源应用采用本地临时签名、未购买 Apple 公证证书），只需在「终端」执行下面一行命令放行即可：
   ```bash
   xattr -cr "/Applications/FaceFusionMac.app"
   ```
   然后双击打开 App！
4. **立刻上手「换脸」**：
   - 在左侧「参考人脸」拖入一张清晰的正面照片；
   - 在右侧「图片工坊」或「视频工坊」拖入目标照片 / MP4 视频；
   - 点击 **「换脸」** 或 **「开始处理并导出 MP4」**（默认内置 **HyperSwap 1A 256** + 512px `FaceParser` 语义遮罩 + 脸型轮廓自适应），正面特写建议开启 **GFPGAN 1.4 (512 高清修复)**。

> **轻量版 DMG 已内置 9 个原生 CoreML 组件**：`ArcFace`、`FaceParser`、`HyperSwap 1A 256`、`GFPGAN 1.4`、`MODNet`、`RMBG 1.4`、`RealESRGAN 2×`、`Wav2Lip 96`、`NSFW Guard`。**只用「图片换脸 / 视频换脸」完全不需要配置任何 Python 环境！**

---

### 🤔「换脸」和「换头」有什么区别？

| 功能 | 替换范围 | 速度与门槛 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **✨ 图片/视频换脸（Face Swap）** | 替换**五官 + 脸颊/下颌轮廓**（512px 语义遮罩 + 轮廓自适应），保留原图发型、耳朵、衣服与背景 | **极速 · 开箱即用**（轻量 DMG 直接支持） | 原图发型与脸型本身比较搭，追求高清快速 |
| **🤯 图片换头（Photo Head Swap）** | 替换**整颗头（五官 + 脸型 + 披肩长发 + 发际线）**，参考图无眼镜时自动清除原图眼镜、镜腿与反光 | **约 15–30 秒/张**（共享常驻进程，支持 3 档画质/速度） | 脸型差异大、长短发切换、去眼镜整头替换 |
| **🎬 视频换头（Video Head Swap）** | 支持 **LivePortrait 3D 神经驱动（转场自动重锚 + 动态追踪原视频背景 + CoreML 加速）** 与 **逐帧生成（短视频时序平滑）** | **CoreML/ANE 加速 + 原始帧零压缩传输**，需配置本地 `HeadRuntime` | 多转场 Vlog 换头、口播视频彻底去眼镜、换长发，或短视频整头精修 |

---

### 第二步（可选）：配置本地「换头 + LivePortrait 驱动」环境（`HeadRuntime`）

如果你只用「图片/视频换脸」，可以直接跳过本节。如果想开启 **图片换头（FLUX.2 Klein 4B）** 与 **视频换头（LivePortrait 3D 神经驱动）**，按下面 4 步即可完成配置：

#### 1. 安装 Python 3.12
前往 [python.org](https://www.python.org/downloads/macos/) 下载并安装 **macOS 版 Python 3.12**（已测版本 `Python 3.12.10`），安装后在终端确认：
```bash
python3.12 --version
```

#### 2. 创建 `~/FaceFusionHeadRuntime` 并安装依赖
打开 macOS「终端」，逐行复制执行（**v1.0.10 会自动识别 `~/FaceFusionHeadRuntime`，无需再敲启动命令**）：
```bash
mkdir -p ~/FaceFusionHeadRuntime
cd ~/FaceFusionHeadRuntime

# 创建虚拟环境并安装 mflux 0.24.0 + LivePortrait ONNX 依赖
python3.12 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install "mflux==0.24.0" onnxruntime opencv-python-headless
```

#### 3. 放入本地模型权重（FLUX.2 + 可选 LivePortrait）
将你准备好的 **FLUX.2 Klein 4B 4-bit** 权重文件夹和 **换头 LoRA** 放入 `~/FaceFusionHeadRuntime/`；如需使用视频换头的 **LivePortrait 驱动模式**，再将 4 个开源 LivePortrait ONNX 模型下载到 `live_portrait/` 子目录：

```bash
# 下载 LivePortrait 4 个 ONNX 驱动模型（约 340 MB）
mkdir -p ~/FaceFusionHeadRuntime/live_portrait
for f in live_portrait_feature_extractor.onnx live_portrait_motion_extractor.onnx live_portrait_generator.onnx live_portrait_stitcher.onnx; do
  curl -fL "https://huggingface.co/facefusion/models-3.0.0/resolve/main/$f" -o ~/FaceFusionHeadRuntime/live_portrait/$f
done
```

最终目录结构如下：
```text
~/FaceFusionHeadRuntime/
├── venv/
│   └── bin/
│       ├── python                      # 必须可执行
│       └── mflux-generate-flux2-edit   # pip 安装 mflux 后自动生成
├── klein-4b-4bit/                      # 本地 FLUX.2 Klein 4B 4-bit 模型目录（含权重分片与 config）
├── head-swap.safetensors               # 换头 LoRA 权重文件
└── live_portrait/                      # 视频换头 LivePortrait 3D 驱动模型（可选，强烈推荐）
    ├── live_portrait_feature_extractor.onnx
    ├── live_portrait_motion_extractor.onnx
    ├── live_portrait_generator.onnx
    └── live_portrait_stitcher.onnx
```

#### 4. 一键自检并直接在 App 中使用
```bash
RT="$HOME/FaceFusionHeadRuntime"
test -x "$RT/venv/bin/python" && \
test -f "$RT/venv/bin/mflux-generate-flux2-edit" && \
test -d "$RT/klein-4b-4bit" && \
test -f "$RT/head-swap.safetensors" && \
"$RT/venv/bin/python" -c "import mlx.core, mflux, onnxruntime, cv2; print('✅ 环境检查通过, mlx =', mlx.core.__version__)" \
|| echo "❌ 缺少文件，请对照上面的目录结构核对"
```
配置完成后直接双击打开 `FaceFusionMac.app` 即可自动识别 `~/FaceFusionHeadRuntime`；如果你的环境放在其他路径，也可以直接在「视频工坊 → 视频换头」栏点击 **「选择换头环境…」** 指定目录（偏好设置自动持久化，升级版本不丢失）。

**常见问题排查：**
- **提示「未配置本地换头环境」**：把目录放到 `~/FaceFusionHeadRuntime`，或在界面点「选择换头环境…」选中你的目录。
- **提示「未找到 LivePortrait 驱动模型」**：执行第 3 步的 `curl` 命令下载 4 个 ONNX 文件到 `live_portrait/` 子目录。
- **视频换头速度建议**：口播、Vlog 多转场和中长视频推荐使用默认的 **「LivePortrait 驱动 (转场自动重锚)」**（自动检测切镜与景别变化并按镜头重建 FLUX.2 锚点，搭配 CoreML 加速与动态追踪实时背景）；大角度转头的 3–10 秒短视频可切换为 **「逐帧生成 (短视频精修)」**（含 Prompt 缓存与运动门控时序平滑）。

---

## 🖼️ 界面预览

| 图片工坊（Photo Studio） | 视频工坊（Video Studio） |
| :---: | :---: |
| ![图片工坊](docs/ui_zh_photo.png) | ![视频工坊](docs/ui_zh_video.png) |

---

## ✨ 核心特性（v1.0.11）

- **🎛️ 完整 FaceFusion 参数体系与场景预设管理（v1.0.11 新增）**
  - **场景预设（Scenario Presets）**：内置 8 套常用预设（默认均衡、自然特写精修、眼镜/刘海防遮挡、多人同框、暗光/复杂光影、影视高清精修、长视频极速、多转场 Vlog 视频换头）；支持自定义**另存为新预设、覆盖更新、删除、重置**以及 **JSON 导入/导出**
  - **Face Swapper & Face Masker**：新增 **Pixel Boost（256 / 512 2× 像素反洗牌增强）**、**Reinhard 肤色迁移强度**、**视频关键点防抖平滑**；支持 `Oval` / `Box` / `Region (FaceParser)` 多选遮罩、四边裁剪边距与 **BiSeNet 12 类语义区域精细开关**
  - **Face Detector & Selector**：支持 `One (按排序选第 N 张脸)` / `Many (全部人脸)` / `Reference Match (目标人物照 + ArcFace 距离匹配)`、8 种人脸排序规则、置信度阈值与最小人脸尺寸过滤
  - **导出与片段裁剪**：支持视频时间段裁剪（Trim Start/End）、画质/码率控制、分辨率上限、保留原音轨开关、图片 PNG/JPEG 导出质量、Face Debugger 5 项调试叠加

- **🖼️ 图片工坊（Photo Studio）**
  - 多参考人脸自动融合（Multi-Source ArcFace 512 维特征均值融合）
  - 512px `FaceParser` 语义遮罩 + 面部轮廓自适应迁移（`PhotoFaceContour`），自然融合脸颊与下颌线
  - 本地 **FLUX.2 Klein 4B 换头**：
    - 共享常驻 Worker（连续换头免去 ~11 秒模型冷启动）+ Qwen3 Prompt 编码缓存 + 高性能核调度与 2 GB MLX 缓存加速
    - 3 档速度/画质预设：**极速 (448px · 4步)** / **均衡 (512px · 4步)** / **高清 (608px · 6步)**
    - 参考图无眼镜且目标帧真戴眼镜时自动清除原图眼镜、镜腿与镜片反光；双尺度头部分割遮罩完整保留披肩长发
  - 自动 EXIF 方向矫正；可串联 **GFPGAN 1.4 高清修复**、**MODNet / RMBG 1.4 抠图换背景**、**RealESRGAN 2× 超分（含融合强度）**

- **🎬 视频工坊（Video Studio）**
  - **高清视频换脸**：与图片工坊同级的 512px `FaceParser` 语义遮罩 + 脸型轮廓自适应 + 可调关键点防抖管线
  - **视频换头（v1.0.11 全面升级）**：
    - **LivePortrait 3D 神经驱动（转场自动重锚）**：自动检测硬切转场、景别跳变与背影回头并按新镜头重建 FLUX.2 锚点；动态人脸框追踪 + 整头语义遮罩 **100% 保留当前帧实时移动背景**；开启 **CoreML/ANE 加速** 与 **无压缩原始 RGBA 零编解码传输**
    - **逐帧扩散生成模式**：常驻 FLUX.2 Worker + Prompt 编码缓存 + 运动门控双层时序平滑
  - 3 帧有界异步流水线（CoreML ANE 推理与 VideoToolbox H.264/HEVC 硬件编码并行），内置逐帧 `autoreleasepool` 与周期纹理缓存回收，万帧长视频内存平稳不闪退
  - 自动矫正手机竖屏旋转视频；内置原生 CoreML **Wav2Lip 96** 口型同步（支持外部音轨混流与 AAC 自动转码）

- **🛡️ 内置本地离线 NSFW 安全防护**
  - 内置 Marqo `nsfw_2`（Apache-2.0）转制的原生 CoreML FP16 模型（`NSFWGuard.mlpackage`，实测 **~2.9 ms / 帧**）
  - 上传参考图、载入目标图、视频导出均在本地自动拦截违规内容，**不上传任何图片到云端**

---

## 🛠️ 开发者从源码编译

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
swift build -c release
bash scripts/bundle_app.sh --with-models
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
