# FaceFusionMac Studio

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

> **Native Apple Silicon macOS Face Swap & AI Media Studio** built with **SwiftUI + CoreML (ANE FP16) + Metal (`MTKView`) + Accelerate (`vDSP`)**.
>
> Zero WebUI, zero cloud uploads, 100% local on-device inference — engineered from the ground up for M1 / M2 / M3 / M4 / M5 Macs, with built-in **English / 简体中文** one-click UI switching.

---

## v1.0.9 Beta for Apple Silicon

FaceFusionMac is derived from the open-source [FaceFusion](https://github.com/facefusion/facefusion) project.

[Download v1.0.9 Beta](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.9-beta) · [Stable releases](https://github.com/ChensirJ/FaceFusionMac/releases/latest)

Open the DMG and drag **FaceFusionMac Beta** to **Applications**. The beta requires macOS 14 or later on Apple Silicon. It ships with selected Core ML models and has separate **Swap Face** and **Swap Head** controls in Photo Studio. It does not have a Live Webcam tab. The screenshots and feature list below describe the stable release.

**Head swap is experimental.** This release reduces residual edges around the ear and jaw. It does not include the newer hair-matting or background-repair experiments. The head-generation runtime is not bundled: on another Mac, configure a compatible local runtime and set `FACEFUSION_HEAD_RUNTIME` in the app process environment. Installing the DMG alone is not enough to enable head swap.

---

## 🖼️ Screenshots

### Live Webcam Studio
![Live Webcam Studio](docs/ui_en_webcam.png)

### Photo Studio & Video Studio
| Photo Studio | Video Studio |
| :---: | :---: |
| ![Photo Studio](docs/ui_en_photo.png) | ![Video Studio](docs/ui_en_video.png) |

---

## ✨ Features

- **🎥 Live Webcam Studio**
  - Zero-copy `AVCaptureSession` → `MTKView` Metal GPU preview pipeline
  - 320px Apple Vision face landmark tracking + EMA smoothing + `vDSP` SIMD tensor normalization
  - Hot-switchable 9 native CoreML FP16 swapper models (HyperSwap 1A/1B/1C, SimSwap 256, InSwapper 128, Ghost 1/2/3, Blendswap)
  - Reinhard skin-tone color transfer + BiSeNet-34 smart face parsing mask (preserves glasses, bangs, and hand occlusions)

- **🖼️ Photo Studio**
  - Multi-source reference face blending (averaged ArcFace 512-dim identity embeddings)
  - Automatic EXIF orientation handling (full support for iPhone portrait photos)
  - Flexible multi-face selection (`Largest`, `All`, `Leftmost`, `Rightmost`)
  - Composable enhancement pipeline: **GFPGAN 1.4 512×512 Face Enhancer**, **MODNet / RMBG 1.4 Background Remover**, **RealESRGAN 2× Tiled Super-Resolution**, plus optional local bridge for **DDColor**, **FRAN Age Modifier**, and **LivePortrait 3D Face Editor**

- **🎬 Video Studio**
  - Bounded 3-frame async Producer–Consumer pipeline overlapping CoreML ANE inference with Apple VideoToolbox H.264 / HEVC hardware encoding
  - Proper handling of rotated mobile vertical videos (`preferredTransform` → `CGImagePropertyOrientation`)
  - Native CoreML **Wav2Lip 96** lip-sync with external audio muxing (MP3 / WAV / M4A) and automatic 192 kbps AAC fallback for non-MP4 audio codecs

- **🛡️ Built-in Local NSFW Guard**
  - Powered by Marqo `nsfw_2` (Apache-2.0) converted to native CoreML FP16 (`NSFWGuard.mlpackage`, **~2.9 ms / frame** on Apple Silicon)
  - Runs 100% offline across reference photo uploads, target photos, video exports (~1 frame/sec sampling), and live webcam preview

---

## 📋 Requirements

- **macOS 14.0+** (Apple Silicon M1 / M2 / M3 / M4 / M5 recommended)
- **Swift 5.9+ / Command Line Tools** (or Xcode 15+)
- **Python 3.10–3.12** (only needed once to convert ONNX weights to `.mlpackage`)

---

## 🛠️ Quick Start

For a prebuilt Apple Silicon app, download the full DMG from [GitHub Releases](https://github.com/ChensirJ/FaceFusionMac/releases/latest). Open it and drag **FaceFusionMac** to **Applications**. The models are installed with the app. The app is ad-hoc signed and has not been notarized by Apple.

To build from source, follow the steps below.

### 1. Clone the repository

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
```

### 2. Convert ONNX models to native CoreML (first-time setup)

Large third-party model weights are excluded from git (`Models/` is in `.gitignore`). Point `FACEFUSION_MODELS_SRC` to your local ONNX models directory and run the conversion scripts:

```bash
python3 -m venv .converter_venv
source .converter_venv/bin/activate
pip install torch onnx onnx2torch coremltools numpy

export FACEFUSION_MODELS_SRC="/path/to/facefusion/.assets/models"

python scripts/convert_models.py
python scripts/convert_all_swappers.py
python scripts/convert_enhancers.py
python scripts/convert_nsfw.py
```

The converted `.mlpackage` files are saved into `Models/`. On first launch, the app compiles and caches `.mlmodelc` bundles locally for instant (< 0.3s) subsequent startups.

> **Environment variables (optional):**
> - `FACEFUSION_MODELS_DIR`: Custom path to the `Models/` directory.
> - `FACEFUSION_PYTHON`: Path to a Python interpreter with `onnxruntime` for DDColor / FRAN / LivePortrait bridge features.

### 3. Build & package `.app`

```bash
swift build -c release
bash scripts/bundle_app.sh
open FaceFusionMac.app
```

---

## 📁 Project Structure

```text
FaceFusionMac/
├── Package.swift                      # Swift Package Manager manifest
├── Sources/FaceFusionMac/
│   ├── FaceFusionMacApp.swift         # macOS entry point & clean shutdown lifecycle
│   ├── ContentView.swift              # 3-mode native SwiftUI workspace
│   ├── CameraController.swift         # Webcam / Photo / Video state & pipeline controller
│   ├── CoreMLSwapEngine.swift         # CoreML + Accelerate + Metal inference engine
│   ├── FaceDetector.swift             # 320px Apple Vision detector + EMA smoothing
│   ├── MediaProcessor.swift           # Async pipelined video I/O, audio muxing & HW encoding
│   ├── MetalPreviewView.swift         # Zero-copy 60 FPS MTKView GPU preview
│   ├── AudioMelExtractor.swift        # vDSP FFT 80-band Mel-Spectrogram extractor (Wav2Lip)
│   ├── NSFWGuard.swift                # Local CoreML FP16 NSFW safety guard
│   ├── ONNXBridgeClient.swift         # Optional local bridge (DDColor / FRAN / LivePortrait)
│   ├── ProcessorTypes.swift           # Model & processor pipeline configuration types
│   └── MathUtils.swift                # 5-point Umeyama similarity transform & warp templates
└── scripts/
    ├── bundle_app.sh                  # Lightweight .app bundler & ad-hoc codesign script
    ├── convert_models.py              # ArcFace / CrossFace / SimSwap CoreML converter
    ├── convert_all_swappers.py        # All 9 face swapper CoreML converters
    ├── convert_enhancers.py           # GFPGAN / FaceParser / MODNet / RMBG / RealESRGAN
    ├── convert_nsfw.py                # Marqo nsfw_2 -> CoreML NSFWGuard converter
    └── native_onnx_bridge.py          # Local background inference bridge worker
```

---

## ⚠️ Ethical Use & License

- Source code is licensed under the [MIT License](LICENSE).
- Third-party pre-trained weights (InsightFace, GFPGAN, RealESRGAN, Wav2Lip, Marqo NSFW, etc.) remain subject to their respective licenses. Model weights are excluded from the Git source tree and bundled in the full DMG.
- **Do not use this software for any illegal, non-consensual, deceptive, or harmful purpose.** Users are solely responsible for complying with applicable laws and obtaining consent before processing any person's likeness.
