# FaceFusionMac Studio

<p align="center">
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

> **Native Apple Silicon (M1–M5) macOS Face Swap, Head Swap & AI Media Studio** built on [FaceFusion](https://github.com/facefusion/facefusion) with **SwiftUI + CoreML (ANE FP16) + Metal + Accelerate**. 100% offline on-device inference, built-in **NSFW Guard**, and one-click **English / 中文** UI switching.

## 🖼️ Screenshots (v1.0.13)

| Photo Studio | Video Studio |
| :---: | :---: |
| ![Photo Studio](docs/ui_en_photo.png) | ![Video Studio](docs/ui_en_video.png) |

---

## 📦 Download & Install (v1.0.13)

[Download v1.0.13 DMG](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.13) · [All Releases](https://github.com/ChensirJ/FaceFusionMac/releases)

> **Requirements**: macOS 14.0+ on Apple Silicon. Bundles 10 native CoreML models (including **DeOldify Colorizer**) — **Photo/Video Face Swap and Old Photo Colorization work out of the box with no Python setup**.

1. Download `FaceFusionMac-v1.0.13-macos-arm64.dmg` and drag **FaceFusionMac.app** into **Applications**.
2. If macOS reports an unidentified developer / damaged app (ad-hoc signed open-source build), run:
   ```bash
   xattr -cr "/Applications/FaceFusionMac.app"
   ```
3. Drop a reference face and target photo/video to start processing.

---

## ✨ Features

- **🎛️ Full FaceFusion Controls & Scenario Presets**
  - **Separate Photo & Video Presets**: Context-aware built-in presets (8 Photo + 9 Video, including Fast Cuts & Head Turns, Old Photo/Video Colorizer, and Multi-Cut Vlog Head Swap) with **Save New, Overwrite, Delete, Reset, and JSON Import/Export**.
  - **Native CoreML Old Photo/Video Colorizer (DeOldify FP16)**: Zero Python setup, preserves 100% original sharp luminance, works standalone without a reference face or chained with Face Swap.
  - **Face Swapper & Masker**: **Pixel Boost (`256×256` / `512×512`)**, Reinhard color-transfer strength, temporal landmark smoothing, combinable `Oval / Box / Region` masks, 4-side box padding, and 12 BiSeNet semantic region toggles.
  - **Face Detector & Selector**: `One (Ordered + Index)`, `Many`, and `Reference Match` (target reference face + ArcFace cosine distance), 8 face ordering rules, detector score threshold, and min face size filter.
  - **Output & Trim**: Video time-range trimming, bitrate quality, resolution cap, audio toggle, PNG/JPEG export quality, and 5 Face Debugger overlay toggles.
- **🖼️ Photo Studio & 🎬 Video Studio**
  - Multi-source ArcFace embedding blending + 512px `FaceParser` semantic masking + adaptive facial contour transfer.
  - Composable **GFPGAN 1.4**, **Wav2Lip 96** lip-sync, **LivePortrait 3D** face editor, **MODNet / RMBG 1.4** background remover, and **RealESRGAN 2×** upscaler.
  - Async VideoToolbox H.264 / HEVC hardware encoding pipeline with rotated mobile video handling and original/external audio muxing.
- **🤯 Local Head Swap & Multi-Cut Adaptation (Optional)**
  - **Photo Head Swap**: Persistent local FLUX.2 Klein 4B worker with 3 speed/quality tiers (448px / 512px / 608px) and smart target eyewear erasure.
  - **Video Head Swap**: **LivePortrait 3D Driver (Auto Scene Cut re-anchoring + dynamic face tracking + live background preservation + CoreML/ANE acceleration + raw RGBA zero-PNG I/O)** and **Per-Frame FLUX.2 Diffusion**.
- **🛡️ Offline NSFW Guard**
  - Native CoreML FP16 Marqo `nsfw_2` classifier (~2.9 ms/frame), 100% local with zero cloud uploads.

---

## 🧩 Optional: Local Head Swap Runtime (`HeadRuntime`)

Skip this section if you only use Face Swap. To enable **Photo / Video Head Swap**, install Python 3.12 and run:

```bash
mkdir -p ~/FaceFusionHeadRuntime/live_portrait && cd ~/FaceFusionHeadRuntime
python3.12 -m venv venv
./venv/bin/python -m pip install -U pip "mflux==0.24.0" onnxruntime opencv-python-headless

# Download the 4 LivePortrait ONNX driver models (~340 MB)
for f in live_portrait_feature_extractor.onnx live_portrait_motion_extractor.onnx live_portrait_generator.onnx live_portrait_stitcher.onnx; do
  curl -fL "https://huggingface.co/facefusion/models-3.0.0/resolve/main/$f" -o live_portrait/$f
done
```

Place `klein-4b-4bit/` and `head-swap.safetensors` inside `~/FaceFusionHeadRuntime/` — the app detects it automatically (or select a custom folder via **Select HeadRuntime…**).

---

## 🛠️ Build From Source

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
swift build -c release
bash scripts/bundle_app.sh --with-models
```

---

## ⚠️ Ethical Use & License

- Licensed under the [MIT License](LICENSE). Third-party model weights are not distributed in this repository.
- **Do not use this software for any illegal, non-consensual, deceptive, or harmful purpose.**
