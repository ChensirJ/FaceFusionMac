# FaceFusionMac Studio

<p align="center">
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

> **Native Apple Silicon macOS Face Swap, Head Swap & AI Media Studio** — built on top of [FaceFusion](https://github.com/facefusion/facefusion) with **SwiftUI + CoreML (ANE FP16) + Metal + Accelerate**.
>
> Zero WebUI, zero cloud uploads, 100% local on-device inference, built-in **offline NSFW Guard**, and one-click **English / 中文** UI switching.

---

## 📦 Download & Beginner Setup Guide (v1.0.11)

[Download v1.0.11 (Lightweight DMG)](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.11) · [All Releases](https://github.com/ChensirJ/FaceFusionMac/releases)

### Step 1: Install the Lightweight DMG (Ready for Photo & Video Face Swap out of the box)

> **Requirements**: macOS 14.0+ on an Apple Silicon Mac (M1 / M2 / M3 / M4 / M5).

1. Download `FaceFusionMac-v1.0.11-macos-arm64.dmg` from Releases. *(Optional)* Place the matching `.sha256` file in the same folder and verify integrity:
   ```bash
   shasum -a 256 -c FaceFusionMac-v1.0.11-macos-arm64.dmg.sha256
   ```
2. Double-click the DMG, drag **FaceFusionMac.app** into **Applications**, and eject the disk image. *(Quit any older running version before replacing it.)*
3. **If macOS says the app is "damaged" or from an "unidentified developer"** (because the open-source build uses ad-hoc signing without paid Apple notarization), run this single command in Terminal:
   ```bash
   xattr -cr "/Applications/FaceFusionMac.app"
   ```
   Then open the app normally.
4. **Start swapping immediately**:
   - Drop one or more clear reference portraits into **Reference Faces** on the left;
   - Drop a target photo into **Photo Studio** or an MP4/MOV file into **Video Studio**;
   - Click **Swap Face** or **Process & Export MP4** (bundled with **HyperSwap 1A 256** + 512px `FaceParser` semantic masking + adaptive face contour blending). For close-up videos, enabling **GFPGAN 1.4 (512 HD Restore)** is strongly recommended.

> **Included in the lightweight DMG (9 native CoreML components)**: `ArcFace`, `FaceParser`, `HyperSwap 1A 256`, `GFPGAN 1.4`, `MODNet`, `RMBG 1.4`, `RealESRGAN 2×`, `Wav2Lip 96`, and `NSFW Guard`. **No Python setup is required for Photo or Video Face Swap.**

---

### 🤔 Face Swap vs. Head Swap — What's the Difference?

| Mode | What Gets Replaced | Speed & Setup | Best For |
| :--- | :--- | :--- | :--- |
| **✨ Photo / Video Face Swap** | Replaces **facial features + cheek/jaw contour** (512px semantic mask + contour adaptation), keeping original hair, ears, clothes & background | **Fast · Out of the box** (included in lightweight DMG) | Sharp, fast results when hair & face shape already match well |
| **🤯 Photo Head Swap** | Transfers the **entire head (features + face shape + long hair + hairline)**; automatically erases target eyeglasses & reflections when the reference has no glasses | **~15–30 s / photo** (shared persistent worker, 3 speed/quality presets) | Different face shapes, changing hairstyles, or removing glasses |
| **🎬 Video Head Swap** | Supports **LivePortrait 3D Neural Driving (1st-frame head swap + 512px expression/lip/pose driver)** and **Per-Frame FLUX.2 (with temporal smoothing)** | **LivePortrait ~2 s / frame**; requires optional local `HeadRuntime` | Talking-head videos needing eyeglass removal & full hairstyle transfer |

---

### Step 2 (Optional): Local Head Swap + LivePortrait Driver (`HeadRuntime`) Setup

Skip this section if you only need Face Swap. To enable local **Photo Head Swap (FLUX.2 Klein 4B)** and **Video Head Swap (LivePortrait 3D Neural Driver)**, follow these 4 steps:

#### 1. Install Python 3.12
Download and install **Python 3.12 for macOS** from [python.org](https://www.python.org/downloads/macos/) (tested on `Python 3.12.10`), then verify in Terminal:
```bash
python3.12 --version
```

#### 2. Create `~/FaceFusionHeadRuntime` and install dependencies
Run these commands in Terminal (**v1.0.10 auto-detects `~/FaceFusionHeadRuntime` automatically — no Terminal launch needed**):
```bash
mkdir -p ~/FaceFusionHeadRuntime
cd ~/FaceFusionHeadRuntime

# Create a virtual environment and install mflux 0.24.0 + LivePortrait ONNX dependencies
python3.12 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install "mflux==0.24.0" onnxruntime opencv-python-headless
```

#### 3. Place the local model weights (FLUX.2 + optional LivePortrait)
Place your local **FLUX.2 Klein 4B 4-bit** model directory and **head-swap LoRA** inside `~/FaceFusionHeadRuntime/`. To enable **LivePortrait 3D Driving** for Video Head Swap, also download the 4 open-source LivePortrait ONNX models into `live_portrait/`:

```bash
# Download the 4 LivePortrait ONNX driver models (~340 MB)
mkdir -p ~/FaceFusionHeadRuntime/live_portrait
for f in live_portrait_feature_extractor.onnx live_portrait_motion_extractor.onnx live_portrait_generator.onnx live_portrait_stitcher.onnx; do
  curl -fL "https://huggingface.co/facefusion/models-3.0.0/resolve/main/$f" -o ~/FaceFusionHeadRuntime/live_portrait/$f
done
```

Ensure the directory layout matches:
```text
~/FaceFusionHeadRuntime/
├── venv/
│   └── bin/
│       ├── python                      # Must be executable
│       └── mflux-generate-flux2-edit   # Installed automatically with mflux
├── klein-4b-4bit/                      # Local FLUX.2 Klein 4B 4-bit weights directory
├── head-swap.safetensors               # Head-swap LoRA adapter file
└── live_portrait/                      # LivePortrait 3D driver models (recommended for video)
    ├── live_portrait_feature_extractor.onnx
    ├── live_portrait_motion_extractor.onnx
    ├── live_portrait_generator.onnx
    └── live_portrait_stitcher.onnx
```

#### 4. Verify and launch directly
```bash
RT="$HOME/FaceFusionHeadRuntime"
test -x "$RT/venv/bin/python" && \
test -f "$RT/venv/bin/mflux-generate-flux2-edit" && \
test -d "$RT/klein-4b-4bit" && \
test -f "$RT/head-swap.safetensors" && \
"$RT/venv/bin/python" -c "import mlx.core, mflux, onnxruntime, cv2; print('OK, mlx =', mlx.core.__version__)" \
|| echo "Missing required files — please check the directory structure above."
```
Simply double-click `FaceFusionMac.app` — it automatically detects `~/FaceFusionHeadRuntime`. If your runtime lives elsewhere, click **Select HeadRuntime…** directly in the Video Head Swap bar (saved persistently in user defaults across app updates).

**Troubleshooting:**
- **"HeadRuntime not configured"**: Place the folder at `~/FaceFusionHeadRuntime` or select it via **Select HeadRuntime…** inside the app.
- **"LivePortrait ONNX models not found"**: Run the `curl` command in Step 3 to place all 4 ONNX models in `live_portrait/`.
- **Choosing a Video Head Swap mode**: Use **LivePortrait Driven (Auto Scene Cut)** (default) for vlogs, multi-cut, talking-head, or longer videos — automatically detects scene cuts and scale jumps to re-anchor FLUX.2 per shot while driving expressions/pose on Apple Silicon CoreML and preserving 100% of the live background. Use **Per-Frame FLUX.2** for short 3–10 s clips with large head turns.

---

## 🖼️ Screenshots

| Photo Studio | Video Studio |
| :---: | :---: |
| ![Photo Studio](docs/ui_en_photo.png) | ![Video Studio](docs/ui_en_video.png) |

---

## ✨ Features (v1.0.11)

- **🎛️ Full FaceFusion Controls & Scenario Presets (New in v1.0.11)**
  - **Scenario Presets**: 8 built-in presets (Standard, Natural Portrait, Glasses & Bangs Safe, Multi-Person, Low-Light, Cinema HD 2× Boost, Fast 720p Batch, Multi-Cut Vlog Head Swap) plus **Save New, Overwrite, Delete, Reset, and JSON Import/Export**
  - **Face Swapper & Face Masker**: **Pixel Boost (`256×256` / `512×512`)**, adjustable Reinhard color-transfer strength, temporal landmark smoothing, combinable `Oval` / `Box` / `Region` masks, 4-side box padding, and **12 BiSeNet semantic region toggles**
  - **Face Detector & Selector**: `One (Ordered + Index)` / `Many` / `Reference Match` (target reference face + ArcFace distance), 8 face ordering rules, detector score threshold, and min face size filter
  - **Output & Video Trim**: Time-range trimming (`Trim Start/End`), output quality/bitrate, resolution cap, audio toggle, PNG/JPEG photo export quality, and 5 Face Debugger overlay toggles

- **🖼️ Photo Studio**
  - Multi-source reference face blending (averaged 512-dim ArcFace embeddings)
  - 512px `FaceParser` semantic masking + adaptive facial contour transfer (`PhotoFaceContour`)
  - Local **FLUX.2 Klein 4B Head Swap**:
    - Shared persistent worker (skips ~11 s cold-start reload across runs) + cached Qwen3 prompt embeddings + `.userInitiated` QoS and 2 GB MLX Metal cache
    - 3 speed/quality presets: **Fast (448px · 4s)** / **Balanced (512px · 4s)** / **HD (608px · 6s)**
    - Smart eyewear detection (only bumps to 6-step HD erasure when the target frame actually wears glasses) + dual-scale head mask preserving long hair
  - Automatic EXIF orientation handling; composable **GFPGAN 1.4**, **MODNet / RMBG 1.4**, and **RealESRGAN 2×** (with blend control)

- **🎬 Video Studio**
  - **High-Quality Video Face Swap**: 512px `FaceParser` semantic masking, adaptive face contour blending, and configurable landmark smoothing
  - **Video Head Swap (Upgraded in v1.0.11)**:
    - **LivePortrait 3D Neural Driver (Auto Scene Cut)**: Automatic scene-cut, zoom-jump, and head-turn re-anchoring; dynamic face-box tracking + live background preservation; accelerated with **`CoreMLExecutionProvider`** and raw RGBA zero-PNG-overhead I/O
    - **Per-Frame FLUX.2 Diffusion**: Persistent worker + cached prompt embeddings + motion-gated temporal smoothing
  - Bounded 3-frame async Producer–Consumer pipeline overlapping CoreML ANE inference with VideoToolbox H.264/HEVC encoding, hardened with per-frame `autoreleasepool` and periodic texture cache cleanup for stable 10,000+ frame exports
  - Proper handling of rotated vertical mobile videos & native CoreML **Wav2Lip 96** lip-sync with external audio muxing + AAC fallback

- **🛡️ Built-in Offline NSFW Guard**
  - Native CoreML FP16 Marqo `nsfw_2` classifier (`NSFWGuard.mlpackage`, **~2.9 ms / frame** on Apple Silicon)
  - Runs 100% locally across reference uploads, target photos, and video exports with zero cloud calls

---

## 🛠️ Build From Source

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
swift build -c release
bash scripts/bundle_app.sh --with-models
open FaceFusionMac.app
```

> To convert ONNX weights into native CoreML `.mlpackage` bundles yourself, see `scripts/convert_*.py` and set `FACEFUSION_MODELS_SRC`.

---

## ⚠️ Ethical Use & License

- Source code is licensed under the [MIT License](LICENSE). Third-party pre-trained weights remain subject to their respective licenses and are not distributed in this repository.
- **Do not use this software for any illegal, non-consensual, deceptive, or harmful purpose.** Users are solely responsible for complying with applicable laws and obtaining consent before processing any person's likeness.
