# FaceFusionMac Studio

<p align="center">
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

> **Native Apple Silicon macOS Face Swap, Head Swap & AI Media Studio** — built on top of [FaceFusion](https://github.com/facefusion/facefusion) with **SwiftUI + CoreML (ANE FP16) + Metal + Accelerate**.
>
> Zero WebUI, zero cloud uploads, 100% local on-device inference, built-in **offline NSFW Guard**, and one-click **English / 中文** UI switching.

---

## 📦 Download & Beginner Setup Guide (v1.0.9 Beta)

[Download v1.0.9 Beta (Lightweight DMG)](https://github.com/ChensirJ/FaceFusionMac/releases/tag/v1.0.9-beta) · [Download Stable Release](https://github.com/ChensirJ/FaceFusionMac/releases/latest)

### Step 1: Install the Lightweight DMG (Ready for Face Swap out of the box)

> **Requirements**: macOS 14.0+ on an Apple Silicon Mac (M1 / M2 / M3 / M4 / M5).

1. Download `FaceFusionMac-v1.0.9-beta-macos-arm64.dmg` from Releases. *(Optional)* Place the matching `.sha256` file in the same folder and verify integrity:
   ```bash
   shasum -a 256 -c FaceFusionMac-v1.0.9-beta-macos-arm64.dmg.sha256
   ```
2. Double-click the DMG, drag **FaceFusionMac Beta** into **Applications**, and eject the disk image. *(Quit any older running version before replacing it.)*
3. **If macOS says the app is "damaged" or from an "unidentified developer"** (because the open-source build uses ad-hoc signing without paid Apple notarization), run this single command in Terminal:
   ```bash
   xattr -cr "/Applications/FaceFusionMac Beta.app"
   ```
   Then open the app normally.
4. **Start swapping immediately**:
   - Drop one or more clear reference portraits into **Reference Faces** on the left;
   - Drop a target photo into **Photo Studio** on the right;
   - Click **Face Swap** (bundled with **HyperSwap 1A 256**), toggle **Compare Original** to inspect, and click **Export**.

> **Included in the lightweight DMG (9 native CoreML components)**: `ArcFace`, `FaceParser`, `HyperSwap 1A 256`, `GFPGAN 1.4`, `MODNet`, `RMBG 1.4`, `RealESRGAN 2×`, `Wav2Lip 96`, and `NSFW Guard`. **No Python setup is required for Face Swap.**

---

### 🤔 Face Swap vs. Head Swap — What's the Difference?

| Mode | What Gets Replaced | Speed & Setup | Best For |
| :--- | :--- | :--- | :--- |
| **✨ Face Swap** | Replaces **facial features + cheek/jaw contour** (v1.0.9 adaptive contour blending), keeping original hair, ears, clothes & background | **Instant · Out of the box** (included in lightweight DMG) | Fast, sharp results when hair & face shape already match well |
| **🤯 Head Swap** | Transfers the **entire head (features + face shape + hair + hairline)** while keeping original body, clothes, pose & lighting | **Slower · Optional local runtime** (~6 GB) | Different face shapes, changing hairstyles, or full-head transfer |

---

### Step 2 (Optional): Step-by-Step Local Head Swap (`HeadRuntime`) Setup

Skip this section if you only need Face Swap. To enable local **Head Swap (FLUX.2 Klein 4B)** with the lightweight DMG, follow these 5 beginner-friendly steps:

#### 1. Install Python 3.12
Download and install **Python 3.12 for macOS** from [python.org](https://www.python.org/downloads/macos/) (tested on `Python 3.12.10`), then verify in Terminal:
```bash
python3.12 --version
```

#### 2. Create `HeadRuntime` and install `mflux`
Run these commands in Terminal (using a persistent folder such as `~/FaceFusionHeadRuntime`):
```bash
mkdir -p ~/FaceFusionHeadRuntime
cd ~/FaceFusionHeadRuntime

# Create a virtual environment and install mflux 0.24.0 (includes mlx)
python3.12 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install "mflux==0.24.0"
```

#### 3. Place the local model weights
The lightweight DMG does not bundle or auto-download large diffusion weights. Place your compatible local **FLUX.2 Klein 4B 4-bit** model directory and **head-swap LoRA adapter** inside `~/FaceFusionHeadRuntime/` so the layout matches **exactly**:

```text
~/FaceFusionHeadRuntime/
├── venv/
│   └── bin/
│       ├── python                      # Must be executable
│       └── mflux-generate-flux2-edit   # Installed automatically with mflux
├── klein-4b-4bit/                      # Local FLUX.2 Klein 4B 4-bit weights directory
└── head-swap.safetensors               # Head-swap LoRA adapter file
```

#### 4. Verify your setup with one command
Run this check in Terminal — if it prints `OK`, your runtime is ready:
```bash
RT="$HOME/FaceFusionHeadRuntime"
test -x "$RT/venv/bin/python" && \
test -f "$RT/venv/bin/mflux-generate-flux2-edit" && \
test -d "$RT/klein-4b-4bit" && \
test -f "$RT/head-swap.safetensors" && \
"$RT/venv/bin/python" -c "import mlx.core, mflux; print('OK, mlx =', mlx.core.__version__)" \
|| echo "Missing required files — please check the directory structure above."
```

#### 5. Launch the app with Head Swap enabled
Quit the app first, then launch it from Terminal with the runtime path:
```bash
FACEFUSION_HEAD_RUNTIME="$HOME/FaceFusionHeadRuntime" \
  "/Applications/FaceFusionMac Beta.app/Contents/MacOS/FaceFusionMac"
```
> **Tip (enable double-click launch)**: To avoid using Terminal every time, write the path into the app's `Info.plist` once:
> ```bash
> defaults write "/Applications/FaceFusionMac Beta.app/Contents/Info.plist" FaceFusionHeadRuntime "$HOME/FaceFusionHeadRuntime"
> ```

**Troubleshooting:**
- **"The local head-generation runtime is incomplete"**: Double-check the exact 4 paths in Step 3 (case-sensitive) and ensure `venv/bin/python` is executable.
- **Generation fails after loading**: Run the Step 4 check to confirm `mlx.core` and `mflux` import cleanly and all shards inside `klein-4b-4bit/` are intact.
- **Known limitations**: Head Swap runs multi-step local diffusion and is slower than Face Swap. v1.0.9 Beta reduces ear-side and jawline artifacts, though complex long hair and hairlines may still show minor seams.

---

## 🖼️ Screenshots

### Live Webcam Studio (Stable Release)
![Live Webcam Studio](docs/ui_en_webcam.png)

### Photo Studio & Video Studio
| Photo Studio | Video Studio |
| :---: | :---: |
| ![Photo Studio](docs/ui_en_photo.png) | ![Video Studio](docs/ui_en_video.png) |

---

## ✨ Features

- **🖼️ Photo Studio**
  - Multi-source reference face blending (averaged 512-dim ArcFace embeddings)
  - v1.0.9 adaptive facial contour transfer (`PhotoFaceContour`) for natural cheek & jawline blending
  - Optional local **FLUX.2 Klein 4B Head Swap** for full-head & hairstyle transfer
  - Automatic EXIF orientation handling (iPhone portrait photos)
  - Composable processors: **GFPGAN 1.4 Face Enhancer**, **MODNet / RMBG 1.4 Background Remover**, **RealESRGAN 2× Super-Resolution**

- **🎬 Video Studio**
  - Bounded 3-frame async Producer–Consumer pipeline overlapping CoreML ANE inference with VideoToolbox H.264/HEVC hardware encoding
  - Proper handling of rotated vertical mobile videos & native CoreML **Wav2Lip 96** lip-sync with external audio muxing + AAC fallback

- **🎥 Live Webcam Studio (Stable)**
  - Zero-copy `AVCaptureSession` → `MTKView` Metal GPU preview with 320px Apple Vision tracking & EMA smoothing

- **🛡️ Built-in Offline NSFW Guard**
  - Native CoreML FP16 Marqo `nsfw_2` classifier (`NSFWGuard.mlpackage`, **~2.9 ms / frame** on Apple Silicon)
  - Runs 100% locally across reference uploads, target photos, and video exports with zero cloud calls

---

## 🛠️ Build From Source

```bash
git clone https://github.com/ChensirJ/FaceFusionMac.git
cd FaceFusionMac
swift build -c release
bash scripts/bundle_app.sh
open FaceFusionMac.app
```

> To convert ONNX weights into native CoreML `.mlpackage` bundles yourself, see `scripts/convert_*.py` and set `FACEFUSION_MODELS_SRC`.

---

## ⚠️ Ethical Use & License

- Source code is licensed under the [MIT License](LICENSE). Third-party pre-trained weights remain subject to their respective licenses and are not distributed in this repository.
- **Do not use this software for any illegal, non-consensual, deceptive, or harmful purpose.** Users are solely responsible for complying with applicable laws and obtaining consent before processing any person's likeness.
