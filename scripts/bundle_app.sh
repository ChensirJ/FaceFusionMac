#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/FaceFusionMac.app"

echo "=== Building Release binary ==="
cd "$ROOT"
swift build -c release

echo "=== Packaging $APP ==="
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cp "$ROOT/.build/release/FaceFusionMac" "$APP/Contents/MacOS/FaceFusionMac"
cp "$ROOT/scripts/native_onnx_bridge.py" "$APP/Contents/Resources/native_onnx_bridge.py"
cp "$ROOT/docs/FaceFusionMac.icns" "$APP/Contents/Resources/FaceFusionMac.icns"
if [[ ${1:-} == "--with-models" ]]; then
    ditto "${FACEFUSION_MODELS_DIR:-$ROOT/Models}" "$APP/Contents/Resources/Models"
fi

cat > "$APP/Contents/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>FaceFusionMac</string>
    <key>CFBundleDisplayName</key>
    <string>FaceFusion Mac</string>
    <key>CFBundleIdentifier</key>
    <string>com.local.facefusionmac</string>
    <key>CFBundleVersion</key>
    <string>1.0.2</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.2</string>
    <key>CFBundleIconFile</key>
    <string>FaceFusionMac.icns</string>
    <key>CFBundleExecutable</key>
    <string>FaceFusionMac</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>FaceFusion Mac 需要访问摄像头以进行实时本地换脸预览（所有推理均在本地 Apple Silicon 上离线完成）。</string>
</dict>
</plist>
EOF

echo "=== Ad-hoc codesign ==="
codesign --force --deep --sign - "$APP"

echo "Done! Launch with: open \"$APP\""
