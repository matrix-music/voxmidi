#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
  echo "This experimental build targets Apple Silicon macOS." >&2
  exit 1
fi
PYTHON=${PYTHON:-.venv/bin/python}
mkdir -p build/voxmidi.iconset
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" voxmidi/ui/assets/voxmidi.png --out "build/voxmidi.iconset/icon_${size}x${size}.png" >/dev/null
  double=$((size * 2))
  sips -z "$double" "$double" voxmidi/ui/assets/voxmidi.png --out "build/voxmidi.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns build/voxmidi.iconset -o build/voxmidi.icns
export PYINSTALLER_CONFIG_DIR="$PWD/build/pyinstaller_cache"
export MACOSX_DEPLOYMENT_TARGET=13.0
"$PYTHON" -m PyInstaller --noconfirm --workpath build --distpath dist packaging/voxmidi.spec
/usr/bin/codesign --verify --deep --strict dist/VoxMIDI.app
echo "Built dist/VoxMIDI.app"
