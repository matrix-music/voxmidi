# Experimental macOS port

Target: Apple Silicon (ARM64), tested on macOS Ventura 13.4. Intel Macs and other macOS releases have not been verified.

## Run from source

With uv installed, from the repository root:

```sh
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-macos.txt
.venv/bin/python -m voxmidi
```

Allow microphone access if prompted. The microphone and speakers use Core Audio. Select **VoxMIDI (Virtual MIDI)** to create a CoreMIDI source named **VoxMIDI**; select this source as an input in your DAW. No loopMIDI installation is needed. Built-in sounds can be used without a DAW. WASAPI exclusive mode does not apply on macOS.

## Build the standalone app

```sh
uv pip install --python .venv/bin/python pyinstaller==6.11.1
bash tools/build_macos.sh
open dist/VoxMIDI.app
```

The app is locally ad-hoc signed, not Developer ID signed or notarized. It includes a microphone usage description.

## Verify

```sh
.venv/bin/python -m voxmidi --self-check
.venv/bin/python -m voxmidi --self-check-audio
dist/VoxMIDI.app/Contents/MacOS/VoxMIDI --self-check
uv pip install --python .venv/bin/python pytest
.venv/bin/python -m pytest -q tests/test_macos_port.py
```

The live audio check uses the microphone briefly without saving recordings. On the tested Mac the source build reported a 120.7 ms input buffer; low-latency tuning and DAW interoperability beyond the CoreMIDI round-trip remain follow-up work.

Original project: NyanNeaw/voxmidi, MIT License. The original DSP algorithms are retained.
