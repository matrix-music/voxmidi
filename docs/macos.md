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

The live audio check uses the microphone briefly without saving recordings.

## Low-latency input configuration

CoreAudio now prefers the device's native sample rate and requests 1 ms of input latency, falling back to the conventional PortAudio low-latency preset if necessary. The default macOS callback block is 64 samples; existing saved buffer preferences are respected. The analysis hop remains 128 samples. No global device settings are changed. The 1 ms request is a hint, not an achieved latency guarantee.

Measured on the tested MacBook Pro (Ventura 13.4):

| Metric | Original port | Optimized |
| --- | ---: | ---: |
| Sample rate | 48000 Hz | 44100 Hz |
| Callback block | 128 | 64 |
| Reported input stream latency | 120.71 ms | 34.15 ms |
| Median callback sample age (ADC timestamp) | 8.32 ms | 4.05 ms |
| Analysis CPU, short live comparison | 14.7% | 13.7% |
| Overruns / xruns, six-second run per configuration | 0 / 0 | 0 / 0 |
| Synthetic melody first-note accuracy | 56/56 | 56/56 |
| Synthetic percussion accuracy | 150/150 | 150/150 |
| Median algorithmic delay, 261.6 Hz | 21.83 ms | 22.49 ms |
| Median algorithmic delay, 440 Hz | 19.17 ms | 19.59 ms |
| Median algorithmic delay, percussion | 8.77 ms | 9.42 ms |

CoreAudio reports 1328 frames (30.1 ms) of microphone stream latency and 114 frames of safety offset at 44100 Hz. Callback ADC timestamps alone therefore must not be used as a complete physical input-latency estimate. The upstream sound-to-MIDI target (20 ms percussion, 30 ms at 440 Hz, 34 ms at 260 Hz) has not been demonstrated on this built-in microphone.

A low-level acoustic speaker-to-microphone-to-CoreMIDI test yielded estimated DAC-to-MIDI medians of 73.5 ms before and 62.0 ms after optimization in its first run; a repeat gave 86.8 and 64.2 ms. The tests had missed or extra note-ons and occasional large outliers; they include speaker playback, acoustic conditions and timestamp uncertainty, and are not equivalent to the upstream virtual-cable benchmark. Real singing accuracy and DAW interoperability remain to be tested. An external low-latency audio interface may reduce the device contribution, but has not been tested.

Shorter analysis hops (64 and 32 samples) were evaluated and not adopted: the 261.6/440 Hz detection improvement was negligible, percussion improved by at most about 1.1 ms, and DSP workload approximately doubled or quadrupled. The recognition algorithms and their thresholds are unchanged.

Original project: NyanNeaw/voxmidi, MIT License. The original DSP algorithms are retained.
