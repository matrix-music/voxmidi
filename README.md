# VoxMIDI

## Experimental macOS port (Apple Silicon)

This fork includes a native ARM64 build tested on macOS Ventura 13.4. The original Windows workflow remains available. See [macOS build and usage instructions](docs/macos.md).

Turn your voice into MIDI. Sing a melody, beatbox a beat, or go "ooo" and "aaa" to sweep a
filter. VoxMIDI listens to your mic and plays your DAW in real time.

![VoxMIDI](docs/images/play.png)

I wanted to sketch ideas in FL Studio without reaching for a keyboard, so this is a standalone
Windows app that sits next to your DAW and sends MIDI through a virtual cable. It works with
anything that accepts MIDI input.

## What it does

- **Sing → notes.** Pitch tracking tuned on real (wobbly, gliding) singing, snapped to a key.
  Pick a scale, let it detect the key while you sing, or sing your melody once and lock to
  exactly those notes.
- **Pitch bend**, either following your voice exactly or only when you really bend.
- **Beatbox → drums.** Record a sound 12 times and it becomes a trigger. Up to 8, with velocity.
- **Vowels → knobs.** "aaa", "eee", "ooo" and loudness each drive a MIDI CC of your choice.
- **Chords.** Every note you sing can play a chord on its own channel.
- **Built-in sounds**, so you can jam without opening a DAW.
- **Capture.** Record a take and drag it into FL Studio as a `.mid` file, with melody, chords,
  drums and controllers on separate tracks. You can re-snap it to a different key afterwards.
- Profiles, a setup wizard, light/dark themes and four colour presets.

| | |
|---|---|
| ![Colour presets](docs/images/play-aqua.png) | ![Capturing a take](docs/images/take.png) |

## Getting started

You'll need Windows 10/11, a microphone, and [loopMIDI](https://www.tobias-erichsen.de/software/loopmidi.html)
(free). Windows can't create virtual MIDI ports on its own, so loopMIDI provides the cable.

1. Open loopMIDI, type `VoxMIDI` and click **+**.
2. Download `VoxMIDI-…-windows-x64.zip` from the
   [latest release](https://github.com/NyanNeaw/voxmidi/releases/latest), unzip it anywhere
   and run `VoxMIDI.exe`. (Windows SmartScreen may warn about an unknown publisher the first
   time; click *More info → Run anyway*.)
3. Pick your mic, press **Start** and go through the short setup (it measures your room noise
   and your vocal range).
4. In FL Studio, enable the `VoxMIDI` port under *Options → MIDI settings* and select an
   instrument channel. It plays what you sing.

### Running from source

Python 3.11 or newer:

```bash
git clone https://github.com/NyanNeaw/voxmidi.git
cd voxmidi
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m voxmidi
```

By default the melody goes out on MIDI channel 1, chords on 2 and drums on 10. You can change
all three.

### Tips

- **Give VoxMIDI the mic to itself.** If FL Studio also uses your mic as its audio input,
  VoxMIDI drops to a slower driver and every note gets about 12 ms later. The status bar tells
  you when that happens.
- **Stickiness** decides how hard it is to leave a note. Turn it up if slides and vibrato make
  extra notes, down if fast runs feel sluggish.
- Right-click any knob to type an exact value.

## Building the .exe

```bash
.venv\Scripts\pip install pyinstaller
powershell -ExecutionPolicy Bypass -File tools\build_exe.ps1
```

You get a portable folder in `dist\VoxMIDI\`. Run `VoxMIDI.exe --self-check` if something seems
off; it writes a report to `%LOCALAPPDATA%\VoxMIDI\logs\`.

## How fast is it?

From sound to MIDI out, with the low-latency driver:

| | |
|---|---|
| sung note around 260 Hz | ~34 ms |
| sung note around 440 Hz | ~30 ms |
| beatbox trigger | ~20 ms |

Low notes are slower. Any pitch tracker needs a couple of cycles of the wave before it can tell
the note, and a low E is a long wave. I could make it faster, but every attempt traded away
accuracy (more wrong or flickering notes), so the defaults lean towards being right. If you
prefer speed, lower Stickiness and the trigger window.

## Development

```bash
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

The test suite (~2,300 tests, about 20 minutes) uses synthetic voices, a fake audio driver and
an offscreen GUI, so it never touches your sound card or MIDI ports.

```
voxmidi/
  audio/        audio engine, analysis loop, device handling
  dsp/          pitch detection (YIN), note tracking, bend, scales, key detection
  triggers/     onset detection and the beatbox classifier
  expression/   vowel formants and CC mapping
  chords/       chord theory, presets and voicing
  sounds/       built-in synth and drum kit
  midi/         MIDI output
  ui/           the PyQt6 interface
  capture.py    recording takes to .mid
tools/          latency measurements and the exe build script
tests/
```

Built with numpy, numba, scipy, sounddevice, mido and PyQt6.

## License

[MIT](LICENSE)
