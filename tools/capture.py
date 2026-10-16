"""Record a sung take for offline diagnosis.

Records the microphone, saves a WAV to captures/, and replays it through the
exact same Analyzer the live engine uses, so what was wrong live can be
reproduced and measured frame by frame.

    python tools/capture.py [--seconds 25] [--device "part of the mic name"] [--api WDM-KS]
    python tools/capture.py --label kick --seconds 15     # a trigger sound, ~20 repeats
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
from scipy.io import wavfile

from voxmidi.audio.analyzer import Analyzer
from voxmidi.audio.devices import list_inputs, sd
from voxmidi.dsp.notes import note_name

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--device", default="", help="part of the mic name (default: the first match on --api)")
    ap.add_argument("--api", default="WASAPI", help="WASAPI, WDM-KS, ASIO, MME")
    ap.add_argument("--label", default="", help="record a trigger sound (e.g. kick) instead of singing")
    args = ap.parse_args()

    dev = next((d for d in list_inputs() if args.device.lower() in d.name.lower()
                and args.api.lower() in d.hostapi.lower()), None)
    if dev is None:
        sys.exit(f"no input matching {args.device!r} on {args.api}")
    sr = 48000
    print(f"\nMic: {dev.label}")
    if args.label:
        print(f"Make your '{args.label}' sound about 20 times, one every half second or so,")
        print("varying it a little (louder/softer) the way you would while performing.")
    else:
        print("Sing slowly up and down a scale (do re mi fa sol la ti do, ~1 s per note),")
        print("then sing the kind of phrase that came out wrong in FL Studio.")
    for k in (3, 2, 1):
        print(f"  starting in {k}...", flush=True)
        time.sleep(1)
    print(f">>> RECORDING {args.seconds:.0f} s - go now <<<", flush=True)
    x = sd().rec(int(args.seconds * sr), samplerate=sr, channels=1, device=dev.index,
                 dtype="float32", blocking=True)[:, 0]
    print(">>> done <<<\n")

    out_dir = ROOT / "captures"
    out_dir.mkdir(exist_ok=True)
    stem = out_dir / dt.datetime.now().strftime("take_%Y%m%d_%H%M%S")
    if args.label:
        stem = out_dir / dt.datetime.now().strftime(f"trig_{args.label}_%Y%m%d_%H%M%S")
        wavfile.write(str(stem) + ".wav", sr, x)
        print(f"Saved {stem.name}.wav  (peak {20 * np.log10(np.max(np.abs(x)) + 1e-9):.1f} dBFS)")
        return
    wavfile.write(str(stem) + ".wav", sr, x)

    an = Analyzer(sr)
    hop = an.hop
    frames, events = [], []
    for i in range(0, x.shape[0] - hop + 1, hop):
        ev = an.process(x[i:i + hop])
        inf = an.info
        frames.append([round((i + hop) / sr, 4), round(inf.level_db, 1), round(inf.f0, 2),
                       round(inf.aperiodicity, 3), inf.note if inf.note is not None else -1])
        for kind, note, vel in ev:
            events.append([round((i + hop) / sr, 4), kind, note, vel])
    json.dump({"sr": sr, "device": dev.label, "hop": hop, "frames": frames, "events": events},
              open(str(stem) + ".json", "w"))

    ons = [(t, n) for t, k, n, _ in events if k == "on"]
    peak = 20 * np.log10(np.max(np.abs(x)) + 1e-9)
    print(f"Saved {stem.name}.wav / .json   (peak level {peak:.1f} dBFS)")
    print(f"{len(ons)} notes: " + " ".join(note_name(n) for _, n in ons[:60]) + (" ..." if len(ons) > 60 else ""))


if __name__ == "__main__":
    main()
