"""Score triggers on real recorded sounds (tools/capture.py --label NAME).

Uses the newest captures/trig_<label>_*.wav per label: the first 12 detected
hits train the trigger, the rest are the test set. Reports accuracy and the
confusion matrix for several classification windows.

    python tools/eval_triggers.py [labels...]   (default: every label found)
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
from scipy.io import wavfile

from voxmidi.triggers.bank import MAX_TAKES, PRE_SAMPLES, TriggerBank
from voxmidi.triggers.onset import OnsetDetector, level_db

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def onsets(x, sr):
    od = OnsetDetector(sr)
    out = []
    for i in range(0, len(x) - 127, 128):
        out += od.process(x[i:i + 128], i)
    return out


def main():
    files = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "captures", "trig_*_*.wav"))):
        label = os.path.basename(f).split("_")[1]
        files[label] = f  # newest wins (sorted by timestamp)
    labels = sys.argv[1:] or sorted(files)
    if len(labels) < 2:
        sys.exit(f"need recordings of at least 2 sounds; found {sorted(files)}")
    clips = {}
    for lab in labels:
        sr, x = wavfile.read(files[lab])
        x = x.astype(np.float32)
        bank = TriggerBank(sr)
        cs = []
        for o in onsets(x, sr):
            c = x[o - PRE_SAMPLES:o - PRE_SAMPLES + bank.clip_samples]
            if c.shape[0] == bank.clip_samples and level_db(c) > -45:
                cs.append(c)
        clips[lab] = cs
        print(f"{lab:10s} {len(cs):3d} hits in {os.path.basename(files[lab])}")
    for window in (4.0, 6.0, 8.0, 12.0, 20.0):
        bank = TriggerBank(sr, window_ms=window)
        ids = {}
        for lab in labels:
            ids[lab] = bank.add(lab)
            bank.get(ids[lab]).clips.extend(clips[lab][:MAX_TAKES])
        bank.set_window_ms(window)  # refit
        conf = {a: {b: 0 for b in labels + ["(rejected)"]} for a in labels}
        n = ok = 0
        for lab in labels:
            for c in clips[lab][MAX_TAKES:]:
                trig, _ = bank.classify(c)
                got = trig.name if trig else "(rejected)"
                conf[lab][got] += 1
                n += 1
                ok += got == lab
        warn = [(bank.get(a).name, bank.get(b).name, round(r, 2)) for a, b, r in bank.warnings]
        print(f"window {window:4.1f} ms: {ok}/{n} correct ({ok / max(n, 1) * 100:.0f}%)  warnings {warn}")
        for lab in labels:
            print("     ", f"{lab:10s}", " ".join(f"{k}:{v}" for k, v in conf[lab].items() if v))


if __name__ == "__main__":
    main()
