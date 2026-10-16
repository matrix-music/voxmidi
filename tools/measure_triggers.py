"""Live trigger check through a loopback cable: train 3 triggers by playing
takes into the real Engine, then play a mixed pattern and score it.

    python tools/measure_triggers.py [--window 8] [--out "CABLE Input"] [--inp "CABLE Output"]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root, from any folder

import argparse
import threading
import time

import numpy as np

from voxmidi.audio.devices import sd
from voxmidi.audio.engine import Engine, EngineConfig
from voxmidi.midi.output import MidiOut

from tests.synth import hits  # noqa: E402
from tools.measure_latency import TimedPort, find  # noqa: E402

KINDS = {"kick": 36, "snare": 38, "hihat": 42}


def play(s, dev, x, sr=48000):
    pos, done = [0], threading.Event()

    def cb(out, frames, ti, st):
        c = x[pos[0]:pos[0] + frames]
        out[:] = 0
        out[:len(c), 0] = c
        out[:len(c), 1] = c
        pos[0] += frames
        if pos[0] >= len(x):
            done.set()
    with s.OutputStream(device=dev, channels=2, samplerate=sr, dtype="float32", callback=cb,
                        extra_settings=s.WasapiSettings(auto_convert=True)):
        done.wait(len(x) / sr + 2)
        time.sleep(0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=8.0)
    ap.add_argument("--out", default="CABLE Input")
    ap.add_argument("--inp", default="CABLE Output")
    ap.add_argument("--in-api", default="Windows WASAPI", help="host API of the input, e.g. \"Windows WDM-KS\"")
    args = ap.parse_args()
    s = sd()
    out_dev, in_dev = find(args.out, "output"), find(args.inp, "input", args.in_api)
    port = TimedPort()
    eng = Engine(EngineConfig(device=in_dev), midi=MidiOut(port, "timed"))
    eng.set_pitch_enabled(False)
    eng.set_trigger_window_ms(args.window)
    eng.start()
    rng = np.random.default_rng(1)
    for k, note in KINDS.items():
        tid = eng.add_trigger(k, note)
        eng.start_training(tid)
        x, _ = hits([k] * 12, rng)
        play(s, out_dev, x)
        st = eng.snapshot()
        info = next(t for t in st.triggers if t.id == tid)
        print(f"trained {k}: {info.takes} takes")
    print("confusion warnings:", eng.snapshot().trigger_warnings)
    port.sent.clear()
    kinds = list(rng.choice(list(KINDS), 60))
    x, truth = hits(kinds, rng)
    t_play = time.perf_counter()
    play(s, out_dev, x)
    st = eng.snapshot()
    eng.stop()
    ons = [(t - t_play, m.note) for t, m in port.sent if m.type == "note_on"]
    got = [n for _, n in ons]
    want = [KINDS[k] for k in kinds]
    import difflib
    sm = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    print(f"pattern: {len(want)} hits played, {len(got)} triggers fired, {matched} in the right order "
          f"({matched / len(want) * 100:.0f}%), rejected {st.trigger_rejected}")
    print(f"stream input buffer {st.stream_latency_ms:.1f} ms; trigger latency = window {args.window} ms "
          f"+ <= 2.7 ms hop + driver buffer; dispatch measured {st.dispatch_ms:.2f} ms (last pitch note)")
    print(f"CPU {st.cpu_analysis_pct:.2f}% of one core; xruns {st.xruns}; held notes after stop {len(eng.midi.held)}")


if __name__ == "__main__":
    main()
