"""Offline latency-vs-accuracy sweep.

For each setting it reports
  * algorithmic note-on latency on clean voice bursts (onset sample -> note-on hop), and
  * accuracy on the user's real takes against the pYIN reference in
    tests/fixtures/sung_pitch_tracks.npz: note F1 (a note-on from 50 ms before to 150 ms
    after the reference onset, same pitch class) and extra note-ons per reference note (flicker).

    python tools/eval_latency_accuracy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.synth import SR, run_analyzer, silence, voice  # noqa: E402
from voxmidi.audio.analyzer import Analyzer  # noqa: E402
from voxmidi.dsp.tracker import NOTE_ON  # noqa: E402

TAKES = {"take1": "captures/take_20261015_184003.wav", "take2": "captures/take_20261015_191927.wav"}
MIN_REF_NOTE_S = 0.08


def load_wav(path: Path) -> np.ndarray:
    from scipy.io import wavfile
    sr, x = wavfile.read(str(path))
    if x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    elif x.dtype.kind == "i":
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, sr
    return x


def ref_notes(midi: np.ndarray, dt: float) -> list[tuple[float, int]]:
    """Runs of one rounded semitone lasting >= MIN_REF_NOTE_S -> (onset s, midi)."""
    out, start, cur = [], None, None
    r = np.where(np.isfinite(midi) & (midi > 0), np.round(midi), -1).astype(int)
    for i, m in enumerate(list(r) + [-1]):
        if m != cur:
            if cur is not None and cur > 0 and (i - start) * dt >= MIN_REF_NOTE_S - 1e-6:
                out.append((start * dt, cur))
            start, cur = i, m
    # merge repeats of the same note that are split only by a short unvoiced gap
    merged = []
    for t, m in out:
        if merged and merged[-1][1] == m and t - merged[-1][0] < 0.25:
            continue
        merged.append((t, m))
    return merged


def make_analyzer(stick: float, fmin: float = 70.0) -> Analyzer:
    an = Analyzer(SR, fmin=fmin)
    an.set_stickiness(stick)
    an.warm_up()
    return an


def latency_ms(stick: float, fmin: float = 70.0) -> dict[float, float]:
    res = {}
    for f in (155.6, 196.0, 261.6, 440.0):
        vals = []
        for rep in range(3):
            pre = silence(0.3 + 0.01 * rep)
            x = np.concatenate([pre, voice(f, 0.4, seed=rep), silence(0.2)])
            ons = [i for i, e in run_analyzer(make_analyzer(stick, fmin), x) if e[0] == NOTE_ON]
            if ons:
                vals.append((ons[0] - len(pre)) / SR * 1000.0)
        res[f] = float(np.median(vals)) if vals else float("nan")
    return res


def _match(ref, pred, offset: float) -> int:
    """Greedy one-to-one match: same pitch class, note-on from 50 ms before to 150 ms after
    the reference onset (a note-on always comes after the sound starts)."""
    used, hit = set(), 0
    for t, m in ref:
        t += offset
        for j, (tp, mp) in enumerate(pred):
            if j not in used and -0.05 - 1e-9 <= tp - t <= 0.15 + 1e-9 and mp % 12 == m % 12:
                used.add(j)
                hit += 1
                break
    return hit


_OFFSETS: dict[str, float] = {}


def _offset(name: str, ref, x) -> float:
    """The reference tracks were trimmed: find their start in the WAV once, with the default
    setting, so every candidate setting is scored against the same alignment."""
    if name not in _OFFSETS:
        pred = [(i / SR, e[1]) for i, e in run_analyzer(make_analyzer(0.5), x) if e[0] == NOTE_ON]
        grid = np.arange(-1.0, 4.0, 0.01)
        _OFFSETS[name] = float(grid[int(np.argmax([_match(ref, pred, o) for o in grid]))])
    return _OFFSETS[name]


def accuracy(stick: float, fmin: float = 70.0) -> dict:
    fx = np.load(ROOT / "tests/fixtures/sung_pitch_tracks.npz")
    tot_ref = tot_hit = tot_pred = 0
    for name, path in TAKES.items():
        x = load_wav(ROOT / path)
        ref = ref_notes(fx[f"{name}_midi"], float(fx[f"{name}_dt"]))
        off = _offset(name, ref, x)
        pred = [(i / SR, e[1]) for i, e in run_analyzer(make_analyzer(stick, fmin), x) if e[0] == NOTE_ON]
        tot_ref += len(ref)
        tot_hit += _match(ref, pred, off)
        tot_pred += len(pred)
    prec = tot_hit / max(1, tot_pred)
    rec = tot_hit / max(1, tot_ref)
    return {"f1": 2 * prec * rec / max(1e-9, prec + rec), "prec": prec, "rec": rec,
            "extra_per_note": (tot_pred - tot_hit) / max(1, tot_ref), "ref": tot_ref, "pred": tot_pred}


def main() -> None:
    print("stick  fmin | latency ms @ 156 / 196 / 262 / 440 Hz | real takes: F1  prec  rec  extra/note")
    for fmin in (70.0,):
        for stick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            lat = latency_ms(stick, fmin)
            acc = accuracy(stick, fmin)
            print(f"{stick:4.2f}  {fmin:4.0f} | " + " / ".join(f"{v:5.1f}" for v in lat.values())
                  + f" | {acc['f1']:.3f} {acc['prec']:.3f} {acc['rec']:.3f}  {acc['extra_per_note']:.2f}"
                  + f"   ({acc['pred']} note-ons for {acc['ref']} notes)")
    print("reference offsets (s):", {k: round(v, 2) for k, v in _OFFSETS.items()})


if __name__ == "__main__":
    main()
