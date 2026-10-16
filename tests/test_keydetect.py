"""Tests for the mode-aware key detector (voxmidi.dsp.keydetect)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from voxmidi.dsp.keydetect import KeyDetector, KeySuggestion
from voxmidi.dsp.scales import SCALES

NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FIXTURE = Path(__file__).parent / "fixtures" / "sung_pitch_tracks.npz"
FRAME = 0.005  # 5 ms analysis frames


def fmt(sugs):
    return ", ".join(f"{NOTE[s.root]} {s.scale} ({s.score:.3f})" for s in sugs)


def melody_frames(root: int, scale: str, seed: int, n_notes: int = 40):
    """Fractional MIDI pitch per 5 ms frame of a synthetic sung melody.

    Notes come from the scale (tonic 3x, fifth 2x), each 0.2-0.5 s, with 15-cent
    jitter, +-30 cent 5.5 Hz vibrato, a +-20 cent per-note detune, and 30% of
    frames gliding between the previous and the current note."""
    rng = np.random.default_rng(seed)
    offsets = list(SCALES[scale])
    w = np.array([3.0 if o == 0 else 2.0 if o == 7 else 1.0 for o in offsets])
    w /= w.sum()
    base = 60 + root                       # tonic near middle C
    notes = []
    for o in rng.choice(offsets, size=n_notes, p=w):
        notes.append(base + (o - 12 if o > 7 else o))   # keep the range within ~an octave
    out = []
    t = 0.0
    prev = notes[0]
    for note in notes:
        dur = rng.uniform(0.2, 0.5)
        n = int(dur / FRAME)
        detune = rng.uniform(-0.2, 0.2)
        for i in range(n):
            tt = t + i * FRAME
            target = note + detune
            if rng.random() < 0.30:
                p = rng.uniform(min(prev, note), max(prev, note))
            else:
                p = target
            p += 0.30 * np.sin(2 * np.pi * 5.5 * tt) + rng.normal(0, 0.15)
            out.append(p)
        t += n * FRAME
        prev = note
    return np.array(out)


def run(frames, dt=FRAME, half_life=None):
    det = KeyDetector(half_life_s=half_life)
    for m in frames:
        det.add(float(m), dt)
    return det


SYNTH_CASES = [
    (0, "Major", 1),
    (9, "Natural minor", 2),
    (4, "Harmonic minor", 3),
    (2, "Dorian", 14),
    (7, "Mixolydian", 5),
    (6, "Major pentatonic", 6),
    (9, "Minor pentatonic", 7),
]


def test_synthetic_keys():
    top1 = 0
    for root, scale, seed in SYNTH_CASES:
        det = run(melody_frames(root, scale, seed))
        sugs = det.suggestions(3)
        names = [(s.root, s.scale) for s in sugs]
        print(f"{NOTE[root]} {scale}: {fmt(sugs)}")
        assert (root, scale) in names, f"{NOTE[root]} {scale} not in top 3"
        top1 += names[0] == (root, scale)
    print("top-1 hits:", top1, "/", len(SYNTH_CASES))
    assert top1 >= 6


def _real(take: str):
    d = np.load(FIXTURE)
    det = KeyDetector(half_life_s=None)
    dt = float(d[f"{take}_dt"])
    for m in d[f"{take}_midi"]:
        if np.isfinite(m) and m > 0:
            det.add(float(m), dt)
    return det


def test_real_take2_is_d_mixolydian():
    sugs = _real("take2").suggestions(3)
    print("take2:", fmt(sugs), "conf", round(sugs[0].confidence, 3))
    assert (sugs[0].root, sugs[0].scale) == (2, "Mixolydian")


def test_real_take1_is_a_sharp_minor_family():
    sugs = _real("take1").suggestions(3)
    print("take1:", fmt(sugs), "conf", round(sugs[0].confidence, 3))
    assert sugs[0].root == 10
    assert sugs[0].scale in {"Natural minor", "Harmonic minor", "Phrygian", "Minor pentatonic"}


def test_decay_follows_modulation():
    cmaj = melody_frames(0, "Major", 11, n_notes=60)
    emaj = melody_frames(4, "Major", 12, n_notes=60)
    # tile/trim so that it is 20 s of C then 60 s of E
    cmaj = np.resize(cmaj, int(20 / FRAME))
    emaj = np.resize(emaj, int(60 / FRAME))
    det = run(np.concatenate([cmaj, emaj]), half_life=20.0)
    top = det.suggestions(3)[0]
    print("decay:", fmt(det.suggestions(3)))
    assert (top.root, top.scale) == (4, "Major")
    # sanity: while only C has been heard, C major wins
    det2 = run(cmaj, half_life=20.0)
    assert (det2.suggestions(1)[0].root, det2.suggestions(1)[0].scale) == (0, "Major")


def test_empty_reset_and_voiced_seconds():
    det = KeyDetector()
    assert det.suggestions() == []
    assert det.voiced_seconds == 0.0
    det.add(60.0, 0.5)
    det.add(62.0, 0.25)
    assert 0.74 < det.voiced_seconds < 0.75   # 0.5 s has decayed very slightly
    assert det.suggestions()
    det.reset()
    assert det.suggestions() == []
    assert det.voiced_seconds == 0.0

    nd = KeyDetector(half_life_s=None)
    for _ in range(100):
        nd.add(60.0, 0.01)
    assert nd.voiced_seconds == pytest.approx(1.0)

    # decayed total: 1 s of old audio is worth half after one half-life of newer audio
    d = KeyDetector(half_life_s=1.0)
    d.add(60.0, 1.0)
    d.add(60.0, 1.0)
    # total = 1*0.5 (first, aged one half-life... ) + 1 -> weights: older 0.5, newest ~1 (within a frame)
    assert 1.4 < d.voiced_seconds < 1.8


def test_suggestion_shape_and_no_chromatic():
    sugs = run(melody_frames(0, "Major", 1)).suggestions(10)
    assert len(sugs) == 10
    assert len({(s.root, s.scale) for s in sugs}) == 10
    scores = [s.score for s in sugs]
    assert scores == sorted(scores, reverse=True)
    for s in sugs:
        assert isinstance(s, KeySuggestion)
        assert 0 <= s.root < 12
        assert s.scale in SCALES and s.scale != "Chromatic"
        assert 0.0 <= s.confidence <= 1.0
    # nothing can be chromatic even when asked for everything
    allk = run(melody_frames(0, "Major", 1)).suggestions(10_000)
    assert all(s.scale != "Chromatic" for s in allk)


def test_long_run_renormalisation_is_stable():
    # a very short half-life forces repeated rescaling of the decay factor
    det = KeyDetector(half_life_s=0.05)
    for i in range(20000):
        det.add(60.0 + 7 * (i % 2), 0.005)
    assert np.isfinite(det.voiced_seconds)
    assert det.suggestions(1)


def test_performance():
    det = KeyDetector()
    rng = np.random.default_rng(0)
    pitches = (60 + rng.uniform(0, 12, 375)).tolist()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for p in pitches:
            det.add(p, 0.00267)
        best = min(best, time.perf_counter() - t0)
    print(f"375 x add(): {best * 1e3:.3f} ms")
    assert best < 0.003

    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        det.suggestions(3)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    print(f"suggestions(): median {med * 1e3:.3f} ms")
    assert med < 0.005


def test_confidence_clean_vs_mixed():
    """Median confidence of clean single-key melodies is clearly above that of
    melodies that alternate between two unrelated keys (C major / F# major)."""
    clean, mixed = [], []
    for seed in range(12):
        clean.append(run(melody_frames(seed % 12, "Major", 200 + seed)).suggestions(1)[0].confidence)
        a = melody_frames(0, "Major", 300 + seed)
        b = melody_frames(6, "Major", 400 + seed)
        n = min(len(a), len(b))
        mixed.append(run(np.concatenate([a[:n], b[:n]])).suggestions(1)[0].confidence)
    c, m = float(np.median(clean)), float(np.median(mixed))
    print(f"confidence clean {c:.3f}  mixed {m:.3f}")
    assert all(0.0 <= x <= 1.0 for x in clean + mixed)
    assert c > m + 0.15 and c > 2 * m
