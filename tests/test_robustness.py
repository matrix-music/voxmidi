"""Offline robustness tests: Analyzer + tracker + detector only (no engine, no devices)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from voxmidi.audio.analyzer import Analyzer, KeySettings
from voxmidi.dsp.notes import hz_to_midi, midi_to_hz
from voxmidi.dsp.scales import SCALES
from voxmidi.dsp.tracker import NOTE_OFF, NOTE_ON
from voxmidi.dsp.yin import PitchDetector

from .synth import SR, run_analyzer, silence, tone, voice

HOP = 128


# --------------------------------------------------------------------------- stress

def _build_stress(seed: int, seconds: float = 60.0):
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    key_changes: dict[int, KeySettings] = {}
    total = 0
    target = int(seconds * SR)
    scale_names = list(SCALES)
    while total < target:
        r = rng.random()
        if r < 0.62:
            midi = float(rng.integers(40, 85))
            hz = midi_to_hz(midi + rng.uniform(-0.3, 0.3))
            seg = voice(hz, float(rng.uniform(0.03, 0.6)), amp=float(10 ** rng.uniform(-2.2, -0.4)),
                        attack_s=float(rng.uniform(0.002, 0.03)), vibrato_cents=float(rng.uniform(0, 40)),
                        noise_db=float(rng.uniform(-70, -35)), seed=int(rng.integers(1 << 30)))
        elif r < 0.78:
            seg = silence(float(rng.uniform(0.01, 0.4)), seed=int(rng.integers(1 << 30)))
        elif r < 0.90:
            n = int(rng.uniform(0.02, 0.15) * SR)
            seg = (float(rng.uniform(0.005, 0.4)) * rng.standard_normal(n)).astype(np.float32)
        else:
            seg = silence(float(rng.uniform(0.005, 0.1)), seed=int(rng.integers(1 << 30)))
            for _ in range(int(rng.integers(1, 4))):
                seg[int(rng.integers(0, seg.shape[0]))] = float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.0))
        # clicks over sung notes too
        if r < 0.62 and rng.random() < 0.15:
            for _ in range(int(rng.integers(1, 4))):
                seg[int(rng.integers(0, seg.shape[0]))] += float(rng.choice([-1, 1]) * rng.uniform(0.3, 0.9))
        if rng.random() < 0.08:
            muted = frozenset(int(v) for v in rng.integers(36, 90, size=int(rng.integers(0, 4))))
            key_changes[total // HOP] = KeySettings(root=int(rng.integers(0, 12)),
                                                    scale=str(rng.choice(scale_names)), muted_notes=muted)
        parts.append(seg)
        total += seg.shape[0]
    return np.concatenate(parts).astype(np.float32), key_changes


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_long_random_stress_never_leaves_stuck_or_double_notes(seed):
    x, key_changes = _build_stress(seed)
    an = Analyzer(SR, hop=HOP)
    held = None
    n_on = n_off = 0
    n_hops = x.shape[0] // HOP

    def apply(events, where):
        nonlocal held, n_on, n_off
        for kind, note, vel in events:
            if kind == "bend":
                continue
            if kind == NOTE_ON:
                assert held is None, f"hop {where}: note_on {note} while {held} still held (second note-on)"
                assert 0 <= note <= 127 and 1 <= vel <= 127, (where, note, vel)
                held = note
                n_on += 1
            else:
                assert held == note, f"hop {where}: note_off {note} but held is {held}"
                held = None
                n_off += 1
        # At most one held note by construction of `held`; the tracker must agree.
        assert an.tracker.active == held, f"hop {where}: tracker.active={an.tracker.active} vs events {held}"

    for h in range(n_hops):
        if h in key_changes:
            apply(an.set_key(key_changes[h]), f"{h} (set_key)")
            if held is not None:
                assert an.tracker.allowed[held]
        apply(an.process(x[h * HOP:(h + 1) * HOP]), h)
        if held is not None:
            assert an.tracker.allowed[held], f"hop {h}: holding disallowed note {held}"
    apply(an.release(), "final release")
    assert held is None
    assert n_on == n_off
    assert n_on > 20, f"stress signal produced only {n_on} notes - test is not exercising anything"
    print(f"stress seed {seed}: {n_hops} hops, {n_on} note-ons, {len(key_changes)} key changes")


# --------------------------------------------------------------------------- glitches

def _glitched(clean: np.ndarray, rng, lo_ms=20, hi_ms=40, glitch=(10, 40)) -> np.ndarray:
    """Copy `clean`, every lo..hi ms either dropping or duplicating 10..40 samples."""
    out, p = [], 0
    n = clean.shape[0]
    while p < n:
        seg = int(rng.uniform(lo_ms, hi_ms) * SR / 1000)
        out.append(clean[p:p + seg])
        p += seg
        g = int(rng.integers(glitch[0], glitch[1] + 1))
        if rng.random() < 0.5:
            p += g  # drop
        else:
            out.append(clean[max(0, p - g):p])  # duplicate the last g samples
    return np.concatenate(out).astype(np.float32)


# 10-40-sample jumps every 20-40 ms. Before the settle/time-based switching
# rules this produced 45-58 extra note-ons/s; it now passes.
@pytest.mark.parametrize("f0", [110.0, 155.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sample_discontinuities_do_not_retrigger(f0, seed):
    rng = np.random.default_rng(seed)
    secs = 4.0
    clean = voice(f0, secs + 0.5, seed=seed)
    x = np.concatenate([silence(0.1), _glitched(clean, rng)])
    events = run_analyzer(Analyzer(SR, hop=HOP), x)
    ons = [e for _, e in events if e[0] == NOTE_ON]
    offs = [e for _, e in events if e[0] == NOTE_OFF]
    dur = (x.shape[0] - 0.1 * SR) / SR
    extra = max(0, len(ons) - 1)
    print(f"glitch {f0:6.1f} Hz seed {seed}: {len(ons)} note-ons ({extra} extra) over {dur:.2f} s = "
          f"{extra / dur:.2f}/s; notes {[e[1] for e in ons][:12]}")
    assert extra / dur <= 2.0, f"{extra} extra note-ons in {dur:.1f} s: {[e[1] for e in ons]}"
    # And whatever happened is balanced after release.
    assert len(ons) - len(offs) in (0, 1)


# --------------------------------------------------------------------------- octave at onset

def _onset_notes(x, an=None):
    events = run_analyzer(an or Analyzer(SR, hop=HOP), x)
    return [e[1] for _, e in events if e[0] == NOTE_ON]


def _profile(kind: str, hz: float) -> np.ndarray:
    if kind == "voice":
        return voice(hz, 0.4)
    if kind == "weak_f0":
        x = tone(hz, 0.4, harmonics=(0.3, 1.0, 0.6, 0.3), amp=0.3)
        a = int(0.005 * SR)
        x[:a] *= np.linspace(0, 1, a, dtype=np.float32)
        return x
    if kind == "weak_f0_abrupt":
        return tone(hz, 0.4, harmonics=(0.3, 1.0, 0.6, 0.3), amp=0.3)
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["voice", "weak_f0", "weak_f0_abrupt"])
@pytest.mark.parametrize("midi", list(range(41, 70)))  # F2 (87 Hz) .. A4 (440 Hz); E2 82.4 added below
def test_first_note_on_has_correct_octave(kind, midi):
    hz = midi_to_hz(midi)
    notes = _onset_notes(np.concatenate([silence(0.15), _profile(kind, hz), silence(0.15)]))
    assert notes, f"{kind} {hz:.1f} Hz: no note-on at all"
    assert notes[0] == midi, f"{kind} {hz:.1f} Hz (midi {midi}): first note-on {notes[0]}, all {notes}"


@pytest.mark.parametrize("kind", ["voice", "weak_f0", "weak_f0_abrupt"])
def test_first_note_on_lowest_range_82hz(kind):
    hz = midi_to_hz(40)  # E2 = 82.41 Hz
    notes = _onset_notes(np.concatenate([silence(0.15), _profile(kind, hz), silence(0.15)]))
    assert notes and notes[0] == 40, f"{kind} 82.4 Hz: {notes}"


# --------------------------------------------------------------------------- accuracy in noise

def test_pitch_accuracy_at_20db_snr_100_to_800hz():
    rng = np.random.default_rng(42)
    freqs = [100, 120, 147, 185, 220, 262, 330, 392, 466, 554, 659, 800]
    worst = (0.0, 0.0)
    rows = []
    for f in freqs:
        sig = voice(float(f), 0.6, noise_db=-120.0)
        sig_rms = float(np.sqrt(np.mean(sig[int(0.1 * SR):] ** 2)))
        noise = rng.standard_normal(sig.shape[0]).astype(np.float32) * (sig_rms * 10 ** (-20 / 20))
        x = sig + noise
        det = PitchDetector(SR)
        hl = det.history_len
        errs, conf_errs, voiced, total = [], [], 0, 0
        for end in range(int(0.15 * SR), x.shape[0], HOP):
            if end < hl:
                continue
            total += 1
            r = det.detect(x[end - hl:end])
            if r.f0 > 0:
                voiced += 1
                errs.append(1200.0 * np.log2(r.f0 / f))
                if r.aperiodicity < 0.12:  # frames the tracker is allowed to act on (confident_ap)
                    conf_errs.append(1200.0 * np.log2(r.f0 / f))
        errs = np.array(errs)
        mx = float(np.max(np.abs(errs))) if errs.size else float("inf")
        cmx = float(np.max(np.abs(conf_errs))) if conf_errs else float("inf")
        rows.append((f, mx, voiced / total, cmx, len(errs) - len(conf_errs)))
        if mx > worst[0]:
            worst = (mx, float(f))
    for f, mx, frac, cmx, n_unconf in rows:
        print(f"20 dB SNR {f:4d} Hz: max |err| {mx:7.2f} cents (confident frames only {cmx:6.2f}; "
              f"{n_unconf} unconfident frames), voiced {100 * frac:5.1f}%")
    print(f"20 dB SNR worst case: {worst[0]:.2f} cents at {worst[1]:.0f} Hz")
    for f, mx, frac, cmx, n_unconf in rows:
        assert frac >= 0.8, f"{f} Hz voiced only {frac:.0%}"
        # Raw detector outliers (90-132 cents at 147/185 Hz, 1-3 frames of 169)
        # all have aperiodicity 0.125-0.148, so the tracker may not act on them.
        # What can reach MIDI is the confident frames: those must be accurate.
        assert cmx < 15.0, f"{f} Hz: max error on confident frames {cmx:.1f} cents"


# --------------------------------------------------------------------------- performance

@pytest.mark.parametrize("f0", [110.0, 880.0])
def test_detect_time_per_call(f0):
    det = PitchDetector(SR)
    x = voice(f0, 0.5)
    frame = np.ascontiguousarray(x[-det.history_len:])
    for _ in range(50):  # warm up (numba compile / cache load)
        det.detect(frame)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        det.detect(frame)
    us = (time.perf_counter() - t0) / n * 1e6
    print(f"detect {f0:5.0f} Hz: {us:.1f} us/call over {n} calls")
    assert us < 200.0
