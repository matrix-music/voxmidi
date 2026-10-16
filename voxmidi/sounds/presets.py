"""Synth presets for the built-in sound engine, plus an offline reference renderer.

The real-time engine (engine.py) implements the *same semantics* as
``render_note`` below; the renderer is the reference for what a preset should
sound like and is what the tests audition.

Semantics (shared by the reference renderer and the real-time engine)
---------------------------------------------------------------------
* Pitch: ``f = 440 * 2**((note - 69) / 12)``. Vibrato adds ``vibrato_cents *
  lfo`` cents (``lfo`` is a sine, -1..1, rate ``lfo_rate_hz``, starting at 0).
* Oscillators: ``osc1`` at level 1.0; ``osc2`` (if not None) at ``f`` detuned by
  ``osc2_detune_cents`` with level ``osc2_level``; ``sub`` is a sine at ``f/2``
  with level ``sub_level``; ``noise`` is white noise (uniform -1..1) at ``noise_level * 0.5``.
  Saw / square are band-limited (polyBLEP). The oscillators are summed (not
  normalised - ``gain_db`` takes care of overall level) and go through the
  filter, then the amp envelope.
* Filter: 2-pole resonant low-pass (RBJ biquad), ``Q = 0.7071 + 9 * resonance``.
  Cutoff = ``cutoff_hz * (f / 261.63) ** keytrack * 2 ** (filter_env_octaves *
  fenv + lfo_filter_octaves * lfo)`` where ``fenv`` is the 0..1 filter ADSR.
  Clamped to 20 Hz .. 0.45 * sample rate.
* ADSR (amp and filter): linear attack, then exponential decay to the sustain
  level and exponential release from whatever level the envelope has at note
  off. Decay and release times are the time to settle (the curve is
  ``exp(-5 t / T)`` rescaled so it lands exactly on its target at ``T``).
  Times below 1 ms are clamped to 1 ms.
* Velocity (1..127): amplitude ``(velocity / 127) ** 0.7``.
* Delay: feedback delay ``d[n] = x[n - D] + feedback * d[n - D]`` with
  ``D = delay_s * sr``; output = ``dry + delay_mix * d`` (a send: the dry
  signal is untouched). ``delay_s == 0`` or ``delay_mix == 0`` disables it.
* ``gain_db`` is applied last.
* Mono presets are legato (one voice, ``glide_s`` portamento between
  overlapping notes); poly presets give every note its own voice. A single
  note, which is all ``render_note`` renders, is identical either way.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

_WAVEFORMS = ("saw", "square", "triangle", "sine")
_FILTER_BLOCK = 64          # samples between filter coefficient updates
_KEYTRACK_REF_HZ = 261.6256  # C4: cutoff_hz is "at rest" for this note when keytrack < 1


@dataclass(frozen=True)
class SynthPreset:
    name: str
    osc1: str                 # "saw" | "square" | "triangle" | "sine"
    osc2: str | None          # second oscillator (same choices) or None
    osc2_detune_cents: float  # osc2 detune against osc1
    osc2_level: float         # 0..1
    sub_level: float          # 0..1, sine one octave down
    noise_level: float        # 0..1 (breath / air)
    cutoff_hz: float          # low-pass cutoff at rest
    resonance: float          # 0..0.9
    filter_env_octaves: float  # filter envelope depth (octaves above cutoff at peak)
    keytrack: float           # 0..1, cutoff follows the note (1 = fully)
    amp_adsr: tuple[float, float, float, float]     # attack s, decay s, sustain 0..1, release s
    filter_adsr: tuple[float, float, float, float]
    lfo_rate_hz: float
    vibrato_cents: float      # LFO -> pitch
    lfo_filter_octaves: float  # LFO -> cutoff
    glide_s: float            # portamento between legato notes (mono presets)
    mono: bool                # True: one voice, legato; False: polyphonic
    delay_s: float            # feedback delay time (0 = off)
    delay_feedback: float     # 0..0.85
    delay_mix: float          # 0..1
    gain_db: float            # output trim so presets sit at similar loudness


PRESETS: dict[str, SynthPreset] = {}


def _add(p: SynthPreset) -> None:
    PRESETS[p.name] = p


# gain_db values were tuned with the renderer below so that every preset has
# about the same RMS on a held note (see tests/test_sounds_design.py).
_add(SynthPreset(
    name="Lead",
    osc1="saw", osc2="square", osc2_detune_cents=7.0, osc2_level=0.5,
    sub_level=0.0, noise_level=0.0,
    cutoff_hz=3200.0, resonance=0.2, filter_env_octaves=1.2, keytrack=0.6,
    amp_adsr=(0.008, 0.20, 0.85, 0.18),
    filter_adsr=(0.004, 0.30, 0.45, 0.25),
    lfo_rate_hz=5.5, vibrato_cents=14.0, lfo_filter_octaves=0.0,
    glide_s=0.06, mono=True,
    delay_s=0.28, delay_feedback=0.30, delay_mix=0.20,
    gain_db=-14.5,
))
_add(SynthPreset(
    name="Bass",
    osc1="saw", osc2="square", osc2_detune_cents=-6.0, osc2_level=0.35,
    sub_level=0.8, noise_level=0.0,
    cutoff_hz=240.0, resonance=0.2, filter_env_octaves=2.8, keytrack=0.25,
    amp_adsr=(0.003, 0.25, 0.75, 0.10),
    filter_adsr=(0.002, 0.16, 0.08, 0.10),
    lfo_rate_hz=0.0, vibrato_cents=0.0, lfo_filter_octaves=0.0,
    glide_s=0.04, mono=True,
    delay_s=0.0, delay_feedback=0.0, delay_mix=0.0,
    gain_db=-15.5,
))
_add(SynthPreset(
    name="Pad",
    osc1="saw", osc2="saw", osc2_detune_cents=12.0, osc2_level=0.9,
    sub_level=0.2, noise_level=0.04,
    cutoff_hz=1500.0, resonance=0.15, filter_env_octaves=1.0, keytrack=0.9,
    amp_adsr=(0.55, 1.0, 0.85, 1.2),
    filter_adsr=(0.8, 1.2, 0.6, 1.5),
    lfo_rate_hz=0.25, vibrato_cents=3.0, lfo_filter_octaves=0.8,
    glide_s=0.0, mono=False,
    delay_s=0.38, delay_feedback=0.45, delay_mix=0.35,
    gain_db=-14.5,
))
_add(SynthPreset(
    name="Pluck",
    osc1="saw", osc2="triangle", osc2_detune_cents=5.0, osc2_level=0.5,
    sub_level=0.0, noise_level=0.0,
    cutoff_hz=1000.0, resonance=0.12, filter_env_octaves=2.4, keytrack=0.7,
    amp_adsr=(0.002, 0.5, 0.0, 0.15),
    filter_adsr=(0.001, 0.22, 0.0, 0.20),
    lfo_rate_hz=0.0, vibrato_cents=0.0, lfo_filter_octaves=0.0,
    glide_s=0.0, mono=False,
    delay_s=0.25, delay_feedback=0.30, delay_mix=0.20,
    gain_db=-7.5,
))
_add(SynthPreset(
    name="Keys",
    osc1="triangle", osc2="square", osc2_detune_cents=4.0, osc2_level=0.18,
    sub_level=0.2, noise_level=0.0,
    cutoff_hz=2300.0, resonance=0.10, filter_env_octaves=1.5, keytrack=0.8,
    amp_adsr=(0.005, 0.9, 0.35, 0.35),
    filter_adsr=(0.002, 0.5, 0.3, 0.30),
    lfo_rate_hz=4.5, vibrato_cents=0.0, lfo_filter_octaves=0.0,
    glide_s=0.0, mono=False,
    delay_s=0.30, delay_feedback=0.25, delay_mix=0.15,
    gain_db=-9.0,
))
_add(SynthPreset(
    name="Square lead",
    osc1="square", osc2="square", osc2_detune_cents=8.0, osc2_level=0.7,
    sub_level=0.0, noise_level=0.0,
    cutoff_hz=2800.0, resonance=0.15, filter_env_octaves=0.5, keytrack=0.5,
    amp_adsr=(0.010, 0.10, 0.85, 0.12),
    filter_adsr=(0.005, 0.20, 0.60, 0.15),
    lfo_rate_hz=5.0, vibrato_cents=18.0, lfo_filter_octaves=0.0,
    glide_s=0.03, mono=True,
    delay_s=0.22, delay_feedback=0.25, delay_mix=0.15,
    gain_db=-17.5,
))

MELODY_DEFAULT = "Lead"
CHORD_DEFAULT = "Pad"


# --------------------------------------------------------------------------
# offline reference renderer
# --------------------------------------------------------------------------

def _blep(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """PolyBLEP residual for a unit step at phase 0 (t in [0,1))."""
    out = np.zeros_like(t)
    m = t < dt
    x = t[m] / dt[m]
    out[m] = x + x - x * x - 1.0
    m = t > 1.0 - dt
    x = (t[m] - 1.0) / dt[m]
    out[m] = x * x + x + x + 1.0
    return out


def _oscillator(kind: str, phase: np.ndarray, dt: np.ndarray) -> np.ndarray:
    if kind == "sine":
        return np.sin(2.0 * np.pi * phase)
    if kind == "triangle":
        return 4.0 * np.abs(phase - 0.5) - 1.0
    if kind == "saw":
        return 2.0 * phase - 1.0 - _blep(phase, dt)
    if kind == "square":
        sq = np.where(phase < 0.5, 1.0, -1.0)
        return sq + _blep(phase, dt) - _blep((phase + 0.5) % 1.0, dt)
    raise ValueError(f"unknown waveform {kind!r}")


def _adsr(n: int, hold_n: int, sr: int, adsr) -> np.ndarray:
    """Envelope (0..1) over n samples; note off at sample ``hold_n``."""
    a, d, s, r = (max(float(adsr[0]), 0.001), max(float(adsr[1]), 0.001),
                  float(adsr[2]), max(float(adsr[3]), 0.001))
    t = np.arange(n) / sr
    k = 5.0
    norm = 1.0 - np.exp(-k)
    env = np.where(
        t < a, t / a,
        s + (1.0 - s) * (np.exp(-k * np.clip(t - a, 0.0, d) / d) - np.exp(-k)) / norm)
    if hold_n < n:
        level = env[hold_n] if hold_n >= 0 else 0.0
        tr = np.clip(t[hold_n:] - hold_n / sr, 0.0, r)
        env[hold_n:] = level * (np.exp(-k * tr / r) - np.exp(-k)) / norm
    return env


def _lowpass(x: np.ndarray, cutoff: np.ndarray, q: float, sr: int) -> np.ndarray:
    """Time-varying RBJ low-pass; coefficients refreshed every _FILTER_BLOCK samples."""
    out = np.empty_like(x)
    zi = np.zeros(2)
    n = len(x)
    for s in range(0, n, _FILTER_BLOCK):
        e = min(s + _FILTER_BLOCK, n)
        fc = cutoff[min(s + _FILTER_BLOCK // 2, n - 1)]
        w0 = 2.0 * np.pi * fc / sr
        cw, alpha = np.cos(w0), np.sin(w0) / (2.0 * q)
        a0 = 1.0 + alpha
        b = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2]) / a0
        a = np.array([1.0, -2.0 * cw / a0, (1.0 - alpha) / a0])
        out[s:e], zi = lfilter(b, a, x[s:e], zi=zi)
    return out


def _delay(x: np.ndarray, delay_s: float, feedback: float, mix: float, sr: int) -> np.ndarray:
    d_n = int(round(delay_s * sr))
    if d_n <= 0 or mix <= 0.0 or d_n >= len(x):
        return x
    wet = np.zeros_like(x)
    for s in range(d_n, len(x), d_n):
        e = min(s + d_n, len(x))
        wet[s:e] = x[s - d_n:e - d_n] + feedback * wet[s - d_n:e - d_n]
    return x + mix * wet


def render_note(preset: SynthPreset, midi_note: int, seconds: float,
                sample_rate: int = 48000, velocity: int = 100,
                hold_s: float | None = None) -> np.ndarray:
    """Render one note offline (float32 mono, ``seconds`` long).

    The note is held for ``hold_s`` seconds (default: the whole render, so no
    release) and then released; the release tail and delay repeats ring out
    for whatever time remains.
    """
    sr = int(sample_rate)
    n = int(round(seconds * sr))
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    hold_n = n if hold_s is None else int(round(max(hold_s, 0.0) * sr))
    t = np.arange(n) / sr

    f0 = 440.0 * 2.0 ** ((midi_note - 69) / 12.0)
    lfo = np.sin(2.0 * np.pi * preset.lfo_rate_hz * t) if preset.lfo_rate_hz > 0 else np.zeros(n)
    f_inst = f0 * 2.0 ** (preset.vibrato_cents * lfo / 1200.0)

    dt1 = np.clip(f_inst / sr, 1e-6, 0.49)
    ph1 = np.cumsum(dt1) % 1.0
    sig = _oscillator(preset.osc1, ph1, dt1)

    if preset.osc2 is not None and preset.osc2_level > 0:
        r2 = 2.0 ** (preset.osc2_detune_cents / 1200.0)
        dt2 = np.clip(dt1 * r2, 1e-6, 0.49)
        ph2 = (np.cumsum(dt2) + 0.37) % 1.0   # fixed phase offset: no "phase-locked" start
        sig = sig + preset.osc2_level * _oscillator(preset.osc2, ph2, dt2)
    if preset.sub_level > 0:
        sig = sig + preset.sub_level * np.sin(np.pi * np.cumsum(dt1))   # half the frequency
    if preset.noise_level > 0:
        rng = np.random.default_rng(midi_note)
        sig = sig + preset.noise_level * 0.5 * rng.uniform(-1.0, 1.0, n)

    fenv = _adsr(n, hold_n, sr, preset.filter_adsr)
    cutoff = preset.cutoff_hz * (f0 / _KEYTRACK_REF_HZ) ** preset.keytrack * 2.0 ** (
        preset.filter_env_octaves * fenv + preset.lfo_filter_octaves * lfo)
    cutoff = np.clip(cutoff, 20.0, 0.45 * sr)
    sig = _lowpass(sig, cutoff, 0.7071 + 9.0 * preset.resonance, sr)

    vel = (min(max(int(velocity), 1), 127) / 127.0) ** 0.7
    sig = sig * _adsr(n, hold_n, sr, preset.amp_adsr) * vel
    sig = _delay(sig, preset.delay_s, preset.delay_feedback, preset.delay_mix, sr)
    sig = sig * 10.0 ** (preset.gain_db / 20.0)
    return sig.astype(np.float32)
