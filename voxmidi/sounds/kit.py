"""808-style drum kit, synthesised with numpy/scipy only (royalty-free).

``python -m voxmidi.sounds.kit [out_dir]`` regenerates the WAV files
(default: ``voxmidi/sounds/kit/``). All files are 48 kHz, 16-bit, mono, peak
about -1 dBFS, DC-free, with a short fade-out.
"""
from __future__ import annotations

import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

KIT_SR = 48000
KIT_DIR = Path(__file__).resolve().parent / "kit"
PEAK = 0.89                      # about -1 dBFS (contract: <= 0.9)

KIT_SOUNDS: tuple[str, ...] = (
    "kick", "snare", "clap", "closed_hat", "open_hat",
    "low_tom", "mid_tom", "high_tom", "rim", "cowbell", "crash",
)

# General MIDI percussion note -> kit sound.
GM_DEFAULT: dict[int, str] = {
    35: "kick",        # acoustic bass drum
    36: "kick",        # bass drum 1
    37: "rim",         # side stick
    38: "snare",       # acoustic snare
    39: "clap",        # hand clap
    40: "snare",       # electric snare
    41: "low_tom",     # low floor tom
    42: "closed_hat",  # closed hi-hat
    43: "low_tom",     # high floor tom
    44: "closed_hat",  # pedal hi-hat
    45: "low_tom",     # low tom
    46: "open_hat",    # open hi-hat
    47: "mid_tom",     # low-mid tom
    48: "mid_tom",     # hi-mid tom
    49: "crash",       # crash cymbal 1
    50: "high_tom",    # high tom
    51: "crash",       # ride cymbal (no ride in the kit)
    52: "crash",       # chinese cymbal
    53: "cowbell",     # ride bell
    54: "closed_hat",  # tambourine
    55: "crash",       # splash cymbal
    56: "cowbell",     # cowbell
    57: "crash",       # crash cymbal 2
}

# 808 hi-hat / cymbal oscillator frequencies (Hz): the classic inharmonic set.
_METAL = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


# --------------------------------------------------------------------------
# synthesis helpers
# --------------------------------------------------------------------------

def _t(dur: float) -> np.ndarray:
    return np.arange(int(round(dur * KIT_SR))) / KIT_SR


def _sweep(t: np.ndarray, f_start: float, f_end: float, tau: float) -> np.ndarray:
    """Sine whose frequency falls exponentially from f_start to f_end."""
    phase = f_end * t + (f_start - f_end) * tau * (1.0 - np.exp(-t / tau))
    return np.sin(2.0 * np.pi * phase)


def _square(t: np.ndarray, f: float, phase: float = 0.0) -> np.ndarray:
    return np.where(((t * f + phase) % 1.0) < 0.5, 1.0, -1.0)


def _noise(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.standard_normal(n)


def _filt(x: np.ndarray, kind: str, freq, order: int = 4) -> np.ndarray:
    sos = butter(order, freq, btype=kind, fs=KIT_SR, output="sos")
    return sosfilt(sos, x)


def _env(t: np.ndarray, tau: float, attack: float = 0.0008) -> np.ndarray:
    e = np.exp(-t / tau)
    if attack > 0:
        e = e * np.minimum(t / attack, 1.0)
    return e


def _finish(x: np.ndarray, fade_s: float = 0.02) -> np.ndarray:
    """Remove DC exactly (under the fade-out window), fade out, normalise to PEAK."""
    w = np.ones(len(x))
    nf = min(int(fade_s * KIT_SR), len(x))
    if nf > 1:
        w[-nf:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, nf)))
    w[-1] = 0.0
    x = (x - np.sum(x * w) / np.sum(w)) * w
    return x / np.max(np.abs(x)) * PEAK


# --------------------------------------------------------------------------
# the sounds
# --------------------------------------------------------------------------

def _kick(rng) -> np.ndarray:
    t = _t(0.6)
    body = _sweep(t, 175.0, 48.0, 0.032) * _env(t, 0.26, 0.0005)
    body = np.tanh(1.7 * body) / np.tanh(1.7)          # warm saturation
    click = _filt(_noise(rng, len(t)), "lowpass", 4500.0, 2) * np.exp(-t / 0.0012)
    thump = _sweep(t, 320.0, 110.0, 0.006) * np.exp(-t / 0.006)
    return _finish(body + 0.22 * click + 0.35 * thump, 0.06)


def _snare(rng) -> np.ndarray:
    t = _t(0.35)
    body = (0.7 * _sweep(t, 230.0, 185.0, 0.02) + 0.35 * _sweep(t, 360.0, 325.0, 0.02)) * _env(t, 0.055)
    noise = _filt(_noise(rng, len(t)), "highpass", 1800.0, 2)
    noise = _filt(noise, "lowpass", 9500.0, 2) * (0.75 * _env(t, 0.07, 0.0003) + 0.25 * _env(t, 0.13, 0.0003))
    return _finish(0.95 * body + 0.95 * noise, 0.05)


def _clap(rng) -> np.ndarray:
    t = _t(0.4)
    n = _filt(_noise(rng, len(t)), "bandpass", [850.0, 3600.0], 2)
    env = np.zeros_like(t)
    for i, start in enumerate((0.0, 0.0105, 0.0215, 0.0335)):
        m = t >= start
        env[m] += np.exp(-(t[m] - start) / 0.0045) * (0.85 if i < 3 else 0.6)
    m = t >= 0.0335
    env[m] += 0.9 * np.exp(-(t[m] - 0.0335) / 0.085)
    env *= np.minimum(t / 0.0004, 1.0)
    room = _filt(_noise(rng, len(t)), "highpass", 4500.0, 2) * 0.12 * np.exp(-t / 0.15)
    return _finish(n * env + room, 0.06)


def _metal(t: np.ndarray, scale: float = 1.0) -> np.ndarray:
    sig = np.zeros_like(t)
    for i, f in enumerate(_METAL):
        sig += _square(t, f * scale, 0.13 * i)
    return sig / len(_METAL)


def _closed_hat(rng) -> np.ndarray:
    t = _t(0.1)
    m = _filt(_metal(t, 1.0) + 0.5 * _noise(rng, len(t)), "highpass", 7000.0, 4)
    m = _filt(m, "lowpass", 15500.0, 2)
    return _finish(m * (0.8 * _env(t, 0.012, 0.0003) + 0.2 * _env(t, 0.03, 0.0003)), 0.02)


def _open_hat(rng) -> np.ndarray:
    t = _t(0.5)
    m = _filt(_metal(t, 1.0) + 0.5 * _noise(rng, len(t)), "highpass", 6500.0, 4)
    m = _filt(m, "lowpass", 15500.0, 2)
    return _finish(m * (0.6 * _env(t, 0.05, 0.0003) + 0.4 * _env(t, 0.11, 0.0003)), 0.08)


def _tom(rng, f_start: float, f_end: float, tau_amp: float, dur: float) -> np.ndarray:
    t = _t(dur)
    body = _sweep(t, f_start, f_end, 0.03) * _env(t, tau_amp, 0.0006)
    body = np.tanh(1.3 * body) / np.tanh(1.3)
    over = 0.18 * _sweep(t, f_start * 1.9, f_end * 1.9, 0.03) * np.exp(-t / (tau_amp * 0.35))
    click = _filt(_noise(rng, len(t)), "bandpass", [800.0, 5000.0], 2) * np.exp(-t / 0.0025)
    return _finish(body + over + 0.2 * click, 0.05)


def _rim(rng) -> np.ndarray:
    t = _t(0.1)
    tone = (_sweep(t, 1750.0, 1650.0, 0.01) + 0.8 * _sweep(t, 480.0, 440.0, 0.01)) * np.exp(-t / 0.011)
    click = _filt(_noise(rng, len(t)), "highpass", 1500.0, 2) * np.exp(-t / 0.0012)
    return _finish(tone + 0.9 * click, 0.02)


def _cowbell(rng) -> np.ndarray:
    t = _t(0.4)
    sig = _square(t, 540.0) + _square(t, 800.0)
    sig = _filt(sig, "bandpass", [700.0, 3200.0], 2)
    env = (0.55 * np.exp(-t / 0.012) + 0.45 * np.exp(-t / 0.095)) * np.minimum(t / 0.0006, 1.0)
    return _finish(sig * env, 0.06)


def _crash(rng) -> np.ndarray:
    t = _t(1.5)
    noise = _filt(_noise(rng, len(t)), "highpass", 3000.0, 3)
    metal = _filt(_metal(t, 1.0) + _metal(t, 1.41), "highpass", 4500.0, 4)
    sig = (0.8 * noise + 0.9 * metal)
    env = (0.35 * np.exp(-t / 0.06) + 0.65 * np.exp(-t / 0.34)) * np.minimum(t / 0.002, 1.0)
    return _finish(sig * env, 0.15)


def _synthesise() -> dict[str, np.ndarray]:
    """name -> float64 mono at KIT_SR (deterministic)."""
    rng = np.random.default_rng(808)
    return {
        "kick": _kick(rng),
        "snare": _snare(rng),
        "clap": _clap(rng),
        "closed_hat": _closed_hat(rng),
        "open_hat": _open_hat(rng),
        "low_tom": _tom(rng, 150.0, 82.0, 0.27, 0.55),
        "mid_tom": _tom(rng, 205.0, 118.0, 0.22, 0.45),
        "high_tom": _tom(rng, 280.0, 165.0, 0.18, 0.40),
        "rim": _rim(rng),
        "cowbell": _cowbell(rng),
        "crash": _crash(rng),
    }


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def generate_kit(out_dir) -> None:
    """(Re)synthesise every WAV (48 kHz 16-bit mono) into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, x in _synthesise().items():
        wavfile.write(str(out / f"{name}.wav"), KIT_SR, _to_int16(x))


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

_cache: dict[int, dict[str, np.ndarray]] = {}


def _read(name: str, fallback: dict[str, np.ndarray] | None) -> np.ndarray:
    path = KIT_DIR / f"{name}.wav"
    if path.is_file():
        sr, data = wavfile.read(str(path))
        if data.ndim > 1:
            data = data.mean(axis=1)
        if data.dtype == np.int16:
            x = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            x = data.astype(np.float32) / 2147483648.0
        else:
            x = data.astype(np.float32)
        if sr != KIT_SR:        # shouldn't happen, but keep the invariant
            x = _resample(x, sr, KIT_SR)
        return x
    return _to_int16(fallback[name]).astype(np.float32) / 32768.0   # type: ignore[index]


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    g = gcd(int(sr_from), int(sr_to))
    y = resample_poly(x.astype(np.float64), int(sr_to) // g, int(sr_from) // g)
    return y.astype(np.float32)


def load_kit(sample_rate: int) -> dict[str, np.ndarray]:
    """name -> float32 mono, peak <= 0.9, at ``sample_rate``.

    Cached per rate; the arrays are shared and read-only (copy before editing).
    If a WAV is missing the sound is synthesised in memory instead.
    """
    sample_rate = int(sample_rate)
    if sample_rate in _cache:
        return dict(_cache[sample_rate])
    fallback = None
    if any(not (KIT_DIR / f"{n}.wav").is_file() for n in KIT_SOUNDS):
        fallback = _synthesise()
    kit: dict[str, np.ndarray] = {}
    for name in KIT_SOUNDS:
        x = _read(name, fallback)
        if sample_rate != KIT_SR:
            x = _resample(x, KIT_SR, sample_rate)
            x[-1] = 0.0
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 0.9:
            x = (x * (0.9 / peak)).astype(np.float32)
        x = np.ascontiguousarray(x, dtype=np.float32)
        x.setflags(write=False)
        kit[name] = x
    _cache[sample_rate] = kit
    return dict(kit)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else KIT_DIR
    generate_kit(target)
    for p in sorted(target.glob("*.wav")):
        print(f"{p.name:16s}{p.stat().st_size / 1024:8.1f} KiB")
