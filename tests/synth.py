"""Synthetic test signals."""

from __future__ import annotations

import numpy as np

SR = 48000
VOICE_HARMONICS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1)


def tone(f0: float, seconds: float, sr: int = SR, harmonics=(1.0,), amp: float = 0.3,
         vibrato_cents: float = 0.0, vibrato_hz: float = 5.5, phase: float = 0.0) -> np.ndarray:
    """Harmonic tone, optionally with vibrato. Peak roughly `amp`."""
    n = int(round(seconds * sr))
    t = np.arange(n) / sr
    if vibrato_cents:
        inst = f0 * 2.0 ** (vibrato_cents / 1200.0 * np.sin(2 * np.pi * vibrato_hz * t))
        ph = 2 * np.pi * np.cumsum(inst) / sr + phase
    else:
        ph = 2 * np.pi * f0 * t + phase
    x = sum(a * np.sin(k * ph) for k, a in enumerate(harmonics, 1))
    x = x / sum(harmonics)
    return (amp * x).astype(np.float32)


def voice(f0: float, seconds: float, sr: int = SR, amp: float = 0.3, attack_s: float = 0.005,
          vibrato_cents: float = 0.0, noise_db: float = -60.0, seed: int = 0) -> np.ndarray:
    """Voice-like tone: harmonic stack, short attack ramp, a little breath noise."""
    x = tone(f0, seconds, sr, VOICE_HARMONICS, amp, vibrato_cents)
    a = int(attack_s * sr)
    if a:
        x[:a] *= np.linspace(0.0, 1.0, a, dtype=np.float32)
    rng = np.random.default_rng(seed)
    x += (10 ** (noise_db / 20) * rng.standard_normal(x.shape[0])).astype(np.float32)
    return x


def silence(seconds: float, sr: int = SR, noise_db: float = -80.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (10 ** (noise_db / 20) * rng.standard_normal(int(round(seconds * sr)))).astype(np.float32)


def run_analyzer(analyzer, x: np.ndarray, bends: bool = False):
    """Feed x hop by hop; returns [(sample_index_at_end_of_hop, event), ...].
    Pitch-bend events are left out unless bends=True."""
    hop = analyzer.hop
    out = []
    n = (x.shape[0] // hop) * hop
    for i in range(0, n, hop):
        for ev in analyzer.process(x[i:i + hop]):
            if bends or ev[0] != "bend":
                out.append((i + hop, ev))
    return out


def sing(notes, seconds_each=0.6, sr: int = SR, amp: float = 0.25, vibrato_cents: float = 40.0,
         vibrato_hz: float = 5.5, detune_cents=0.0, scoop_cents: float = -120.0, scoop_s: float = 0.06,
         glide_s: float = 0.05, legato: bool = True, gap_s: float = 0.12, jitter_cents: float = 8.0,
         seed: int = 0) -> np.ndarray:
    """A more human singer than voice(): every note scoops up into pitch, has
    vibrato that grows in after onset, a per-note detune (singers rarely sit on
    the exact centre), slow random pitch drift, and legato glides between notes
    (or short gaps when legato=False). Returns float32 mono."""
    rng = np.random.default_rng(seed)
    if np.isscalar(detune_cents):
        detune = np.full(len(notes), float(detune_cents))
    else:
        detune = np.asarray(detune_cents, dtype=float)
    seg = int(seconds_each * sr)
    pitch, gain = [], []
    prev = None
    for k, m in enumerate(notes):
        t = np.arange(seg) / sr
        target = m + detune[k] / 100.0
        p = np.full(seg, target)
        if legato and prev is not None:
            g = int(glide_s * sr)
            p[:g] = prev + (target - prev) * (0.5 - 0.5 * np.cos(np.pi * np.arange(g) / g))
        else:
            s = int(scoop_s * sr)
            p[:s] += (scoop_cents / 100.0) * (1 - np.arange(s) / s) ** 2
        vib_env = np.clip((t - 0.15) / 0.2, 0, 1)
        p += vib_env * (vibrato_cents / 100.0) * np.sin(2 * np.pi * vibrato_hz * t + rng.uniform(0, 6.28))
        drift = np.cumsum(rng.normal(0, 1, seg)) / np.sqrt(seg)
        p += (jitter_cents / 100.0) * drift
        gn = np.ones(seg)
        a = int(0.02 * sr)
        if not legato or prev is None:
            gn[:a] = np.linspace(0, 1, a)
        if not legato:
            r = int(0.03 * sr)
            gn[-r:] = np.linspace(1, 0, r)
        pitch.append(p)
        gain.append(gn)
        if not legato:
            gp = int(gap_s * sr)
            pitch.append(np.full(gp, target))
            gain.append(np.zeros(gp))
        prev = target
    p = np.concatenate(pitch)
    gn = np.concatenate(gain)
    f = 440.0 * 2.0 ** ((p - 69.0) / 12.0)
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = sum(a * np.sin(k * ph) for k, a in enumerate(VOICE_HARMONICS, 1)) / sum(VOICE_HARMONICS)
    x = amp * gn * x + 10 ** (-60 / 20) * rng.standard_normal(p.shape[0])
    return x.astype(np.float32)


# ---------------------------------------------------------------- percussion

def _bandpass_noise(rng, n, sr, lo, hi):
    """White noise shaped to lo..hi Hz with an FFT mask (smooth edges)."""
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / sr)
    mask = np.clip((f - lo * 0.7) / (lo * 0.3 + 1e-9), 0, 1) * np.clip((hi * 1.3 - f) / (hi * 0.3), 0, 1)
    y = np.fft.irfft(X * mask, n)
    return y / (np.max(np.abs(y)) + 1e-12)


def percussion(kind: str, rng, sr: int = SR, amp: float | None = None) -> np.ndarray:
    """One beatbox-like hit with per-take variation (loudness, pitch, decay,
    brightness). kinds: kick, snare, hihat, clap, click, hum (a sung 'oo' that
    should NOT be taken for a percussive trigger)."""
    a = amp if amp is not None else rng.uniform(0.15, 0.7)
    v = lambda lo, hi: rng.uniform(lo, hi)  # noqa: E731
    if kind == "kick":
        n = int(v(0.12, 0.2) * sr); t = np.arange(n) / sr
        f0, f1 = v(110, 160), v(45, 70)
        f = f1 + (f0 - f1) * np.exp(-t / v(0.012, 0.025))
        x = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / v(0.04, 0.08))
        x += 0.25 * _bandpass_noise(rng, n, sr, 200, 2000) * np.exp(-t / 0.004)  # lip click
    elif kind == "snare":
        n = int(v(0.12, 0.2) * sr); t = np.arange(n) / sr
        x = _bandpass_noise(rng, n, sr, v(900, 1500), v(4500, 7000)) * np.exp(-t / v(0.03, 0.06))
        x += 0.5 * np.sin(2 * np.pi * v(170, 240) * t) * np.exp(-t / v(0.02, 0.04))
    elif kind == "hihat":
        n = int(v(0.05, 0.12) * sr); t = np.arange(n) / sr
        x = _bandpass_noise(rng, n, sr, v(5000, 7000), v(11000, 15000)) * np.exp(-t / v(0.012, 0.03))
        a *= 0.6
    elif kind == "clap":
        n = int(v(0.12, 0.18) * sr); t = np.arange(n) / sr
        env = np.zeros(n)
        for k, gap in enumerate((0.0, v(0.008, 0.012), v(0.018, 0.024))):
            s = int(gap * sr)
            env[s:] += (0.7 if k < 2 else 1.0) * np.exp(-(t[: n - s]) / (0.004 if k < 2 else v(0.03, 0.05)))
        x = _bandpass_noise(rng, n, sr, v(800, 1200), v(2500, 3500)) * env
    elif kind == "click":
        n = int(0.03 * sr); t = np.arange(n) / sr
        x = _bandpass_noise(rng, n, sr, v(1500, 2500), v(3000, 5000)) * np.exp(-t / v(0.002, 0.004))
    elif kind == "hum":
        n = int(v(0.3, 0.5) * sr)
        return voice(v(150, 300), n / sr, amp=a * 0.6, attack_s=0.03, seed=int(rng.integers(1 << 30)))
    else:
        raise ValueError(kind)
    x = x / (np.max(np.abs(x)) + 1e-12) * a
    f = min(int(0.005 * sr), x.shape[0] // 4)  # fade out: a hard cut is itself a click
    x[-f:] *= np.linspace(1.0, 0.0, f)
    return x.astype(np.float32)


def hits(kinds, rng, gap_s=(0.25, 0.45), sr: int = SR, lead_s: float = 0.2, noise_db: float = -70.0):
    """A sequence of hits separated by random gaps. Returns (audio, [(onset_sample, kind), ...])."""
    parts = [silence(lead_s, sr, noise_db)]
    pos = parts[0].shape[0]
    truth = []
    for k in kinds:
        h = percussion(k, rng, sr)
        truth.append((pos, k))
        g = silence(rng.uniform(*gap_s), sr, noise_db, seed=int(rng.integers(1 << 30)))
        parts += [h, g]
        pos += h.shape[0] + g.shape[0]
    return np.concatenate(parts).astype(np.float32), truth


# ---------------------------------------------------------------- vowels

# Average adult formants (Hz), roughly Hillenbrand et al. 1995, male / female.
VOWEL_FORMANTS = {
    "aaa": {"male": (730, 1090, 2440), "female": (850, 1220, 2810)},
    "ooo": {"male": (300, 870, 2240), "female": (370, 950, 2670)},
    "eee": {"male": (270, 2290, 3010), "female": (310, 2790, 3310)},
}
_BW = (80.0, 100.0, 150.0)


def vowel(f0: float, formants, seconds: float, sr: int = SR, amp: float = 0.25,
          vibrato_cents: float = 15.0, noise_db: float = -60.0, seed: int = 0) -> np.ndarray:
    """Source-filter vowel: a glottal-like harmonic source (-12 dB/octave),
    each harmonic weighted by a cascade of formant resonances at its own
    frequency (exact additive synthesis, so it follows vibrato), plus a
    little breath noise. `formants` = (F1, F2, F3) in Hz, or a key of
    VOWEL_FORMANTS with '/male' or '/female', e.g. 'aaa/male'."""
    if isinstance(formants, str):
        name, who = formants.split("/")
        formants = VOWEL_FORMANTS[name][who]
    rng = np.random.default_rng(seed)
    n = int(round(seconds * sr))
    t = np.arange(n) / sr
    inst = f0 * 2.0 ** (vibrato_cents / 1200.0 * np.sin(2 * np.pi * 5.3 * t))
    ph = 2 * np.pi * np.cumsum(inst) / sr
    x = np.zeros(n)
    kmax = int((sr / 2 * 0.9) / (f0 * 1.02))
    for k in range(1, kmax + 1):
        fk = k * inst
        g = 1.0 / k  # source slope (with radiation, ~ -6 dB/oct net)
        for F, B in zip(formants, _BW):
            # magnitude of a 2-pole resonance at fk, normalised to 1 at DC
            g = g * (F * F + (B / 2) ** 2) / np.sqrt((F * F - fk * fk + (B / 2) ** 2) ** 2 + (fk * B) ** 2)
        x += g * np.sin(k * ph)
    x = x / (np.max(np.abs(x)) + 1e-12) * amp
    a = int(0.02 * sr)
    x[:a] *= np.linspace(0, 1, a)
    x += 10 ** (noise_db / 20) * rng.standard_normal(n)
    return x.astype(np.float32)
