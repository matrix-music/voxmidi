"""Formant (F1, F2) estimation by LPC, for the vowel trackers.

Each estimate looks at the newest FRAME_MS of audio, low-passes and decimates
it to ~12 kHz (formants of interest are below 4 kHz, and a lower rate makes a
short LPC order enough), pre-emphasises it, fits an all-pole model of order
2 + fs/1000 with the autocorrelation method, and reads resonances from the
roots of the predictor polynomial: frequency = angle * fs / 2pi, bandwidth =
-ln|r| * fs / pi. F1 is the lowest sharp resonance in 200-1300 Hz, F2 the next
one in 600-4000 Hz (high voices reach ~1.1 kHz F1 in 'aaa' and ~3.7 kHz F2 in
'eee'; a 3.2 kHz ceiling made calibration of such an 'eee' find no frames).

Vowel identity lives in F1/F2, but at high pitch (above ~300 Hz) the
harmonics are so far apart that the spectral envelope - and with it LPC - is
sampled too coarsely to place F1 reliably. That is a property of the signal,
not of the method; the vowel trackers report lower confidence there.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import firwin

FRAME_MS = 25.0
TARGET_SR = 12000


class FormantTracker:
    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self.down = max(1, int(round(sample_rate / TARGET_SR)))
        self.fs = sample_rate / self.down
        self.frame = int(FRAME_MS * sample_rate / 1000)
        self.order = int(2 + self.fs / 1000)
        # anti-alias FIR for the decimation, applied only at the kept samples
        self._fir = firwin(8 * self.down + 1, 0.9 / self.down) if self.down > 1 else np.ones(1)
        n = len(range(0, self.frame - self._fir.shape[0] + 1, self.down))
        self._win = np.hamming(n)

    def estimate(self, x: np.ndarray) -> tuple[float, float] | None:
        """x: at least `frame` newest samples. Returns (F1, F2) in Hz or None."""
        if x.shape[0] < self.frame:
            return None
        seg = np.asarray(x[-self.frame:], dtype=np.float64)
        if self.down > 1:
            # filter + keep every `down`-th sample in one strided product
            k = self._fir.shape[0]
            idx = np.arange(0, self.frame - k + 1, self.down)[:, None] + np.arange(k)[None, :]
            seg = seg[idx] @ self._fir[::-1]
        seg = np.append(seg[0], seg[1:] - 0.97 * seg[:-1])  # pre-emphasis
        seg = seg * self._win[: seg.shape[0]]
        n = seg.shape[0]
        # only the order+1 lags the model needs (full correlation was most of the cost)
        r = np.array([seg[: n - k] @ seg[k:] for k in range(self.order + 1)])
        if r[0] <= 1e-12:
            return None
        r[0] *= 1.0001  # tiny white-noise floor keeps the system well conditioned
        try:
            a = solve_toeplitz(r[:-1], -r[1:])
        except Exception:
            return None
        roots = np.roots(np.concatenate([[1.0], a]))
        roots = roots[np.imag(roots) > 0.0]
        freqs = np.angle(roots) * self.fs / (2 * math.pi)
        bws = -np.log(np.abs(roots) + 1e-12) * self.fs / math.pi
        cand = sorted(f for f, b in zip(freqs, bws) if 150.0 < f < 4500.0 and b < 500.0)
        f1 = next((f for f in cand if 200.0 <= f <= 1300.0), None)
        if f1 is None:
            return None
        f2 = next((f for f in cand if f >= f1 + 200.0 and 600.0 <= f <= 4000.0), None)
        if f2 is None:
            return None
        return float(f1), float(f2)


def bark(f: float) -> float:
    """Traunmueller's Bark scale: equal steps sound equally far apart."""
    return 26.81 * f / (1960.0 + f) - 0.53
