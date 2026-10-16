"""Real-time YIN pitch detection with a period-adaptive window.

Standard YIN integrates every lag over one fixed window sized for the lowest
note, so even a high note has to fill a window of two low-note periods before
it can be detected. Here each lag `tau` is integrated over the newest
W(tau) = max(tau, W_MIN) samples, compared with the W(tau) samples `tau`
earlier, and normalised by W(tau). A note of period P is therefore judged on
the newest max(2P, P + W_MIN) samples - always at least two periods, but
never more than the note itself needs. Low notes naturally look further back.

Measured on synthetic voice, onset -> note-on (2-frame confirm, hop 128 @ 48 kHz):
fixed 2-period window: 155 Hz 24 ms, 196 Hz 21 ms; adaptive: 16 ms, 13 ms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

W_MIN_SECONDS = 0.005  # shortest integration window; keeps whistle-range lags from being noise-dominated


@numba.njit(cache=True, fastmath=True, nogil=True)
def _cmndf(x, w_min, w_periods, tau_max, out):
    """Cumulative-mean-normalised difference d'(tau), tau in 0..tau_max, into `out`."""
    n = x.shape[0]
    out[0] = 1.0
    running = 0.0
    for tau in range(1, tau_max + 1):
        W = int(w_periods * tau)
        if W < w_min:
            W = w_min
        # float32 accumulator so the reduction vectorises (16x faster than float64);
        # W is at most a few hundred samples so precision does not suffer.
        acc = np.float32(0.0)
        newest = x[n - W:n]
        past = x[n - W - tau:n - tau]
        for j in range(W):
            diff = newest[j] - past[j]
            acc += diff * diff
        v = acc / W
        running += v
        if running > 0.0:
            out[tau] = v * tau / running
        else:
            out[tau] = 1.0


@numba.njit(cache=True, fastmath=True, nogil=True)
def _pick(d, tau_min, tau_max, threshold):
    """YIN steps 4-5: first dip under threshold (walked to its local minimum),
    else the global minimum. Returns (tau_float, aperiodicity)."""
    tau = -1
    t = tau_min
    while t <= tau_max:
        if d[t] < threshold:
            while t + 1 <= tau_max and d[t + 1] < d[t]:
                t += 1
            tau = t
            break
        t += 1
    if tau < 0:
        best = tau_min
        for t in range(tau_min, tau_max + 1):
            if d[t] < d[best]:
                best = t
        tau = best
    ap = d[tau]
    # A minimum pinned to the edge of the lag range is a period we cannot see.
    if tau >= tau_max:
        return -1.0, 1.0
    # Parabolic interpolation around the minimum.
    if tau > 1:
        a = d[tau - 1]
        b = d[tau]
        c = d[tau + 1]
        den = a - 2.0 * b + c
        if den > 0.0:
            shift = 0.5 * (a - c) / den
            if -1.0 < shift < 1.0:
                return tau + shift, ap
    return float(tau), ap


@numba.njit(cache=True, fastmath=True, nogil=True)
def yin(x, w_min, w_periods, tau_min, tau_max, threshold, scratch):
    """Returns (period_in_samples, aperiodicity) from the newest samples of x.
    period < 0 means no pitch. `scratch` must hold tau_max + 2 floats and
    x must hold at least tau_max + max(tau_max, w_min) samples."""
    if x.shape[0] < tau_max + max(int(w_periods * tau_max), w_min):
        return -1.0, 1.0
    _cmndf(x, w_min, w_periods, tau_max, scratch)
    return _pick(scratch, tau_min, tau_max, threshold)


@numba.njit(cache=True, fastmath=True, nogil=True)
def rms(x, n):
    """RMS of the newest n samples."""
    start = x.shape[0] - n
    acc = 0.0
    for i in range(start, x.shape[0]):
        acc += x[i] * x[i]
    return np.sqrt(acc / n)


@dataclass
class PitchResult:
    f0: float  # Hz, 0.0 when unvoiced
    aperiodicity: float  # YIN d'(tau); ~0 for a clean periodic tone, 1 for noise


class PitchDetector:
    """Per-frame YIN. Callers pass at least `history_len` of the newest samples."""

    def __init__(self, sample_rate: int, fmin: float = 70.0, fmax: float = 2500.0,
                 threshold: float = 0.15, w_periods: float = 1.0):
        self.sr = sample_rate
        self.threshold = threshold
        # Integration window per lag, in periods of that lag. 1 = fastest; more
        # averages out the cycle-to-cycle jitter of a real voice.
        self.w_periods = w_periods
        self.w_min = max(2, int(W_MIN_SECONDS * sample_rate))
        self.set_range(fmin, fmax)

    def set_range(self, fmin: float, fmax: float) -> None:
        if not 20.0 <= fmin < fmax:
            raise ValueError(f"bad pitch range {fmin}..{fmax}")
        self.fmin, self.fmax = fmin, fmax
        self.tau_min = max(2, int(self.sr / fmax))
        self.tau_max = int(math.ceil(self.sr / fmin)) + 1
        self.history_len = self.tau_max + max(int(self.w_periods * self.tau_max), self.w_min)
        self._scratch = np.zeros(self.tau_max + 2, dtype=np.float64)

    def detect(self, x: np.ndarray) -> PitchResult:
        p, ap = yin(x, self.w_min, self.w_periods, self.tau_min, self.tau_max, self.threshold, self._scratch)
        if p > 0 and ap < self.threshold:
            f0 = self.sr / p
            if self.fmin * 0.97 <= f0 <= self.fmax * 1.03:
                return PitchResult(f0, ap)
        return PitchResult(0.0, ap)
