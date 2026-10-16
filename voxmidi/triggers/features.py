"""Features of the first few milliseconds of a hit.

Everything is computed from a short window starting at the onset (a few
samples of pre-roll included), because a trigger has to fire before the sound
is over. The window is split into an early and a late half, so the features
capture both the spectral SHAPE of the attack and how it changes:

  shape_early, shape_late  20 log-mel bands each, mean removed (loudness-free)
  centroid, rolloff        log-frequency brightness of the whole window
  flatness                 noise-like (1) vs tonal (0)
  zcr                      zero-crossing rate
  decay                    late minus early energy, dB
  level                    peak dBFS / 20 (small weight: loudness should not
                           decide the class, but a kick is rarely quiet)
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

N_MELS = 20
FEATURE_VERSION = 1


@lru_cache(maxsize=8)
def _mel_bank(sr: int, n_fft: int) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    fmax = min(16000.0, sr / 2)
    mels = np.linspace(hz_to_mel(40.0), hz_to_mel(fmax), N_MELS + 2)
    hz = mel_to_hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bank = np.zeros((N_MELS, bins.size))
    for m in range(N_MELS):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - lo) / max(c - lo, 1e-9)
        down = (hi - bins) / max(hi - c, 1e-9)
        bank[m] = np.clip(np.minimum(up, down), 0.0, None)
    # bands narrower than a bin at low n_fft: make sure each has some weight
    empty = bank.sum(axis=1) == 0
    if empty.any():
        for m in np.flatnonzero(empty):
            bank[m, int(np.argmin(np.abs(bins - hz[m + 1])))] = 1.0
    return bank


def _spectrum(x: np.ndarray, n_fft: int) -> np.ndarray:
    w = np.hanning(x.shape[0])
    return np.abs(np.fft.rfft(x * w, n_fft)) ** 2


def extract(x: np.ndarray, sr: int) -> np.ndarray:
    """x: the samples from just before the onset to the end of the window."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    half = n // 2
    n_fft = 1 << max(8, int(np.ceil(np.log2(max(half, 64)))))
    bank = _mel_bank(sr, n_fft)
    p1, p2 = _spectrum(x[:half], n_fft), _spectrum(x[half:], n_fft)
    m1 = np.log10(bank @ p1 + 1e-10) * 10.0
    m2 = np.log10(bank @ p2 + 1e-10) * 10.0
    e1, e2 = float(np.log10(p1.sum() + 1e-12) * 10.0), float(np.log10(p2.sum() + 1e-12) * 10.0)

    n_full = 1 << max(8, int(np.ceil(np.log2(n))))
    pf = _spectrum(x, n_full)
    f = np.fft.rfftfreq(n_full, 1.0 / sr)
    tot = pf.sum() + 1e-20
    centroid = float((f * pf).sum() / tot)
    cum = np.cumsum(pf)
    rolloff = float(f[min(int(np.searchsorted(cum, 0.85 * cum[-1])), f.size - 1)])
    flatness = float(np.exp(np.mean(np.log(pf + 1e-20))) / (np.mean(pf) + 1e-20))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))
    peak = float(np.max(np.abs(x))) + 1e-9

    return np.concatenate([
        m1 - m1.mean(), m2 - m2.mean(),
        [np.log2(centroid + 50.0), np.log2(rolloff + 50.0), flatness * 10.0, zcr * 10.0,
         (e2 - e1) / 10.0, 20.0 * np.log10(peak) / 20.0],
    ]).astype(np.float32)
