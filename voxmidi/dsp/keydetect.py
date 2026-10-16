"""Mode-aware key detection from sung pitch.

INTERFACE CONTRACT (the engine and UI depend on exactly this):

    det = KeyDetector(half_life_s=30.0)
    det.add(midi, seconds)        # one confident voiced frame: fractional MIDI pitch, its duration
    det.voiced_seconds            # float, decayed total weight added
    det.suggestions(n=3)          # list[KeySuggestion], best first
    det.reset()

    KeySuggestion(root: int 0-11, scale: str (a key of scales.SCALES, never "Chromatic"),
                  score: float, confidence: float 0..1)

`add` is called from the real-time analysis thread up to ~375 times a second,
so it is O(1) and allocation-free. `suggestions` is called about twice a
second and takes well under 5 ms (one matrix-vector product over all keys).

ALGORITHM
0. Tuning offset: singers are rarely exactly at A440. The circular mean of the
   histogram modulo 100 cents estimates how far the whole performance sits
   from the semitone grid; if that periodicity is strong enough (the singer
   actually dwells on notes) the histogram is shifted by it (to the nearest
   10 cents) before scoring. Heavy gliding makes the estimate unreliable, so it
   is gated by its own strength and otherwise ignored.
1. Pitch-class histogram with 10-cent bins (120 bins per octave). Mass is
   `seconds` of voiced time, decayed exponentially (see `add`).
2. FIT of a candidate (root, scale) = fraction of histogram mass that is
   "close" to an allowed pitch class. Membership is soft per bin: 1 within
   30 cents of an allowed note, falling linearly to 0 at 60 cents. Singers
   glide a lot, so a hard nearest-note count would be too noisy.
3. score = FIT - LAMBDA * n_notes/12 + MU * tonic_mass + MU5 * fifth_mass
           - PRIOR[scale].
   * The LAMBDA term penalises big note sets, so a 7-note scale does not
     beat a fitting 5-note one (and overfitting to everything is impossible).
   * PRIOR is a small commonness prior (rare scales need slightly more evidence;
     melodic minor loses to harmonic/natural minor on ambiguous singing,
     whole tone is effectively excluded: it is symmetric, has no perfect fifth
     and fits any wandering pitch roughly as well as a 7-note scale).
   * Modes of one parent scale share a note set and so the same FIT and
     penalty; the tonic/fifth terms (mass within +-50 cents of the root /
     the fifth) decide which mode is meant: the tonic is usually the most
     sung pitch class.
4. confidence compares the best suggestion with the best candidate that has a
   DIFFERENT NOTE SET (so D Mixolydian vs G major, the same notes, is not a
   rival):  confidence = clip((best - best_other_set) / CONF_FULL_MARGIN, 0, 1).
   It measures how clearly the notes (not just the tonic) pick the key. A
   score margin of CONF_FULL_MARGIN counts as fully certain; neighbouring keys
   differ by a single, rarely sung note so even clean singing has margins of
   only ~0.03-0.08 (dividing by `best` would squash everything below ~0.1).
   All returned suggestions carry the confidence of the top one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .scales import SCALES

# ---------------------------------------------------------------- constants
N_BINS = 120                 # 10-cent bins over one octave
BIN_CENTS = 1200.0 / N_BINS
FULL_CENTS = 30.0            # within this of an allowed note: full membership
ZERO_CENTS = 60.0            # beyond this: no membership (linear in between)
LAMBDA = 0.40                # penalty per (n_notes / 12): favours the smaller fitting set
MU = 0.50                    # weight of the mass sung on the tonic
MU5 = 0.15                   # weight of the mass sung on the fifth (smaller: weak evidence)
CONF_FULL_MARGIN = 0.12      # score lead over the best rival note set that means confidence 1.0
TUNING_GATE = 0.15           # min. strength (0..1) of the 100-cent periodicity to trust a tuning offset
# Commonness prior, subtracted from the score. Tiny, only breaks near-ties.
PRIOR = {
    "Major": 0.0, "Natural minor": 0.0, "Major pentatonic": 0.0, "Minor pentatonic": 0.0,
    "Dorian": 0.01, "Mixolydian": 0.01, "Harmonic minor": 0.02,
    "Lydian": 0.03, "Phrygian": 0.03, "Melodic minor": 0.04, "Blues": 0.04,
    "Locrian": 0.05, "Whole tone": 0.30,
}
TONIC_CENTS = 50.0           # a pitch counts as "on" the tonic/fifth within this
RENORM_AT = 1e6              # rescale the running decay factor before it overflows


@dataclass(frozen=True)
class KeySuggestion:
    root: int
    scale: str
    score: float
    confidence: float


def _build_tables():
    """Precompute everything that does not depend on the sung data."""
    names = [s for s in SCALES if s != "Chromatic"]
    centres = (np.arange(N_BINS) + 0.5) * BIN_CENTS          # cents above C

    def pc_distance(pc: int) -> np.ndarray:                   # circular, cents
        d = np.abs(centres - pc * 100.0)
        return np.minimum(d, 1200.0 - d)

    pc_dist = np.stack([pc_distance(pc) for pc in range(12)])  # (12, 120)
    pc_member = np.clip((ZERO_CENTS - pc_dist) / (ZERO_CENTS - FULL_CENTS), 0.0, 1.0)
    pc_near = (pc_dist <= TONIC_CENTS).astype(float)           # (12, 120)

    rows, meta, masks = [], [], []
    for root in range(12):
        for name in names:
            pcs = [(root + s) % 12 for s in SCALES[name]]
            # a bin's membership is that of its nearest allowed pitch class
            rows.append(pc_member[pcs].max(axis=0))
            meta.append((root, name, len(pcs)))
            m = 0
            for pc in pcs:
                m |= 1 << pc
            masks.append(m)
    member = np.array(rows)                                    # (K, 120)
    roots = np.array([m[0] for m in meta])
    size_pen = (LAMBDA * np.array([m[2] for m in meta]) / 12.0
                + np.array([PRIOR.get(m[1], 0.05) for m in meta]))
    # candidate -> row in the tonic / fifth mass tables
    tonic_near = pc_near                                       # (12, 120)
    fifth_idx = (roots + 7) % 12
    mask_arr = np.array(masks)
    # rival[i, j] True when candidate j has a different note set than i
    group = np.unique(mask_arr, return_inverse=True)[1]
    bin_phase = np.exp(2j * np.pi * (centres / 100.0))      # position within a semitone
    return names, meta, member, roots, fifth_idx, size_pen, tonic_near, group, bin_phase


(_NAMES, _META, _MEMBER, _ROOTS, _FIFTHS, _SIZE_PEN, _TONIC_NEAR, _GROUP, _PHASE) = _build_tables()
_N_GROUPS = int(_GROUP.max()) + 1
_LN2 = math.log(2.0)


class KeyDetector:
    def __init__(self, half_life_s: float | None = 30.0):
        self.half_life_s = half_life_s
        self._rate = 0.0 if not half_life_s else _LN2 / half_life_s
        self._hist = np.zeros(N_BINS)       # mass, stored multiplied by self._scale
        self._scale = 1.0                   # running growth factor (replaces per-bin decay)
        self._total = 0.0                   # sum of _hist, same scaling
        self.voiced_seconds = 0.0

    def reset(self) -> None:
        self._hist[:] = 0.0
        self._scale = 1.0
        self._total = 0.0
        self.voiced_seconds = 0.0

    def add(self, midi: float, seconds: float) -> None:
        """O(1), allocation-free. Exponential decay without touching every bin:
        instead of shrinking old mass, grow the weight of new mass by
        exp(rate * t); relative weights are identical. Renormalise rarely."""
        if not (seconds > 0.0) or midi != midi:          # also rejects NaN
            return
        if self._rate:
            self._scale *= math.exp(self._rate * seconds)
        w = seconds * self._scale
        b = int(((midi * 100.0) % 1200.0) / BIN_CENTS)
        if b >= N_BINS:
            b = N_BINS - 1
        self._hist[b] += w
        self._total += w
        self.voiced_seconds = self._total / self._scale
        if self._scale > RENORM_AT:
            inv = 1.0 / self._scale
            self._hist *= inv
            self._total *= inv
            self._scale = 1.0

    def pc_histogram(self) -> np.ndarray:
        """Share of sung time per pitch class (12 values summing to 1; zeros
        before anything was sung). Each 10-cent bin goes to its nearest note."""
        out = np.zeros(12)
        if self._total <= 0.0:
            return out
        h = self._hist / self._total
        centres = (np.arange(N_BINS) + 0.5) * BIN_CENTS
        pcs = np.rint(centres / 100.0).astype(int) % 12
        np.add.at(out, pcs, h)
        return out

    def suggestions(self, n: int = 3) -> list[KeySuggestion]:
        if self._total <= 0.0:
            return []
        h = self._hist / self._total                       # sums to 1
        z = h @ _PHASE                                     # tuning offset (see module doc)
        if abs(z) >= TUNING_GATE:
            h = np.roll(h, -int(round(np.angle(z) / (2 * np.pi) * (100.0 / BIN_CENTS))))
        fit = _MEMBER @ h
        tonic = (_TONIC_NEAR @ h)                          # (12,) mass on each pc
        scores = fit - _SIZE_PEN + MU * tonic[_ROOTS] + MU5 * tonic[_FIFTHS]
        order = np.argsort(-scores)
        best = scores[order[0]]
        # best score per note set, then best among the other sets
        by_set = np.full(_N_GROUPS, -np.inf)
        np.maximum.at(by_set, _GROUP, scores)
        by_set[_GROUP[order[0]]] = -np.inf
        other = by_set.max()
        conf = 0.0
        if other > -np.inf:
            conf = float(min(1.0, max(0.0, (best - other) / CONF_FULL_MARGIN)))
        out = []
        for i in order[:max(0, n)]:
            root, name, _ = _META[i]
            out.append(KeySuggestion(int(root), name, float(scores[i]), conf))
        return out
