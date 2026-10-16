"""When should auto key actually change the key?

The detector's best guess wobbles while a melody is still unfolding - on a real
take it went D major -> D minor -> D mixolydian within 16 s. Every key change
re-snaps the notes being sung, so the policy is deliberately conservative:

  first lock   (from Chromatic): >= FIRST_VOICED_S of singing, confidence
               >= MIN_CONFIDENCE, same best key for FIRST_HOLD_S.
  later change the new key must stay best for CHANGE_HOLD_S, have
               confidence >= MIN_CONFIDENCE, and beat the current key's score by
               CHANGE_MARGIN (or the current key has dropped out of the top 3).

Notes-agree rule (needs the sung pitch-class histogram): a simple tune can
leave "which key" genuinely open - "Mary had a little lamb" hummed in C uses
only C D E G, which C major, G major, E minor, F major and the pentatonics all
contain, so confidence stayed at 0.13 and auto key never locked, leaving the
hum's glides to come out as extra chromatic notes. What matters for the output
is only that the key contains the notes being sung, so:
  * first lock is also allowed when every candidate within AGREE_MARGIN of the
    best contains all STRONG pitch classes (>= STRONG_SHARE of sung time);
  * a later change is only made when the current key is MISSING one of those
    strong pitch classes - swapping between keys that all contain them changes
    nothing audible but would still re-snap held notes.

`update()` is called with fresh suggestions every `interval_s` and returns the
(root, scale) to apply, or None.
"""

from __future__ import annotations

import numpy as np

from .keydetect import KeySuggestion
from .scales import pitch_class_mask

FIRST_VOICED_S = 3.0
FIRST_HOLD_S = 1.0
CHANGE_HOLD_S = 3.0
MIN_CONFIDENCE = 0.15
CHANGE_MARGIN = 0.02
STRONG_SHARE = 0.08  # a pitch class sung at least this share of the time must be in the key
AGREE_MARGIN = 0.05  # candidates this close to the best must all contain the strong notes
COVER_SHARE = 0.05  # notes sung at least this often must be in the key that gets locked...
COVER_MARGIN = 0.10  # ...chosen among keys scoring within this of the best: the SMALLEST that
# contains them. A hummed C-D-E-G tune locked E minor (best score, confident) and its B
# and F# caught the hum's scoops; C major pentatonic, 0.02 behind, played the tune
# 25 of 26 notes right. A full 7-note melody sings each degree > 5%, so it keeps 7 notes.


def _contains(root: int, scale: str, pcs) -> bool:
    mask = pitch_class_mask(root, scale)
    return all(mask[p] for p in pcs)


class AutoKeyPolicy:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.reset()

    def reset(self) -> None:
        self._cand: tuple[int, str] | None = None
        self._held_s = 0.0

    def update(self, suggestions: list[KeySuggestion] | tuple, voiced_s: float,
               current: tuple[int, str] | None, histogram=None) -> tuple[int, str] | None:
        """`current` is the applied key, or None while still Chromatic.
        `histogram`: 12 shares of sung time per pitch class (enables the notes-agree rule)."""
        if not suggestions or voiced_s < FIRST_VOICED_S:
            self.reset()
            return None
        best = suggestions[0]
        key = (best.root, best.scale)
        strong = None
        if histogram is not None:
            h = np.asarray(histogram, dtype=float)
            strong = [p for p in range(12) if h[p] >= STRONG_SHARE]
        if key == current:
            self.reset()
            return None
        if current is not None and strong and current[1] != "Custom" and _contains(current[0], current[1], strong):
            self.reset()  # the current key already allows every note being sung
            return None
        agree = bool(strong) and all(_contains(s.root, s.scale, strong)
                                     for s in suggestions if best.score - s.score <= AGREE_MARGIN)
        if best.confidence < MIN_CONFIDENCE and not (current is None and agree):
            self.reset()
            return None
        if histogram is not None:
            # Lock the smallest close key that holds every note actually sung
            # (fewest wrong notes for scoops and glides to snap to).
            cover = [p for p in range(12) if h[p] >= COVER_SHARE]
            close = [s for s in suggestions
                     if best.score - s.score <= COVER_MARGIN and _contains(s.root, s.scale, cover)]
            if close:
                pick = min(close, key=lambda s: (len(np.flatnonzero(pitch_class_mask(s.root, s.scale))), -s.score))
                key = (pick.root, pick.scale)
                if key == current:
                    self.reset()
                    return None
        if current is not None:
            cur = next((s for s in suggestions if (s.root, s.scale) == current), None)
            if cur is not None and best.score - cur.score < CHANGE_MARGIN:
                self.reset()
                return None
        if key == self._cand:
            self._held_s += self.interval_s
        else:
            self._cand, self._held_s = key, self.interval_s
        need = FIRST_HOLD_S if current is None else CHANGE_HOLD_S
        if self._held_s >= need - 1e-9:
            self.reset()
            return key
        return None
