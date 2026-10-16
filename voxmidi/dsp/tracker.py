"""Turns per-frame pitch estimates into MIDI note events.

Real singing is not a sequence of steady tones: notes scoop up into pitch,
carry 30-60 cents of vibrato, sit 20-30 cents off-centre, and glide into each
other. A tracker that moves as soon as the pitch crosses a note boundary turns
all of that into flicker. The rules (all times in ms, so they hold for any hop):

  * Gate on input level with hysteresis, so breath noise never triggers.
  * Note-on only once the pitch has SETTLED: over the last max(`on_ms`,
    `on_periods` periods of the note) the
    (3-frame median filtered) pitch must stay within `on_spread_cents` and
    snap to one note. A scoop is still sliding, so it never becomes a note of
    its own; the note starts when the voice arrives.
  * While a note sounds, how long a new note must persist depends on how far
    past the midpoint between the two notes the pitch is:
        >= `switch_fast_cents` past: `switch_fast_ms`  (a deliberate move)
        >= `hysteresis_cents`  past: `switch_slow_ms`  (borderline)
    Vibrato swings back within half a cycle (~90 ms at 5.5 Hz), so it can
    never satisfy the slow path, and it rarely reaches the fast threshold.
    (Stickiness scales these numbers.)
  * Within `onset_grace_ms` of a note-on - before vibrato normally starts -
    a borderline correction also only needs `switch_fast_ms`, so a note that
    started while the voice was still settling is corrected quickly.
  * Once the level has fallen `tail_hold_db` below the note's peak, the
    syllable is fading and its pitch bend belongs to the same note: no switch.
  * Note-off after `off_ms` without a usable pitch, so short dropouts inside a
    sung note do not retrigger it.
  * Only confident frames (YIN aperiodicity < `confident_ap`) may start or
    change a note. Weakly periodic frames - clicks, dropouts, breath, the
    edges of a glitch - keep the current note alive but never move it.
    Measured through a glitchy loopback: good frames ~0.00, glitch frames
    0.14 - just under the 0.15 detection threshold.
Defaults were tuned on a real sung take (G2-D5 voice, syllabic melody,
2026-10-15) scored per syllable against an offline pYIN reference, and on the
synthetic singer set: original tracker 157 blips (<80 ms notes), main
note right 90%; these defaults 20 blips, 88%, note-on 54 ms after syllable start.

Every note-on is answered by exactly one note-off: the tracker only ever
holds one note and `release()` hands it back.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .notes import hz_to_midi
from .scales import snap

NOTE_ON = "on"
NOTE_OFF = "off"
BEND = "bend"  # (BEND, value -8192..8191, 0) - emitted by the Analyzer, not the tracker

# Stickiness 0..1 moves every timing/threshold rule along one axis. 0.5 is the
# set tuned on real sung takes (see module docstring); 0 is about as fast as
# the original tracker (flickery on gliding voices), 1 holds notes
# through wide vibrato and slides.  (value at 0, at 0.5, at 1)
STICKINESS_TABLE = {
    "on_ms": (6.0, 12.0, 18.0),
    "on_spread_cents": (25.0, 12.0, 8.0),
    "on_periods": (1.0, 1.5, 2.0),
    # the top half was too mild to hear before: at 1 a neighbouring semitone now
    # needs to be held almost on pitch for ~0.35 s, and a jump must clearly overshoot
    "switch_fast_ms": (12.0, 25.0, 70.0),
    "switch_fast_cents": (35.0, 50.0, 80.0),
    "switch_slow_ms": (50.0, 110.0, 350.0),
    "hysteresis_cents": (10.0, 20.0, 45.0),
}


def stickiness_values(s: float) -> dict[str, float]:
    """Tracker parameter values for a stickiness in 0..1 (piecewise linear)."""
    s = min(1.0, max(0.0, float(s)))
    out = {}
    for name, (lo, mid, hi) in STICKINESS_TABLE.items():
        out[name] = lo + (mid - lo) * (s / 0.5) if s <= 0.5 else mid + (hi - mid) * ((s - 0.5) / 0.5)
    return out


@dataclass
class TrackerParams:
    hop_ms: float = 128 / 48.0  # set by the Analyzer from its hop and sample rate
    on_ms: float = 12.0
    on_periods: float = 1.5  # settle window is at least this many periods of the note (low notes smear more)
    on_spread_cents: float = 12.0  # used when on_drift_cents == 0 (strict band)
    on_drift_cents: float = 0.0  # >0: settle = halves' means within this, jitter-tolerant
    on_dev_cents: float = 40.0  # ... and no frame further than this from the window median
    switch_fast_ms: float = 25.0
    switch_fast_cents: float = 50.0
    switch_slow_ms: float = 110.0
    hysteresis_cents: float = 20.0
    onset_grace_ms: float = 150.0  # early in a note, a borderline correction needs only switch_fast_ms
    off_ms: float = 10.0
    on_trend_ms: float = 0.0  # >0: also require a flat trend over up to this many ms (slow scoops)
    on_trend_cents: float = 3.0  # max |slope| in cents per 10 ms for that trend
    tail_hold_db: float = 6.0  # >0: once the level is this far below the note's peak, the note can't change
    confident_ap: float = 0.12
    gate_db: float = -50.0
    gate_hysteresis_db: float = 6.0
    vel_floor_db: float = -50.0  # level that maps to velocity 1
    vel_ceil_db: float = -10.0  # level that maps to velocity 127

    def apply_stickiness(self, s: float) -> None:
        for name, value in stickiness_values(s).items():
            setattr(self, name, value)

    def frames(self, ms: float) -> int:
        return max(1, int(math.ceil(ms / self.hop_ms - 1e-9)))


class NoteTracker:
    def __init__(self, allowed: np.ndarray, params: TrackerParams | None = None):
        self.p = params or TrackerParams()
        self.allowed = allowed
        self.active: int | None = None
        self.gate_open = False
        self._raw3: deque[float] = deque(maxlen=3)  # for the median filter
        self._settle: deque[float] = deque(maxlen=64)
        self._cand: int | None = None
        self._fast_n = 0
        self._slow_n = 0
        self._miss_n = 0
        self._age_n = 0  # frames since the current note started
        self._peak_db = -120.0  # loudest level since the current note started
        # Read by the UI: last raw pitch in fractional MIDI (None when unvoiced).
        self.raw_midi: float | None = None

    # -- configuration -------------------------------------------------------

    def set_allowed(self, allowed: np.ndarray) -> list[tuple]:
        """Change the key/mute mask. Releases the held note if it is no longer allowed."""
        self.allowed = allowed
        self._reset_switch()
        if self.active is not None and not allowed[self.active]:
            return self.release()
        return []

    def release(self) -> list[tuple]:
        """Drop the held note (key change, stop, panic). Returns its note-off."""
        events = []
        if self.active is not None:
            events.append((NOTE_OFF, self.active, 0))
        self.active = None
        self._miss_n = 0
        self._raw3.clear()
        self._settle.clear()
        self._reset_switch()
        return events

    # -- per frame -----------------------------------------------------------

    def velocity(self, level_db: float) -> int:
        p = self.p
        t = (level_db - p.vel_floor_db) / (p.vel_ceil_db - p.vel_floor_db)
        return int(min(127, max(1, round(1 + t * 126))))

    def update_gate(self, level_db: float) -> bool:
        """Advance only the level gate (used while Pitch is off, so other
        consumers of `gate_open` - the vowel trackers - stay current)."""
        p = self.p
        if self.gate_open:
            self.gate_open = level_db > p.gate_db - p.gate_hysteresis_db
        else:
            self.gate_open = level_db > p.gate_db
        return self.gate_open

    def process(self, f0: float, level_db: float, aperiodicity: float = 0.0,
                offset_semitones: float = 0.0) -> list[tuple]:
        p = self.p
        if self.gate_open:
            self.gate_open = level_db > p.gate_db - p.gate_hysteresis_db
        else:
            self.gate_open = level_db > p.gate_db

        if not (self.gate_open and f0 > 0.0):
            self.raw_midi = None
            self._raw3.clear()
            self._settle.clear()
            self._reset_switch()
            self._miss_n += 1
            if self.active is not None and self._miss_n >= p.frames(p.off_ms):
                return self.release()
            return []
        self._miss_n = 0

        raw = hz_to_midi(f0) + offset_semitones
        self.raw_midi = raw
        if aperiodicity >= p.confident_ap:
            # Usable as "still singing" but not trusted enough to start or move a note.
            return []
        self._raw3.append(raw)
        pitch = sorted(self._raw3)[len(self._raw3) // 2]  # median of the last 3

        if self.active is None:
            self._settle.append(pitch)
            need = p.frames(max(p.on_ms, p.on_periods * 1000.0 / f0))
            if len(self._settle) < need:
                return []
            window = list(self._settle)[-need:]
            if p.on_drift_cents > 0:
                w = np.asarray(window)
                h = len(w) // 2
                med = float(np.median(w))
                if (abs(w[h:].mean() - w[:h].mean()) * 100.0 > p.on_drift_cents
                        or np.max(np.abs(w - med)) * 100.0 > p.on_dev_cents):
                    return []
                note = snap(med, self.allowed)
                if note is None:
                    return []
            else:
                if (max(window) - min(window)) * 100.0 > p.on_spread_cents:
                    return []
                if p.on_trend_ms > 0:
                    # A slow scoop (e.g. 100 cents over 150 ms) changes < 12 cents in
                    # 12 ms and passes the spread test; a line fit over a longer
                    # stretch sees its steady slope while frame jitter averages out.
                    m = max(need, min(len(self._settle), p.frames(p.on_trend_ms)))
                    w = np.asarray(list(self._settle)[-m:])
                    tt = np.arange(m) * p.hop_ms
                    slope = np.polyfit(tt, w, 1)[0] * 100.0 * 10.0  # cents per 10 ms
                    if abs(slope) > p.on_trend_cents:
                        return []
                note = snap(pitch, self.allowed)
                if note is None or snap(window[0], self.allowed) != note:
                    return []
            self.active = note
            self._age_n = 0
            self._peak_db = level_db
            self._settle.clear()
            self._reset_switch()
            return [(NOTE_ON, note, self.velocity(level_db))]

        self._age_n += 1
        self._peak_db = max(self._peak_db, level_db)
        if p.tail_hold_db > 0 and level_db < self._peak_db - p.tail_hold_db:
            # The syllable is fading; its pitch bend belongs to this note.
            self._reset_switch()
            return []
        target = snap(pitch, self.allowed)
        if target is None or target == self.active:
            self._reset_switch()
            return []
        if target != self._cand:
            self._cand, self._fast_n, self._slow_n = target, 0, 0
        midpoint = 0.5 * (self.active + target)
        past = (pitch - midpoint) * (1.0 if target > self.active else -1.0) * 100.0
        self._fast_n = self._fast_n + 1 if past >= p.switch_fast_cents else 0
        self._slow_n = self._slow_n + 1 if past >= p.hysteresis_cents else 0
        slow_needed = p.frames(p.switch_fast_ms if self._age_n <= p.frames(p.onset_grace_ms) else p.switch_slow_ms)
        if self._fast_n >= p.frames(p.switch_fast_ms) or self._slow_n >= slow_needed:
            old = self.active
            self.active = target
            self._age_n = 0
            self._peak_db = level_db
            self._reset_switch()
            return [(NOTE_OFF, old, 0), (NOTE_ON, target, self.velocity(level_db))]
        return []

    def _reset_switch(self) -> None:
        self._cand, self._fast_n, self._slow_n = None, 0, 0
