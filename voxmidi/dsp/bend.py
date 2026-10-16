"""Pitch bend from the sung pitch, relative to the note being played.

Two modes:
  TruBend     bend = sung pitch - note. Follows the voice exactly, including
              vibrato and the cents between notes.
  IntelliBend the note stays put while the voice is near it: deviations inside
              a dead zone send no bend at all; beyond it the bend fades in over
              a soft knee and then follows the voice. So scoops, slides and
              deliberate bends are heard, but normal wobble around a held
              note is not. The dead zone grows with Stickiness.

Bend is smoothed with a one-pole filter (YIN jitters ~10-15 cents frame to
frame on a real voice, which would otherwise warble), clamped to the range,
and only sent when it moves by more than ~1.5 cents, so a held note produces
very little MIDI traffic. On every note-on the bend for the NEW note is sent
first (and the filter restarts), so a note never starts with the previous
note's bend.
"""

from __future__ import annotations

import math

TRUBEND = "trubend"
INTELLIBEND = "intellibend"
SMOOTH_MS = 12.0
SEND_STEP_CENTS = 1.5
KNEE_CENTS = 30.0
SLEW_SEMITONES = 1.0  # a voice cannot move further than this in one hop (~2.7 ms)...
SLEW_CONFIRM = 3  # ...unless this many frames in a row agree (then it is a real jump)
MIN_GAP_MS = 5.0  # at most one bend message per 5 ms (~200/s): TruBend on vibrato sent ~285/s


def intellibend_dead_zone(stickiness: float) -> float:
    """Cents around the note that IntelliBend ignores: 20 (fast) .. 60 (stable)."""
    return 20.0 + 40.0 * min(1.0, max(0.0, stickiness))


class BendProcessor:
    def __init__(self, hop_ms: float):
        self.hop_ms = hop_ms
        self.enabled = True
        self.mode = INTELLIBEND
        self.range = 2
        self.dead_zone = intellibend_dead_zone(0.5)
        self._alpha = 1.0 - math.exp(-hop_ms / SMOOTH_MS)
        self._y = 0.0  # smoothed bend, cents
        self._sent: int | None = None  # last value sent (None = nothing since reset)
        self._target = 0.0
        self.semitones = 0.0  # current bend, for display
        self._last_raw: float | None = None  # last pitch accepted by the slew guard
        self._pending: list[float] = []  # frames of a jump waiting for confirmation
        self._gap = max(1, int(math.ceil(MIN_GAP_MS / hop_ms)))
        self._since_send = 0  # hops since the last bend message

    def configure(self, enabled: bool, mode: str, range_semitones: int) -> None:
        self.enabled = bool(enabled)
        self.mode = mode
        self.range = max(1, min(12, int(range_semitones)))

    def shape(self, cents: float) -> float:
        """Bend in cents to send for a deviation from the note, before smoothing."""
        if self.mode == INTELLIBEND:
            a = abs(cents)
            if a <= self.dead_zone:
                return 0.0
            # soft knee: 0 at the dead zone edge, full tracking KNEE_CENTS later
            t = min(1.0, (a - self.dead_zone) / KNEE_CENTS)
            k = t * t * (3.0 - 2.0 * t)
            return cents * k
        return cents

    def _value(self, cents: float) -> int:
        full = self.range * 100.0
        c = max(-full, min(full, cents))
        return max(-8192, min(8191, int(round(c / full * 8191))))

    def _slew_guard(self, raw: float | None) -> float | None:
        """Drop single-frame pitch jumps (a tone stopping abruptly can produce
        one confident frame an octave off). A jump that persists is accepted."""
        if raw is None:
            return None
        if self._last_raw is None or abs(raw - self._last_raw) <= SLEW_SEMITONES:
            self._last_raw, self._pending = raw, []
            return raw
        if self._pending and abs(raw - self._pending[-1]) > SLEW_SEMITONES:
            self._pending = []
        self._pending.append(raw)
        if len(self._pending) >= SLEW_CONFIRM:
            self._last_raw, self._pending = raw, []
            return raw
        return None

    def reset(self) -> list[tuple]:
        """Back to centre (pitch off, bend off, panic). Returns the event if one is needed."""
        self._last_raw, self._pending = None, []
        self._y = 0.0
        self._target = 0.0
        self.semitones = 0.0
        if self._sent:
            self._sent = 0
            return [("bend", 0, 0)]
        self._sent = 0
        return []

    def process(self, raw_midi: float | None, note: int | None, new_note: bool) -> list[tuple]:
        if not self.enabled or note is None:
            self._last_raw, self._pending = None, []
            return []
        if new_note:
            self._last_raw, self._pending = None, []
        raw_midi = self._slew_guard(raw_midi)
        if raw_midi is not None:
            self._target = self.shape((raw_midi - note) * 100.0)
        if new_note:
            self._y = self._target  # restart: no glide over from the previous note
        else:
            self._y += self._alpha * (self._target - self._y)
        self.semitones = max(-self.range, min(self.range, self._y / 100.0))
        value = self._value(self._y)
        step = max(1, int(SEND_STEP_CENTS / (self.range * 100.0) * 8191))
        self._since_send += 1
        due = self._since_send >= self._gap
        if new_note or self._sent is None or (due and (abs(value - self._sent) >= step or (value == 0 and self._sent != 0))):
            self._sent = value
            self._since_send = 0
            return [("bend", value, 0)]
        return []
