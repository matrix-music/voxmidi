"""Real-time chord player: melody note events in, chord note events out.

Runs on the analysis thread right after the note tracker. Each melody note-on
looks up the chord for the sung pitch class in the current key (ChordMap),
voices it around the sung note (voice()), releases the previous chord and
plays the new one; the melody note's note-off releases the chord. With chord
bend on, the melody's pitch bend is mirrored onto the chord channel, so a
slide bends the whole chord.

Events (3-tuples, like the rest of the analyzer):
  ("chord_on", note, velocity)  ("chord_off", note, 0)  ("chord_bend", value, 0)
Every chord_on is answered by a chord_off: the player remembers what it holds
and release() hands it all back (key change, stop, panic, chords off).
"""

from __future__ import annotations

from ..dsp.tracker import BEND, NOTE_OFF, NOTE_ON
from .mapping import ChordMap
from .voicing import Voicing, voice

CHORD_ON = "chord_on"
CHORD_OFF = "chord_off"
CHORD_BEND = "chord_bend"


class ChordPlayer:
    def __init__(self):
        self.enabled = False  # chords are opt-in, like the CC trackers
        self.bend = False  # mirror the melody bend onto the chord channel
        self.map = ChordMap()
        # one octave under the sung note: at shift 0 the chord root doubled the melody note
        self.voicing = Voicing(shift=-1)
        self.key = (0, "Chromatic", None)  # (root, scale, custom)
        self.velocity_scale = 0.85  # chords a little under the melody
        self.held: list[int] = []
        self.melody_note: int | None = None
        self.current = None  # Chord sounding now, or None
        self._bent = False

    def set_key(self, root: int, scale: str, custom=None) -> None:
        self.key = (root, scale, tuple(custom) if custom is not None else None)

    def release(self) -> list[tuple]:
        ev = [(CHORD_OFF, n, 0) for n in self.held]
        if self._bent:
            ev.append((CHORD_BEND, 0, 0))
            self._bent = False
        self.held = []
        self.melody_note = None
        self.current = None
        return ev

    def _chord_for(self, note: int):
        root, scale, custom = self.key
        return self.map.chord_for(note % 12, root, scale, custom)

    def process(self, events: list[tuple]) -> list[tuple]:
        if not self.enabled:
            return []
        out: list[tuple] = []
        for kind, a, b in events:
            if kind == NOTE_ON:
                out += [(CHORD_OFF, n, 0) for n in self.held]
                self.held = []
                self.melody_note = a
                chord = self._chord_for(a)
                self.current = chord
                if chord is not None:
                    vel = max(1, min(127, int(round(b * self.velocity_scale))))
                    notes = voice(chord, a, self.voicing)
                    out += [(CHORD_ON, n, vel) for n in notes]
                    self.held = list(notes)
            elif kind == NOTE_OFF and a == self.melody_note:
                out += [(CHORD_OFF, n, 0) for n in self.held]
                self.held = []
                self.melody_note = None
                self.current = None
            elif kind == BEND and self.bend:
                # bend for the new chord goes out before its notes, as for the melody
                out.append((CHORD_BEND, a, 0))
                self._bent = a != 0
        return out
