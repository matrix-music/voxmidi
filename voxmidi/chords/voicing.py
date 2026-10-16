"""Turning a Chord into concrete MIDI notes.

``voice(chord, sung_midi, v) -> list[int]`` always returns a sorted list of
unique notes inside 21..108 whose pitch classes are exactly the chord's
(``Chord.pitch_classes()``, so a slash bass counts) plus, when ``v.bass`` is on,
the sung note's pitch class.

Steps
-----
1. Close voicing from the chord's stacked intervals (``QUALITIES``; a 9th is
   14 semitones above the root). ``inversion`` 0..3 (values outside are
   clamped) makes tone number ``inversion`` of the stack (root, 3rd, 5th, 7th,
   9th) the lowest note by lifting the tones before it above it. It wraps by
   chord size: inversion 3 on a triad is root position, on a power chord
   (2 notes) inversion 1 and 3 put the fifth lowest.
2. Placement (anchor):
     follow=False  the chord ROOT of the root-position chord sits in octave 3
                   (MIDI 48..59, i.e. C3..B3) and ``shift`` moves it by octaves.
     follow=True   the LOWEST note of the close voicing is the nearest note with
                   its pitch class at or below the sung note (so for root
                   position the root is at/just below the sung note, the chord
                   climbs up through the melody note and never sits an octave
                   above it); ``shift`` (-2..+2 meaningful, clamped to -4..4)
                   adds octaves.
3. Spread, applied to the close voicing:
     close  as is.
     open   drop-2: the second-highest note goes down an octave (so for a triad
            in root position the third ends up lowest; "inversion puts tone N
            lowest" therefore holds for close and wide only). A 2-note chord
            drops its lower note.
     wide   the lowest note drops an octave (root position: root an octave
            below, the rest close above).
4. Slash chords: the slash bass pitch class is added as the lowest note,
   below the whole voicing (it may double a chord tone).
5. ``bass=True``: the sung note's pitch class is added as the nearest note
   that is at least a minor third (3 semitones) below the lowest note so far;
   with ``follow=True`` that is the sung note transposed down one octave, or two
   when the chord reaches too low (wide voicings, inversions, slash bass). With
   a fixed octave it is simply the nearest such note below the chord.
6. Range: the whole voicing moves by octaves into 21..108 (keeping its
   shape). Only if it is wider than the keyboard allows (never in practice)
   are notes folded individually.
"""

from __future__ import annotations

from dataclasses import dataclass

from voxmidi.chords.theory import QUALITIES, Chord

LOW, HIGH = 21, 108
SPREADS = ("close", "open", "wide")
FIXED_OCTAVE_BASE = 48  # C3: default root position when follow is False


@dataclass
class Voicing:
    follow: bool = True
    shift: int = 0
    inversion: int = 0
    spread: str = "close"
    bass: bool = False

    def to_dict(self) -> dict:
        return {"follow": bool(self.follow), "shift": int(self.shift), "inversion": int(self.inversion),
                "spread": self.spread, "bass": bool(self.bass)}

    @classmethod
    def from_dict(cls, d: dict) -> "Voicing":
        d = d or {}
        base = cls()
        spread = d.get("spread", base.spread)
        return cls(
            follow=bool(d.get("follow", base.follow)),
            shift=int(d.get("shift", base.shift)),
            inversion=int(d.get("inversion", base.inversion)),
            spread=spread if spread in SPREADS else base.spread,
            bass=bool(d.get("bass", base.bass)),
        )


def _close_offsets(chord: Chord, inversion: int) -> list[int]:
    """Offsets above the root of the close voicing, tone number `inversion` lowest."""
    base = list(QUALITIES[chord.quality])
    k = max(0, min(3, int(inversion))) % len(base)
    low = base[k]
    moved = []
    for o in base[:k]:
        while o <= low:
            o += 12
        moved.append(o)
    return sorted(base[k:] + moved)


def _spread(offs: list[int], spread: str) -> list[int]:
    offs = sorted(offs)
    if spread == "close":
        return offs
    if spread == "open":
        offs[-2] -= 12
        return sorted(offs)
    if spread == "wide":
        offs[0] -= 12
        return sorted(offs)
    raise ValueError(f"unknown spread {spread!r}; choose from {SPREADS}")


def _nearest_below(pc: int, ceiling: int) -> int:
    """Highest note with pitch class `pc` that is <= ceiling."""
    return ceiling - ((ceiling - pc) % 12)


def _fit(notes: list[int]) -> list[int]:
    lo, hi = min(notes), max(notes)
    shift = 0
    while lo + shift < LOW:
        shift += 12
    while hi + shift > HIGH and lo + shift - 12 >= LOW:
        shift -= 12
    out = [n + shift for n in notes]
    # Still out of range only if the voicing is wider than the keyboard allows: fold.
    folded = []
    for n in out:
        while n < LOW:
            n += 12
        while n > HIGH:
            n -= 12
        folded.append(n)
    return sorted(set(folded))


def voice(chord: Chord, sung_midi: int, v: Voicing) -> list[int]:
    """MIDI notes for `chord` sung at `sung_midi` (see module docstring)."""
    sung = int(sung_midi)
    shift = max(-4, min(4, int(v.shift)))
    close = _close_offsets(chord, v.inversion)

    if v.follow:
        low_pc = (chord.root + close[0]) % 12
        lowest = _nearest_below(low_pc, sung) + 12 * shift
        root_midi = lowest - close[0]
    else:
        root_midi = FIXED_OCTAVE_BASE + chord.root + 12 * shift

    notes = [root_midi + o for o in _spread(close, v.spread)]

    if chord.bass is not None:
        notes.append(_nearest_below(chord.bass, min(notes) - 1))
    if v.bass:
        notes.append(_nearest_below(sung % 12, min(notes) - 3))

    return _fit(notes)
