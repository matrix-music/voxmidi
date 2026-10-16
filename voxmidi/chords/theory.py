"""Chord vocabulary: qualities, the immutable Chord value type, names and parsing.

Qualities
---------
``QUALITIES`` maps a quality id to its semitone intervals above the root, in
stacking order (root, third/sus note, fifth, seventh, ninth ...). Intervals may
exceed 11: the 9th of ``add9``/``9``/``maj9``/``m9`` is written as 14 so the
close voicing puts it above the octave. Pitch classes always reduce them
modulo 12. Beyond the contract's minimum two qualities were added so that every
diatonic seventh chord of the harmonic/melodic minor scales and the whole-tone
scale can be named: ``maj7#5`` (0,4,8,11) and ``aug7`` (0,4,8,10).

Names
-----
Output names always use sharps (``NOTE_NAMES``), e.g. ``C#m7``, ``A#``. Slash
chords append ``/<bass>`` (``C/E``, ``Am7/G``). ``parse_chord`` is the exact
inverse of ``Chord.name()`` and additionally accepts flats (``Bb``, ``E♭``)
and the common alternative spellings listed in ``ALIASES`` (``CM7``, ``Cmin``,
``C-``, ``C°``, ``Csus`` (= sus4) ...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from voxmidi.dsp.notes import NOTE_NAMES

QUALITIES: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "5": (0, 7),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
    "mMaj7": (0, 3, 7, 11),
    "maj7#5": (0, 4, 8, 11),
    "aug7": (0, 4, 8, 10),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14),
}

#: Chord-name suffix written by Chord.name() for each quality.
SUFFIXES: dict[str, str] = {
    "maj": "", "min": "m", "dim": "dim", "aug": "aug", "sus2": "sus2", "sus4": "sus4",
    "5": "5", "6": "6", "m6": "m6", "7": "7", "maj7": "maj7", "m7": "m7", "m7b5": "m7b5",
    "dim7": "dim7", "mMaj7": "mMaj7", "maj7#5": "maj7#5", "aug7": "aug7",
    "add9": "add9", "madd9": "madd9", "9": "9", "maj9": "maj9", "m9": "m9",
}

#: Extra spellings accepted by parse_chord (case sensitive: "M7" is major, "m7" minor).
ALIASES: dict[str, str] = {
    "": "maj", "maj": "maj", "M": "maj", "major": "maj",
    "m": "min", "min": "min", "-": "min", "mi": "min", "minor": "min",
    "dim": "dim", "°": "dim", "o": "dim",
    "aug": "aug", "+": "aug",
    "sus": "sus4", "sus4": "sus4", "sus2": "sus2",
    "5": "5",
    "6": "6", "maj6": "6", "M6": "6",
    "m6": "m6", "min6": "m6", "-6": "m6",
    "7": "7", "dom7": "7",
    "maj7": "maj7", "M7": "maj7", "ma7": "maj7", "Δ": "maj7", "Δ7": "maj7",
    "m7": "m7", "min7": "m7", "mi7": "m7", "-7": "m7",
    "m7b5": "m7b5", "min7b5": "m7b5", "m7-5": "m7b5", "m7(b5)": "m7b5", "-7b5": "m7b5",
    "ø": "m7b5", "ø7": "m7b5",
    "dim7": "dim7", "°7": "dim7", "o7": "dim7",
    "mMaj7": "mMaj7", "mM7": "mMaj7", "mmaj7": "mMaj7", "minMaj7": "mMaj7",
    "m(maj7)": "mMaj7", "-M7": "mMaj7", "mΔ": "mMaj7", "mΔ7": "mMaj7",
    "maj7#5": "maj7#5", "M7#5": "maj7#5", "+maj7": "maj7#5", "maj7+5": "maj7#5",
    "aug7": "aug7", "7#5": "aug7", "+7": "aug7",
    "add9": "add9", "madd9": "madd9", "m(add9)": "madd9", "minadd9": "madd9", "-add9": "madd9",
    "9": "9", "dom9": "9", "maj9": "maj9", "M9": "maj9", "m9": "m9", "min9": "m9", "-9": "m9",
}
# "Maj7", "MAJ7", "Dim", "Sus4" ...: lower-case lookup for the all-lowercase alias spellings
# of three or more characters only (so "M7" vs "m7" is never folded together).
_LOWER_ALIASES = {a: q for a, q in ALIASES.items() if len(a) >= 3 and a == a.lower() and a.isalnum()}

_ACCIDENTAL = {"": 0, "#": 1, "♯": 1, "b": -1, "♭": -1}
_NOTE_BASE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ROOT_RE = re.compile(r"^([A-Ga-g])([#b♯♭]?)(.*)$", re.DOTALL)


def pc_name(pc: int) -> str:
    """Sharp-spelled note name of a pitch class: 1 -> 'C#'."""
    return NOTE_NAMES[pc % 12]


def parse_note(text: str) -> int:
    """'C#', 'Db', 'e', 'B♭' -> pitch class. Raises ValueError."""
    m = _ROOT_RE.match(text.strip())
    if not m or m.group(3):
        raise ValueError(f"not a note name: {text!r}")
    return (_NOTE_BASE[m.group(1).upper()] + _ACCIDENTAL[m.group(2)]) % 12


@dataclass(frozen=True)
class Chord:
    """A chord: root pitch class, quality id (key of QUALITIES), optional slash-bass pitch class.

    root and bass are normalised modulo 12; an unknown quality raises ValueError.
    """

    root: int
    quality: str
    bass: int | None = None

    def __post_init__(self) -> None:
        if self.quality not in QUALITIES:
            raise ValueError(f"unknown chord quality {self.quality!r}")
        object.__setattr__(self, "root", int(self.root) % 12)
        if self.bass is not None:
            object.__setattr__(self, "bass", int(self.bass) % 12)

    def intervals(self) -> tuple[int, ...]:
        """Intervals above the root in stacking order (a 9th is 14)."""
        return QUALITIES[self.quality]

    def pitch_classes(self) -> tuple[int, ...]:
        """Root first, then the other chord tones in stacking order, then the slash bass
        if it is not already a chord tone. No duplicates."""
        out: list[int] = []
        for iv in QUALITIES[self.quality]:
            pc = (self.root + iv) % 12
            if pc not in out:
                out.append(pc)
        if self.bass is not None and self.bass not in out:
            out.append(self.bass)
        return tuple(out)

    def name(self) -> str:
        s = NOTE_NAMES[self.root] + SUFFIXES[self.quality]
        if self.bass is not None:
            s += "/" + NOTE_NAMES[self.bass]
        return s

    def __str__(self) -> str:
        return self.name()


def parse_chord(text: str) -> Chord:
    """Inverse of Chord.name(); also accepts flats and the spellings in ALIASES.

    >>> parse_chord("Bbm7/F").name()
    'A#m7/F'
    """
    if not isinstance(text, str):
        raise ValueError(f"chord name must be a string, got {type(text).__name__}")
    s = text.strip().replace(" ", "")
    if not s:
        raise ValueError("empty chord name")
    head, sep, tail = s.partition("/")
    bass = None
    if sep:
        if "/" in tail or not tail:
            raise ValueError(f"bad slash chord: {text!r}")
        bass = parse_note(tail)
    m = _ROOT_RE.match(head)
    if not m:
        raise ValueError(f"bad chord root in {text!r}")
    root = (_NOTE_BASE[m.group(1).upper()] + _ACCIDENTAL[m.group(2)]) % 12
    suffix = m.group(3)
    quality = ALIASES.get(suffix)
    if quality is None:
        quality = _LOWER_ALIASES.get(suffix.lower())
    if quality is None:
        raise ValueError(f"unknown chord quality {suffix!r} in {text!r}")
    return Chord(root, quality, bass)
