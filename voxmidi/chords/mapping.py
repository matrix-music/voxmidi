"""Sung pitch class -> chord: presets, custom overrides, suggestions.

Everything here is pure, deterministic, non-real-time logic.

How a preset chord is built for one key note
--------------------------------------------
The chord is *rooted on the sung note*. Its notes come from the key:

Heptatonic scales (Major, the three minors, the 5 modes)
    "Stack thirds inside the scale": for degree ``i`` of the 7 scale notes the
    third, fifth, seventh and ninth are degrees i+2, i+4, i+6 and i+1. Triads
    therefore come out maj/min/dim/aug exactly as in theory (C major: C Dm Em F
    G Am Bdim; harmonic minor has the augmented III+ and the diminished vii).

    Presets (T = triad of the degree, 3rd/5th/7th/2nd/4th = the in-scale notes):
      Triads    T.
      Sevenths  the diatonic seventh chord (maj7, m7, 7, m7b5, dim7, mMaj7, maj7#5).
      Sus2      root + major 2nd + perfect 5th. If the scale's 2nd above this
                degree is not a major 2nd (it is a b2 or an augmented 2nd), the
                nearest in-scale alternative is used: sus4 if the scale has a
                perfect 4th there, else the power chord ("5").
      Sus4      root + perfect 4th + 5th; if the scale's 4th is a tritone, sus2
                (if the 2nd is major) else the power chord.
      Power     root + perfect 5th ("5").
      Add9      T + the in-scale 9th, when T is major or minor and the 9th is a
                major 2nd above the root (add9 / madd9).
    Degrees WITHOUT a perfect fifth (vii of major, ii of Locrian...: diminished
    fifth; III+ of harmonic/melodic minor: augmented fifth) cannot carry a sus
    or power chord using only scale notes, so Sus2, Sus4 and Power fall back to
    that degree's diatonic triad (dim / aug). Likewise Add9 falls back to the
    triad when it is dim/aug or when the in-scale 9th is a b9. Result: every
    preset chord of a heptatonic scale uses only notes of that scale.

Non-heptatonic scales
    Major pentatonic   -> the parent Major scale with the same root.
    Minor pentatonic   -> the parent Natural minor scale with the same root.
    Blues              -> Natural minor, same root. The blue note (b5) is not in
                          the parent minor; it is handled by the "note set" rule
                          below, using the Blues notes (C blues, Gb -> Ebm).
    Whole tone         -> "note set" rule on the 6 whole-tone notes, which gives
                          an augmented triad on every note (Sevenths: aug7;
                          Sus/Power/Add9 have no perfect fifth, so they stay aug).
    Chromatic          -> "note set" rule on all 12 notes, which gives a
                          major-type chord on every note: maj, maj7, sus2, sus4,
                          5, add9 for the six presets.
    Custom             -> "note set" rule on the custom notes.

    "Note set" rule (custom, chromatic, whole tone, blues' blue note): look at the
    notes of the key relative to the chord root. The triad is the first of
    maj (4,7), min (3,7), dim (3,6), aug (4,8) whose notes are all in the set
    ("stack thirds using the key's notes"). Sevenths pick maj7 / 7 for a major
    triad, m7 / mMaj7 for minor, m7b5 / dim7 for dim, aug7 / maj7#5 for aug, as
    available, otherwise the triad. Sus2 / Sus4 / Power / Add9 need their notes
    in the set exactly as above. If NO such triad exists on the sung note, the
    fallback is the plain major or minor triad (whatever the preset) that
    contains the sung note and has the most notes in the set; ties prefer the sung
    note as root, then as third, then as fifth, then major over minor, then the
    lowest root. (Custom {C, E, G, A}: E -> C; custom {C} -> C.)

Notes outside the key give ``None``. Exceptions to "only scale notes": the blue
note chord of the Blues scale and the nearest-triad fallback of custom keys use
at least the sung note but may contain out-of-key notes.

Overrides
---------
``ChordMap.overrides`` maps a sung pitch class (absolute, 0-11) to any ``Chord``
(slash chords included) or to ``None`` (that note plays no chord). An override
wins over the preset, and it is independent of the key.

Suggestions
-----------
``suggestions_for_note`` returns, without duplicates and every chord containing
the sung pitch class (or having it as the slash bass), in this group order:

  A  diatonic triads of the key  (parent scale for pentatonic/blues)
  B  diatonic seventh chords
  C  diatonic sus2 / sus4 / add9 chords
  D  common borrowed / secondary chords (major-ish keys: bVII, iv, V/V, bVI,
     bIII, V/ii, V/vi, V7, V7/V, I7, bII, iv7 ; minor-ish keys: V, V7, IV, ...)
  E  slash chords of the diatonic triads/sevenths with the sung note as bass
     (sung E in C: C/E, Am/E ...)
  F  plain major / minor triads containing the note, as a last resort so the list
     is never empty.
Within A-C chords are sorted by ``5 * function weight + role of the sung note``
(function: I 1.0, V .9, IV .85, vi .8, ii .6, iii .5, vii .2 in major; i, iv, v,
VI, III, VII, ii in minor; role: root 1.5, fifth 1.0, third .6, seventh .5, ninth
.3). When the list is cut to ``n``, one or two slots (n>=5: one each; n>=8: two
each) are reserved for groups D and E so borrowed and slash chords stay visible,
and the result keeps group order. (Chromatic keys use the Major scale's chords.)

``suggest_for_melody`` (the "Suggest chords for my melody" helper)
    Input: 12 weights (how much each pitch class was sung). For every key note
    with weight > 0 it returns one chord (only those notes; notes with zero
    weight, or outside the key, are not in the dict). Method, all deterministic:
      1. Candidates are the diatonic triads of the key.
      2. ``support(c)`` = function_weight(c) * sum_n hist[n] * role(n, c)
         with role root 1.0, fifth 0.9, third 0.8 (0 when n is not in c);
         ``prominence(c)`` = support(c) / max support, in [0, 1].
      3. For each sung note n, among the candidates that contain n choose the
         maximum of  role(n,c) * (1 + prominence(c)) * function_weight(c) ** (0.5
         + hist[n]/max(hist)).
         Heavily sung notes thus lean on the strong functional chords (I, IV, V,
         vi / i, iv, v, VI), rarely sung notes on whatever fits best, and all
         notes tend to share the few chords that carry most of the melody,
         giving a coherent I-IV-V-vi style palette.
      4. Ties break on function weight, then on the lowest root. If no
         candidate contains the note (chromatic key, odd custom key) the key's
         preset-"Triads" chord for that note is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from voxmidi.chords.theory import QUALITIES, Chord, parse_chord
from voxmidi.dsp.scales import CUSTOM, SCALES, pitch_class_mask

PRESETS: tuple[str, ...] = ("Triads", "Sevenths", "Sus2", "Sus4", "Power", "Add9")
DEFAULT_PRESET = "Triads"

_TRIAD = {(4, 7): "maj", (3, 7): "min", (3, 6): "dim", (4, 8): "aug"}
_SEVENTH = {
    (4, 7, 11): "maj7", (3, 7, 10): "m7", (4, 7, 10): "7", (3, 6, 10): "m7b5",
    (3, 6, 9): "dim7", (3, 7, 11): "mMaj7", (4, 8, 11): "maj7#5", (4, 8, 10): "aug7",
}
_PARENT = {"Major pentatonic": "Major", "Minor pentatonic": "Natural minor", "Blues": "Natural minor"}

# --- function weights by interval of the chord root above the tonic -------------------------
_FUNC_MAJOR = {0: 1.0, 7: 0.9, 5: 0.85, 9: 0.8, 2: 0.6, 4: 0.5, 11: 0.2}
_FUNC_MINOR = {0: 1.0, 5: 0.9, 7: 0.85, 8: 0.8, 3: 0.6, 10: 0.55, 2: 0.2}
_FUNC_OTHER = 0.35

# --- borrowed / secondary chords: (interval above tonic, quality) ---------------------------
_BORROWED_MAJOR = (
    (10, "maj"), (5, "min"), (2, "maj"), (8, "maj"), (3, "maj"), (9, "maj"), (4, "maj"),
    (7, "7"), (2, "7"), (0, "7"), (1, "maj"), (5, "m7"), (10, "7"), (9, "7"), (4, "7"),
)
_BORROWED_MINOR = (
    (7, "maj"), (7, "7"), (5, "maj"), (10, "7"), (0, "maj"), (11, "dim7"), (3, "7"),
    (0, "7"), (5, "7"), (1, "maj"), (2, "dim"), (7, "min"), (7, "m7"), (5, "m7"),
)

_ROLE_SUGGEST = (1.5, 0.6, 1.0, 0.5, 0.3)   # index in stacking order: root, 3rd, 5th, 7th, 9th
_ROLE_MELODY = {0: 1.0, 1: 0.8, 2: 0.9}     # triad tone index -> weight


@dataclass(frozen=True)
class _Profile:
    """What a scale offers above one chord root (intervals in semitones)."""

    third: int
    fifth: int
    seventh: int | None
    sec2: bool      # a major 2nd above the root is available (sus2 / add9)
    fourth5: bool   # a perfect 4th above the root is available (sus4)


class _Key:
    """A resolved key: its notes and, if it has one, the 7-note parent scale."""

    def __init__(self, root: int, scale: str, custom: tuple[bool, ...] | None):
        self.root = root % 12
        self.scale = scale
        mask = pitch_class_mask(self.root, scale, custom)
        self.key_pcs = frozenset(int(i) for i in np.flatnonzero(mask))
        if scale == CUSTOM:
            parent = None
        elif scale in SCALES and len(SCALES[scale]) == 7:
            parent = scale
        else:
            parent = _PARENT.get(scale)
        self.parent_pcs: tuple[int, ...] | None = (
            tuple((self.root + x) % 12 for x in SCALES[parent]) if parent else None
        )
        self.minor_ish = (self.root + 3) % 12 in self.key_pcs and (self.root + 4) % 12 not in self.key_pcs

    def roots(self) -> list[int]:
        """Chord roots of the key's own chords: parent degrees (+ key notes outside the
        parent, e.g. the blue note), or the key notes ordered from the tonic."""
        if self.parent_pcs is not None:
            extra = sorted((p for p in self.key_pcs if p not in self.parent_pcs),
                           key=lambda p: (p - self.root) % 12)
            return list(self.parent_pcs) + extra
        return sorted(self.key_pcs, key=lambda p: (p - self.root) % 12)

    def func_weight(self, chord_root: int) -> float:
        table = _FUNC_MINOR if self.minor_ish else _FUNC_MAJOR
        return table.get((chord_root - self.root) % 12, _FUNC_OTHER)


def _custom_tuple(custom) -> tuple[bool, ...] | None:
    return None if custom is None else tuple(bool(v) for v in custom)


@lru_cache(maxsize=256)
def _key(root: int, scale: str, custom: tuple[bool, ...] | None) -> _Key:
    return _Key(root, scale, custom)


# --- profiles ------------------------------------------------------------------------------
def _hepta_profile(scale_pcs: tuple[int, ...], pc: int) -> _Profile:
    i = scale_pcs.index(pc)

    def iv(k: int) -> int:
        return (scale_pcs[(i + k) % 7] - pc) % 12

    return _Profile(iv(2), iv(4), iv(6), iv(1) == 2, iv(3) == 5)


def _pick_seventh(third: int, fifth: int, rel: set[int]) -> int | None:
    if (third, fifth) == (4, 7):
        order = (11, 10)
    elif (third, fifth) == (3, 7):
        order = (10, 11)
    elif (third, fifth) == (3, 6):
        order = (10, 9)
    else:
        order = (10, 11)
    for s in order:
        if s in rel:
            return s
    return None


def _set_profile(pc: int, pcs) -> _Profile | None:
    """The note-set rule: first of maj/min/dim/aug fully inside ``pcs``, else None."""
    rel = {(x - pc) % 12 for x in pcs}
    for third, fifth in ((4, 7), (3, 7), (3, 6), (4, 8)):
        if third in rel and fifth in rel:
            return _Profile(third, fifth, _pick_seventh(third, fifth, rel), 2 in rel, 5 in rel)
    return None


def _nearest_triad(pc: int, pcs) -> Chord:
    """Plain maj/min triad containing ``pc`` with the most notes in ``pcs`` (see module doc)."""
    best = None
    for root in range(12):
        for q, ivs in (("maj", (0, 4, 7)), ("min", (0, 3, 7))):
            tones = [(root + i) % 12 for i in ivs]
            if pc not in tones:
                continue
            k = (-sum(t in pcs for t in tones), tones.index(pc), q != "maj", root)
            if best is None or k < best[0]:
                best = (k, Chord(root, q))
    return best[1]


def _quality(preset: str, p: _Profile) -> str:
    triad = _TRIAD.get((p.third, p.fifth), "maj" if p.third == 4 else "min")
    if preset == "Triads":
        return triad
    if preset == "Sevenths":
        if p.seventh is None:
            return triad
        return _SEVENTH.get((p.third, p.fifth, p.seventh), triad)
    perfect = p.fifth == 7
    if preset == "Power":
        return "5" if perfect else triad
    if preset == "Add9":
        if triad in ("maj", "min") and p.sec2:
            return "add9" if triad == "maj" else "madd9"
        return triad
    if preset in ("Sus2", "Sus4"):
        if not perfect:
            return triad
        order = ("sus2", "sus4") if preset == "Sus2" else ("sus4", "sus2")
        for q in order:
            if (q == "sus2" and p.sec2) or (q == "sus4" and p.fourth5):
                return q
        return "5"
    raise ValueError(f"unknown chord preset {preset!r}")


def _build(key: _Key, pc: int, preset: str) -> Chord:
    """The preset chord rooted on ``pc`` (no check that pc is a key note)."""
    if key.parent_pcs is not None and pc in key.parent_pcs:
        return Chord(pc, _quality(preset, _hepta_profile(key.parent_pcs, pc)))
    prof = _set_profile(pc, key.key_pcs)
    if prof is None:
        return _nearest_triad(pc, key.key_pcs)
    return Chord(pc, _quality(preset, prof))


@lru_cache(maxsize=4096)
def _preset_chord(preset: str, root: int, scale: str, custom: tuple[bool, ...] | None, pc: int) -> Chord | None:
    key = _key(root, scale, custom)
    if pc not in key.key_pcs:
        return None
    return _build(key, pc, preset)


def _diatonic(key: _Key, preset: str) -> list[Chord]:
    return [_build(key, pc, preset) for pc in key.roots()]


def _check_preset(preset: str) -> str:
    if preset not in PRESETS:
        raise ValueError(f"unknown chord preset {preset!r}; choose from {PRESETS}")
    return preset


class ChordMap:
    """Preset + per-note overrides. ``chord_for`` is cheap enough for the note-on path."""

    def __init__(self, preset: str = DEFAULT_PRESET):
        self._preset = _check_preset(preset)
        self.overrides: dict[int, Chord | None] = {}

    @property
    def preset(self) -> str:
        return self._preset

    @preset.setter
    def preset(self, value: str) -> None:
        self._preset = _check_preset(value)

    # --- overrides ---------------------------------------------------------------------
    def set_override(self, sung_pc: int, chord: Chord | None) -> None:
        """Pin ``sung_pc`` to ``chord`` (None = silent for that note)."""
        self.overrides[int(sung_pc) % 12] = chord

    def clear_override(self, sung_pc: int) -> None:
        self.overrides.pop(int(sung_pc) % 12, None)

    def clear_overrides(self) -> None:
        self.overrides.clear()

    # --- lookup ------------------------------------------------------------------------
    def chord_for(self, sung_pc: int, root: int, scale: str, custom: tuple | None = None) -> Chord | None:
        pc = int(sung_pc) % 12
        if pc in self.overrides:
            return self.overrides[pc]
        return _preset_chord(self._preset, int(root) % 12, scale, _custom_tuple(custom), pc)

    def table(self, root: int, scale: str, custom: tuple | None = None) -> list[tuple[int, Chord | None]]:
        """(pitch class, chord) for every key note, ordered upward from the tonic."""
        key = _key(int(root) % 12, scale, _custom_tuple(custom))
        pcs = sorted(key.key_pcs, key=lambda p: (p - key.root) % 12)
        return [(pc, self.chord_for(pc, root, scale, custom)) for pc in pcs]

    # --- persistence -------------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-safe: {"preset": str, "overrides": {"<pc>": "Am/C" | None}}."""
        return {
            "preset": self._preset,
            "overrides": {str(pc): (None if c is None else c.name()) for pc, c in sorted(self.overrides.items())},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChordMap":
        """Inverse of to_dict. Lenient for stored profiles: an unknown preset becomes the
        default and an unparseable override entry is skipped."""
        d = d or {}
        preset = d.get("preset", DEFAULT_PRESET)
        cm = cls(preset if preset in PRESETS else DEFAULT_PRESET)
        for k, v in _overrides_dict(d.get("overrides")).items():
            try:
                pc = int(k) % 12
                cm.overrides[pc] = None if v is None else parse_chord(v)
            except (ValueError, TypeError):
                continue
        return cm

    def __eq__(self, other) -> bool:
        return isinstance(other, ChordMap) and self._preset == other._preset and self.overrides == other.overrides

    __hash__ = None  # mutable

    def __repr__(self) -> str:
        return f"ChordMap(preset={self._preset!r}, overrides={ {pc: (c.name() if c else None) for pc, c in self.overrides.items()} })"


# =============================================================================================
# Suggestions
# =============================================================================================
def _suggest_key(root: int, scale: str, custom) -> _Key:
    # A chromatic key has no harmony of its own: borrow the major scale's chords.
    return _key(int(root) % 12, "Major" if scale == "Chromatic" else scale, _custom_tuple(custom))


def _score(key: _Key, chord: Chord, pc: int) -> float:
    tones = chord.pitch_classes()
    role = _ROLE_SUGGEST[tones.index(pc)] if pc in tones and tones.index(pc) < 5 else 0.3
    return 5.0 * key.func_weight(chord.root) + role


def suggestions_for_note(sung_pc: int, root: int, scale: str, custom: tuple | None = None, n: int = 8) -> list[Chord]:
    """Chords containing the sung note that fit the key, best first (see module docstring)."""
    pc = int(sung_pc) % 12
    key = _suggest_key(root, scale, custom)
    seen: set[Chord] = set()
    groups: list[list[Chord]] = [[] for _ in range(6)]

    def add(g: int, chord: Chord) -> None:
        if chord in seen or pc not in chord.pitch_classes():
            return
        seen.add(chord)
        groups[g].append(chord)

    def ranked(preset: str) -> list[Chord]:
        cs = _diatonic(key, preset)
        return sorted(cs, key=lambda c: (-round(_score(key, c, pc), 9), -key.func_weight(c.root), c.root))

    triads = [c for c in ranked("Triads") if pc in c.pitch_classes()]
    sevenths = [c for c in ranked("Sevenths") if pc in c.pitch_classes()]
    for c in triads:
        add(0, c)
    for c in sevenths:
        add(1, c)
    extras = [c for preset in ("Sus2", "Sus4", "Add9") for c in ranked(preset) if pc in c.pitch_classes()]
    for c in sorted(extras, key=lambda c: (-round(_score(key, c, pc), 9), c.root, c.quality)):
        add(2, c)

    for iv, q in (_BORROWED_MINOR if key.minor_ish else _BORROWED_MAJOR):
        add(3, Chord((key.root + iv) % 12, q))

    for c in triads + sevenths:
        if c.root != pc:
            add(4, Chord(c.root, c.quality, bass=pc))

    for role_idx in (0, 1, 2):
        for q in ("maj", "min"):
            r = (pc - QUALITIES[q][role_idx]) % 12
            add(5, Chord(r, q))

    return _select(groups, int(n))


def _select(groups: list[list[Chord]], n: int) -> list[Chord]:
    """Cut the grouped candidates to n, reserving slots for borrowed (3) and slash (4) chords."""
    if n <= 0:
        return []
    tagged = [(g, i, c) for g, cs in enumerate(groups) for i, c in enumerate(cs)]
    if len(tagged) <= n:
        return [c for _, _, c in tagged]
    reserve = 2 if n >= 8 else (1 if n >= 5 else 0)
    chosen: list[tuple[int, int, Chord]] = []
    for g in (3, 4):
        chosen += [t for t in tagged if t[0] == g][:reserve]
    front = [t for t in tagged if t[0] in (0, 1, 2)]
    chosen += front[: n - len(chosen)]
    if len(chosen) < n:
        rest = [t for t in tagged if t not in chosen]
        chosen += rest[: n - len(chosen)]
    chosen.sort(key=lambda t: (t[0], t[1]))
    return [c for _, _, c in chosen[:n]]


def suggest_for_melody(histogram12, root: int, scale: str, custom: tuple | None = None) -> dict[int, Chord]:
    """One harmonising chord per sung key note (method in the module docstring)."""
    h = np.nan_to_num(np.asarray(histogram12, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if h.shape != (12,):
        raise ValueError("histogram must have 12 values")
    h = np.clip(h, 0.0, None)
    peak = float(h.max())
    if peak <= 0.0:
        return {}
    real = _key(int(root) % 12, scale, _custom_tuple(custom))
    key = _suggest_key(root, scale, custom)
    cands = list(dict.fromkeys(_diatonic(key, "Triads")))

    def role(pc: int, c: Chord) -> float:
        tones = c.pitch_classes()
        return _ROLE_MELODY[tones.index(pc)] if pc in tones[:3] else 0.0

    support = {c: key.func_weight(c.root) * sum(float(h[p]) * role(p, c) for p in range(12)) for c in cands}
    top = max(support.values()) or 1.0
    prom = {c: support[c] / top for c in cands}

    out: dict[int, Chord] = {}
    for pc in sorted(real.key_pcs):
        w = float(h[pc])
        if w <= 0.0:
            continue
        expo = 0.5 + w / peak
        best = None
        for c in cands:
            r = role(pc, c)
            if r <= 0.0:
                continue
            s = r * (1.0 + prom[c]) * math.pow(key.func_weight(c.root), expo)
            k = (-round(s, 9), -key.func_weight(c.root), c.root, c.quality)
            if best is None or k < best[0]:
                best = (k, c)
        out[pc] = best[1] if best else _build(real, pc, "Triads")
    return out


def _overrides_dict(o) -> dict:
    """Saved overrides must be a mapping; anything else is a malformed file
    (a list here used to leak an AttributeError instead of a ValueError)."""
    if o is None:
        return {}
    if not isinstance(o, dict):
        raise ValueError(f"'overrides' must be a dict, not {type(o).__name__}")
    return o
