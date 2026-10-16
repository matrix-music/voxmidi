"""Chord logic: theory, preset mapping, suggestions, voicing (non-real-time)."""

from __future__ import annotations

import itertools
import json
import random

import numpy as np
import pytest

from voxmidi.chords.mapping import (
    PRESETS,
    ChordMap,
    suggest_for_melody,
    suggestions_for_note,
)
from voxmidi.chords.theory import ALIASES, QUALITIES, SUFFIXES, Chord, parse_chord
from voxmidi.chords.voicing import SPREADS, Voicing, voice
from voxmidi.dsp.notes import NOTE_NAMES
from voxmidi.dsp.scales import CUSTOM, SCALES, pitch_class_mask

HEPTATONIC = [n for n, s in SCALES.items() if len(s) == 7]
SCALE_NAMES = list(SCALES)
PARENT = {"Major pentatonic": "Major", "Minor pentatonic": "Natural minor", "Blues": "Natural minor"}


def pcs(root: int, scale: str) -> set[int]:
    return {(root + x) % 12 for x in SCALES[scale]}


# =============================================================================================
# Theory
# =============================================================================================
EXPECTED_INTERVALS = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "5": (0, 7),
    "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9), "mMaj7": (0, 3, 7, 11),
    "add9": (0, 4, 7, 14), "madd9": (0, 3, 7, 14),
    "9": (0, 4, 7, 10, 14), "maj9": (0, 4, 7, 11, 14), "m9": (0, 3, 7, 10, 14),
}


def test_intervals_of_every_required_quality():
    for q, ivs in EXPECTED_INTERVALS.items():
        assert QUALITIES[q] == ivs, q


def test_every_quality_is_sane():
    assert set(SUFFIXES) == set(QUALITIES)
    for q, ivs in QUALITIES.items():
        assert ivs[0] == 0 and list(ivs) == sorted(ivs), q
        assert len({i % 12 for i in ivs}) == len(ivs), q  # no two tones share a pitch class


def test_contract_example_names():
    assert Chord(0, "maj").name() == "C"
    assert Chord(9, "min").name() == "Am"
    assert Chord(11, "dim").name() == "Bdim"
    assert Chord(7, "7").name() == "G7"
    assert Chord(5, "maj7").name() == "Fmaj7"
    assert Chord(2, "sus4").name() == "Dsus4"
    assert Chord(4, "5").name() == "E5"
    assert Chord(0, "maj", 4).name() == "C/E"
    assert Chord(9, "m7", 7).name() == "Am7/G"
    assert Chord(1, "min").name() == "C#m"
    assert Chord(10, "maj").name() == "A#"


def test_pitch_classes_root_first_unique_and_bass():
    assert Chord(0, "maj").pitch_classes() == (0, 4, 7)
    assert Chord(7, "7").pitch_classes() == (7, 11, 2, 5)
    assert Chord(0, "add9").pitch_classes() == (0, 4, 7, 2)
    assert Chord(0, "maj", 4).pitch_classes() == (0, 4, 7)       # bass already a chord tone
    assert Chord(0, "maj", 2).pitch_classes() == (0, 4, 7, 2)    # C/D: bass appended
    for q in QUALITIES:
        for r in range(12):
            p = Chord(r, q).pitch_classes()
            assert p[0] == r and len(set(p)) == len(p) == len(QUALITIES[q])


def test_chord_is_frozen_hashable_and_normalised():
    c = Chord(0, "maj")
    with pytest.raises(Exception):
        c.root = 1  # type: ignore[misc]
    assert {Chord(0, "maj"), Chord(0, "maj")} == {c}
    assert Chord(12, "maj") == c
    with pytest.raises(ValueError):
        Chord(0, "nonsense")


@pytest.mark.parametrize("root", range(12))
def test_name_parse_round_trip_all_qualities_with_and_without_bass(root):
    for q in QUALITIES:
        for bass in [None, *range(12)]:
            c = Chord(root, q, bass)
            name = c.name()
            assert parse_chord(name) == c, name
            assert parse_chord(name).name() == name


def test_names_are_unique_per_chord():
    names = {Chord(r, q).name() for r in range(12) for q in QUALITIES}
    assert len(names) == 12 * len(QUALITIES)


FLATS = {"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10, "Cb": 11, "Fb": 4}


@pytest.mark.parametrize("flat,pc", FLATS.items())
def test_flat_input_accepted_output_stays_sharp(flat, pc):
    assert parse_chord(flat) == Chord(pc, "maj")
    assert parse_chord(flat + "m7") == Chord(pc, "m7")
    assert parse_chord(flat + "m7/" + "Bb") == Chord(pc, "m7", 10)
    assert "b" not in parse_chord(flat).name()[1:]
    assert parse_chord(flat).name() == NOTE_NAMES[pc]


def test_unicode_accidentals_and_lowercase_root():
    assert parse_chord("B♭") == Chord(10, "maj")
    assert parse_chord("F♯") == Chord(6, "maj")
    assert parse_chord("am") == Chord(9, "min")
    assert parse_chord(" C maj7 ") == Chord(0, "maj7")


@pytest.mark.parametrize("text,expect", [
    ("C", Chord(0, "maj")), ("Cmaj", Chord(0, "maj")), ("CM", Chord(0, "maj")),
    ("Cmaj7", Chord(0, "maj7")), ("CM7", Chord(0, "maj7")), ("Maj7", None),
    ("Cm", Chord(0, "min")), ("Cmin", Chord(0, "min")), ("C-", Chord(0, "min")),
    ("Cdim", Chord(0, "dim")), ("C°", Chord(0, "dim")), ("Co", Chord(0, "dim")),
    ("C7", Chord(0, "7")), ("C5", Chord(0, "5")), ("Csus4", Chord(0, "sus4")),
    ("Csus", Chord(0, "sus4")), ("Csus2", Chord(0, "sus2")), ("Cadd9", Chord(0, "add9")),
    ("Cm7b5", Chord(0, "m7b5")), ("Cø", Chord(0, "m7b5")), ("Cmin7", Chord(0, "m7")),
    ("CMaj7", Chord(0, "maj7")), ("CMAJ7", Chord(0, "maj7")), ("Caug", Chord(0, "aug")),
    ("C+", Chord(0, "aug")), ("Cdim7", Chord(0, "dim7")), ("C°7", Chord(0, "dim7")),
    ("CmM7", Chord(0, "mMaj7")), ("Cm6", Chord(0, "m6")), ("C9", Chord(0, "9")),
    ("Cm9", Chord(0, "m9")), ("Cmadd9", Chord(0, "madd9")),
    ("Cmaj7/E", Chord(0, "maj7", 4)), ("Am7/G", Chord(9, "m7", 7)), ("C/E", Chord(0, "maj", 4)),
    ("Bb", Chord(10, "maj")), ("Bbm", Chord(10, "min")), ("Ebmaj7", Chord(3, "maj7")),
    ("C/Bb", Chord(0, "maj", 10)),
])
def test_parse_spellings(text, expect):
    if expect is None:
        with pytest.raises(ValueError):
            parse_chord(text)  # "Maj7" has no root
    else:
        assert parse_chord(text) == expect


def test_every_alias_parses_to_its_quality():
    for alias, q in ALIASES.items():
        assert parse_chord("D" + alias) == Chord(2, q), alias


@pytest.mark.parametrize("bad", ["", " ", "H", "C#x", "Cfoo", "C/", "C//E", "C/Efoo", "/E", "C7/", "123", "Cmaj7/9", None, 5])
def test_parse_rejects_garbage(bad):
    with pytest.raises(ValueError):
        parse_chord(bad)


# =============================================================================================
# Mapping helpers: an independent reference for diatonic chords
# =============================================================================================
TRIAD_Q = {(4, 7): "maj", (3, 7): "min", (3, 6): "dim", (4, 8): "aug"}
SEVENTH_Q = {(4, 7, 11): "maj7", (3, 7, 10): "m7", (4, 7, 10): "7", (3, 6, 10): "m7b5",
             (3, 6, 9): "dim7", (3, 7, 11): "mMaj7", (4, 8, 11): "maj7#5"}


def ref_diatonic(root: int, scale: str, sevenths: bool) -> dict[int, Chord]:
    s = [(root + x) % 12 for x in SCALES[scale]]
    out = {}
    for i, pc in enumerate(s):
        t, f, sv = ((s[(i + k) % 7] - pc) % 12 for k in (2, 4, 6))
        out[pc] = Chord(pc, SEVENTH_Q[(t, f, sv)] if sevenths else TRIAD_Q[(t, f)])
    return out


def names(cm: ChordMap, root: int, scale: str, custom=None) -> list[str]:
    return [c.name() if c else "-" for _, c in cm.table(root, scale, custom)]


def test_c_major_triads_and_sevenths():
    assert names(ChordMap("Triads"), 0, "Major") == ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]
    assert names(ChordMap("Sevenths"), 0, "Major") == ["Cmaj7", "Dm7", "Em7", "Fmaj7", "G7", "Am7", "Bm7b5"]


def test_default_preset_is_triads():
    assert ChordMap().preset == "Triads"
    assert PRESETS[0] == "Triads"
    for p in ("Triads", "Sevenths", "Sus2", "Sus4", "Power", "Add9"):
        assert p in PRESETS


def test_a_natural_minor():
    assert names(ChordMap("Triads"), 9, "Natural minor") == ["Am", "Bdim", "C", "Dm", "Em", "F", "G"]
    assert names(ChordMap("Sevenths"), 9, "Natural minor") == ["Am7", "Bm7b5", "Cmaj7", "Dm7", "Em7", "Fmaj7", "G7"]


def test_d_dorian_and_g_mixolydian():
    assert names(ChordMap("Triads"), 2, "Dorian") == ["Dm", "Em", "F", "G", "Am", "Bdim", "C"]
    assert names(ChordMap("Sevenths"), 2, "Dorian") == ["Dm7", "Em7", "Fmaj7", "G7", "Am7", "Bm7b5", "Cmaj7"]
    assert names(ChordMap("Triads"), 7, "Mixolydian") == ["G", "Am", "Bdim", "C", "Dm", "Em", "F"]
    assert names(ChordMap("Sevenths"), 7, "Mixolydian") == ["G7", "Am7", "Bm7b5", "Cmaj7", "Dm7", "Em7", "Fmaj7"]


def test_f_sharp_major_uses_sharp_names():
    assert names(ChordMap("Triads"), 6, "Major") == ["F#", "G#m", "A#m", "B", "C#", "D#m", "Fdim"]
    assert names(ChordMap("Sevenths"), 6, "Major") == ["F#maj7", "G#m7", "A#m7", "Bmaj7", "C#7", "D#m7", "Fm7b5"]


def test_e_flat_harmonic_minor():
    # Eb F Gb Ab Bb Cb D : Ebm Fdim Gb+ Abm Bb B(=Cb) Ddim   (sharp names)
    assert names(ChordMap("Triads"), 3, "Harmonic minor") == ["D#m", "Fdim", "F#aug", "G#m", "A#", "B", "Ddim"]
    assert names(ChordMap("Sevenths"), 3, "Harmonic minor") == [
        "D#mMaj7", "Fm7b5", "F#maj7#5", "G#m7", "A#7", "Bmaj7", "Ddim7"]


def test_melodic_minor_sevenths():
    # C melodic minor: Cm(maj7) Dm7 Eb+maj7 F7 G7 Am7b5 Bm7b5
    assert names(ChordMap("Sevenths"), 0, "Melodic minor") == [
        "CmMaj7", "Dm7", "D#maj7#5", "F7", "G7", "Am7b5", "Bm7b5"]


@pytest.mark.parametrize("scale", HEPTATONIC)
@pytest.mark.parametrize("root", range(12))
def test_diatonic_triads_and_sevenths_match_reference_for_every_key(scale, root):
    for preset, sev in (("Triads", False), ("Sevenths", True)):
        ref = ref_diatonic(root, scale, sev)
        cm = ChordMap(preset)
        for pc in range(12):
            got = cm.chord_for(pc, root, scale)
            if pc in ref:
                assert got == ref[pc], (scale, root, preset, pc)
            else:
                assert got is None


def test_major_triad_qualities_by_degree():
    cm = ChordMap()
    quals = [cm.chord_for(pc, 0, "Major").quality for pc in (0, 2, 4, 5, 7, 9, 11)]
    assert quals == ["maj", "min", "min", "maj", "maj", "min", "dim"]


# --- every preset x every scale -------------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("scale", SCALE_NAMES)
def test_every_preset_gives_a_sensible_chord_for_every_key_note(preset, scale):
    cm = ChordMap(preset)
    for root in range(12):
        key = pcs(root, scale)
        table = cm.table(root, scale)
        assert {pc for pc, _ in table} == key
        parent = pcs(root, PARENT.get(scale, scale)) if scale != "Whole tone" else key
        for pc in range(12):
            chord = cm.chord_for(pc, root, scale)
            if pc not in key:
                assert chord is None
                continue
            assert chord is not None, (preset, scale, root, pc)
            assert pc in chord.pitch_classes()
            assert chord.bass is None
            if scale == "Blues" and pc not in parent:
                # documented exception: the blue note is outside the parent minor scale; its chord
                # is the best triad made of blues notes that contains it
                assert set(chord.pitch_classes()) <= key
                assert chord.quality in ("min", "maj") or preset != "Triads"
                continue
            # documented rule: chord is built on the sung note and uses only parent-scale notes
            assert chord.root == pc
            assert set(chord.pitch_classes()) <= parent, (preset, scale, root, chord.name())


def test_table_is_ordered_from_the_tonic_and_matches_chord_for():
    cm = ChordMap("Triads")
    t = cm.table(2, "Dorian")
    assert [pc for pc, _ in t] == [2, 4, 5, 7, 9, 11, 0]
    for pc, c in t:
        assert c == cm.chord_for(pc, 2, "Dorian")


# --- the preset rules in detail -------------------------------------------------------------
def test_sus_and_power_and_add9_in_c_major():
    assert names(ChordMap("Sus2"), 0, "Major") == ["Csus2", "Dsus2", "Esus4", "Fsus2", "Gsus2", "Asus2", "Bdim"]
    assert names(ChordMap("Sus4"), 0, "Major") == ["Csus4", "Dsus4", "Esus4", "Fsus2", "Gsus4", "Asus4", "Bdim"]
    assert names(ChordMap("Power"), 0, "Major") == ["C5", "D5", "E5", "F5", "G5", "A5", "Bdim"]
    assert names(ChordMap("Add9"), 0, "Major") == ["Cadd9", "Dmadd9", "Em", "Fadd9", "Gadd9", "Amadd9", "Bdim"]


def test_sus_chords_fall_back_inside_the_scale_when_the_sus_note_is_missing():
    # E in C major: F is a b2 above E, so "sus2" is replaced by sus4 (E A B); F: B is a #4, so sus4 -> sus2
    assert ChordMap("Sus2").chord_for(4, 0, "Major") == Chord(4, "sus4")
    assert ChordMap("Sus4").chord_for(5, 0, "Major") == Chord(5, "sus2")
    # E phrygian tonic: sus2 impossible (b2) -> sus4
    assert ChordMap("Sus2").chord_for(4, 4, "Phrygian") == Chord(4, "sus4")
    # harmonic minor B (VI of D#): neither a major 2nd nor a perfect 4th -> power chord
    assert ChordMap("Sus2").chord_for(11, 3, "Harmonic minor") == Chord(11, "5")


def test_degrees_without_a_perfect_fifth_keep_the_diatonic_triad():
    for preset in ("Sus2", "Sus4", "Power", "Add9"):
        cm = ChordMap(preset)
        assert cm.chord_for(11, 0, "Major") == Chord(11, "dim")             # vii of major
        assert cm.chord_for(11, 11, "Locrian") == Chord(11, "dim")          # i of Locrian
        assert cm.chord_for(6, 3, "Harmonic minor") == Chord(6, "aug")      # III+ of Eb harmonic minor
    # every such chord is in the scale (the whole point of the rule)
    assert set(Chord(11, "dim").pitch_classes()) <= pcs(0, "Major")


def test_no_preset_chord_ever_has_a_b9_or_out_of_scale_ninth():
    cm = ChordMap("Add9")
    for scale in HEPTATONIC:
        for root in range(12):
            for pc, c in cm.table(root, scale):
                if c.quality in ("add9", "madd9"):
                    assert (pc + 2) % 12 in pcs(root, scale)


def test_pentatonics_use_the_parent_scale_chords():
    for preset in PRESETS:
        cm = ChordMap(preset)
        for root in range(12):
            for scale, parent in (("Major pentatonic", "Major"), ("Minor pentatonic", "Natural minor"),
                                  ("Blues", "Natural minor")):
                for pc in pcs(root, scale):
                    if scale == "Blues" and pc == (root + 6) % 12:
                        continue
                    assert cm.chord_for(pc, root, scale) == cm.chord_for(pc, root, parent)
    assert names(ChordMap(), 0, "Major pentatonic") == ["C", "Dm", "Em", "G", "Am"]
    assert names(ChordMap(), 9, "Minor pentatonic") == ["Am", "C", "Dm", "Em", "G"]


def test_blues_blue_note_gets_a_triad_from_blues_notes():
    c = ChordMap().chord_for(6, 0, "Blues")  # Gb in C blues
    assert c == Chord(3, "min")  # Ebm = Eb Gb Bb, all blues notes, contains the blue note
    assert 6 in c.pitch_classes() and set(c.pitch_classes()) <= pcs(0, "Blues")


def test_whole_tone_is_augmented_triads_everywhere():
    for root in range(12):
        for pc in pcs(root, "Whole tone"):
            for preset in PRESETS:
                c = ChordMap(preset).chord_for(pc, root, "Whole tone")
                assert c.root == pc
                assert c.quality == ("aug7" if preset == "Sevenths" else "aug")
                assert set(c.pitch_classes()) <= pcs(root, "Whole tone")


def test_chromatic_is_major_type_chords_on_every_note():
    expect = {"Triads": "maj", "Sevenths": "maj7", "Sus2": "sus2", "Sus4": "sus4", "Power": "5", "Add9": "add9"}
    for preset, q in expect.items():
        cm = ChordMap(preset)
        for pc in range(12):
            assert cm.chord_for(pc, 5, "Chromatic") == Chord(pc, q)


# --- custom scale ---------------------------------------------------------------------------
def mask(*pcs_: int) -> tuple[bool, ...]:
    return tuple(i in pcs_ for i in range(12))


def test_custom_scale_stacks_thirds_from_the_custom_notes():
    c_major = mask(0, 2, 4, 5, 7, 9, 11)
    cm = ChordMap()
    assert names(cm, 0, CUSTOM, c_major) == ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]
    assert names(ChordMap("Sevenths"), 0, CUSTOM, c_major) == ["Cmaj7", "Dm7", "Em7", "Fmaj7", "G7", "Am7", "Bm7b5"]
    # a custom copy of any scale matches the scale itself (rooted at its tonic)
    for scale in HEPTATONIC:
        for root in (0, 5, 8):
            m = tuple(bool(v) for v in pitch_class_mask(root, scale))
            for preset in ("Triads", "Sevenths"):
                a = ChordMap(preset)
                assert a.table(root, CUSTOM, m) == a.table(root, scale), (scale, root)


def test_custom_scale_partial_sets_and_fallbacks():
    cm = ChordMap()
    s = mask(0, 4, 7, 9)             # C E G A
    assert cm.chord_for(0, 0, CUSTOM, s) == Chord(0, "maj")
    assert cm.chord_for(9, 0, CUSTOM, s) == Chord(9, "min")        # A C E
    # E has no triad inside {C,E,G,A}; nearest maj/min triad containing E: C (E is its third)
    assert cm.chord_for(4, 0, CUSTOM, s) == Chord(0, "maj")
    # a single-note scale: that note's major triad
    assert cm.chord_for(0, 0, CUSTOM, mask(0)) == Chord(0, "maj")
    assert cm.chord_for(1, 0, CUSTOM, mask(0)) is None
    # sung note not in the custom set -> None
    assert cm.chord_for(2, 0, CUSTOM, s) is None


def test_custom_chords_always_contain_the_sung_note_for_random_sets():
    rng = random.Random(7)
    for _ in range(150):
        notes = [i for i in range(12) if rng.random() < rng.choice((0.2, 0.4, 0.7))] or [rng.randrange(12)]
        m = mask(*notes)
        for preset in PRESETS:
            cm = ChordMap(preset)
            for pc in range(12):
                c = cm.chord_for(pc, rng.randrange(12), CUSTOM, m)
                if pc in notes:
                    assert c is not None and pc in c.pitch_classes(), (preset, notes, pc)
                else:
                    assert c is None


def test_custom_requires_a_valid_mask():
    with pytest.raises(ValueError):
        ChordMap().chord_for(0, 0, CUSTOM, None)
    with pytest.raises(ValueError):
        ChordMap().chord_for(0, 0, "Nope")


# --- overrides ------------------------------------------------------------------------------
def test_overrides_replace_none_and_slash_chords():
    cm = ChordMap()
    cm.overrides[7] = Chord(0, "maj", 7)           # G -> C/G
    cm.overrides[2] = None                         # D -> nothing
    cm.set_override(9, parse_chord("Am7"))
    assert cm.chord_for(7, 0, "Major") == Chord(0, "maj", 7)
    assert cm.chord_for(2, 0, "Major") is None
    assert cm.chord_for(9, 0, "Major") == Chord(9, "m7")
    assert cm.chord_for(0, 0, "Major") == Chord(0, "maj")          # untouched notes still follow the preset
    t = dict(cm.table(0, "Major"))
    assert t[2] is None and t[7].name() == "C/G"
    # overrides are per absolute pitch class: they survive a key change
    assert cm.chord_for(7, 7, "Major") == Chord(0, "maj", 7)
    cm.clear_override(7)
    assert cm.chord_for(7, 0, "Major") == Chord(7, "maj")
    cm.clear_overrides()
    assert cm.overrides == {}


def test_changing_preset_keeps_overrides():
    cm = ChordMap()
    cm.overrides[0] = Chord(4, "min", 0)
    cm.preset = "Sevenths"
    assert cm.chord_for(0, 0, "Major") == Chord(4, "min", 0)
    assert cm.chord_for(7, 0, "Major") == Chord(7, "7")
    with pytest.raises(ValueError):
        cm.preset = "Bogus"
    with pytest.raises(ValueError):
        ChordMap("Bogus")


def test_to_dict_from_dict_round_trip_is_json_safe():
    cm = ChordMap("Sus4")
    cm.overrides[0] = Chord(9, "min", 0)
    cm.overrides[5] = None
    cm.overrides[11] = Chord(11, "m7b5")
    cm.overrides[1] = Chord(1, "maj7#5", 8)
    d = cm.to_dict()
    d2 = json.loads(json.dumps(d))
    assert d2 == d
    back = ChordMap.from_dict(d2)
    assert back == cm
    assert back.preset == "Sus4"
    assert back.overrides == cm.overrides
    assert ChordMap.from_dict(back.to_dict()).to_dict() == d
    for pc in range(12):
        assert back.chord_for(pc, 0, "Major") == cm.chord_for(pc, 0, "Major")


def test_every_preset_round_trips_and_empty_maps():
    for p in PRESETS:
        cm = ChordMap(p)
        assert ChordMap.from_dict(json.loads(json.dumps(cm.to_dict()))) == cm
    assert ChordMap.from_dict({}).preset == "Triads"


def test_from_dict_is_lenient_with_stale_profiles():
    cm = ChordMap.from_dict({"preset": "Gone", "overrides": {"3": "H#x", "4": "C/E", "x": "C"}})
    assert cm.preset == "Triads"
    assert cm.overrides == {4: Chord(0, "maj", 4)}


# =============================================================================================
# suggestions_for_note
# =============================================================================================
def key_pcs(root, scale, custom=None):
    return {int(i) for i in np.flatnonzero(pitch_class_mask(root, scale, custom))}


@pytest.mark.parametrize("scale", SCALE_NAMES)
def test_suggestions_contain_the_sung_note_have_no_duplicates(scale):
    for root in (0, 3, 6, 9):
        for pc in range(12):
            for n in (1, 3, 8, 30):
                out = suggestions_for_note(pc, root, scale, None, n)
                assert len(out) <= n
                assert len(set(out)) == len(out), (scale, root, pc, n)
                assert out, (scale, root, pc, n)
                for c in out:
                    assert pc in c.pitch_classes(), (scale, root, pc, c.name())
                    assert c.bass is None or c.bass == pc, (scale, root, pc, c.name())


def test_suggestions_work_for_custom_scales():
    s = mask(0, 4, 7, 9, 10)
    for pc in range(12):
        out = suggestions_for_note(pc, 0, CUSTOM, s, 12)
        assert out and len(set(out)) == len(out)
        assert all(pc in c.pitch_classes() for c in out)


def test_suggestions_sung_e_in_c_major():
    out = suggestions_for_note(4, 0, "Major", n=8)
    assert [c.name() for c in out[:3]] == ["C", "Am", "Em"]          # diatonic triads, best first
    assert out[3].name() == "Cmaj7"                                  # then diatonic sevenths
    assert len(out) == 8
    big = [c.name() for c in suggestions_for_note(4, 0, "Major", n=40)]
    assert "C/E" in big and "Am/E" in big
    assert "C/E" in [c.name() for c in out]                          # slash chord survives the default cut
    assert Chord(0, "maj", 4) == parse_chord("C/E")


def test_suggestions_group_order_diatonic_then_borrowed_then_slash():
    key = pcs(0, "Major")
    out = suggestions_for_note(4, 0, "Major", n=60)
    plain = [c for c in out if c.bass is None]
    diatonic = [c for c in plain if set(c.pitch_classes()) <= key]
    other = [c for c in plain if not set(c.pitch_classes()) <= key]
    assert diatonic and other
    assert max(out.index(c) for c in diatonic) < min(out.index(c) for c in other)
    first_slash = min(i for i, c in enumerate(out) if c.bass is not None)
    last_slash = max(i for i, c in enumerate(out) if c.bass is not None)
    assert last_slash - first_slash + 1 == sum(c.bass is not None for c in out)   # slash chords are one block
    assert out.index(Chord(9, "7")) < first_slash                                 # borrowed (V7/ii) before slash
    assert all(out.index(c) < first_slash for c in diatonic)
    assert all(c.quality in ("maj", "min", "dim") for c in plain[:3])             # triads first


def test_suggestions_borrowed_chords_for_notes_outside_the_diatonic_triads():
    # A# (Bb) is not in C major: bVII is the first suggestion, then other borrowed chords
    out = suggestions_for_note(10, 0, "Major", n=8)
    assert out[0] == Chord(10, "maj")                                # bVII
    assert Chord(5, "min") in suggestions_for_note(8, 0, "Major", n=8)   # iv has Ab
    assert Chord(2, "7") in suggestions_for_note(6, 0, "Major", n=12)    # V7/V has F#
    assert Chord(9, "maj") in suggestions_for_note(1, 0, "Major", n=12)  # V/ii has C#


def test_suggestions_for_minor_keys_start_diatonic():
    out = suggestions_for_note(4, 9, "Natural minor", n=8)           # E in A minor
    assert out[0].name() in ("Am", "C", "Em")
    assert {c.name() for c in out[:3]} == {"Am", "C", "Em"}
    out = suggestions_for_note(8, 9, "Natural minor", n=8)           # G# is the leading tone, not diatonic
    assert Chord(4, "maj") in out                                    # E major (V)


def test_suggestions_first_is_diatonic_for_every_key_note():
    for scale in HEPTATONIC + ["Major pentatonic", "Minor pentatonic", "Blues"]:
        parent = PARENT.get(scale, scale)
        for root in range(12):
            for pc in key_pcs(root, scale) & pcs(root, parent):
                out = suggestions_for_note(pc, root, scale, n=8)
                assert set(out[0].pitch_classes()) <= pcs(root, parent), (scale, root, pc, out[0].name())


def test_suggestions_n_edge_cases():
    assert suggestions_for_note(0, 0, "Major", n=0) == []
    assert len(suggestions_for_note(0, 0, "Major", n=1)) == 1
    assert suggestions_for_note(0, 0, "Major", n=1)[0] == Chord(0, "maj")
    five = suggestions_for_note(0, 0, "Major", n=5)
    assert len(five) == 5 and five[0] == Chord(0, "maj")
    a = suggestions_for_note(7, 0, "Major", n=8)
    assert a == suggestions_for_note(7, 0, "Major", n=8)             # deterministic
    assert suggestions_for_note(7 + 12, 0, "Major", n=8) == a        # pitch class is taken mod 12


# =============================================================================================
# suggest_for_melody
# =============================================================================================
def hist(**w) -> list[float]:
    h = [0.0] * 12
    for k, v in w.items():
        h[NOTE_NAMES.index(k.replace("s", "#"))] = float(v)
    return h


def test_melody_heavy_on_triad_notes_maps_to_the_tonic_family():
    h = hist(C=10, E=8, G=9, D=1, F=1, A=1, B=0)
    out = suggest_for_melody(h, 0, "Major")
    assert out[0] in (Chord(0, "maj"), Chord(9, "min"))              # C -> C (or Am)
    assert out[7] in (Chord(7, "maj"), Chord(0, "maj"))              # G -> G or C
    assert out[4] in (Chord(0, "maj"), Chord(9, "min"))              # E -> C or Am
    strong = {Chord(0, "maj"), Chord(5, "maj"), Chord(7, "maj"), Chord(9, "min")}
    for pc in (0, 4, 7):
        assert out[pc] in strong
    # a chord for every sung key note, and only for those
    assert set(out) == {0, 2, 4, 5, 7, 9}
    for pc, c in out.items():
        assert pc in c.pitch_classes()


def test_melody_returns_exactly_the_sung_key_notes():
    h = hist(C=3, D=2, E=1, F=4, G=5, A=6, B=1)
    out = suggest_for_melody(h, 0, "Major")
    assert set(out) == {0, 2, 4, 5, 7, 9, 11}
    h2 = hist(C=3, Cs=5, E=1)                                       # C# is outside the key: ignored
    assert set(suggest_for_melody(h2, 0, "Major")) == {0, 4}
    assert suggest_for_melody([0.0] * 12, 0, "Major") == {}


def test_melody_strong_notes_get_functional_chords_in_several_keys():
    rng = random.Random(3)
    functional_major = {0, 5, 7, 9}
    for root in range(12):
        # sung: tonic, mediant and dominant of the key dominate
        h = [0.0] * 12
        for iv, w in ((0, 10), (4, 7), (7, 8), (2, 2), (5, 2), (9, 2), (11, 1)):
            h[(root + iv) % 12] = w + rng.random() * 0.01
        out = suggest_for_melody(h, root, "Major")
        for iv in (0, 4, 7):
            c = out[(root + iv) % 12]
            assert (c.root - root) % 12 in functional_major, (root, iv, c.name())
        # minor key: tonic, minor third, fifth
        h = [0.0] * 12
        for iv, w in ((0, 10), (3, 7), (7, 8), (2, 2), (5, 2), (8, 2), (10, 1)):
            h[(root + iv) % 12] = w
        out = suggest_for_melody(h, root, "Natural minor")
        for iv in (0, 3, 7):
            c = out[(root + iv) % 12]
            assert (c.root - root) % 12 in {0, 5, 7, 8}, (root, iv, c.name())


def test_melody_gives_a_chord_containing_each_note_for_every_scale():
    rng = random.Random(11)
    for scale in SCALE_NAMES:
        for root in (0, 4, 10):
            key = key_pcs(root, scale)
            h = [rng.random() if rng.random() < 0.7 else 0.0 for _ in range(12)]
            out = suggest_for_melody(h, root, scale)
            assert set(out) == {pc for pc in key if h[pc] > 0}
            for pc, c in out.items():
                assert pc in c.pitch_classes() and c.bass is None
    s = mask(0, 4, 7, 9, 10)
    out = suggest_for_melody([1] * 12, 0, CUSTOM, s)
    assert set(out) == {0, 4, 7, 9, 10} and all(pc in c.pitch_classes() for pc, c in out.items())


def test_melody_is_deterministic_and_accepts_arrays():
    h = np.array([5, 0, 2, 0, 4, 3, 0, 4, 0, 2, 0, 1], dtype=float)
    a = suggest_for_melody(h, 0, "Major")
    assert a == suggest_for_melody(h.tolist(), 0, "Major")
    assert a == suggest_for_melody(tuple(h), 0, "Major")
    assert a == suggest_for_melody(h * 100, 0, "Major")              # scale invariant
    assert list(a) == sorted(a)                                      # stable key order


def test_melody_input_validation():
    with pytest.raises(ValueError):
        suggest_for_melody([1.0] * 11, 0, "Major")
    out = suggest_for_melody([float("nan"), -3, 1] + [0] * 9, 0, "Major")   # NaN/negative -> no weight
    assert set(out) == {2}


def test_melody_suggestion_applied_as_overrides():
    cm = ChordMap()
    for pc, c in suggest_for_melody(hist(C=9, E=4, G=6, A=5, F=3), 0, "Major").items():
        cm.set_override(pc, c)
    assert cm.chord_for(0, 0, "Major") is not None
    assert ChordMap.from_dict(cm.to_dict()) == cm


# =============================================================================================
# Voicing
# =============================================================================================
def check_basic(notes, chord, sung, v):
    assert notes == sorted(set(notes)), (chord.name(), v)
    assert all(isinstance(n, int) for n in notes)
    assert notes[0] >= 21 and notes[-1] <= 108, (chord.name(), sung, v, notes)
    want = set(chord.pitch_classes())
    if v.bass:
        want.add(sung % 12)
    assert {n % 12 for n in notes} == want, (chord.name(), sung, v, notes)


def test_voicing_defaults_match_the_contract():
    v = Voicing()
    assert (v.follow, v.shift, v.inversion, v.spread, v.bass) == (True, 0, 0, "close", False)
    assert Voicing(False, 1, 2, "wide", True) == Voicing(follow=False, shift=1, inversion=2, spread="wide", bass=True)
    assert Voicing.from_dict(Voicing(False, -1, 3, "open", True).to_dict()) == Voicing(False, -1, 3, "open", True)
    assert Voicing.from_dict({"spread": "bogus"}).spread == "close"


def test_voice_exhaustive_sweep_is_sorted_unique_in_range_with_right_pitch_classes():
    chords = [Chord(r, q) for q in QUALITIES for r in (0, 6, 9)]
    chords += [Chord(0, "maj", 4), Chord(9, "m7", 7), Chord(0, "maj", 2), Chord(11, "maj", 11), Chord(7, "7", 1)]
    count = 0
    for chord in chords:
        for sung in (21, 33, 60, 87, 108):
            for follow, shift, inv, spread, bass in itertools.product(
                    (True, False), range(-2, 3), range(4), SPREADS, (False, True)):
                v = Voicing(follow, shift, inv, spread, bass)
                check_basic(voice(chord, sung, v), chord, sung, v)
                count += 1
    assert count > 50000


def test_voice_every_sung_note_and_extreme_shifts_stay_in_range():
    for sung in range(21, 109):
        for chord in (Chord(0, "maj"), Chord(10, "9"), Chord(4, "5"), Chord(2, "m7b5", 8)):
            for v in (Voicing(), Voicing(bass=True, spread="wide", shift=-2),
                      Voicing(bass=True, spread="wide", shift=2, inversion=3),
                      Voicing(follow=False, shift=-9, bass=True), Voicing(follow=False, shift=9, spread="open")):
                check_basic(voice(chord, sung, v), chord, sung, v)
    # out-of-range sung notes (never produced by the engine) must still give legal notes
    for sung in (0, 12, 127):
        check_basic(voice(Chord(0, "maj"), sung, Voicing(bass=True)), Chord(0, "maj"), sung, Voicing(bass=True))


def test_extreme_sung_notes_21_and_108():
    assert voice(Chord(9, "min"), 21, Voicing()) == [21, 24, 28]          # A0 C1 E1
    low = voice(Chord(0, "maj"), 21, Voicing())
    assert low[0] >= 21 and {n % 12 for n in low} == {0, 4, 7}
    top = voice(Chord(0, "maj"), 108, Voicing())
    assert top == [96, 100, 103]                                          # C8 would not fit: moved down an octave
    assert voice(Chord(0, "maj"), 100, Voicing()) == [96, 100, 103]
    top = voice(Chord(11, "maj"), 108, Voicing(bass=True))
    assert top[-1] <= 108 and top[0] % 12 == 0


def test_close_root_position_follow_false_sits_in_octave_3():
    for root in range(12):
        for q in QUALITIES:
            n = voice(Chord(root, q), 70, Voicing(follow=False))
            assert n[0] == 48 + root and 48 <= n[0] <= 59
            assert n == sorted(48 + root + i for i in QUALITIES[q])
    assert voice(Chord(0, "maj"), 70, Voicing(follow=False)) == [48, 52, 55]


def test_shift_moves_by_octaves_when_not_following():
    base = voice(Chord(7, "7"), 60, Voicing(follow=False))
    for s in (-2, -1, 1, 2):
        assert voice(Chord(7, "7"), 60, Voicing(follow=False, shift=s)) == [n + 12 * s for n in base]
    # the sung note does not matter when not following
    assert voice(Chord(7, "7"), 100, Voicing(follow=False)) == base


def test_follow_true_root_sits_at_or_just_below_the_sung_note():
    # (above ~MIDI 85 a chord that would pass 108 is moved down an octave, tested separately)
    for sung in range(40, 85):
        for root in range(12):
            for q in ("maj", "min", "dim", "7", "maj7", "5", "add9", "9"):
                n = voice(Chord(root, q), sung, Voicing(follow=True))
                assert n[0] % 12 == root
                assert sung - 11 <= n[0] <= sung, (sung, root, q, n)
                assert n[-1] - sung <= 19


def test_follow_true_shift_is_an_extra_octave_offset():
    for sung in (50, 62, 77):
        base = voice(Chord(0, "maj"), sung, Voicing())
        for s in (-2, -1, 1, 2):
            assert voice(Chord(0, "maj"), sung, Voicing(shift=s)) == [n + 12 * s for n in base]


def test_follow_keeps_chord_within_about_an_octave_of_the_sung_note():
    for sung in range(45, 85):
        for q in ("maj", "min", "7", "maj7"):
            for root in range(12):
                for inv in range(4):
                    n = voice(Chord(root, q), sung, Voicing(inversion=inv))
                    assert n[0] <= sung and n[0] >= sung - 11
                    assert n[-1] <= sung + 24
                    assert min(abs(x - sung) for x in n) <= 11     # chord straddles/touches the melody note
        for spread in ("open", "wide"):
            n = voice(Chord(0, "maj"), sung, Voicing(spread=spread))
            assert sung - 23 <= n[0] and n[-1] <= sung + 19


def test_follow_chord_surrounds_a_chord_tone_melody_note():
    # sung G4 over C: chord is C4 E4 G4 so the melody note is a member of the chord
    assert voice(Chord(0, "maj"), 67, Voicing()) == [60, 64, 67]
    assert voice(Chord(0, "maj"), 64, Voicing()) == [60, 64, 67]
    assert voice(Chord(9, "min"), 72, Voicing()) == [69, 72, 76]
    # a high melody note does not drag the chord an octave above it
    assert max(voice(Chord(5, "maj"), 60, Voicing())) <= 60 + 12


def test_inversions_put_the_right_chord_tone_lowest():
    for q, ivs in QUALITIES.items():
        n_tones = len(ivs)
        for root in (0, 5, 10):
            chord = Chord(root, q)
            pcs_ = chord.pitch_classes()
            for inv in range(4):
                expect_pc = pcs_[inv % n_tones]
                for spread in ("close", "wide"):
                    for follow in (False, True):
                        notes = voice(chord, 66, Voicing(follow=follow, inversion=inv, spread=spread))
                        assert notes[0] % 12 == expect_pc, (q, root, inv, spread, follow, notes)


def test_inversion_wraps_for_triads_and_power_chords():
    for follow in (True, False):
        c = Chord(0, "maj")
        assert voice(c, 64, Voicing(follow=follow, inversion=3)) == voice(c, 64, Voicing(follow=follow, inversion=0))
        p = Chord(7, "5")
        assert voice(p, 64, Voicing(follow=follow, inversion=2)) == voice(p, 64, Voicing(follow=follow, inversion=0))
        assert voice(p, 64, Voicing(follow=follow, inversion=3)) == voice(p, 64, Voicing(follow=follow, inversion=1))
    assert voice(Chord(0, "maj"), 0, Voicing(follow=False, inversion=1)) == [52, 55, 60]
    assert voice(Chord(0, "maj"), 0, Voicing(follow=False, inversion=2)) == [55, 60, 64]
    assert voice(Chord(0, "7"), 0, Voicing(follow=False, inversion=3)) == [58, 60, 64, 67]
    # out-of-contract inversion values are clamped, not an error
    assert voice(Chord(0, "7"), 0, Voicing(follow=False, inversion=9)) == [58, 60, 64, 67]
    assert voice(Chord(0, "7"), 0, Voicing(follow=False, inversion=-4)) == [48, 52, 55, 58]


def test_inversion_spans_stay_close():
    for q in ("maj", "7", "maj7", "m7b5"):
        for inv in range(4):
            n = voice(Chord(0, q), 0, Voicing(follow=False, inversion=inv))
            assert n[-1] - n[0] < 12


def test_open_voicing_is_drop_two_of_the_close_voicing():
    close = voice(Chord(0, "maj7"), 0, Voicing(follow=False))
    assert close == [48, 52, 55, 59]
    assert voice(Chord(0, "maj7"), 0, Voicing(follow=False, spread="open")) == [43, 48, 52, 59]
    assert voice(Chord(0, "maj"), 0, Voicing(follow=False, spread="open")) == [40, 48, 55]
    # drop-2 = the second highest close note an octave lower; everything else identical
    for q in QUALITIES:
        for inv in range(4):
            cl = voice(Chord(2, q), 0, Voicing(follow=False, inversion=inv))
            op = voice(Chord(2, q), 0, Voicing(follow=False, inversion=inv, spread="open"))
            expect = sorted(cl[:-2] + [cl[-2] - 12] + cl[-1:])
            assert op == expect, (q, inv)


def test_wide_voicing_has_the_root_an_octave_below_the_rest():
    assert voice(Chord(0, "maj"), 0, Voicing(follow=False, spread="wide")) == [36, 52, 55]
    assert voice(Chord(0, "maj7"), 0, Voicing(follow=False, spread="wide")) == [36, 52, 55, 59]
    close = voice(Chord(4, "min"), 0, Voicing(follow=False))
    wide = voice(Chord(4, "min"), 0, Voicing(follow=False, spread="wide"))
    assert wide[0] == close[0] - 12 and wide[1:] == close[1:]
    # on a follow=True chord the "root at/just below the sung note" becomes a root an octave lower
    assert voice(Chord(0, "maj"), 64, Voicing(spread="wide")) == [48, 64, 67]


def test_open_and_wide_are_wider_than_close():
    for q in ("maj", "min", "7", "maj7"):
        c = voice(Chord(0, q), 60, Voicing())
        assert voice(Chord(0, q), 60, Voicing(spread="open"))[-1] - voice(Chord(0, q), 60, Voicing(spread="open"))[0] > c[-1] - c[0]
        w = voice(Chord(0, q), 60, Voicing(spread="wide"))
        assert w[-1] - w[0] > c[-1] - c[0]


def test_bass_note_is_the_sung_note_below_the_chord():
    for chord in (Chord(0, "maj"), Chord(9, "min"), Chord(7, "7"), Chord(2, "maj7"), Chord(5, "5")):
        for sung in range(48, 100):
            for spread in SPREADS:
                for inv in range(4):
                    for follow in (True, False):
                        v = Voicing(follow=follow, inversion=inv, spread=spread, bass=True)
                        n = voice(chord, sung, v)
                        assert n[0] % 12 == sung % 12
                        assert n[1] - n[0] >= 3, (chord.name(), sung, v, n)
                        rest = voice(chord, sung, Voicing(follow=follow, inversion=inv, spread=spread))
                        assert n[1:] == rest or n[1:] == [x + 12 for x in rest] or n[1:] == [x - 12 for x in rest]
    # worked examples: sung E4 over C, close root position
    assert voice(Chord(0, "maj"), 64, Voicing(bass=True)) == [52, 60, 64, 67]
    assert voice(Chord(0, "maj"), 64, Voicing(bass=True, follow=False)) == [40, 48, 52, 55]


def test_bass_is_one_or_two_octaves_below_the_sung_note_when_following():
    for sung in range(55, 100):
        for chord in (Chord(0, "maj"), Chord(4, "min"), Chord(7, "7")):
            n = voice(chord, sung, Voicing(bass=True))
            b = n[0]
            assert (sung - b) in (12, 24), (sung, chord.name(), n)


def test_bass_never_collides_with_the_chord_when_the_sung_note_is_a_chord_tone():
    n = voice(Chord(0, "maj"), 60, Voicing(bass=True))      # sung C over C: C2? C3 below C4 chord
    assert n == [48, 60, 64, 67]
    n = voice(Chord(0, "maj"), 21, Voicing(bass=True))      # keyboard bottom: whole chord lifts to make room
    assert n == [21, 24, 28, 31]


def test_slash_chord_bass_is_the_lowest_note():
    for follow in (True, False):
        for spread in SPREADS:
            for inv in range(4):
                n = voice(Chord(0, "maj", 4), 64, Voicing(follow=follow, spread=spread, inversion=inv))
                assert n[0] % 12 == 4 and {x % 12 for x in n} == {0, 4, 7}
                n = voice(Chord(9, "m7", 7), 64, Voicing(follow=follow, spread=spread, inversion=inv))
                assert n[0] % 12 == 7
    assert voice(Chord(0, "maj", 4), 60, Voicing()) == [52, 60, 64, 67]
    n = voice(Chord(0, "maj", 2), 60, Voicing())            # C/D: the bass is not a chord tone
    assert n[0] % 12 == 2 and {x % 12 for x in n} == {0, 2, 4, 7}
    n = voice(Chord(0, "maj", 4), 64, Voicing(bass=True))   # slash bass plus sung bass
    assert n[0] % 12 == 4 and n[1] - n[0] >= 1 and {x % 12 for x in n} == {0, 4, 7}


def test_voice_is_deterministic_and_does_not_mutate_the_voicing():
    v = Voicing(True, 1, 2, "open", True)
    snap = v.to_dict()
    a = voice(Chord(3, "m9"), 71, v)
    assert a == voice(Chord(3, "m9"), 71, v) and v.to_dict() == snap


def test_unknown_spread_raises():
    with pytest.raises(ValueError):
        voice(Chord(0, "maj"), 60, Voicing(spread="huge"))


# =============================================================================================
# Integration: map -> voicing for a whole key
# =============================================================================================
def test_every_mapped_chord_voices_cleanly_in_every_key():
    for scale in SCALE_NAMES:
        for preset in PRESETS:
            cm = ChordMap(preset)
            for root in (0, 5, 11):
                for pc, chord in cm.table(root, scale):
                    sung = 48 + (pc - 48) % 12 + 12 * (pc % 3)
                    for v in (Voicing(), Voicing(follow=False, spread="open", bass=True, inversion=1)):
                        check_basic(voice(chord, sung, v), chord, sung, v)
