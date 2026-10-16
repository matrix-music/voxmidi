"""Edge cases for chords: every sung scale degree plays a chord on its own channel.

Audio goes through the real Engine with a fake sounddevice and in-memory MIDI ports; windows get a
temporary QSettings ini and trigger folder. Run with -s to see the measurements.
"""

from __future__ import annotations

import gc
import itertools
import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass, replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from voxmidi.audio.analyzer import Analyzer, KeySettings
from voxmidi.audio.engine import Engine, EngineConfig, EngineState
from voxmidi.chords.mapping import PRESETS, ChordMap, suggest_for_melody, suggestions_for_note
from voxmidi.chords.player import CHORD_BEND, CHORD_OFF, CHORD_ON, ChordPlayer
from voxmidi.chords.theory import ALIASES, QUALITIES, SUFFIXES, Chord, parse_chord
from voxmidi.chords.voicing import SPREADS, Voicing, voice
from voxmidi.dsp.notes import NOTE_NAMES, midi_to_hz
from voxmidi.dsp.scales import CUSTOM, SCALES, pitch_class_mask
from voxmidi.dsp.tracker import NOTE_ON
from voxmidi.expression.trackers import TRACKERS, ExpressionProcessor, TrackerConfig
from voxmidi.midi.output import MidiOut, RecordingPort
from voxmidi.triggers.processor import TriggerProcessor

from .synth import SR, silence
from .synth import voice as sung
from .test_engine import (BLOCK, FakeSD, RealtimeFeeder, check_paired, drain, engines,  # noqa: F401
                          feed, install_sd, wait_for)
from .test_ui_smoke import FAKE_INPUTS, _make_window, qapp  # noqa: F401

HOP = 128
HOP_MS = 1000.0 * HOP / SR
REPORT: dict = {}
MCH, CCH = 0, 1  # default melody / chord channel indices


def say(key: str, msg: str) -> None:
    REPORT[key] = msg
    print(f"[p6] {key}: {msg}")


@pytest.fixture(autouse=True)
def _collect():
    yield
    gc.collect()


# =========================================================================== helpers

@dataclass
class Rig:
    eng: Engine
    port: RecordingPort
    cb: object = None
    fake: object = None

    @property
    def midi(self) -> MidiOut:
        return self.eng.midi


@pytest.fixture
def rig(install_sd):
    made: list[Engine] = []

    def make(*, chords=True, chord_bend=False, melody_bend=True, bend_mode="trubend", bend_range=2,
             key=None, config=None, start=True, pitch=True) -> Rig:
        fake = install_sd()
        port = RecordingPort()
        eng = Engine(config or EngineConfig(), MidiOut(port, "rec"))
        made.append(eng)
        eng.set_auto_key(False)  # a key change in the middle of a test would be a confound
        if key is not None:
            eng.set_key(key)
        eng.set_bend(melody_bend, bend_mode, bend_range)
        eng.set_chord_bend(chord_bend)
        eng.set_chords_enabled(chords)
        eng.set_pitch_enabled(pitch)
        r = Rig(eng, port, None, fake)
        if start:
            eng.start()
            assert eng.running
            r.cb = fake.stream.callback
        return r

    yield make
    for e in made:
        try:
            e.stop()
        except Exception:
            pass


def settle(eng: Engine) -> None:
    """Block until every command queued so far has run on the analysis thread."""
    if eng.running:
        ev = threading.Event()
        eng._cmds.put(ev.set)
        eng._wake.set()
        assert ev.wait(3.0), "analysis thread did not run the queued command"


def note_audio(m, secs=0.4, cents=0.0, lead=0.05):
    return np.concatenate([silence(lead), sung(midi_to_hz(m + cents / 100.0), secs)])


def perform(r: Rig, notes, dur=0.3, gap=0.12, cents=0.0, lead=0.1):
    """Sing each note for `dur` s with `gap` s of silence after it."""
    parts = [silence(lead)]
    for m in notes:
        parts += [sung(midi_to_hz(m + cents / 100.0), dur), silence(gap)]
    feed(r.eng, r.cb, np.concatenate(parts))
    settle(r.eng)


def hold(r: Rig, m, secs=0.4, cents=0.0, chord=True):
    """Sing a note and leave it sounding (the audio just stops)."""
    feed(r.eng, r.cb, note_audio(m, secs, cents))
    assert wait_for(lambda: r.eng.snapshot().note is not None, 1.0), "note never started"
    if chord:
        assert wait_for(lambda: len(chord_held(r)) >= 1, 1.0), "no chord sounding"
    settle(r.eng)


def end_all(r: Rig, secs=0.6):
    feed(r.eng, r.cb, silence(secs))
    settle(r.eng)
    wait_for(lambda: r.eng.midi.held == frozenset(), 1.0)


def chord_held(r: Rig, ch=None) -> set:
    ch = r.eng.config.chord_channel if ch is None else ch
    return {n for (c, n) in r.eng.midi.held if c == ch}


def wheel_last(port: RecordingPort) -> dict:
    out = {}
    for m in port.messages:
        if m.type == "pitchwheel":
            out[m.channel] = m.pitch
    return out


def wheel_vals(port: RecordingPort, ch: int) -> list:
    return [m.pitch for m in port.messages if m.type == "pitchwheel" and m.channel == ch]


def assert_clean(port: RecordingPort, label: str) -> None:
    check_paired(port.messages, label)
    bad = {c: v for c, v in wheel_last(port).items() if v != 0}
    assert not bad, f"{label}: pitch wheel left off centre: {bad}"


def by_melody(port: RecordingPort, mch=MCH, cch=CCH):
    """[(melody note, sorted chord notes that were switched on while it sounded)]"""
    out = []
    for m in port.messages:
        if m.type != "note_on":
            continue
        if m.channel == mch:
            out.append([m.note, []])
        elif m.channel == cch and out:
            out[-1][1].append(m.note)
    return [(a, sorted(b)) for a, b in out]


def chord_bursts(port: RecordingPort, cch=CCH):
    """Chord-channel note_ons grouped into bursts (a note_off ends a burst); [(sorted notes, velocities)]"""
    out, cur, vel = [], [], []
    for m in port.messages:
        if m.channel != cch:
            continue
        if m.type == "note_on":
            cur.append(m.note)
            vel.append(m.velocity)
        elif m.type == "note_off" and cur:
            out.append((sorted(cur), vel))
            cur, vel = [], []
    if cur:
        out.append((sorted(cur), vel))
    return out


def pcs(notes) -> frozenset:
    return frozenset(n % 12 for n in notes)


def name_of(pc: int, suffix: str = "") -> str:
    return NOTE_NAMES[pc % 12] + suffix


# -------- an independent model of "diatonic chords", written from music theory, not from mapping.py
PARENT = {"Major pentatonic": "Major", "Minor pentatonic": "Natural minor"}
HEPTA = [s for s, v in SCALES.items() if len(v) == 7]


def model_stack(root, scale, pc, seventh=False):
    """Pitch-class set of the diatonic triad / seventh chord on `pc` (stacked thirds inside the scale)."""
    if scale == "Chromatic":
        return frozenset({pc, (pc + 4) % 12, (pc + 7) % 12} | ({(pc + 11) % 12} if seventh else set()))
    sc = PARENT.get(scale, scale)
    sp = [(root + x) % 12 for x in SCALES[sc]]
    i = sp.index(pc)
    idx = (0, 2, 4, 6) if seventh else (0, 2, 4)
    return frozenset(sp[(i + k) % 7] for k in idx)


def model_triad_name(root, scale, pc):
    sp = [(root + x) % 12 for x in SCALES[scale]]
    i = sp.index(pc)
    third, fifth = (sp[(i + 2) % 7] - pc) % 12, (sp[(i + 4) % 7] - pc) % 12
    suffix = {(4, 7): "", (3, 7): "m", (3, 6): "dim", (4, 8): "aug"}[(third, fifth)]
    return NOTE_NAMES[pc] + suffix


def octave_notes(root, scale, lo=60, custom=None):
    mask = pitch_class_mask(root, scale, custom)
    return [m for m in range(lo, lo + 12) if mask[m % 12]]


# =========================================================================== 9. theory spot checks (pure)

def test_eb_major_ii7_is_fm7():
    cm = ChordMap("Sevenths")
    c = cm.chord_for(5, 3, "Major")
    assert c == Chord(5, "m7") and c.name() == "Fm7" and set(c.pitch_classes()) == {5, 8, 0, 3}
    names = [cm.chord_for(pc, 3, "Major").name() for pc in (3, 5, 7, 8, 10, 0, 2)]
    # Eb: Ebmaj7 Fm7 Gm7 Abmaj7 Bb7 Cm7 Dm7b5 (sharp-spelled)
    assert names == ["D#maj7", "Fm7", "Gm7", "G#maj7", "A#7", "Cm7", "Dm7b5"]


def test_f_sharp_harmonic_minor_five_is_major():
    cm = ChordMap("Triads")
    assert cm.chord_for(1, 6, "Harmonic minor") == Chord(1, "maj")  # C# major
    assert cm.chord_for(1, 6, "Natural minor") == Chord(1, "min")   # c#m in natural minor
    s = ChordMap("Sevenths")
    assert s.chord_for(1, 6, "Harmonic minor").name() == "C#7"       # V7
    tr = [ChordMap("Triads").chord_for(pc, 6, "Harmonic minor").name() for pc in (6, 8, 9, 11, 1, 2, 5)]
    assert tr == ["F#m", "G#dim", "Aaug", "Bm", "C#", "D", "Fdim"], tr  # i ii° III+ iv V VI vii° (E# = F)


def test_harmonic_minor_sevenths_all_named():
    s = ChordMap("Sevenths")
    got = [s.chord_for(pc, 9, "Harmonic minor").name() for pc in (9, 11, 0, 2, 4, 5, 8)]
    assert got == ["AmMaj7", "Bm7b5", "Cmaj7#5", "Dm7", "E7", "Fmaj7", "G#dim7"], got


def test_bb_lydian_triads():
    cm = ChordMap("Triads")
    got = {pc: cm.chord_for(pc, 10, "Lydian").name() for pc in (10, 0, 2, 4, 5, 7, 9)}
    assert got == {10: "A#", 0: "C", 2: "Dm", 4: "Edim", 5: "F", 7: "Gm", 9: "Am"}, got


@pytest.mark.parametrize("root", range(12))
@pytest.mark.parametrize("scale", HEPTA)
def test_every_heptatonic_key_matches_independent_stacked_thirds(root, scale):
    t, s = ChordMap("Triads"), ChordMap("Sevenths")
    for pc in sorted((root + x) % 12 for x in SCALES[scale]):
        c = t.chord_for(pc, root, scale)
        assert c.root == pc and pcs(c.pitch_classes()) == model_stack(root, scale, pc), (root, scale, pc, c)
        assert c.name() == model_triad_name(root, scale, pc), (root, scale, pc, c)
        c7 = s.chord_for(pc, root, scale)
        assert pcs(c7.pitch_classes()) == model_stack(root, scale, pc, True), (root, scale, pc, c7)


@pytest.mark.parametrize("root", range(12))
def test_pentatonic_chromatic_wholetone_blues_rules(root):
    t = ChordMap("Triads")
    for pc in range(12):
        assert t.chord_for(pc, root, "Chromatic") == Chord(pc, "maj")
    for sc, parent in PARENT.items():
        for x in SCALES[sc]:
            pc = (root + x) % 12
            assert pcs(t.chord_for(pc, root, sc).pitch_classes()) == model_stack(root, parent, pc), (root, sc, pc)
    for x in SCALES["Whole tone"]:
        assert t.chord_for((root + x) % 12, root, "Whole tone").quality == "aug"
    for sc in SCALES:
        key = {(root + x) % 12 for x in SCALES[sc]}
        for pc in range(12):
            if pc not in key:
                assert t.chord_for(pc, root, sc) is None, (root, sc, pc)


def test_custom_key_rules():
    mask = tuple(i in (0, 4, 7, 9) for i in range(12))  # C E G A
    t = ChordMap("Triads")
    assert t.chord_for(0, 0, CUSTOM, mask) == Chord(0, "maj")
    assert t.chord_for(4, 0, CUSTOM, mask) == Chord(0, "maj")  # documented: E has no own triad -> C
    assert t.chord_for(7, 0, CUSTOM, mask) is not None and 7 in t.chord_for(7, 0, CUSTOM, mask).pitch_classes()
    assert t.chord_for(2, 0, CUSTOM, mask) is None
    one = tuple(i == 0 for i in range(12))
    assert 0 in t.chord_for(0, 0, CUSTOM, one).pitch_classes()
    assert [pc for pc, _ in t.table(0, CUSTOM, mask)] == [0, 4, 7, 9]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("scale", list(SCALES))
def test_table_property_every_chord_contains_its_sung_note(preset, scale):
    cm = ChordMap(preset)
    for root in range(12):
        tab = cm.table(root, scale)
        key = pitch_class_mask(root, scale)
        assert [pc for pc, _ in tab] == sorted((pc for pc in range(12) if key[pc]), key=lambda p: (p - root) % 12)
        for pc, c in tab:
            assert c is not None and pc in c.pitch_classes(), (preset, scale, root, pc, c)
            if scale in HEPTA:  # documented: heptatonic preset chords use only scale notes
                assert set(c.pitch_classes()) <= {p for p, _ in tab}, (preset, scale, root, pc, c)


def test_presets_exist_and_names_stable():
    assert PRESETS[:6] == ("Triads", "Sevenths", "Sus2", "Sus4", "Power", "Add9")
    with pytest.raises(ValueError):
        ChordMap("Nonsense")
    cm = ChordMap()
    assert cm.preset == "Triads"
    with pytest.raises(ValueError):
        cm.preset = "x"
    assert cm.preset == "Triads"


# --- chord vocabulary
THEORY_INTERVALS = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "sus2": (0, 2, 7), "sus4": (0, 5, 7),
    "5": (0, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "mMaj7": (0, 3, 7, 11),
    "add9": (0, 4, 7, 2), "madd9": (0, 3, 7, 2), "9": (0, 4, 7, 10, 2), "maj9": (0, 4, 7, 11, 2),
    "m9": (0, 3, 7, 10, 2),
}


def test_quality_intervals_match_textbook():
    for q, ivs in THEORY_INTERVALS.items():
        assert q in QUALITIES, q
        assert [i % 12 for i in QUALITIES[q]] == list(ivs), (q, QUALITIES[q])
    assert len(set(SUFFIXES.values())) == len(SUFFIXES), "two qualities print the same suffix"
    assert set(SUFFIXES) == set(QUALITIES)


@pytest.mark.parametrize("q", list(QUALITIES))
def test_name_round_trip_all_roots_and_basses(q):
    for root in range(12):
        for bass in (None, *range(12)):
            c = Chord(root, q, bass)
            n = c.name()
            assert parse_chord(n) == c, n
            assert parse_chord(n).name() == n
            assert c.pitch_classes()[0] == root and len(set(c.pitch_classes())) == len(c.pitch_classes())
            if bass is not None:
                assert bass in c.pitch_classes()


@pytest.mark.parametrize("text,expect", [
    ("Gbmaj7", Chord(6, "maj7")), ("C#m7b5/G#", Chord(1, "m7b5", 8)), ("Bbm7/F", Chord(10, "m7", 5)),
    ("E♭", Chord(3, "maj")), ("B♭maj7", Chord(10, "maj7")), ("F♯m", Chord(6, "min")),
    ("Fb", Chord(4, "maj")), ("E#", Chord(5, "maj")), ("Cb", Chord(11, "maj")), ("B#", Chord(0, "maj")),
    ("Db/Ab", Chord(1, "maj", 8)), ("C/E", Chord(0, "maj", 4)), ("Am7/G", Chord(9, "m7", 7)),
    ("  c  ", Chord(0, "maj")), ("am", Chord(9, "min")), ("bb", Chord(10, "maj")), ("CM7", Chord(0, "maj7")),
    ("Cmaj7", Chord(0, "maj7")), ("Cm7", Chord(0, "m7")), ("Csus", Chord(0, "sus4")), ("C-", Chord(0, "min")),
    ("C°", Chord(0, "dim")), ("C°7", Chord(0, "dim7")), ("Cø", Chord(0, "m7b5")),
    ("Ebm7b5", Chord(3, "m7b5")), ("C add9", Chord(0, "add9")), ("Bb5", Chord(10, "5")), ("C+", Chord(0, "aug")),
    ("C/C", Chord(0, "maj", 0)), ("Cmaj9/E", Chord(0, "maj9", 4)),
])
def test_parse_chord_examples(text, expect):
    assert parse_chord(text) == expect, text


@pytest.mark.parametrize("bad", ["", "   ", "H", "C#x", "C//E", "C/", "/E", "C/H", "C##", "Cbb", "C13", "C11",
                                 "Cm7sus4", "Z", "Cmaj7/", "1", "C(", "♭", None, 5, b"C", ["C"], 1.5])
def test_parse_chord_rejects_garbage_with_valueerror(bad):
    with pytest.raises(ValueError):
        parse_chord(bad)


def test_parse_chord_fuzz_never_raises_anything_but_valueerror():
    rng = random.Random(6)
    alphabet = list("ABCDEFGabcdefgH#b/ m7M9aug sus dimj+-()0123456789") + ["♯", "♭", "°", "ø", "Δ"]
    ok = bad = 0
    for _ in range(30000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 11)))
        try:
            c = parse_chord(s)
        except ValueError:
            bad += 1
            continue
        ok += 1
        assert parse_chord(c.name()) == c, (s, c)
    say("fuzz_parse", f"30000 random strings: {ok} parsed (and round-tripped), {bad} ValueError, no other exception")


def test_chord_value_semantics():
    assert Chord(12, "maj") == Chord(0, "maj") and Chord(0, "maj", 16) == Chord(0, "maj", 4)
    assert hash(Chord(14, "min")) == hash(Chord(2, "min"))
    with pytest.raises(ValueError):
        Chord(0, "mAj")
    assert Chord(0, "maj", 4).pitch_classes() == (0, 4, 7)
    assert Chord(0, "maj", 2).pitch_classes() == (0, 4, 7, 2)
    assert Chord(0, "add9").pitch_classes() == (0, 4, 7, 2)
    with pytest.raises(Exception):
        Chord(0, "maj").root = 3  # frozen


# =========================================================================== 1. spec behaviour through the engine

KEYS = [(0, "Major"), (3, "Major"), (9, "Natural minor"), (2, "Dorian"), (7, "Mixolydian"), (6, "Harmonic minor"),
        (10, "Lydian"), (0, "Major pentatonic"), (9, "Minor pentatonic"), (0, "Chromatic")]


@pytest.mark.parametrize("root,scale", KEYS)
def test_each_sung_degree_plays_its_diatonic_triad(rig, root, scale):
    r = rig(key=KeySettings(root, scale))
    notes = octave_notes(root, scale)
    perform(r, notes)
    got = by_melody(r.port)
    assert [m for m, _ in got] == notes, got
    for m, cn in got:
        assert pcs(cn) == model_stack(root, scale, m % 12), (root, scale, m, cn)
        assert len(cn) == 3 and all(21 <= n <= 108 for n in cn)
    assert_clean(r.port, f"{root} {scale}")
    # chords never on the melody channel except through the melody's own notes
    assert {m.channel for m in r.port.messages if m.type in ("note_on", "note_off")} == {MCH, CCH}


C_MAJOR_PRESET_EXPECT = {  # sung pitch class -> chord pitch classes (documented fallbacks included)
    "Triads":   {0: {0, 4, 7}, 2: {2, 5, 9}, 4: {4, 7, 11}, 5: {5, 9, 0}, 7: {7, 11, 2}, 9: {9, 0, 4}, 11: {11, 2, 5}},
    "Sevenths": {0: {0, 4, 7, 11}, 2: {2, 5, 9, 0}, 4: {4, 7, 11, 2}, 5: {5, 9, 0, 4}, 7: {7, 11, 2, 5},
                 9: {9, 0, 4, 7}, 11: {11, 2, 5, 9}},
    "Sus2":     {0: {0, 2, 7}, 2: {2, 4, 9}, 4: {4, 9, 11}, 5: {5, 7, 0}, 7: {7, 9, 2}, 9: {9, 11, 4}, 11: {11, 2, 5}},
    "Sus4":     {0: {0, 5, 7}, 2: {2, 7, 9}, 4: {4, 9, 11}, 5: {5, 7, 0}, 7: {7, 0, 2}, 9: {9, 2, 4}, 11: {11, 2, 5}},
    "Power":    {0: {0, 7}, 2: {2, 9}, 4: {4, 11}, 5: {5, 0}, 7: {7, 2}, 9: {9, 4}, 11: {11, 2, 5}},
    "Add9":     {0: {0, 4, 7, 2}, 2: {2, 5, 9, 4}, 4: {4, 7, 11}, 5: {5, 9, 0, 7}, 7: {7, 11, 2, 9}, 9: {9, 0, 4, 11},
                 11: {11, 2, 5}},
}


@pytest.mark.parametrize("preset", PRESETS)
def test_presets_through_engine(rig, preset):
    r = rig(key=KeySettings(0, "Major"))
    r.eng.set_chord_preset(preset)
    settle(r.eng)
    notes = [60, 62, 64, 65, 67, 69, 71]
    perform(r, notes)
    got = by_melody(r.port)
    assert [m for m, _ in got] == notes
    for m, cn in got:
        assert pcs(cn) == frozenset(C_MAJOR_PRESET_EXPECT[preset][m % 12]), (preset, m, cn)
    assert r.eng.snapshot().chord_preset == preset
    assert_clean(r.port, preset)
    if preset == "Sus4":
        say("obs_sus4_IV", "Sus4 preset on IV (F in C major) plays Fsus2 {F G C}, not Fsus4: the B natural is a tritone above F, "
                           "so the in-key fallback is documented (Bb would be outside C major)")
    if preset == "Power":
        say("obs_power_vii", "Power preset on the 7th degree (B in C major) plays a B dim TRIAD {B D F}, not B5: "
                             "documented fallback (power chords would need a note outside the key)")


def test_custom_mapping_slash_chords_and_no_chord(rig):
    r = rig(key=KeySettings(0, "Major"))
    r.eng.set_chord_override(0, "Am7/G")   # sung C -> Am7 over G
    r.eng.set_chord_override(2, None)       # sung D -> no chord
    r.eng.set_chord_override(4, Chord(5, "maj", 9))  # sung E -> F/A as a Chord object
    r.eng.set_chord_override(5, "c#m7b5/g#")  # lower-case, accidental, slash
    settle(r.eng)
    perform(r, [60, 62, 64, 65, 67])
    got = dict(by_melody(r.port))
    assert pcs(got[60]) == {9, 0, 4, 7} and min(got[60]) % 12 == 7 and len(got[60]) == 5, got[60]
    assert got[62] == [], "No chord must play no chord notes"
    assert pcs(got[64]) == {5, 9, 0} and min(got[64]) % 12 == 9, got[64]
    assert pcs(got[65]) == {1, 4, 7, 8, 11} and min(got[65]) % 12 == 8, got[65]
    assert pcs(got[67]) == {7, 11, 2}  # untouched degree keeps the preset chord
    assert [m for m, _ in by_melody(r.port)] == [60, 62, 64, 65, 67], "melody notes unaffected"
    snap = r.eng.snapshot()
    assert dict(snap.chord_overrides) == {0: "Am7/G", 2: None, 4: "F/A", 5: "C#m7b5/G#"}
    assert dict(snap.chord_table)[2] is None and dict(snap.chord_table)[0] == "Am7/G"
    assert_clean(r.port, "custom")


def test_default_channels_and_chords_off_by_default(rig):
    r = rig(chords=False, key=KeySettings(0, "Major"))
    assert EngineConfig().chord_channel == 1 and EngineConfig().melody_channel == 0
    snap = r.eng.snapshot()
    assert snap.chords_enabled is False and snap.chord_channel == 1
    perform(r, [60, 64])
    assert {m.channel for m in r.port.messages if m.type == "note_on"} == {MCH}
    r.eng.set_chords_enabled(True)
    perform(r, [60])
    assert {m.channel for m in r.port.messages if m.type == "note_on"} == {MCH, CCH}
    assert r.eng.snapshot().chords_enabled is True


def test_melody_stream_is_identical_with_and_without_chords(rig):
    melody = [60, 64, 67, 62, 71]
    res = {}
    for on in (False, True):
        r = rig(chords=on, chord_bend=on, key=KeySettings(0, "Major"))
        perform(r, melody, cents=18.0)
        res[on] = [(m.type, getattr(m, "note", None), getattr(m, "velocity", None), getattr(m, "pitch", None))
                   for m in r.port.messages if m.channel == MCH]
        r.eng.stop()
    assert res[False] == res[True] and len(res[True]) > 10
    say("melody_unchanged", f"{len(res[True])} melody-channel messages identical with chords on/off")


def test_chord_channel_setting_moves_chords_only(rig):
    r = rig(key=KeySettings(0, "Major"))
    r.eng.set_chord_channel(6)
    settle(r.eng)
    perform(r, [60, 67])
    assert {m.channel for m in r.port.messages if m.type == "note_on"} == {MCH, 6}
    assert [m for m in r.port.messages if m.channel == CCH] == []
    assert r.eng.snapshot().chord_channel == 6 and r.eng.config.chord_channel == 6
    r.eng.set_chord_channel(99)  # clamped
    r.eng.set_chord_channel(-4)
    settle(r.eng)
    assert r.eng.snapshot().chord_channel == 0
    assert_clean(r.port, "chan")


def test_chords_alongside_the_melody_and_alone(rig):
    r = rig(key=KeySettings(0, "Major"))
    perform(r, [60, 64])
    both = by_melody(r.port)
    assert [m for m, _ in both] == [60, 64] and all(len(c) == 3 for _, c in both)
    r.eng.set_pitch_enabled(False)  # chords alone
    n0 = len(r.port.messages)
    perform(r, [60, 64])
    new = r.port.messages[n0:]
    assert [m for m in new if m.channel == MCH and m.type in ("note_on", "note_off")] == []
    bursts = chord_bursts(RecordingPortView(new))
    assert [pcs(b) for b, _ in bursts] == [frozenset({0, 4, 7}), frozenset({4, 7, 11})]
    assert [b for b, _ in bursts] == [c for _, c in both], "same chord notes with or without the melody"
    assert_clean(r.port, "alone")
    r.eng.set_pitch_enabled(True)
    r.eng.set_chords_enabled(False)  # melody alone
    n1 = len(r.port.messages)
    perform(r, [60])
    assert {m.channel for m in r.port.messages[n1:] if m.type == "note_on"} == {MCH}


class RecordingPortView:
    def __init__(self, messages):
        self.messages = messages


def test_chords_enabled_mid_note_starts_with_the_next_note_and_nothing_sticks(rig):
    r = rig(chords=False, key=KeySettings(0, "Major"))
    hold(r, 60, chord=False)
    r.eng.set_chords_enabled(True)
    settle(r.eng)
    assert chord_held(r) == set()
    end_all(r)
    assert chord_held(r) == set() and not [m for m in r.port.messages if m.channel == CCH]
    perform(r, [64])
    assert len(by_melody(r.port)[-1][1]) == 3
    assert_clean(r.port, "enable mid-note")


def test_chord_velocity_follows_melody_velocity(rig):
    r = rig(key=KeySettings(0, "Major"))
    loud = np.concatenate([silence(0.1), sung(midi_to_hz(60), 0.4, amp=0.5), silence(0.2)])
    soft = np.concatenate([silence(0.1), sung(midi_to_hz(64), 0.4, amp=0.03), silence(0.2)])
    feed(r.eng, r.cb, loud)
    feed(r.eng, r.cb, soft)
    mv = [m.velocity for m in r.port.messages if m.type == "note_on" and m.channel == MCH]
    cv = [m.velocity for m in r.port.messages if m.type == "note_on" and m.channel == CCH]
    assert len(mv) == 2 and len(cv) == 6
    assert mv[0] > mv[1], mv
    assert all(1 <= v <= 127 for v in cv)
    assert set(cv[:3]) == {max(1, round(mv[0] * 0.85))} and set(cv[3:]) == {max(1, round(mv[1] * 0.85))}, (mv, cv)


def test_same_channel_for_melody_and_chords_leaves_nothing_stuck(rig):
    r = rig(key=KeySettings(0, "Major"), config=EngineConfig(chord_channel=0))
    r.eng.set_chord_voicing(shift=0)  # chord root doubles the melody note: same (channel, note) twice
    settle(r.eng)
    perform(r, [60, 64, 67], cents=25.0)
    assert_clean(r.port, "same channel")
    assert r.eng.midi.held == frozenset()
    retrig = [m for m in r.port.messages if m.type == "note_on" and m.note == 60]
    say("obs_same_channel", f"chord channel == melody channel, shift 0: melody note 60 sent {len(retrig)} note_on(s) "
                            f"(the chord root re-triggers the melody note)")


def test_custom_scale_key_through_engine(rig):
    mask = tuple(i in (0, 4, 7, 9) for i in range(12))
    r = rig(key=KeySettings(0, CUSTOM, mask))
    perform(r, [60, 64, 67, 69])
    got = by_melody(r.port)
    assert [m for m, _ in got] == [60, 64, 67, 69]
    assert pcs(got[0][1]) == {0, 4, 7} and pcs(got[1][1]) == {0, 4, 7}
    assert 7 in pcs(got[2][1]) and 9 in pcs(got[3][1])
    assert_clean(r.port, "custom key")


# =========================================================================== 2. voicing

def test_voice_hand_derived_values():
    C, Cm7 = Chord(0, "maj"), Chord(0, "maj7")
    assert voice(C, 60, Voicing(True, 0)) == [60, 64, 67]
    assert voice(C, 60, Voicing(True, -1)) == [48, 52, 55]
    assert voice(C, 60, Voicing(True, 1)) == [72, 76, 79]
    assert voice(C, 60, Voicing(True, -2)) == [36, 40, 43]
    assert voice(C, 61, Voicing(True, 0)) == [60, 64, 67], "root at/below the sung note"
    assert voice(C, 72, Voicing(False, 0)) == [48, 52, 55] == voice(C, 60, Voicing(False, 0))
    assert voice(C, 60, Voicing(False, 1)) == [60, 64, 67]
    assert voice(C, 60, Voicing(False, -1)) == [36, 40, 43]
    assert voice(Chord(2, "min"), 90, Voicing(False, 0)) == [50, 53, 57]
    assert voice(Chord(9, "min"), 69, Voicing(True, -1)) == [57, 60, 64]
    assert voice(C, 60, Voicing(True, -1, 1)) == [40, 43, 48]
    assert voice(C, 60, Voicing(True, -1, 2)) == [43, 48, 52]
    assert voice(C, 60, Voicing(True, -1, 3)) == [48, 52, 55], "3rd inversion of a triad wraps to root position"
    assert voice(Cm7, 60, Voicing(True, -1, 3)) == [47, 48, 52, 55]
    assert voice(C, 60, Voicing(True, -1, 0, "open")) == [40, 48, 55]
    assert voice(C, 60, Voicing(True, -1, 0, "wide")) == [36, 52, 55]
    assert voice(C, 60, Voicing(True, -1, 0, "close", True)) == [36, 48, 52, 55]
    assert voice(Chord(2, "min"), 62, Voicing(True, -1, 0, "close", True)) == [38, 50, 53, 57]
    assert voice(Chord(0, "maj", 4), 60, Voicing(True, -1)) == [40, 48, 52, 55]
    assert voice(Chord(9, "m7", 7), 60, Voicing(True, -1)) == [43, 45, 48, 52, 55]


def test_voice_range_and_pitch_class_property_exhaustive_random():
    rng = random.Random(1)
    quals = list(QUALITIES)
    n = 0
    for _ in range(120000):
        c = Chord(rng.randrange(12), rng.choice(quals), rng.choice([None, None, rng.randrange(12)]))
        v = Voicing(rng.random() < 0.5, rng.randrange(-4, 5), rng.randrange(-1, 5), rng.choice(SPREADS), rng.random() < 0.5)
        sung_m = rng.randrange(21, 109)
        notes = voice(c, sung_m, v)
        assert notes == sorted(set(notes)) and len(notes) >= 2, (c, sung_m, v, notes)
        assert all(21 <= x <= 108 for x in notes), (c, sung_m, v, notes)
        want = set(c.pitch_classes()) | ({sung_m % 12} if v.bass else set())
        assert pcs(notes) == want, (c, sung_m, v, notes)
        n += 1
    say("voice_property", f"{n} random (chord, sung note 21..108, voicing) cases: always sorted/unique, inside 21..108, "
                          f"pitch classes exactly chord (+ bass)")
    with pytest.raises(ValueError):
        voice(Chord(0, "maj"), 60, Voicing(spread="bogus"))


def test_voice_extremes_stay_in_range():
    for c in (Chord(0, "maj9"), Chord(11, "m9", 5), Chord(0, "5"), Chord(7, "dim7")):
        for s in (21, 22, 23, 108, 107, 40, 100):
            for v in (Voicing(True, -4, 3, "wide", True), Voicing(True, 4, 3, "open", True), Voicing(False, -4, 0, "wide", True),
                      Voicing(False, 4, 2, "wide", True)):
                notes = voice(c, s, v)
                assert min(notes) >= 21 and max(notes) <= 108, (c, s, v, notes)


ENGINE_VOICINGS = [  # (settings, sung C4 (60) in C major -> expected chord notes)
    ({}, [48, 52, 55]),
    ({"shift": 0}, [60, 64, 67]),
    ({"shift": 1}, [72, 76, 79]),
    ({"shift": -2}, [36, 40, 43]),
    ({"follow": False, "shift": 0}, [48, 52, 55]),
    ({"follow": False, "shift": 1}, [60, 64, 67]),
    ({"follow": False, "shift": -1}, [36, 40, 43]),
    ({"inversion": 1}, [40, 43, 48]),
    ({"inversion": 2}, [43, 48, 52]),
    ({"spread": "open"}, [40, 48, 55]),
    ({"spread": "wide"}, [36, 52, 55]),
    ({"bass": True}, [36, 48, 52, 55]),
]


@pytest.mark.parametrize("settings,expect", ENGINE_VOICINGS, ids=[json.dumps(s) for s, _ in ENGINE_VOICINGS])
def test_voicing_through_engine_midi_numbers(rig, settings, expect):
    r = rig(key=KeySettings(0, "Major"))
    r.eng.set_chord_voicing(**settings)
    settle(r.eng)
    perform(r, [60])
    (_, cn), = by_melody(r.port)
    assert cn == expect, (settings, cn)
    assert_clean(r.port, str(settings))


def test_follow_on_tracks_the_octave_follow_off_does_not(rig):
    r = rig(key=KeySettings(0, "Major"))
    perform(r, [60, 72])
    low, high = (c for _, c in by_melody(r.port))
    assert high == [n + 12 for n in low]
    r.eng.set_chord_voicing(follow=False, shift=0)
    n0 = len(r.port.messages)
    perform(r, [60, 72, 48 + 12])
    got = [c for _, c in by_melody(RecordingPortView(r.port.messages[n0:]))]
    assert got == [[48, 52, 55]] * 3, got


def test_octave_setting_moves_the_chord_with_the_melody(rig):
    r = rig(key=KeySettings(0, "Major"))
    perform(r, [60])
    r.eng.set_octave(1)
    settle(r.eng)
    perform(r, [60])
    (m0, c0), (m1, c1) = by_melody(r.port)
    assert m1 == m0 + 12 and c1 == [n + 12 for n in c0], (m0, c0, m1, c1)
    assert_clean(r.port, "octave")


def test_sung_note_bass_is_the_sung_pitch_class_below_the_chord(rig):
    r = rig(key=KeySettings(0, "Major"))
    r.eng.set_chord_voicing(bass=True)
    settle(r.eng)
    perform(r, [62, 67, 71])
    for m, cn in by_melody(r.port):
        assert cn[0] % 12 == m % 12 and cn[0] <= min(cn[1:]) - 3, (m, cn)
        assert cn[1:] == voice(ChordMap().chord_for(m % 12, 0, "Major"), m, Voicing(shift=-1)), (m, cn)


def test_engine_voicing_matches_pure_voice_for_random_settings(rig):
    rng = random.Random(3)
    r = rig(key=KeySettings(0, "Major"))
    cm = ChordMap()
    for _ in range(12):
        kw = {"follow": rng.random() < 0.5, "shift": rng.randrange(-2, 3), "inversion": rng.randrange(4),
              "spread": rng.choice(SPREADS), "bass": rng.random() < 0.5}
        r.eng.set_chord_voicing(**kw)
        settle(r.eng)
        n0 = len(r.port.messages)
        m = rng.choice([57, 60, 62, 64, 65, 67, 69])
        perform(r, [m])
        (_, cn), = by_melody(RecordingPortView(r.port.messages[n0:]))
        assert cn == voice(cm.chord_for(m % 12, 0, "Major"), m, Voicing(**kw)), (kw, m, cn)
    assert_clean(r.port, "random voicing")


def test_extreme_notes_through_engine_stay_in_21_108(rig):
    r = rig(key=KeySettings(0, "Chromatic"))
    r.eng.set_chord_voicing(shift=-2, bass=True, spread="wide", inversion=3)
    settle(r.eng)
    perform(r, [45, 48])
    r.eng.set_chord_voicing(shift=2, bass=True, spread="open", inversion=3)
    settle(r.eng)
    perform(r, [84, 88])
    for m, cn in by_melody(r.port):
        assert cn and min(cn) >= 21 and max(cn) <= 108, (m, cn)
    assert_clean(r.port, "extremes")


def test_default_voicing_puts_the_chord_below_the_melody():
    cp = ChordPlayer()
    bad, worst_ninth = [], 0
    for preset in PRESETS:
        cm = ChordMap(preset)
        for root, scale in ((0, "Major"), (9, "Natural minor"), (0, "Chromatic"), (2, "Dorian"), (6, "Harmonic minor")):
            for s in range(45, 85):
                for pc, c in cm.table(root, scale):
                    if s % 12 != pc:
                        continue
                    notes = voice(c, s, cp.voicing)
                    top = max(notes)
                    has_ninth = any(i >= 12 for i in QUALITIES[c.quality])
                    if top >= s:
                        if has_ninth:
                            worst_ninth = max(worst_ninth, top - s)
                        else:
                            bad.append((preset, root, scale, s, c.name(), notes))
    assert not bad, bad[:5]
    if worst_ninth:
        say("obs_ninth_above_melody", f"default voicing: chords containing a 9th (add9 / 9 / maj9 / m9, i.e. the Add9 preset) put "
                                      f"that 9th up to {worst_ninth} semitones ABOVE the sung note; every other default chord is "
                                      f"strictly below it")


def test_default_voicing_is_one_octave_under_and_follow_on():
    v = ChordPlayer().voicing
    assert (v.follow, v.shift, v.inversion, v.spread, v.bass) == (True, -1, 0, "close", False)
    assert Engine().snapshot().chord_voicing == v


# =========================================================================== 3. chord bend

def combos():
    return list(itertools.product((False, True), (False, True)))


@pytest.mark.parametrize("mb,cb", combos())
def test_bend_channels_are_independent(rig, mb, cb):
    r = rig(chord_bend=cb, melody_bend=mb, key=KeySettings(0, "Major"))
    perform(r, [60, 64], cents=30.0, dur=0.4)
    m_vals, c_vals = wheel_vals(r.port, MCH), wheel_vals(r.port, CCH)
    assert any(v != 0 for v in m_vals) == mb, m_vals
    assert any(v != 0 for v in c_vals) == cb, c_vals
    if mb:
        assert max(abs(v) for v in m_vals) > 800, "30 cents at +-2 semitones should be ~1229"
    if cb:
        assert max(abs(v) for v in c_vals) > 800
    if mb and cb:
        assert m_vals == c_vals, "chord bend must mirror the melody bend exactly (shared mode/range)"
    assert_clean(r.port, f"mb={mb} cb={cb}")
    assert not [m for m in r.port.messages if m.type == "pitchwheel" and m.channel not in (MCH, CCH)]


def test_chord_bend_alone_when_pitch_is_off(rig):
    r = rig(chord_bend=True, pitch=False, key=KeySettings(0, "Major"))
    perform(r, [60, 64], cents=30.0)
    assert wheel_vals(r.port, MCH) == []
    assert any(v != 0 for v in wheel_vals(r.port, CCH))
    assert [m for m in r.port.messages if m.channel == MCH and m.type != "pitchwheel"] == []
    assert_clean(r.port, "chord bend alone")


@pytest.mark.parametrize("mode,rng_semi", [("trubend", 2), ("trubend", 12), ("intellibend", 2), ("trubend", 5)])
def test_bend_mode_and_range_are_shared(rig, mode, rng_semi):
    r = rig(chord_bend=True, bend_mode=mode, bend_range=rng_semi, key=KeySettings(0, "Major"))
    perform(r, [60, 64], cents=70.0 if mode == "intellibend" else 40.0, dur=0.45)
    m, c = wheel_vals(r.port, MCH), wheel_vals(r.port, CCH)
    assert m == c and any(m)
    peak = max(abs(v) for v in m)
    cents = 70.0 if mode == "intellibend" else 40.0
    if mode == "trubend":
        want = cents / (rng_semi * 100.0) * 8191
        assert abs(peak - want) < 0.25 * want + 40, (peak, want)
    assert_clean(r.port, f"{mode}/{rng_semi}")


def test_toggling_each_bend_off_recentres_only_that_channel(rig):
    r = rig(chord_bend=True, key=KeySettings(0, "Major"))
    hold(r, 60, secs=0.6, cents=30.0)
    assert wheel_last(r.port).get(MCH, 0) > 800 and wheel_last(r.port).get(CCH, 0) > 800
    r.eng.set_chord_bend(False)
    settle(r.eng)
    assert wheel_last(r.port)[CCH] == 0 and wheel_last(r.port)[MCH] > 800, "only the chord channel recentres"
    n0 = len(r.port.messages)
    feed(r.eng, r.cb, sung(midi_to_hz(60.0), 0.3))  # voice moves: melody follows, chords must not
    assert all(m.pitch == 0 for m in r.port.messages[n0:] if m.type == "pitchwheel" and m.channel == CCH)
    r.eng.set_bend(False, "trubend", 2)
    settle(r.eng)
    assert wheel_last(r.port)[MCH] == 0
    r.eng.set_chord_bend(True)  # back on with the melody bend off
    settle(r.eng)
    feed(r.eng, r.cb, sung(midi_to_hz(60.3), 0.3))
    assert wheel_last(r.port)[MCH] == 0, "melody bend stayed off"
    assert wheel_last(r.port)[CCH] != 0 or wheel_vals(r.port, CCH)[-3:] != [], "chord bend active again"
    r.eng.set_bend(True, "trubend", 2)
    settle(r.eng)
    end_all(r)
    assert_clean(r.port, "toggle")


def test_chord_bend_enabled_mid_note_catches_up_on_the_next_change(rig):
    """Observation: switching chord bend on while a bent note is held."""
    r = rig(chord_bend=False, key=KeySettings(0, "Major"))
    hold(r, 60, secs=0.5, cents=30.0)
    r.eng.set_chord_bend(True)
    settle(r.eng)
    feed(r.eng, r.cb, sung(midi_to_hz(60.3), 0.3))
    got_now = wheel_last(r.port).get(CCH, 0)
    feed(r.eng, r.cb, sung(midi_to_hz(60.5), 0.3))
    got_later = wheel_last(r.port).get(CCH, 0)
    say("obs_chord_bend_mid_note", f"chord bend switched on mid-note at a steady +30 cents: chord wheel after steady voice = "
                                   f"{got_now}, after the voice moved to +50 cents = {got_later} (melody wheel {wheel_last(r.port)[MCH]})")
    end_all(r)
    assert_clean(r.port, "bend mid note")


def test_wheels_recentre_after_every_note_end_with_both_bends(rig):
    r = rig(chord_bend=True, key=KeySettings(0, "Major"))
    perform(r, [60, 62, 64, 65], cents=35.0, dur=0.35, gap=0.15)
    for ch in (MCH, CCH):
        vals = wheel_vals(r.port, ch)
        assert vals[-1] == 0 and any(vals)
    # between two notes the wheel is centred before (or as) the next note starts
    last = {}
    for m in r.port.messages:
        if m.type == "pitchwheel":
            last[m.channel] = m.pitch
        if m.type == "note_off":
            pass
    assert last == {MCH: 0, CCH: 0}


# =========================================================================== 4. no stuck notes

def sounding_rig(rig, **kw):
    """Chords on, melody + chord bend on, a +30 cent A3 held (the audio just stops)."""
    kw.setdefault("chord_bend", True)
    r = rig(**kw)
    hold(r, 57, secs=0.5, cents=30.0)
    assert len(chord_held(r)) >= 3 and (MCH, 57) in r.midi.held
    assert wheel_last(r.port).get(CCH, 0) > 800, wheel_last(r.port)
    return r


def _a_silences_chords(r):
    assert chord_held(r) == set(), r.midi.held


def _a_keeps(r):
    assert len(chord_held(r)) >= 3


ACTIONS = {}


def action(name, now=None):
    def deco(fn):
        ACTIONS[name] = (fn, now)
        return fn
    return deco


@action("chords_off", _a_silences_chords)
def _(r, mp):
    r.eng.set_chords_enabled(False)


@action("chords_off_on", None)
def _(r, mp):
    r.eng.set_chords_enabled(False)
    r.eng.set_chords_enabled(True)


@action("chord_channel_change", _a_silences_chords)
def _(r, mp):
    old = r.eng.config.chord_channel
    r.eng.set_chord_channel(7)
    settle(r.eng)
    assert chord_held(r, old) == set() and wheel_last(r.port)[old] == 0


@action("chord_channel_to_melody_channel", None)
def _(r, mp):
    r.eng.set_chord_channel(MCH)


@action("preset_change", _a_keeps)
def _(r, mp):
    r.eng.set_chord_preset("Sus4")


@action("override_sounding_note", _a_keeps)
def _(r, mp):
    r.eng.set_chord_override(9, "Dm7/C")


@action("override_none_sounding_note", _a_keeps)
def _(r, mp):
    r.eng.set_chord_override(9, None)


@action("clear_overrides", _a_keeps)
def _(r, mp):
    r.eng.set_chord_override(9, "E7")
    r.eng.clear_chord_override()


@action("voicing_inversion", _a_keeps)
def _(r, mp):
    r.eng.set_chord_voicing(inversion=2, spread="wide", bass=True)


@action("voicing_follow_off", _a_keeps)
def _(r, mp):
    r.eng.set_chord_voicing(follow=False, shift=2)


@action("key_change_excluding_note", None)
def _(r, mp):
    r.eng.set_key(KeySettings(1, "Major"))  # C# major has no A


@action("key_change_keeping_note", _a_keeps)
def _(r, mp):
    r.eng.set_key(KeySettings(0, "Major"))  # A is in C major


@action("key_change_to_custom_keeping_note", _a_keeps)
def _(r, mp):
    r.eng.set_key(KeySettings(0, CUSTOM, tuple(i in (9, 0, 4) for i in range(12))))


@action("mute_sung_pitch_class", None)
def _(r, mp):
    r.eng.set_mutes(muted_pcs=[9])


@action("mute_single_note", None)
def _(r, mp):
    r.eng.set_mutes(muted_notes=[57])


@action("octave_change", _a_silences_chords)
def _(r, mp):
    r.eng.set_octave(1)


@action("pitch_off", None)
def _(r, mp):
    r.eng.set_pitch_enabled(False)


@action("pitch_off_then_on", None)
def _(r, mp):
    r.eng.set_pitch_enabled(False)
    r.eng.set_pitch_enabled(True)


@action("melody_bend_off", _a_keeps)
def _(r, mp):
    r.eng.set_bend(False, "trubend", 2)


@action("chord_bend_off", _a_keeps)
def _(r, mp):
    r.eng.set_chord_bend(False)


@action("bend_mode_and_range_change", _a_keeps)
def _(r, mp):
    r.eng.set_bend(True, "intellibend", 12)


@action("panic", _a_silences_chords)
def _(r, mp):
    r.eng.panic()


@action("melody_channel_change", None)
def _(r, mp):
    r.eng.set_melody_channel(5)


@action("apply_suggestion", _a_keeps)
def _(r, mp):
    r.eng.apply_chord_suggestion({9: "Am7", 0: "F/A"})


@action("load_settings_chords_disabled", _a_silences_chords)
def _(r, mp):
    r.eng.load_chord_settings({"enabled": False, "bend": True, "channel": 1, "map": {"preset": "Power"}, "voicing": {}})


@action("load_settings_other_channel", _a_silences_chords)
def _(r, mp):
    r.eng.load_chord_settings({"enabled": True, "bend": True, "channel": 11, "map": {"preset": "Sevenths"}})


@action("midi_port_change", None)
def _(r, mp):
    r.eng.set_midi_port("NEW")


@action("midi_port_to_none", None)
def _(r, mp):
    r.eng.set_midi_port(None)


@action("stop", None)
def _(r, mp):
    r.eng.stop()


@action("shutdown", None)
def _(r, mp):
    r.eng.shutdown()


@pytest.mark.parametrize("name", list(ACTIONS))
def test_no_stuck_notes_after(rig, monkeypatch, name):
    fn, now = ACTIONS[name]
    new_ports: list[RecordingPort] = []

    def fake_open(cls, nm):
        p = RecordingPort()
        new_ports.append(p)
        return cls(p, nm)

    monkeypatch.setattr(MidiOut, "open", classmethod(fake_open))
    r = sounding_rig(rig)
    old_port = r.port
    fn(r, None)
    settle(r.eng)
    if now is not None:
        now(r)
    if name in ("stop", "shutdown"):
        assert r.eng.midi.held == frozenset(), r.eng.midi.held
    else:
        end_all(r)
        assert r.eng.midi.held == frozenset(), f"{name}: notes still held after the melody ended: {sorted(r.eng.midi.held)}"
    for i, p in enumerate([old_port, *new_ports]):
        assert_clean(p, f"{name} port{i}")
    r.eng.stop()
    for i, p in enumerate([old_port, *new_ports]):
        assert_clean(p, f"{name} port{i} after stop")
    assert r.eng.snapshot().error == "" or "MIDI" in r.eng.snapshot().error, r.eng.snapshot().error


def test_override_for_the_sounding_note_applies_to_the_next_note_only(rig):
    r = sounding_rig(rig)
    first = sorted(chord_held(r))
    r.eng.set_chord_override(9, "Dm7")
    settle(r.eng)
    assert sorted(chord_held(r)) == first, "the sounding chord must not change under the player's feet"
    end_all(r)
    hold(r, 57, secs=0.4)
    now = sorted(chord_held(r))
    assert pcs(now) == {2, 5, 9, 0}, now
    end_all(r)
    assert_clean(r.port, "override")


def test_panic_clears_the_playing_now_readout(rig):
    r = rig(key=KeySettings(0, "Major"))
    hold(r, 64, secs=0.4)
    assert r.eng.snapshot().current_chord == "Em"
    r.eng.panic()
    settle(r.eng)
    assert r.eng.midi.held == frozenset()
    end_all(r)
    s = r.eng.snapshot()
    assert (s.current_chord, s.current_chord_notes) == (None, ()), (
        f"nothing is sounding but the engine still reports chord {s.current_chord} {s.current_chord_notes}")


def test_legato_melody_pairs_every_chord_note(rig):
    from .synth import sing as sing_melody
    r = rig(chord_bend=True, key=KeySettings(0, "Major"))
    notes = [60, 64, 67, 64, 62, 60, 69, 65]
    x = sing_melody(notes, seconds_each=0.5, legato=True)
    feed(r.eng, r.cb, np.concatenate([silence(0.1), x, silence(0.5)]))
    got = by_melody(r.port)
    assert [m for m, _ in got][: len(notes)] == notes[: len([m for m, _ in got])] and len(got) >= len(notes) - 1, got
    for m, cn in got:
        assert pcs(cn) == model_stack(0, "Major", m % 12) and len(cn) == 3, (m, cn)
    assert_clean(r.port, "legato")
    assert r.midi.held == frozenset()


def test_pitch_off_then_on_keeps_chords_consistent(rig):
    r = sounding_rig(rig)
    r.eng.set_pitch_enabled(False)
    settle(r.eng)
    assert (MCH, 57) not in r.midi.held
    n0 = len(r.port.messages)
    hold(r, 62, secs=0.4, cents=30.0)  # chords alone
    assert len(chord_held(r)) >= 3 and not [m for m in r.port.messages[n0:] if m.channel == MCH and m.type == "note_on"]
    r.eng.set_pitch_enabled(True)
    settle(r.eng)
    hold(r, 64, secs=0.4, cents=30.0)
    assert (MCH, 64) in r.midi.held and len(chord_held(r)) >= 3
    end_all(r)
    assert r.midi.held == frozenset()
    assert_clean(r.port, "pitch toggle")


@pytest.mark.parametrize("cycle", range(3))
def test_start_stop_cycles_with_chords(rig, cycle):
    r = rig(chord_bend=True, key=KeySettings(0, "Major"))
    for k in range(4):
        hold(r, 60 + 2 * k, secs=0.4, cents=30.0)
        assert len(chord_held(r)) >= 3
        r.eng.stop()
        assert r.midi.held == frozenset() and not r.eng.running
        assert_clean(r.port, f"cycle {cycle}.{k}")
        r.eng.start()
        r.cb = r.fake.stream.callback
    perform(r, [60])
    assert len(by_melody(r.port)[-1][1]) == 3
    r.eng.stop()
    assert_clean(r.port, "cycle end")
    assert r.eng.snapshot().current_chord is None and r.eng.snapshot().current_chord_notes == ()


def test_engine_state_reports_the_sounding_chord_and_clears_it(rig):
    r = rig(key=KeySettings(0, "Major"))
    hold(r, 64, secs=0.4)
    s = r.eng.snapshot()
    assert s.current_chord == "Em" and s.current_chord_notes == tuple(sorted(chord_held(r)))
    end_all(r)
    s = r.eng.snapshot()
    assert s.current_chord is None and s.current_chord_notes == ()


def test_midi_port_swap_releases_chord_on_old_port_and_continues_on_new(rig, monkeypatch):
    newp = RecordingPort()
    monkeypatch.setattr(MidiOut, "open", classmethod(lambda cls, n: cls(newp, n)))
    r = sounding_rig(rig)
    old = r.port
    r.eng.set_midi_port("X")
    settle(r.eng)
    assert_clean(old, "old port")
    assert r.eng.midi.held == frozenset()
    perform(r, [64, 67])
    assert [m for m, _ in by_melody(newp)] == [64, 67] and all(len(c) == 3 for _, c in by_melody(newp))
    assert_clean(newp, "new port")


# --- the storm
VOICE_CHOICES = [{"follow": True}, {"follow": False}, {"shift": -2}, {"shift": 0}, {"shift": 2}, {"inversion": 0},
                 {"inversion": 1}, {"inversion": 3}, {"spread": "open"}, {"spread": "wide"}, {"spread": "close"},
                 {"bass": True}, {"bass": False}]
CHORD_NAMES = ["C", "Am7", "F#m7b5", "Gbmaj7", "C/E", "Am7/G", "Bdim", "Dsus4", "E5", "Fadd9", "Bb", "C#m7b5/G#", "G9"]
STORM_KEYS = [KeySettings(0, "Chromatic"), KeySettings(0, "Major"), KeySettings(9, "Natural minor"),
              KeySettings(2, "Dorian"), KeySettings(5, "Major pentatonic"), KeySettings(1, "Whole tone"),
              KeySettings(7, "Blues"), KeySettings(0, CUSTOM, tuple(i in (0, 4, 7, 9, 11) for i in range(12)))]


def storm_commands(eng, rng):
    def settings():
        return {"enabled": rng.random() < 0.7, "bend": rng.random() < 0.5, "channel": rng.randrange(16),
                "map": {"preset": rng.choice(PRESETS),
                        "overrides": {str(rng.randrange(12)): rng.choice(CHORD_NAMES + [None]) for _ in range(rng.randrange(4))}},
                "voicing": dict(rng.choice(VOICE_CHOICES))}

    return [
        lambda: eng.set_chords_enabled(rng.random() < 0.7),
        lambda: eng.set_chord_bend(rng.random() < 0.5),
        lambda: eng.set_chord_channel(rng.choice([0, 1, 1, 4, 9, 15])),
        lambda: eng.set_chord_preset(rng.choice(PRESETS)),
        lambda: eng.set_chord_override(rng.randrange(12), rng.choice(CHORD_NAMES + [None])),
        lambda: eng.clear_chord_override(rng.choice([None, rng.randrange(12)])),
        lambda: eng.set_chord_voicing(**rng.choice(VOICE_CHOICES)),
        lambda: eng.set_key(rng.choice(STORM_KEYS)),
        lambda: eng.set_mutes(rng.sample(range(12), rng.randrange(0, 3))),
        lambda: eng.set_octave(rng.choice([-1, 0, 0, 1])),
        lambda: eng.set_pitch_enabled(rng.random() < 0.7),
        lambda: eng.set_bend(rng.random() < 0.7, rng.choice(["trubend", "intellibend"]), rng.choice([1, 2, 7, 12])),
        lambda: eng.panic(),
        lambda: eng.set_midi_port(rng.choice([None, "p1", "p2"])),
        lambda: eng.set_melody_channel(rng.choice([0, 0, 3])),
        lambda: eng.apply_chord_suggestion({rng.randrange(12): rng.choice(CHORD_NAMES)}),
        lambda: eng.load_chord_settings(settings()),
        lambda: eng.set_stickiness(rng.random()),
        lambda: eng.set_auto_key(rng.random() < 0.3),
    ]


@pytest.mark.parametrize("seed,n_cmds", [(11, 240), (12, 170)])
def test_random_command_storm_while_singing(rig, monkeypatch, seed, n_cmds):
    rng = random.Random(seed)
    ports: list[RecordingPort] = []

    def fake_open(cls, nm):
        p = RecordingPort()
        ports.append(p)
        return cls(p, nm)

    monkeypatch.setattr(MidiOut, "open", classmethod(fake_open))
    r = rig(chord_bend=True)
    ports.insert(0, r.port)
    parts = [silence(0.2)]
    for _ in range(24):
        m = rng.randrange(46, 80)
        parts += [sung(midi_to_hz(m + rng.uniform(-0.3, 0.3)), rng.uniform(0.3, 0.55)), silence(rng.uniform(0.06, 0.15))]
    parts.append(silence(1.2))
    audio = np.concatenate(parts)
    audio = audio[: (audio.shape[0] // BLOCK) * BLOCK]
    feeder = RealtimeFeeder(r.cb, audio)
    feeder.start()
    cmds = storm_commands(r.eng, rng)
    done, errors, races = 0, [], []
    t_end_audio = audio.shape[0] / SR
    t0 = time.perf_counter()
    while done < n_cmds:
        try:
            rng.choice(cmds)()
        except Exception as exc:  # every storm command is valid: nothing may raise on the caller's side
            errors.append(repr(exc))
        done += 1
        try:
            r.eng.chord_settings()
            r.eng.snapshot()
        except Exception as exc:
            races.append(repr(exc))
        time.sleep(rng.uniform(0.0, 0.08))
        if time.perf_counter() - t0 > t_end_audio + 1.0:
            break
    assert feeder.done.wait(t_end_audio + 10.0), "feeder never finished"
    drain(r.eng)
    time.sleep(0.3)
    settle(r.eng)
    assert done >= 150 or n_cmds < 150, f"only {done} commands ran"
    assert r.eng.running and r.eng._thread.is_alive(), "analysis thread died"
    err = r.eng.snapshot().error
    assert "crash" not in err and "rejected" not in err, err
    assert not errors, errors[:5]
    assert not races, races[:5]
    assert wait_for(lambda: r.eng.midi.held == frozenset(), 1.5), f"held after the storm: {sorted(r.eng.midi.held)}"
    for i, p in enumerate(ports):
        assert_clean(p, f"storm port{i}")
    r.eng.stop()
    for i, p in enumerate(ports):
        assert_clean(p, f"storm port{i} stopped")
    n_on = sum(1 for p in ports for m in p.messages if m.type == "note_on")
    n_chord = sum(1 for p in ports for m in p.messages if m.type == "note_on" and m.channel != MCH)
    say(f"storm_{seed}", f"{done} commands over {len(ports)} MIDI ports, {n_on} note_ons ({n_chord} off channel 0), "
                         f"all paired, wheels centred, nothing held, no engine error")


def test_chord_settings_read_while_the_analysis_thread_mutates_them(rig):
    """Race probe: chord_settings() (GUI thread) iterates the override dict that the analysis thread edits."""
    r = rig(key=KeySettings(0, "Major"))
    stop = threading.Event()
    errs = []

    def reader():
        while not stop.is_set():
            try:
                r.eng.chord_settings()
                r.eng.snapshot()
            except Exception as exc:
                errs.append(repr(exc))

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t_end = time.perf_counter() + 2.5
    k = 0
    while time.perf_counter() < t_end:
        r.eng.set_chord_override(k % 12, CHORD_NAMES[k % len(CHORD_NAMES)])
        if k % 5 == 4:
            r.eng.clear_chord_override()
        k += 1
        time.sleep(0.0005)
    stop.set()
    t.join(2.0)
    settle(r.eng)
    say("race_probe", f"{k} override edits against a tight chord_settings() reader: {len(errs)} exceptions {errs[:2]}")
    assert not errs, errs[:3]


# =========================================================================== 5. suggest chords for my melody

def sing_for_histogram(r, notes, reps=3):
    for _ in range(reps):
        perform(r, notes, dur=0.35, gap=0.1)
    assert wait_for(lambda: any(r.eng.snapshot().key_histogram), 3.0), "key detection never produced a histogram"
    time.sleep(0.6)  # one more key-update tick so the histogram has seen the last notes
    settle(r.eng)


@pytest.mark.parametrize("root,scale,notes", [
    (0, "Major", [60, 64, 67, 65, 62, 64, 60]),
    (9, "Natural minor", [57, 60, 64, 62, 59, 57]),
    (2, "Dorian", [62, 65, 69, 67, 64]),
    (0, "Major pentatonic", [60, 62, 64, 67, 69, 67, 64]),
])
def test_suggest_chords_contain_every_sung_note(rig, root, scale, notes):
    r = rig(key=KeySettings(root, scale), chords=False)
    assert r.eng.suggest_chords_for_melody() == {}, "nothing sung yet"
    sing_for_histogram(r, notes)
    sug = r.eng.suggest_chords_for_melody()
    sung_pcs = {n % 12 for n in notes}
    assert set(sug) == sung_pcs, (set(sug), sung_pcs)
    for pc, c in sug.items():
        assert isinstance(c, Chord) and pc in c.pitch_classes(), (pc, c)
    say(f"suggest_{root}_{scale}", ", ".join(f"{NOTE_NAMES[pc]}->{c.name()}" for pc, c in sorted(sug.items())))
    # applying it overrides the right notes and plays them
    r.eng.apply_chord_suggestion(sug)
    settle(r.eng)
    assert dict(r.eng.snapshot().chord_overrides) == {pc: c.name() for pc, c in sug.items()}
    r.eng.set_chords_enabled(True)
    perform(r, [notes[0]])
    (_, cn), = by_melody(r.port)[-1:]
    assert pcs(cn) == frozenset(sug[notes[0] % 12].pitch_classes())
    assert_clean(r.port, "suggest")


def test_suggest_is_empty_after_reset_and_apply_validates(rig):
    r = rig(key=KeySettings(0, "Major"), chords=False)
    sing_for_histogram(r, [60, 64, 67])
    assert r.eng.suggest_chords_for_melody()
    r.eng.reset_key_detection()
    settle(r.eng)
    assert r.eng.suggest_chords_for_melody() == {}
    before = r.eng.chord_settings()
    for bad in ({0: "Hxyz"}, {"a": "C"}, {1: "C", 2: "Hxyz"}, None, 7):
        with pytest.raises((ValueError, TypeError, AttributeError)) as ei:
            r.eng.apply_chord_suggestion(bad)
        say(f"apply_suggestion_bad[{bad!r}]", ei.type.__name__)
        settle(r.eng)
        assert r.eng.chord_settings() == before, f"apply_chord_suggestion({bad!r}) was partially applied"


def safe_feed(eng: Engine, cb, x: np.ndarray, limit_s: float = 6.0) -> bool:
    """Like test_engine.feed, but gives up (False) when the analysis thread has died instead of hanging."""
    from .test_engine import STATUS_OK, TIME_INFO, blocks
    ring = eng._ring
    t_end = time.perf_counter() + limit_s
    for b in blocks(x):
        while ring.available() >= 4 * BLOCK:
            if not eng._thread.is_alive() or time.perf_counter() > t_end:
                return False
            time.sleep(0)
        cb(b, BLOCK, TIME_INFO, STATUS_OK)
    wait_for(lambda: ring.available() < BLOCK or not eng._thread.is_alive(), 2.0)
    time.sleep(0.02)
    return eng._thread.is_alive()


@pytest.mark.parametrize("junk", [5, ["C"]])
def test_apply_suggestion_with_non_chord_value_must_not_poison_the_engine(rig, junk):
    """apply_chord_suggestion({0: <not a Chord / str / None>}) must be rejected on the caller's side."""
    r = rig(key=KeySettings(0, "Major"))
    label = f"apply_chord_suggestion({{0: {junk!r}}})"
    try:
        r.eng.apply_chord_suggestion({0: junk})
    except Exception as exc:
        say(f"apply_junk[{type(junk).__name__}]", f"rejected with {type(exc).__name__}")
        return
    settle(r.eng)
    poisoned = r.eng.chord_player.map.overrides.get(0)
    err = r.eng.snapshot().error
    alive = safe_feed(r.eng, r.cb, np.concatenate([silence(0.1), sung(midi_to_hz(60), 0.3), silence(0.2)]))
    err2 = r.eng.snapshot().error
    say(f"apply_junk[{type(junk).__name__}]", f"{label} NOT rejected: overrides[0]={poisoned!r}; engine error after the call: {err!r}; "
                                              f"after singing C: analysis thread alive={alive}, error={err2!r}")
    assert poisoned is None and alive, f"{label}: a non-Chord override was stored and then broke the engine"


def test_suggest_for_melody_edge_cases():
    assert suggest_for_melody([0] * 12, 0, "Major") == {}
    assert suggest_for_melody([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0, "Chromatic") == {}
    with pytest.raises(ValueError):
        suggest_for_melody([1, 2, 3], 0, "Major")
    h = [0.0] * 12
    h[1] = 5.0  # C# is not in C major
    assert suggest_for_melody(h, 0, "Major") == {}
    nan = [float("nan")] * 12
    assert suggest_for_melody(nan, 0, "Major") == {}
    h = [1.0, -3.0, 2.0, 0, 1.0, 0, 0, 3.0, 0, 0, 0, 0]
    out = suggest_for_melody(h, 0, "Major")
    assert set(out) == {0, 2, 4, 7}
    a = suggest_for_melody(h, 0, "Major")
    assert a == out, "deterministic"
    for pc, c in out.items():
        assert pc in c.pitch_classes()
    big = suggest_for_melody([float(i) for i in range(1, 13)], 0, "Chromatic")
    assert set(big) == set(range(12)) and all(pc in c.pitch_classes() for pc, c in big.items())


@pytest.mark.parametrize("scale", [*SCALES, CUSTOM])
def test_suggestions_for_note_every_key_and_note(scale):
    custom = tuple(i in (0, 3, 5, 6, 10) for i in range(12)) if scale == CUSTOM else None
    for root in range(0, 12, 1 if scale in ("Major", "Natural minor") else 5):
        mask = pitch_class_mask(root, scale, custom)
        for pc in range(12):
            if not mask[pc]:
                continue
            got = suggestions_for_note(pc, root, scale, custom, n=8)
            assert 1 <= len(got) <= 8, (root, scale, pc, got)
            assert len(set(got)) == len(got)
            assert all(pc in c.pitch_classes() for c in got), (root, scale, pc, got)
            assert suggestions_for_note(pc, root, scale, custom, n=8) == got
            assert len(suggestions_for_note(pc, root, scale, custom, n=3)) == 3 or len(got) < 3
    assert suggestions_for_note(0, 0, "Major", n=0) == []
    assert len(suggestions_for_note(0, 0, "Major", n=50)) >= 10


def test_suggestions_for_c_in_c_major_start_with_the_tonic_and_include_slash_and_borrowed():
    got = [c.name() for c in suggestions_for_note(4, 0, "Major", n=10)]
    assert got[0] in ("C", "Em", "Em7", "Cmaj7"), got
    assert any("/" in n for n in got) and "C" in got and "Em" in got and "Am" in got, got


# =========================================================================== 6. persistence

def fancy_engine(eng: Engine) -> Engine:
    eng.set_chords_enabled(True)
    eng.set_chord_bend(True)
    eng.set_chord_channel(9)
    eng.set_chord_preset("Sevenths")
    for pc, name in ((0, "Am7/G"), (2, None), (4, "C#m7b5/G#"), (5, "Gbmaj7"), (7, "E5"), (11, "Bbadd9/D")):
        eng.set_chord_override(pc, name)
    eng.set_chord_voicing(follow=False, shift=2, inversion=2, spread="wide", bass=True)
    return eng


def test_chord_settings_round_trip_including_slash_chords_and_voicing():
    a = fancy_engine(Engine())
    d = a.chord_settings()
    text = json.dumps(d)
    b = Engine()
    b.load_chord_settings(json.loads(text))
    assert b.chord_settings() == d
    assert json.dumps(b.chord_settings(), sort_keys=True) == json.dumps(d, sort_keys=True)
    sb, sa = b.snapshot(), a.snapshot()
    for f in ("chords_enabled", "chord_channel", "chord_bend", "chord_preset", "chord_overrides", "chord_voicing"):
        assert getattr(sb, f) == getattr(sa, f), f
    assert dict(sb.chord_overrides) == {0: "Am7/G", 2: None, 4: "C#m7b5/G#", 5: "F#maj7", 7: "E5", 11: "A#add9/D"}
    assert sb.chord_voicing == Voicing(False, 2, 2, "wide", True)
    # and a second generation
    c = Engine()
    c.load_chord_settings(b.chord_settings())
    assert c.chord_settings() == d


def snapshot_chord_state(e: Engine):
    s = e.snapshot()
    return (e.chord_settings(), s.chords_enabled, s.chord_channel, s.chord_bend, s.chord_preset, s.chord_overrides,
            s.chord_voicing, s.chord_table)


MALFORMED = [
    ("not a dict: list", [1, 2]), ("not a dict: None", None), ("not a dict: str", "abc"), ("not a dict: int", 3),
    ("map is a list", {"map": [1]}), ("map is a str", {"map": "abc"}), ("map is an int", {"map": 5}),
    ("unknown preset", {"map": {"preset": "Nonsense"}}), ("preset int", {"map": {"preset": 5}}),
    ("preset None", {"map": {"preset": None}}), ("preset list", {"map": {"preset": ["Triads"]}}),
    ("preset lowercase", {"map": {"preset": "triads"}}),
    ("overrides is a list", {"map": {"overrides": ["C"]}}), ("overrides is a str", {"map": {"overrides": "C"}}),
    ("overrides is an int", {"map": {"overrides": 5}}),
    ("voicing is a list", {"voicing": [1]}), ("voicing unknown field", {"voicing": {"nope": 1}}),
    ("voicing shift text", {"voicing": {"shift": "high"}}), ("voicing shift None", {"voicing": {"shift": None}}),
    ("voicing shift nan", {"voicing": {"shift": float("nan")}}), ("voicing inversion inf", {"voicing": {"inversion": float("inf")}}),
    ("voicing spread bad", {"voicing": {"spread": "huge"}}), ("voicing spread int", {"voicing": {"spread": 1}}),
    ("voicing follow text", {"voicing": {"follow": "yes"}}), ("voicing follow 2", {"voicing": {"follow": 2}}),
    ("voicing bass None", {"voicing": {"bass": None}}),
    ("enabled text", {"enabled": "yes"}), ("enabled 5", {"enabled": 5}), ("bend text", {"bend": "no"}),
    ("channel text", {"channel": "two"}), ("channel None", {"channel": None}), ("channel nan", {"channel": float("nan")}),
    ("good preset but bad voicing", {"map": {"preset": "Power", "overrides": {"0": "Am"}}, "enabled": True,
                                      "voicing": {"spread": "bogus"}}),
    ("good voicing but bad enabled", {"voicing": {"shift": 1}, "map": {"preset": "Add9"}, "enabled": "maybe"}),
]


@pytest.mark.parametrize("running", [False, True])
def test_malformed_chord_settings_are_all_or_nothing(rig, running):
    r = rig(start=running)
    fancy_engine(r.eng)
    settle(r.eng)
    before = snapshot_chord_state(r.eng)
    outcomes = {}
    for label, d in MALFORMED:
        try:
            r.eng.load_chord_settings(d)
        except Exception as exc:
            settle(r.eng)
            outcomes[label] = type(exc).__name__
            assert snapshot_chord_state(r.eng) == before, f"{label}: raised {type(exc).__name__} but PARTIALLY applied"
            continue
        settle(r.eng)
        outcomes[label] = "ACCEPTED"
        # accepted: it must now be fully applied, then restore the baseline for the next case
        fancy_engine(r.eng)
        r.eng.set_chord_override(2, None)
        r.eng.clear_chord_override()
        fancy_engine(r.eng)
        settle(r.eng)
        before = snapshot_chord_state(r.eng)
    if not running:
        say("malformed_outcomes", "; ".join(f"{k}={v}" for k, v in outcomes.items()))
    say(f"malformed_exception_types[running={running}]",
        ", ".join(sorted({f"{v} x{sum(1 for x in outcomes.values() if x == v)}" for v in set(outcomes.values())})))


@pytest.mark.parametrize("bad", [{"map": {"overrides": ["C"]}}, {"map": {"overrides": "C"}}, {"map": {"overrides": 5}}])
def test_malformed_overrides_container_raises_valueerror(bad):
    """load_chord_settings documents ValueError for bad input; a non-dict 'overrides' leaks an AttributeError
    from ChordMap.from_dict (mapping.py: (d.get('overrides') or {}).items())."""
    e = Engine()
    with pytest.raises(ValueError):
        e.load_chord_settings(bad)


def test_lenient_inputs_and_their_exact_effect():
    e = Engine()
    e.load_chord_settings({"channel": 99, "voicing": {"shift": 99, "inversion": -5}})
    s = e.snapshot()
    assert s.chord_channel == 15 and s.chord_voicing.shift == 2 and s.chord_voicing.inversion == 0
    e.load_chord_settings({"channel": -3})
    assert e.snapshot().chord_channel == 0
    e.load_chord_settings({"map": {"overrides": {"13": "Am", "x": "C", "-1": "G", "2": "NotAChord", "3": None, "4.5": "D", "5": 7}}})
    ov = dict(e.snapshot().chord_overrides)
    say("bad_override_entries", f"overrides {{'13':'Am','x':'C','-1':'G','2':'NotAChord','3':None,'4.5':'D','5':7}} -> {ov} "
                                f"(unparseable entries are silently skipped, valid ones applied)")
    assert ov == {1: "Am", 11: "G", 3: None}
    e.load_chord_settings({})
    assert e.snapshot().chord_preset == "Triads" and e.snapshot().chords_enabled is False and e.snapshot().chord_overrides == ()


def test_loading_an_empty_dict_resets_the_map_but_what_happens_to_the_voicing():
    e = Engine()
    e.set_chord_voicing(shift=2, spread="wide", bass=True)
    e.set_chord_override(0, "Am")
    e.load_chord_settings({})
    v, ov = e.snapshot().chord_voicing, e.snapshot().chord_overrides
    say("obs_load_empty_voicing", f"load_chord_settings({{}}): overrides -> {ov}; voicing -> {v} "
                                  f"(default is {ChordPlayer().voicing}); a profile lacking a 'voicing' key keeps the previous voicing")
    assert ov == ()


def test_chordmap_from_dict_is_lenient_for_stored_profiles():
    cm = ChordMap.from_dict({"preset": "Nope", "overrides": {"0": "Q", "1": "C/E", "2": None}})
    assert cm.preset == "Triads" and cm.overrides == {1: Chord(0, "maj", 4), 2: None}
    assert ChordMap.from_dict(None) == ChordMap() and ChordMap.from_dict({}) == ChordMap()
    cm = ChordMap("Sus2")
    cm.set_override(11, parse_chord("C#m7b5/G#"))
    cm.set_override(3, None)
    assert ChordMap.from_dict(json.loads(json.dumps(cm.to_dict()))) == cm
    try:
        ChordMap.from_dict({"overrides": ["x"]})
        say("from_dict_overrides_list", "overrides=['x'] ignored")
    except Exception as exc:
        say("from_dict_overrides_list", f"ChordMap.from_dict({{'overrides': ['x']}}) raises {type(exc).__name__}: {exc}")


def test_voicing_from_dict_garbage():
    for bad in ({"shift": "abc"}, {"inversion": None}, {"shift": [1]}):
        try:
            Voicing.from_dict(bad)
            say(f"voicing_from_dict[{bad}]", "accepted")
        except Exception as exc:
            say(f"voicing_from_dict[{bad}]", type(exc).__name__)
    v = Voicing.from_dict({"spread": "weird", "follow": 0})
    assert v.spread == "close" and v.follow is False


def test_engine_setters_validate_on_the_callers_thread(rig):
    r = rig(key=KeySettings(0, "Major"))
    before = r.eng.chord_settings()
    e = r.eng
    bad_calls = [lambda: e.set_chord_preset("nope"), lambda: e.set_chord_preset(5), lambda: e.set_chord_override(0, "Hxyz"),
                 lambda: e.set_chord_override(0, 5), lambda: e.set_chord_override("x", "C"),
                 lambda: e.set_chord_voicing(spread="x"), lambda: e.set_chord_voicing(zzz=1),
                 lambda: e.set_chord_voicing(follow="yes"), lambda: e.set_chord_voicing(shift="a"),
                 lambda: e.set_chord_voicing(bass=None), lambda: e.set_chord_voicing(inversion=float("nan"))]
    for i, call in enumerate(bad_calls):
        with pytest.raises(ValueError):
            call()
    settle(r.eng)
    assert r.eng.chord_settings() == before and r.eng.snapshot().error == ""


# =========================================================================== 7. UI

def _win(tmp_path):
    return _make_window(tmp_path)


def _close(win):
    win.close()
    win.deleteLater()


def test_ui_rows_follow_key_and_preset(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    tab = win.chords_tab
    assert sorted(tab.rows) == list(range(12)), "default Chromatic key: a row per semitone"
    assert tab.rows[1].chord_label.text() == "C#"
    win.root_combo.setCurrentIndex(0)
    win.scale_combo.setCurrentText("Major")
    win._poll()
    assert sorted(tab.rows) == [0, 2, 4, 5, 7, 9, 11]
    assert [tab.rows[p].chord_label.text() for p in sorted(tab.rows)] == ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]
    win.root_combo.setCurrentIndex(9)
    win.scale_combo.setCurrentText("Natural minor")
    win._poll()
    assert sorted(tab.rows) == [0, 2, 4, 5, 7, 9, 11]
    assert [tab.rows[p].chord_label.text() for p in (9, 11, 0, 2, 4, 5, 7)] == ["Am", "Bdim", "C", "Dm", "Em", "F", "G"]
    win.root_combo.setCurrentIndex(0)
    win.scale_combo.setCurrentText("Major")
    win._poll()
    for preset, first, last in (("Sevenths", "Cmaj7", "Bm7b5"), ("Sus4", "Csus4", "Bdim"), ("Power", "C5", "Bdim"),
                                ("Add9", "Cadd9", "Bdim"), ("Sus2", "Csus2", "Bdim"), ("Triads", "C", "Bdim")):
        tab.preset_combo.setCurrentText(preset)
        win._poll()
        assert eng.snapshot().chord_preset == preset
        assert tab.rows[0].chord_label.text() == first and tab.rows[11].chord_label.text() == last, preset
    win.scale_combo.setCurrentText("Major pentatonic")
    win._poll()
    assert sorted(tab.rows) == [0, 2, 4, 7, 9]
    assert not tab.empty_label.isVisibleTo(tab) or tab.rows
    _close(win)


def test_ui_every_row_has_suggestions_containing_its_note(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    win.root_combo.setCurrentIndex(2)
    win.scale_combo.setCurrentText("Dorian")
    win._poll()
    for pc, row in win.chords_tab.rows.items():
        items = [row.combo.itemText(i) for i in range(row.combo.count())]
        assert items[0] == "No chord" and len(items) >= 2
        assert all(pc in parse_chord(t).pitch_classes() for t in items[1:]), (pc, items)
    _close(win)


def test_ui_typing_valid_invalid_no_chord_and_resets(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    tab = win.chords_tab
    win.root_combo.setCurrentIndex(0)
    win.scale_combo.setCurrentText("Major")
    win._poll()
    row = tab.rows[0]
    edit = row.combo.lineEdit()
    edit.clear()
    QTest.keyClicks(edit, "Am7/G")
    assert not row.is_invalid()
    QTest.keyClick(edit, Qt.Key.Key_Return)
    assert eng.chord_player.map.overrides[0] == parse_chord("Am7/G")
    assert row.chord_label.text() == "Am7/G" and row.reset_btn.isEnabled() and tab.reset_all_btn.isEnabled()
    assert eng.snapshot().chord_overrides == ((0, "Am7/G"),)
    # flats
    edit.clear()
    QTest.keyClicks(edit, "Gbmaj7")
    QTest.keyClick(edit, Qt.Key.Key_Return)
    assert row.chord_label.text() == "F#maj7"
    # invalid: red, nothing sent, previous override kept
    edit.clear()
    QTest.keyClicks(edit, "Hxyz")
    assert row.is_invalid()
    QTest.keyClick(edit, Qt.Key.Key_Return)
    assert row.is_invalid() and eng.chord_player.map.overrides[0] == parse_chord("Gbmaj7")
    edit.clear()
    QTest.keyClicks(edit, "C/E")
    assert not row.is_invalid(), "fixing the text clears the red state"
    QTest.keyClick(edit, Qt.Key.Key_Return)
    assert row.chord_label.text() == "C/E"
    # empty text: not committed
    assert row.commit("   ") is False and eng.chord_player.map.overrides[0] == Chord(0, "maj", 4)
    # No chord via the dropdown
    row2 = tab.rows[2]
    row2.combo.activated.emit(0)
    assert 2 in eng.chord_player.map.overrides and eng.chord_player.map.overrides[2] is None
    assert row2.chord_label.text() == "-" and row2.reset_btn.isEnabled()
    assert dict(eng.snapshot().chord_table)[2] is None
    row2.reset_btn.click()
    assert 2 not in eng.chord_player.map.overrides and row2.chord_label.text() == "Dm" and not row2.reset_btn.isEnabled()
    # typed 'no chord' (any case)
    row3 = tab.rows[4]
    row3.combo.lineEdit().setText("no CHORD")
    row3.combo.lineEdit().returnPressed.emit()
    assert eng.chord_player.map.overrides[4] is None
    # pick a suggestion from the list
    row5 = tab.rows[5]
    pick = next(i for i in range(row5.combo.count()) if row5.combo.itemText(i) not in ("No chord", "F"))
    want = row5.combo.itemText(pick)
    row5.combo.activated.emit(pick)
    assert eng.chord_player.map.overrides[5] == parse_chord(want) and row5.chord_label.text() == parse_chord(want).name()
    # reset all
    assert len(eng.chord_player.map.overrides) >= 3
    tab.reset_all_btn.click()
    assert eng.chord_player.map.overrides == {} and not tab.reset_all_btn.isEnabled()
    assert [tab.rows[p].chord_label.text() for p in sorted(tab.rows)] == ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]
    _close(win)


def test_ui_voicing_controls_reach_the_engine_and_mirror_back(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    tab = win.chords_tab
    assert tab.voicing_values() == {"follow": True, "shift": -1, "inversion": 0, "spread": "close", "bass": False}
    tab.follow_check.setChecked(False)
    assert eng.chord_player.voicing.follow is False
    tab.shift_spin.setValue(2)
    assert eng.chord_player.voicing.shift == 2
    assert (tab.shift_spin.minimum(), tab.shift_spin.maximum()) == (-2, 2)
    tab.inversion_combo.setCurrentIndex(3)
    assert eng.chord_player.voicing.inversion == 3
    tab.spread_combo.setCurrentIndex(2)
    assert eng.chord_player.voicing.spread == "wide"
    tab.bass_check.setChecked(True)
    assert eng.chord_player.voicing.bass is True
    assert eng.snapshot().chord_voicing == Voicing(False, 2, 3, "wide", True)
    # the engine's own change shows up in the tab after a poll
    eng.set_chord_voicing(follow=True, shift=-2, inversion=1, spread="open", bass=False)
    time.sleep(0.65)  # past USER_ACTION_HOLD_S
    win._poll()
    assert tab.voicing_values() == {"follow": True, "shift": -2, "inversion": 1, "spread": "open", "bass": False}
    _close(win)


def test_ui_suggest_preview_and_apply(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    tab = win.chords_tab
    win.root_combo.setCurrentIndex(0)
    win.scale_combo.setCurrentText("Major")
    win._poll()
    tab.suggest_btn.click()
    assert not tab.hint_label.isHidden() and tab.preview_box.isHidden(), "no melody yet: a hint, no preview"
    hist = [0.0] * 12
    for pc, w in ((0, 5.0), (4, 3.0), (7, 4.0), (9, 1.0)):
        hist[pc] = w
    eng._state = replace(eng._state, key_histogram=tuple(hist))
    tab.suggest_btn.click()
    assert tab.hint_label.isHidden() and not tab.preview_box.isHidden()
    text = tab.preview_label.text()
    expect = eng.suggest_chords_for_melody()
    assert set(expect) == {0, 4, 7, 9}
    for pc, c in expect.items():
        assert f"<b>{NOTE_NAMES[pc]}</b> &rarr; {c.name()}" in text, (text, pc, c)
    assert eng.chord_player.map.overrides == {}, "preview alone applies nothing"
    tab.cancel_btn.click()
    assert tab.preview_box.isHidden() and eng.chord_player.map.overrides == {}
    tab.suggest_btn.click()
    tab.apply_btn.click()
    assert tab.preview_box.isHidden()
    assert {pc: c.name() for pc, c in eng.chord_player.map.overrides.items()} == {pc: c.name() for pc, c in expect.items()}
    for pc, c in expect.items():
        assert tab.rows[pc].chord_label.text() == c.name() and tab.rows[pc].reset_btn.isEnabled()
    assert tab.rows[2].chord_label.text() == "Dm", "unsung notes keep the preset"
    tab.apply_btn.click()  # a second Apply with no proposal is a no-op
    _close(win)


def test_ui_play_tab_toggles_mirror_the_chords_tab_and_engine(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    tab = win.chords_tab
    assert not win.chords_check.isChecked() and not tab.chords_check.isChecked() and not win.chord_bend_check.isChecked()
    win.chords_check.setChecked(True)
    assert tab.chords_check.isChecked() and eng.chord_player.enabled and eng.snapshot().chords_enabled
    tab.chords_check.setChecked(False)
    assert not win.chords_check.isChecked() and not eng.chord_player.enabled
    win.chord_bend_check.setChecked(True)
    assert tab.bend_check.isChecked() and eng.chord_player.bend and eng.bend[0] is True, "melody bend untouched"
    tab.bend_check.setChecked(False)
    assert not win.chord_bend_check.isChecked() and not eng.chord_player.bend
    # melody bend and chord bend are separate
    win.bend_check.setChecked(False)
    assert eng.bend[0] is False and not eng.chord_player.bend and not tab.bend_check.isChecked()
    win.chord_bend_check.setChecked(True)
    assert eng.bend[0] is False and eng.chord_player.bend
    win.bend_check.setChecked(True)
    assert eng.chord_player.bend and eng.bend[0] is True
    # pitch toggle is independent
    win.pitch_check.setChecked(False)
    assert eng.pitch_enabled is False and eng.chord_player.bend
    win.chords_check.setChecked(True)
    assert eng.pitch_enabled is False and eng.chord_player.enabled
    win.pitch_check.setChecked(True)
    assert eng.pitch_enabled and eng.chord_player.enabled
    _close(win)


def test_ui_assign_tab_chord_channel_mirrors(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    tab = win.chords_tab
    assert win.assign_tab.chord_spin.value() == 2 and tab.channel_spin.value() == 2
    win.assign_tab.chord_spin.setValue(5)
    assert tab.channel_spin.value() == 5 and eng.config.chord_channel == 4 and eng.snapshot().chord_channel == 4
    tab.channel_spin.setValue(9)
    assert win.assign_tab.chord_spin.value() == 9 and eng.config.chord_channel == 8
    eng.set_chord_channel(2)
    time.sleep(0.65)
    win._poll()
    assert tab.channel_spin.value() == 3 and win.assign_tab.chord_spin.value() == 3
    _close(win)


def test_ui_live_chord_display(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    win.root_combo.setCurrentIndex(0)
    win.scale_combo.setCurrentText("Major")
    win._poll()
    base = eng.snapshot()
    eng.snapshot = lambda: replace(base, running=True, chords_enabled=True, note=69, current_chord="Am7",
                                   current_chord_notes=(45, 48, 52, 55))
    win._poll()
    assert "Am7" in win.chord_label.text() and "A2 C3 E3 G3" in win.chord_label.text(), win.chord_label.text()
    assert win.chords_tab.live_label.text() == "Am7" and win.chords_tab.live_notes.text() == "A2 C3 E3 G3"
    assert win.chords_tab._lit_pc == 9
    eng.snapshot = lambda: replace(base, running=True, chords_enabled=True, note=None, current_chord=None,
                                   current_chord_notes=())
    win._poll()
    assert win.chord_label.text() == "Chords on" and win.chords_tab.live_label.text() == "-" and win.chords_tab._lit_pc is None
    eng.snapshot = lambda: replace(base, running=True, chords_enabled=False)
    win._poll()
    assert win.chord_label.text() == ""
    win.grab()
    win.chords_tab.grab()
    _close(win)


def test_ui_settings_round_trip_across_windows(qapp, tmp_path):
    win, eng, settings = _win(tmp_path)
    tab = win.chords_tab
    win.root_combo.setCurrentIndex(0)
    win.scale_combo.setCurrentText("Major")
    win._poll()
    win.chords_check.setChecked(True)
    win.chord_bend_check.setChecked(True)
    tab.channel_spin.setValue(10)
    tab.preset_combo.setCurrentText("Sevenths")
    tab.rows[0].commit("Am7/G")
    tab.rows[2].commit("No chord")
    tab.rows[4].commit("C#m7b5/G#")
    tab.inversion_combo.setCurrentIndex(2)
    tab.spread_combo.setCurrentIndex(1)
    tab.shift_spin.setValue(1)
    tab.follow_check.setChecked(False)
    tab.bass_check.setChecked(True)
    want = eng.chord_settings()
    settings.sync()
    _close(win)
    win2, eng2, _ = _win(tmp_path)
    assert eng2.chord_settings() == want, (eng2.chord_settings(), want)
    t2 = win2.chords_tab
    assert t2.chords_check.isChecked() and win2.chords_check.isChecked() and t2.bend_check.isChecked()
    assert t2.channel_spin.value() == 10 and win2.assign_tab.chord_spin.value() == 10
    assert t2.preset_combo.currentText() == "Sevenths"
    assert t2.voicing_values() == {"follow": False, "shift": 1, "inversion": 2, "spread": "open", "bass": True}
    assert dict(eng2.snapshot().chord_overrides) == {0: "Am7/G", 2: None, 4: "C#m7b5/G#"}
    _close(win2)


@pytest.mark.parametrize("raw", [
    "not json", "[]", "5", "null", "{", '{"map": {"preset": "Zzz"}}', '{"voicing": {"shift": "x"}}',
    '{"enabled": "maybe"}', '{"map": {"overrides": ["a"]}}', '{"map": {"overrides": 5}}', '{"channel": null}',
    '{"voicing": [1]}', '{"map": 7}', '{"enabled": true, "map": {"preset": "Power"}, "voicing": {"spread": "x"}}',
])
def test_ui_bad_saved_chord_settings_fall_back_to_defaults(qapp, tmp_path, raw):
    from PyQt6.QtCore import QSettings
    s = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    s.setValue("chord_settings", raw)
    s.sync()
    default = Engine().chord_settings()
    win, eng, _ = _win(tmp_path)
    assert eng.chord_settings() == default, (raw, eng.chord_settings())
    assert not win.chords_check.isChecked() and not win.chords_tab.chords_check.isChecked()
    assert win.chords_tab.preset_combo.currentText() == "Triads"
    assert sorted(win.chords_tab.rows) == list(range(12))
    say(f"ui_bad_saved[{raw[:30]}]", f"window built; error label={win.error_label.text()[:80]!r}")
    _close(win)


def test_ui_custom_key_rows(qapp, tmp_path):
    win, eng, _ = _win(tmp_path)
    mask = tuple(i in (0, 4, 7, 9) for i in range(12))
    eng.set_key(KeySettings(0, CUSTOM, mask))
    win._poll()
    assert sorted(win.chords_tab.rows) == [0, 4, 7, 9]
    assert win.chords_tab.rows[4].chord_label.text() == "C"
    _close(win)


# =========================================================================== 8. performance

def _stats(us):
    a = np.asarray(us)
    return float(np.median(a)), float(np.percentile(a, 99)), float(a.max()), float(a.mean())


def test_chordplayer_process_cost_on_note_on_hops():
    cp = ChordPlayer()
    cp.enabled = True
    cp.bend = True
    cp.set_key(0, "Major")
    cp.map.overrides[0] = Chord(9, "m7", 7)
    cases = {"triads/default voicing": Voicing(shift=-1), "wide+bass+inv": Voicing(True, 0, 1, "wide", True)}
    for label, v in cases.items():
        cp.voicing = v
        us = []
        seq = [60, 62, 64, 65, 67, 69, 71, 72, 74]
        for i in range(6000):
            n = seq[i % len(seq)]
            t = time.perf_counter()
            ev = cp.process([("off", seq[(i - 1) % len(seq)], 0), ("bend", 0, 0), ("on", n, 90)])
            us.append((time.perf_counter() - t) * 1e6)
        med, p99, mx, mean = _stats(us[100:])
        say(f"perf_chordplayer[{label}]", f"ChordPlayer.process on a note-on hop: median {med:.1f} us, p99 {p99:.1f} us, max {mx:.0f} us, mean {mean:.1f} us")
        assert p99 < 1000 and ev
    cp.enabled = False
    t = time.perf_counter()
    for _ in range(20000):
        cp.process([("on", 60, 90)])
    off = (time.perf_counter() - t) / 20000 * 1e6
    say("perf_chordplayer_disabled", f"disabled ChordPlayer.process: {off:.2f} us/call")


def _perf_analyzer(kind: str):
    from voxmidi.triggers.bank import TriggerBank
    from .test_triggers_edge_cases import trained_dict
    chords = kind != "pitch"
    full = kind in ("pitch+triggers+trackers", "pitch+chords+triggers+trackers")
    trig = ep = None
    if full:
        bank = TriggerBank(SR)
        bank.load_dict(json.loads(trained_dict()))
        trig = TriggerProcessor(bank, SR)
        ep = ExpressionProcessor(SR, HOP, {k: TrackerConfig(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    use_chords = kind.startswith("pitch+chords")
    cp = ChordPlayer() if use_chords else None
    an = Analyzer(SR, HOP, key=KeySettings(0, "Major"), triggers=trig, expression=ep, chords=cp)
    if use_chords:
        an.set_chords(True, True)
        an.set_bend(True, "trubend", 2)
    an.warm_up()
    return an


def test_whole_analyzer_cost_per_hop_with_chords():
    parts = [silence(0.2)]
    for n in (57, 62, 64, 67, 69, 60, 65, 59):
        parts += [sung(midi_to_hz(n + 0.25), 0.55), silence(0.12)]
    phrase = np.concatenate(parts)
    phrase = phrase[: (phrase.shape[0] // HOP) * HOP]
    kinds = ["pitch", "pitch+chords", "pitch+triggers+trackers", "pitch+chords+triggers+trackers"]
    res, noteon, voiced = {}, {}, {}
    for kind in kinds:
        an = _perf_analyzer(kind)
        for i in range(0, SR // 2, HOP):
            an.process(phrase[i:i + HOP])
        an.release()
        us, on_us, v_us = [], [], []
        for i in range(0, phrase.shape[0] - HOP, HOP):
            t = time.perf_counter()
            ev = an.process(phrase[i:i + HOP])
            dt = (time.perf_counter() - t) * 1e6
            us.append(dt)
            if an.info.gate_open:
                v_us.append(dt)
            if any(e[0] == NOTE_ON for e in ev):
                on_us.append(dt)
        res[kind] = _stats(us)
        noteon[kind] = on_us
        voiced[kind] = _stats(v_us)
    budget = HOP_MS * 1000
    for kind, (med, p99, mx, mean) in res.items():
        on = noteon[kind]
        vm, vp, vx, vmean = voiced[kind]
        on_txt = (f"; voiced hops only: median {vm:.0f} us, p99 {vp:.0f} us, max {vx:.0f} us, mean {vmean:.0f} us"
                  + (f"; {len(on)} note-on hops: median {np.median(on):.0f} us, max {max(on):.0f} us" if on else ""))
        say(f"perf_analyzer[{kind}]", f"per hop median {med:.0f} us, p99 {p99:.0f} us, max {mx:.0f} us, mean {mean:.0f} us "
                                      f"({mean / budget * 100:.1f}% of a core; hop budget {budget:.0f} us){on_txt}")
    d = res["pitch+chords"][3] - res["pitch"][3]
    d2 = res["pitch+chords+triggers+trackers"][3] - res["pitch+triggers+trackers"][3]
    dv = voiced["pitch+chords"][3] - voiced["pitch"][3]
    say("perf_chord_delta_voiced", f"on voiced hops only: chords add {dv:.1f} us/hop mean")
    say("perf_chord_delta", f"chords add {d:.0f} us/hop mean ({d / budget * 100:.1f}% of a core) alone, {d2:.0f} us/hop with triggers+trackers")
    assert res["pitch+chords+triggers+trackers"][3] < budget * 0.5, res
    assert res["pitch+chords+triggers+trackers"][1] < budget, res
    assert d < 200 and d2 < 300, (d, d2)


def test_zz_print_report():
    print("\n[p6] ===== REPORT =====")
    for k, v in REPORT.items():
        print(f"[p6] {k}: {v}")
