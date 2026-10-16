"""Real-time chord path: melody notes -> chords on their own channel."""

import numpy as np
import pytest

from voxmidi.audio.analyzer import Analyzer, KeySettings
from voxmidi.audio.engine import Engine
from voxmidi.chords.player import CHORD_BEND, CHORD_OFF, CHORD_ON, ChordPlayer
from voxmidi.chords.theory import Chord
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.dsp.tracker import BEND, NOTE_OFF, NOTE_ON

from .synth import SR, run_analyzer, silence, voice

SCALE_C = [60, 62, 64, 65, 67, 69, 71]
TRIADS_C = [{0, 4, 7}, {2, 5, 9}, {4, 7, 11}, {5, 9, 0}, {7, 11, 2}, {9, 0, 4}, {11, 2, 5}]


def melody(notes, dur=0.35, gap=0.12, cents=0.0):
    parts = [silence(0.2)]
    for m in notes:
        parts += [voice(midi_to_hz(m + cents / 100), dur), silence(gap)]
    return np.concatenate(parts)


def analyzer(key=KeySettings(0, "Major"), pitch=True, chord_bend=False):
    cp = ChordPlayer()
    an = Analyzer(SR, key=key, chords=cp)
    an.set_chords(True, chord_bend)
    an.set_pitch_enabled(pitch)
    return an, cp


def chords_played(events):
    """[(melody note, set of chord pitch classes)] from an event stream."""
    out, cur, mel = [], None, None
    for k, a, b in events:
        if k == NOTE_ON:
            mel = a
        if k == CHORD_ON:
            if cur is None or cur[0] != mel:
                cur = (mel, set())
                out.append(cur)
            cur[1].add(a % 12)
    return out


def balanced(events, on, off):
    held = set()
    for k, a, b in events:
        if k == on:
            held.add(a)
        elif k == off:
            held.discard(a)
    return held


def test_diatonic_triads_follow_a_sung_c_major_scale():
    an, cp = analyzer()
    ev = [e for _, e in run_analyzer(an, melody(SCALE_C), bends=True)]
    got = chords_played(ev)
    assert [m for m, _ in got] == SCALE_C
    assert [pcs for _, pcs in got] == TRIADS_C


@pytest.mark.parametrize("root,scale,first", [(9, "Natural minor", {9, 0, 4}), (2, "Dorian", {2, 5, 9}),
                                              (7, "Mixolydian", {7, 11, 2})])
def test_tonic_chord_in_other_keys(root, scale, first):
    an, cp = analyzer(KeySettings(root, scale))
    ev = [e for _, e in run_analyzer(an, melody([48 + root + 12]), bends=True)]
    assert chords_played(ev)[0][1] == first


def test_chords_only_when_pitch_is_off():
    an, cp = analyzer(pitch=False)
    ev = [e for _, e in run_analyzer(an, melody(SCALE_C[:3]), bends=True)]
    assert not any(e[0] in (NOTE_ON, NOTE_OFF, BEND) for e in ev)  # no melody output
    assert sum(1 for e in ev if e[0] == CHORD_ON) == 9  # three triads


def test_chords_off_plays_nothing_and_releases():
    an, cp = analyzer()
    run_analyzer(an, np.concatenate([silence(0.2), voice(261.63, 0.3)]))
    held_before = set(cp.held)
    assert held_before
    ev = an.set_chords(False)
    assert {e[1] for e in ev if e[0] == CHORD_OFF} == held_before
    assert cp.held == []
    ev2 = [e for _, e in run_analyzer(an, melody([64]), bends=True)]
    assert not any(e[0] == CHORD_ON for e in ev2)


def test_chord_ends_with_the_melody_note_and_nothing_stays_held():
    an, cp = analyzer()
    ev = [e for _, e in run_analyzer(an, melody(SCALE_C + SCALE_C[::-1]), bends=True)] + an.release()
    assert balanced(ev, CHORD_ON, CHORD_OFF) == set()


@pytest.mark.parametrize("change", ["key", "octave", "pitch_off", "release", "chords_off"])
def test_no_stuck_chord_notes_after_changes_mid_chord(change):
    an, cp = analyzer()
    ev = [e for _, e in run_analyzer(an, np.concatenate([silence(0.2), voice(midi_to_hz(64), 0.3)]), bends=True)]
    assert cp.held
    if change == "key":
        ev += an.set_key(KeySettings(1, "Major"))  # E not in C# major -> melody released -> chord too
    elif change == "octave":
        ev += an.set_octave(-1)
    elif change == "pitch_off":
        ev += an.set_pitch_enabled(False)
    elif change == "release":
        ev += an.release()
    else:
        ev += an.set_chords(False)
    assert balanced(ev, CHORD_ON, CHORD_OFF) == set(), change


def test_override_and_slash_chord_and_no_chord():
    an, cp = analyzer()
    cp.map.overrides[0] = Chord(5, "maj", 9)  # sung C -> F/A
    cp.map.overrides[2] = None  # sung D -> no chord
    ev = [e for _, e in run_analyzer(an, melody([60, 62, 64]), bends=True)]
    got = chords_played(ev)
    assert got[0] == (60, {5, 9, 0}) and got[1][0] == 64  # D played no chord
    notes_for_c = sorted(e[1] for e in ev if e[0] == CHORD_ON)[:3]
    assert notes_for_c[0] % 12 == 9  # A is the lowest note of F/A


def test_voicing_sits_below_the_melody_by_default_and_follows_settings():
    an, cp = analyzer()
    ev = [e for _, e in run_analyzer(an, melody([67]), bends=True)]
    notes = sorted(e[1] for e in ev if e[0] == CHORD_ON)
    assert max(notes) < 67  # one octave under the sung G4 by default
    cp.voicing.bass = True
    ev = [e for _, e in run_analyzer(an, melody([67]), bends=True)]
    notes = sorted(e[1] for e in ev if e[0] == CHORD_ON)
    assert len(notes) == 4 and notes[0] % 12 == 7 and notes[0] < notes[1] - 2


def test_chord_bend_mirrors_the_melody_and_recentres():
    an, cp = analyzer(chord_bend=True)
    an.set_bend(True, "trubend", 2)
    ev = [e for _, e in run_analyzer(an, melody([64], cents=30), bends=True)] + an.release()
    cb = [e[1] for e in ev if e[0] == CHORD_BEND]
    mb = [e[1] for e in ev if e[0] == BEND]
    assert cb and max(cb) > 1000 and cb[-1] == 0
    assert mb and max(mb) > 1000


def test_chord_bend_works_with_melody_bend_off():
    an, cp = analyzer(chord_bend=True)
    an.set_bend(False, "trubend", 2)
    ev = [e for _, e in run_analyzer(an, melody([64], cents=30), bends=True)]
    assert not any(e[0] == BEND and e[1] != 0 for e in ev)
    assert any(e[0] == CHORD_BEND and e[1] > 1000 for e in ev)


# ------------------------------------------------------------------ engine API

def test_engine_chord_api_validates_and_round_trips():
    eng = Engine()
    with pytest.raises(ValueError):
        eng.set_chord_preset("Jazz hands")
    with pytest.raises(ValueError):
        eng.set_chord_override(0, "H#zz")
    with pytest.raises(ValueError):
        eng.set_chord_voicing(spread="mushy")
    with pytest.raises(ValueError):
        eng.set_chord_voicing(colour=3)
    eng.set_key(KeySettings(0, "Major"))
    eng.set_chords_enabled(True)
    eng.set_chord_channel(4)
    eng.set_chord_preset("Sevenths")
    eng.set_chord_override(0, "C/E")
    eng.set_chord_voicing(inversion=1, spread="open", bass=True)
    st = eng.snapshot()
    assert st.chords_enabled and st.chord_channel == 4 and st.chord_preset == "Sevenths"
    assert dict(st.chord_table)[0] == "C/E" and dict(st.chord_table)[7] == "G7"
    b = Engine()
    b.load_chord_settings(eng.chord_settings())
    assert b.chord_settings() == eng.chord_settings()


def test_load_chord_settings_is_all_or_nothing():
    eng = Engine()
    before = eng.chord_settings()
    with pytest.raises((ValueError, TypeError)):
        eng.load_chord_settings({"enabled": True, "channel": 5, "voicing": {"spread": "mushy"}})
    assert eng.chord_settings() == before


def test_chord_table_follows_the_key():
    eng = Engine()
    eng.set_key(KeySettings(9, "Natural minor"))
    t = dict(eng.snapshot().chord_table)
    assert t[9] == "Am" and t[4] == "Em" and t[11] == "Bdim"


def test_suggest_for_melody_needs_singing():
    eng = Engine()
    assert eng.suggest_chords_for_melody() == {}
