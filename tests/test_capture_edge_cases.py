"""Edge cases for MIDI Capture: file structure, timing, re-snapping, limits and threading.

Audio goes through a fake sounddevice and MIDI through RecordingPort; files only go to tmp_path.
Run with -s to see the measurements.
"""

from __future__ import annotations

import copy
import random
import threading
import time

import mido
import numpy as np
import pytest

import voxmidi.capture as capmod
from voxmidi.audio.analyzer import KeySettings
from voxmidi.capture import ORIGINAL, PPQ, SUGGESTED, Capture, CapturedNote, Take
from voxmidi.chords.player import CHORD_BEND, CHORD_OFF, CHORD_ON, ChordPlayer
from voxmidi.chords.theory import parse_chord
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.dsp.tracker import BEND, NOTE_OFF, NOTE_ON
from voxmidi.expression.trackers import CC_EVENT
from voxmidi.midi.output import MidiOut, RecordingPort
from voxmidi.triggers.processor import TRIG_OFF, TRIG_ON

from .synth import SR, silence, voice
from .test_engine import STATUS_OK, TIME_INFO, FakeSD, RealtimeFeeder, wait_for


def say(key: str, msg: str) -> None:
    print(f"[p9] {key}: {msg}")


# ============================================================================================ helpers

def sing_note(cap, t0, t1, note, raw=None, vel=100, hop=0.01):
    cap.record(t0, [(NOTE_ON, note, vel)])
    t = t0
    while t < t1:
        cap.on_hop(note if raw is None else raw)
        t += hop
    cap.record(t1, [(NOTE_OFF, note, 0)])


def abs_messages(track):
    t, out = 0, []
    for m in track:
        t += m.time
        if not m.is_meta:
            out.append((t, m))
    return out


def track(mid, name):
    for tr in mid.tracks:
        if any(m.is_meta and m.type == "track_name" and m.name == name for m in tr):
            return tr
    return None


def pairs(tr):
    """[(start_tick, end_tick, note, channel)] by FIFO matching of note_on/note_off."""
    open_, out = {}, []
    for t, m in abs_messages(tr):
        k = (m.channel, getattr(m, "note", None))
        if m.type == "note_on" and m.velocity > 0:
            open_.setdefault(k, []).append(t)
        elif m.type in ("note_off", "note_on") and open_.get(k):
            out.append((open_[k].pop(0), t, m.note, m.channel))
    return sorted(out)


def problems(tr):
    """Everything a DAW could trip over in one track: orphan note_offs, a note_on while the same (ch, note) is
    already sounding, notes still on at the end of the track."""
    sounding, bad = {}, []
    for t, m in abs_messages(tr):
        if m.type == "note_on" and m.velocity > 0:
            k = (m.channel, m.note)
            if sounding.get(k, 0):
                bad.append(f"tick {t}: second note_on for sounding {k}")
            sounding[k] = sounding.get(k, 0) + 1
        elif m.type in ("note_off", "note_on"):
            k = (m.channel, m.note)
            if not sounding.get(k, 0):
                bad.append(f"tick {t}: note_off without note_on {k}")
            else:
                sounding[k] -= 1
    bad += [f"hanging {k}" for k, v in sounding.items() if v > 0]
    return bad


def all_problems(mid):
    out = []
    for tr in mid.tracks:
        name = next((m.name for m in tr if m.is_meta and m.type == "track_name"), "?")
        out += [f"{name}: {p}" for p in problems(tr)]
    return out


def structure_ok(mid):
    """Delta times >= 0, data bytes in range, no velocity-0 note_on, track names in the documented order."""
    order = ["VoxMIDI capture", "Melody", "Chords", "Triggers", "Expression"]
    names = [next(m.name for m in tr if m.is_meta and m.type == "track_name") for tr in mid.tracks]
    assert names == [n for n in order if n in names]
    for tr in mid.tracks:
        for m in tr:
            assert m.time >= 0
            if m.type in ("note_on", "note_off"):
                assert 0 <= m.note <= 127 and 0 <= m.channel <= 15
                if m.type == "note_on":
                    assert 1 <= m.velocity <= 127
            elif m.type == "pitchwheel":
                assert -8192 <= m.pitch <= 8191
            elif m.type == "control_change":
                assert 0 <= m.control <= 127 and 0 <= m.value <= 127


def snapshot(take):
    return (copy.deepcopy(take.events), copy.deepcopy(take.notes), take.seconds, take.truncated,
            copy.deepcopy(take.chord_player.__dict__) if take.chord_player else None)


def midi_bytes(mid, tmp_path, name="x.mid"):
    p = tmp_path / name
    mid.save(str(p))
    return p.read_bytes()


def live_chords(cp, cap, notes):
    """Drive a live ChordPlayer exactly like the Engine does and record its events into the capture."""
    for start, end, note, vel in notes:
        cap.record(start, cp.process([(NOTE_ON, note, vel)]))
        cap.record(end, cp.process([(NOTE_OFF, note, 0)]))


# ============================================================================================ export structure

def test_fuzzed_melody_chord_exports_are_clean_at_every_tempo():
    """Random legal melodies (+live chords) never leave a hanging/overlapping/orphan note, whatever the tempo,
    original or re-snapped, and the file is structurally valid."""
    rng = random.Random(9)
    for rep in range(12):
        cp = ChordPlayer()
        cp.enabled = True
        cp.set_key(0, "Major")
        cap = Capture(SR, KeySettings(0, "Major"), melody_channel=rng.randrange(16), chord_channel=rng.randrange(16),
                      trigger_channel=9, chord_player=cp)
        t, notes = 0.1, []
        for _ in range(rng.randrange(1, 25)):
            note = rng.choice([48, 50, 52, 53, 55, 57, 59, 60, 62, 64, 65, 67, 72])
            dur = rng.uniform(0.04, 0.8)
            notes.append((t, t + dur, note, rng.randrange(1, 128)))
            t += dur + rng.choice([0.0, 0.0, 0.01, 0.2])      # legato back-to-back notes are common
        for start, end, note, vel in notes:
            sing_note(cap, start, end, note, note + rng.uniform(-0.4, 0.4), vel)
        live_chords(copy.deepcopy(cp), cap, notes)
        take = cap.finish(t + 0.2)
        for bpm in (20, 45, 120, 400):
            for key in (ORIGINAL, SUGGESTED, KeySettings(2, "Natural minor"), KeySettings(0, "Blues")):
                mid = take.to_midifile(key, bpm)
                structure_ok(mid)
                assert all_problems(mid) == [], (rep, bpm, key)


def test_every_melody_note_is_exported_with_its_timing_and_channel(tmp_path):
    cap = Capture(SR, KeySettings(), melody_channel=3, chord_channel=5, trigger_channel=9, t0=2.0)
    spans = [(2.1, 2.4, 60), (2.4, 2.9, 62), (3.0, 3.01, 64), (3.5, 5.0, 65)]
    for a, b, n in spans:
        sing_note(cap, a, b, n, n, vel=77)
    take = cap.finish(6.0)
    assert take.seconds == pytest.approx(4.0)
    for bpm in (20, 90, 400):
        mid = take.to_midifile(ORIGINAL, bpm)
        tick = PPQ * bpm / 60
        got = pairs(track(mid, "Melody"))
        want = sorted((round((a - 2.0) * tick), round((b - 2.0) * tick), n, 3) for a, b, n in spans)
        assert got == want
        assert {m.velocity for _, m in abs_messages(track(mid, "Melody")) if m.type == "note_on"} == {77}
    path = tmp_path / "t.mid"
    take.save(path, ORIGINAL, 90)
    back = mido.MidiFile(str(path))
    assert pairs(track(back, "Melody")) == pairs(track(take.to_midifile(ORIGINAL, 90), "Melody"))


def test_tempo_bounds_are_inclusive_and_bad_types_rejected(tmp_path):
    take = Capture(SR, KeySettings()).finish()
    for ok in (20, 20.0, 400, 400.0, "120"):
        take.to_midifile(tempo_bpm=ok)
    for bad in (19.999, 400.001, 0, -120, float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            take.to_midifile(tempo_bpm=bad)
    with pytest.raises((TypeError, ValueError)):
        take.to_midifile(tempo_bpm=None)
    p = tmp_path / "keep.mid"
    p.write_bytes(b"precious")
    with pytest.raises(ValueError):
        take.save(p, tempo_bpm=1000)
    with pytest.raises(ValueError):
        take.save(p, key="nonsense")
    with pytest.raises(ValueError):
        take.save(p, key=KeySettings(0, "No such scale"))
    assert p.read_bytes() == b"precious"            # a rejected export must not clobber an existing file
    assert list(tmp_path.iterdir()) == [p]


def test_tempo_meta_and_file_length_round_trip_at_extremes(tmp_path):
    cap = Capture(SR, KeySettings())
    sing_note(cap, 0.5, 1.5, 60)
    take = cap.finish(1.5)
    for bpm in (20, 400):
        p = tmp_path / f"t{bpm}.mid"
        take.save(p, tempo_bpm=bpm)
        back = mido.MidiFile(str(p))
        tempo = [m for m in back.tracks[0] if m.type == "set_tempo"][0]
        assert mido.tempo2bpm(tempo.tempo) == pytest.approx(bpm)
        # playback seconds of the last event equal the take's, to one tick
        assert back.length == pytest.approx(1.5, abs=60.0 / (bpm * PPQ) + 1e-6)


def test_very_long_take_tick_counts_survive_the_file_format(tmp_path):
    """MAX_SECONDS (1 h) at 400 BPM = 11.5 M ticks: the delta time needs a 4-byte VLQ and must round-trip."""
    cap = Capture(SR, KeySettings())
    sing_note(cap, 0.0, 0.5, 60)
    sing_note(cap, capmod.MAX_SECONDS - 1.0, capmod.MAX_SECONDS - 0.5, 62)
    cap.record(capmod.MAX_SECONDS - 0.2, [(TRIG_ON, 36, 100)])
    take = cap.finish(capmod.MAX_SECONDS - 0.1)
    assert not take.truncated
    p = tmp_path / "long.mid"
    take.save(p, tempo_bpm=400)
    back = mido.MidiFile(str(p))
    assert back.length == pytest.approx(capmod.MAX_SECONDS - 0.1, abs=0.01)   # trigger off at -0.1 s
    assert [n for _, _, n, _ in pairs(track(back, "Melody"))] == [60, 62]
    assert all_problems(back) == []


def test_data_bytes_are_clamped_into_midi_range():
    cap = Capture(SR, KeySettings(), chord_channel=2)
    cap.record(0.0, [(NOTE_ON, 60, 0), (BEND, 99999, 0), (CHORD_ON, 130, 300), (TRIG_ON, 200, 0)])
    cap.record(0.1, [(BEND, -99999, 0), (CC_EVENT, 15 * 128 + 127, 999), (CC_EVENT, 5 * 128 + 1, -4)])
    cap.record(0.3, [(NOTE_OFF, 60, 0), (CHORD_OFF, 130, 0)])
    mid = cap.finish().to_midifile()
    structure_ok(mid)
    bends = [m.pitch for _, m in abs_messages(track(mid, "Melody")) if m.type == "pitchwheel"]
    assert bends == [8191, -8192]
    ccs = sorted((m.channel, m.control, m.value) for _, m in abs_messages(track(mid, "Expression")))
    assert ccs == [(5, 1, 0), (15, 127, 127)]


def test_export_does_not_mutate_the_take_and_original_is_unaffected_by_resnap(tmp_path):
    cp = ChordPlayer()
    cp.enabled = True
    cap = Capture(SR, KeySettings(), chord_player=cp)
    notes = [(0.0, 0.4, 61, 90), (0.5, 1.0, 66, 100), (1.0, 1.5, 70, 80)]
    for s, e, n, v in notes:
        sing_note(cap, s, e, n, n + 0.3, v)
    live_chords(copy.deepcopy(cp), cap, notes)
    cap.record(0.2, [(TRIG_ON, 36, 100), (CC_EVENT, 74, 20), (BEND, 100, 0)])
    take = cap.finish(2.0)
    before = snapshot(take)
    orig_a = midi_bytes(take.to_midifile(ORIGINAL), tmp_path, "a.mid")
    r1 = take.resnap(KeySettings(0, "Major"))
    sug1 = midi_bytes(take.to_midifile(SUGGESTED), tmp_path, "s1.mid")
    midi_bytes(take.to_midifile(KeySettings(7, "Dorian")), tmp_path, "d.mid")
    r2 = take.resnap(KeySettings(0, "Major"))
    sug2 = midi_bytes(take.to_midifile(SUGGESTED), tmp_path, "s2.mid")
    orig_b = midi_bytes(take.to_midifile(ORIGINAL), tmp_path, "b.mid")
    assert r1 == r2 and sug1 == sug2 and orig_a == orig_b
    assert snapshot(take) == before
    assert [n.note for n in take.notes] == [61, 66, 70]    # the take itself is never re-snapped in place


def test_finish_twice_is_stable_and_take_is_detached_from_the_capture():
    cap = Capture(SR, KeySettings())
    cap.record(0.0, [(NOTE_ON, 60, 100)])
    cap.on_hop(60.0)
    a = cap.finish(1.0)
    b = cap.finish(1.0)
    assert [(n.start, n.end, n.note) for n in a.notes] == [(n.start, n.end, n.note) for n in b.notes] == [(0.0, 1.0, 60)]
    cap.record(1.5, [(BEND, 5, 0)])
    assert a.events == [] and len(b.events) == 0     # later events never leak into finished takes


# ============================================================================================ timing semantics

def test_take_started_mid_note_drops_that_note_without_orphans():
    """A note that began before the take only delivers its NOTE_OFF: it is ignored (the first, partial
    note is lost, nothing hangs and the melody track has no orphan note_off)."""
    cap = Capture(SR, KeySettings())
    cap.record(0.1, [(NOTE_OFF, 60, 0)])
    sing_note(cap, 0.2, 0.5, 62)
    take = cap.finish(0.6)
    assert [n.note for n in take.notes] == [62]
    assert all_problems(take.to_midifile()) == []


def test_legato_batches_in_either_order_keep_both_notes_and_pair_up():
    for batch in ([(NOTE_ON, 62, 90), (NOTE_OFF, 60, 0)], [(NOTE_OFF, 60, 0), (NOTE_ON, 62, 90)]):
        cap = Capture(SR, KeySettings())
        cap.record(0.0, [(NOTE_ON, 60, 100)])
        for _ in range(5):
            cap.on_hop(60.0)
        cap.record(0.5, batch)
        for _ in range(5):
            cap.on_hop(62.1)
        cap.record(1.0, [(NOTE_OFF, 62, 0)])
        take = cap.finish()
        assert [(n.note, n.start, n.end) for n in take.notes] == [(60, 0.0, 0.5), (62, 0.5, 1.0)]
        assert take.notes[0].raw == 60.0 and take.notes[1].raw == pytest.approx(62.1)
        mid = take.to_midifile()
        assert all_problems(mid) == []
        assert pairs(track(mid, "Melody")) == [(0, 480, 60, 0), (480, 960, 62, 0)]


def test_events_before_t0_clamp_to_zero_and_t0_offset_applies_to_every_part():
    cap = Capture(SR, KeySettings(), t0=5.0)
    cap.record(4.0, [(BEND, 10, 0), (TRIG_ON, 36, 100)])         # before the take began
    cap.record(5.5, [(CC_EVENT, 7, 50)])
    take = cap.finish(6.0)
    assert [e[0] for e in take.events] == [0.0, 0.0, 0.5] and take.seconds == pytest.approx(1.0)
    mid = take.to_midifile()
    assert abs_messages(track(mid, "Triggers"))[0][0] == 0
    assert abs_messages(track(mid, "Expression"))[0][0] == 480


def test_repeated_note_on_without_off_closes_the_old_note():
    cap = Capture(SR, KeySettings())
    cap.record(0.0, [(NOTE_ON, 60, 100)])
    cap.on_hop(60.0)
    cap.record(0.4, [(NOTE_ON, 60, 90)])
    cap.on_hop(60.2)
    cap.record(0.8, [(NOTE_OFF, 60, 0)])
    take = cap.finish()
    assert [(n.start, n.end, n.velocity, n.raw) for n in take.notes] == [(0.0, 0.4, 100, 60.0), (0.4, 0.8, 90, 60.2)]
    assert all_problems(take.to_midifile()) == []


def test_raw_pitch_memory_is_bounded_per_note():
    cap = Capture(SR, KeySettings())
    cap.record(0.0, [(NOTE_ON, 60, 100)])
    for i in range(250_000):
        cap.on_hop(60.0 + (i % 3) * 0.1)
    assert len(cap._open[60][2]) == 100_000
    cap.record(1.0, [(NOTE_OFF, 60, 0)])
    assert cap.finish().notes[0].raw == pytest.approx(60.1, abs=0.1)
    cap.on_hop(61.0)                                              # no note sounding: nothing is stored anywhere
    assert cap._raw is None


# ============================================================================================ bugs: pairing

def test_fast_trigger_rehit_does_not_overlap_the_same_note():
    cap = Capture(SR, KeySettings())
    cap.record(1.0, [(TRIG_ON, 36, 100)])
    cap.record(1.05, [(TRIG_ON, 36, 100)])
    cap.record(1.08, [(TRIG_ON, 36, 90)])
    mid = cap.finish(2.0).to_midifile()
    say("trig-rehit", f"problems={problems(track(mid, 'Triggers'))}")
    assert problems(track(mid, "Triggers")) == []


def test_trigger_hits_on_different_notes_and_slow_rehits_are_fine():
    cap = Capture(SR, KeySettings())
    for t, n in ((1.0, 36), (1.02, 38), (1.04, 42), (1.2, 36), (1.31, 36)):
        cap.record(t, [(TRIG_ON, n, 100)])
    mid = cap.finish(2.0).to_midifile()
    assert problems(track(mid, "Triggers")) == []


def test_chord_open_at_the_end_of_the_take_is_closed_in_the_original_export():
    cp = ChordPlayer()
    cp.enabled = True
    cap = Capture(SR, KeySettings(), chord_player=cp)
    cap.record(0.0, [(NOTE_ON, 60, 100)] + cp.process([(NOTE_ON, 60, 100)]))
    for _ in range(5):
        cap.on_hop(60.0)
    take = cap.finish(1.0)                         # what stop_capture does while a note is held
    orig = take.to_midifile(ORIGINAL)
    say("chord-open", f"original={problems(track(orig, 'Chords'))} "
        f"resnapped={problems(track(take.to_midifile(KeySettings(0, 'Major')), 'Chords'))}")
    assert problems(track(take.to_midifile(KeySettings(0, "Major")), "Chords")) == []     # the re-snap path is fine
    assert problems(track(orig, "Chords")) == []


@pytest.mark.parametrize("bpm", [20, 60])
def test_zero_length_melody_note_is_not_exported_as_off_before_on(bpm):
    cap = Capture(SR, KeySettings())
    cap.record(1.0, [(NOTE_ON, 60, 100), (NOTE_OFF, 60, 0)])
    mid = cap.finish(2.0).to_midifile(ORIGINAL, bpm)
    say(f"zero-note@{bpm}", f"problems={problems(track(mid, 'Melody'))}")
    assert problems(track(mid, "Melody")) == []


def test_zero_length_melody_note_is_fine_at_normal_tempi():
    cap = Capture(SR, KeySettings())
    cap.record(1.0, [(NOTE_ON, 60, 100), (NOTE_OFF, 60, 0)])
    take = cap.finish(2.0)
    for bpm in (120, 400):
        assert problems(track(take.to_midifile(ORIGINAL, bpm), "Melody")) == []


def test_resnapped_chords_of_a_zero_length_note_do_not_hang_at_low_tempo():
    cp = ChordPlayer()
    cp.enabled = True
    cp.set_key(0, "Major")
    cap = Capture(SR, KeySettings(0, "Major"), chord_player=cp)
    cap.record(1.0, [(NOTE_ON, 60, 100), (NOTE_OFF, 60, 0)])
    mid = cap.finish(2.0).to_midifile(KeySettings(0, "Major"), 30)
    assert problems(track(mid, "Chords")) == []


def test_take_started_mid_chord_has_no_orphan_note_off():
    cap = Capture(SR, KeySettings(), chord_player=_enabled_player())
    cap.record(0.2, [(NOTE_OFF, 60, 0), (CHORD_OFF, 48, 0), (CHORD_OFF, 55, 0)])
    mid = cap.finish(1.0).to_midifile()
    tr = track(mid, "Chords")
    assert tr is None or problems(tr) == []          # orphan offs are dropped (here: nothing left at all)


def _enabled_player(key=(0, "Major")):
    cp = ChordPlayer()
    cp.enabled = True
    cp.set_key(*key)
    return cp


# ============================================================================================ limits

def test_truncation_flag_and_event_guard(monkeypatch):
    monkeypatch.setattr(capmod, "MAX_EVENTS", 50)
    cap = Capture(SR, KeySettings())
    for i in range(500):
        cap.record(i * 0.001, [(CC_EVENT, 74, i % 100)])
    assert cap.full and len(cap.events) == 50
    take = cap.finish(1.0)
    assert take.truncated and len(take.events) == 50
    structure_ok(take.to_midifile())


def test_take_truncated_at_the_limit_ends_at_the_limit(monkeypatch):
    monkeypatch.setattr(capmod, "MAX_SECONDS", 2.0)
    cap = Capture(SR, KeySettings())
    sing_note(cap, 0.5, 1.5, 60)
    cap.record(1.8, [(NOTE_ON, 62, 100)])
    cap.record(2.5, [(NOTE_OFF, 62, 0)])          # beyond the limit: dropped
    take = cap.finish(60.0)                       # the user stops a minute later
    say("trunc", f"truncated={take.truncated} seconds={take.seconds} notes="
        f"{[(n.note, n.start, n.end) for n in take.notes]}")
    assert take.truncated
    assert take.seconds <= 2.0 + 1e-9
    assert all(n.end <= 2.0 + 1e-9 for n in take.notes)


def test_events_past_the_limit_are_ignored_for_every_part(monkeypatch):
    monkeypatch.setattr(capmod, "MAX_SECONDS", 1.0)
    cap = Capture(SR, KeySettings())
    cap.record(0.5, [(BEND, 1, 0)])
    cap.record(1.5, [(BEND, 2, 0), (TRIG_ON, 36, 100), (CHORD_ON, 48, 80), (CC_EVENT, 1, 1)])
    cap.record(0.9, [(BEND, 3, 0)])               # even a later call with an earlier time: the take is over
    take = cap.finish(1.0)
    assert take.truncated and [e[2] for e in take.events] == [1]


# ============================================================================================ re-snap

def test_resnap_raw_none_falls_back_to_the_sent_note_and_octave_shift_variants():
    take = Take(notes=[CapturedNote(0, 1, 61, 100, None), CapturedNote(1, 2, 49, 100, 61.2),
                       CapturedNote(2, 3, 73, 100, 61.2), CapturedNote(3, 4, 37, 100, 61.2)], seconds=4)
    got = [n.note for n in take.resnap(KeySettings(0, "Major"))]
    assert got == [60, 50, 74, 38]       # raw None: the sent note is snapped (C# is a tie: lower wins)


def test_resnap_ties_and_range_edges():
    take = Take(notes=[CapturedNote(0, 1, 61, 100, 61.5), CapturedNote(1, 2, 0, 100, 0.0),
                       CapturedNote(2, 3, 127, 100, 126.6), CapturedNote(3, 4, 127, 100, 140.0),
                       CapturedNote(4, 5, 60, 100, -3.0)], seconds=5)
    out = take.resnap(KeySettings(0, "Major"))
    assert out[0].note == 62                 # 61.5 is half a semitone from D, 1.5 from C
    assert 0 <= min(n.note for n in out) and max(n.note for n in out) <= 127
    assert out[3].note == 127 and out[4].note == 60     # raw out of 0..128: not snappable, the sent note stays


def test_resnap_cannot_snap_when_every_note_is_muted_so_the_sent_note_is_kept():
    take = Take(notes=[CapturedNote(0, 1, 61, 100, 61.4)], seconds=1)
    muted = KeySettings(0, "Major", None, frozenset(range(12)), frozenset())
    assert [n.note for n in take.resnap(muted)] == [61]
    assert structure_ok(take.to_midifile(muted)) is None


def test_resnap_honours_muted_pitch_classes_and_notes_and_custom_scales():
    rng = random.Random(3)
    notes = [CapturedNote(i, i + 0.5, 48 + (i % 24), 100, 48 + (i % 24) + rng.uniform(-.5, .5)) for i in range(60)]
    take = Take(notes=notes, seconds=60)
    key = KeySettings(0, "Major", None, frozenset({2, 9}), frozenset({60, 64, 71}))
    allowed = key.allowed()
    for n in take.resnap(key):
        assert allowed[n.note], n
    custom = KeySettings(0, "Custom", (True, False, False, False, True, False, False, True, False, False, False, False))
    assert {n.note % 12 for n in take.resnap(custom)} <= {0, 4, 7}


def test_resnap_to_the_played_key_reproduces_the_original_notes_for_in_tune_singing():
    key = KeySettings(5, "Dorian")
    rng = random.Random(5)
    allowed = np.flatnonzero(key.allowed())
    notes = []
    for i in range(80):
        shift = rng.choice([-12, 0, 12])
        raw = float(rng.choice(allowed[(allowed > 40) & (allowed < 80)])) + rng.uniform(-0.45, 0.45)
        from voxmidi.dsp.scales import snap
        sent = snap(raw + shift, key.allowed())
        notes.append(CapturedNote(i, i + 0.4, sent, 100, raw))
    take = Take(notes=notes, seconds=80)
    assert [n.note for n in take.resnap(key)] == [n.note for n in notes]


def test_suggested_key_edge_cases():
    # only triggers + CCs: nothing to suggest, export stays the original
    cap = Capture(SR, KeySettings())
    cap.record(0.1, [(TRIG_ON, 36, 100), (CC_EVENT, 74, 5)])
    take = cap.finish(1.0)
    assert take.suggest_key() is None and take._target_key(SUGGESTED) is None
    mid = take.to_midifile(SUGGESTED)
    assert track(mid, "Triggers") is not None and track(mid, "Melody") is None
    # zero-length notes carry no weight; raw None uses the sent note
    take = Take(notes=[CapturedNote(1, 1, 60, 100, None)], seconds=2)
    assert take.suggest_key() is None
    take = Take(notes=[CapturedNote(0, 1, n, 100, None) for n in (60, 62, 64, 65, 67, 69, 71, 60, 60)], seconds=9)
    assert take.suggest_key() is not None


def test_suggested_export_of_an_in_key_take_moves_no_melody_note():
    cap = Capture(SR, KeySettings())
    t = 0.0
    tune = [62, 66, 69, 62, 64, 66, 67, 69, 71, 73, 74, 62, 69, 62]
    for n in tune:
        sing_note(cap, t, t + 0.4, n, n + 0.1)
        t += 0.45
    take = cap.finish()
    s = take.suggest_key()
    sug = [n.note for n in take.resnap(KeySettings(s.root, s.scale))]
    say("suggested", f"{s.root} {s.scale}: {sug}")
    assert sug == tune or all(a == b or abs(a - b) == 1 for a, b in zip(sug, tune))
    # the original export is exactly the sung notes; the suggested one never loses a note
    assert len(pairs(track(take.to_midifile(SUGGESTED), "Melody"))) == len(tune)


# ----- chord regeneration

def test_chord_regeneration_matches_the_live_player_in_the_played_key_with_overrides_and_voicing():
    rng = random.Random(11)
    for variant in range(6):
        cp = _enabled_player((0, "Major"))
        if variant % 2:
            cp.map.overrides[0] = parse_chord("Am7")
            cp.map.overrides[7] = None                       # no chord on G
            cp.voicing.shift = 0
            cp.voicing.spread = "open"
            cp.voicing.bass = True
            cp.velocity_scale = 0.6
        if variant >= 4:
            cp.map.preset = "Sevenths"
        cap = Capture(SR, KeySettings(0, "Major"), chord_channel=6, chord_player=cp)
        t, notes = 0.0, []
        for _ in range(20):
            note = rng.choice([48, 50, 52, 53, 55, 57, 59, 60, 62, 64, 65, 67, 69, 72])
            d = rng.uniform(0.1, 0.6)
            notes.append((t, t + d, note, rng.randrange(20, 128)))
            sing_note(cap, t, t + d, note, note + rng.uniform(-0.4, 0.4), notes[-1][3])
            t += d + rng.choice([0.0, 0.15])
        live_chords(copy.deepcopy(cp), cap, notes)
        take = cap.finish(t + 0.5)
        orig = track(take.to_midifile(ORIGINAL), "Chords")
        again = track(take.to_midifile(KeySettings(0, "Major")), "Chords")
        assert pairs(orig) == pairs(again), variant
        assert {c for *_, c in pairs(again)} <= {6}


def test_chords_follow_the_resnapped_melody_in_a_new_key_and_use_the_chord_channel():
    cp = _enabled_player((0, "Chromatic"))
    cap = Capture(SR, KeySettings(), chord_channel=4, chord_player=cp)
    notes = [(0.0, 0.5, 61, 100), (0.5, 1.0, 66, 100)]
    for s, e, n, v in notes:
        sing_note(cap, s, e, n, n + 0.1)
    live_chords(cp, cap, notes)
    take = cap.finish(1.0)
    key = KeySettings(0, "Major")
    mid = take.to_midifile(key, 120)
    got = pairs(track(mid, "Chords"))
    # expected: what a live player in C major would play for the re-snapped melody 62, 65
    ref = _enabled_player((0, "Major"))
    want = []
    for s, n in ((0, 62), (480, 67)):  # 66.1 is nearer G than F
        want += [(s, s + 480, c, 4) for _, c, _ in [e for e in ref.process([(NOTE_ON, n, 100)]) if e[0] == CHORD_ON]]
        ref.process([(NOTE_OFF, n, 0)])
    assert got == sorted(want)
    assert all_problems(mid) == []


def test_chord_regeneration_runs_on_a_copy_and_ignores_chord_bends():
    cp = _enabled_player((0, "Major"))
    cp.bend = True
    cap = Capture(SR, KeySettings(0, "Major"), chord_player=cp)
    sing_note(cap, 0.0, 1.0, 60, 60.0)
    cap.record(0.5, [(CHORD_BEND, 500, 0)])
    take = cap.finish(1.0)
    held_before = list(take.chord_player.held)
    mid = take.to_midifile(KeySettings(2, "Major"))
    assert not any(m.type == "pitchwheel" for _, m in abs_messages(track(mid, "Chords")))
    assert take.chord_player.held == held_before and take.chord_player.enabled
    # the original keeps the chord bend
    orig = take.to_midifile(ORIGINAL)
    assert any(m.type == "pitchwheel" and m.channel == 1 for _, m in abs_messages(track(orig, "Chords")))


def test_chords_toggled_on_after_the_take_started_vanish_on_resnap():
    """Capture snapshots the chord settings at start; if the user switches chords on mid-take the
    original export has chord notes but every re-snapped export silently drops the whole Chords track."""
    cp = ChordPlayer()           # disabled at the start
    cap = Capture(SR, KeySettings(0, "Major"), chord_player=cp)
    cp.enabled = True            # too late, the capture holds no player
    sing_note(cap, 0.0, 1.0, 60, 60.0)
    cap.record(0.0, [(CHORD_ON, 48, 80)])
    cap.record(1.0, [(CHORD_OFF, 48, 0)])
    take = cap.finish(1.0)
    assert track(take.to_midifile(ORIGINAL), "Chords") is not None
    assert track(take.to_midifile(KeySettings(0, "Major")), "Chords") is None


def test_stray_pitchbend_expression_is_kept_as_played_after_resnap():
    """Bends are copied unchanged (the module docstring says so), although a bend was measured against the
    note that was sent, so a re-snapped note carries the old offset."""
    cap = Capture(SR, KeySettings())
    sing_note(cap, 0.0, 1.0, 61, 61.3)
    cap.record(0.5, [(BEND, 2457, 0)])
    mid = cap.finish().to_midifile(KeySettings(0, "Major"))
    assert [m.pitch for _, m in abs_messages(track(mid, "Melody")) if m.type == "pitchwheel"] == [2457]


def test_file_length_is_the_take_length_trailing_silence_included(tmp_path):
    """The file keeps the take's trailing silence, so a 3 s take whose last note
    ends at 1 s is 3 s long."""
    cap = Capture(SR, KeySettings())
    sing_note(cap, 0.5, 1.0, 60)
    take = cap.finish(3.0)
    assert take.seconds == pytest.approx(3.0)
    p = tmp_path / "x.mid"
    take.save(p)
    assert mido.MidiFile(str(p)).length == pytest.approx(3.0, abs=0.01)


# ============================================================================================ Engine

@pytest.fixture
def running(monkeypatch):
    from voxmidi.audio.engine import Engine
    fake = FakeSD()
    monkeypatch.setattr("voxmidi.audio.engine.sd", lambda: fake)
    port = RecordingPort()
    eng = Engine(midi=MidiOut(port, "rec"))
    eng.start()
    yield eng, fake, port
    eng.stop()


def start_feed(fake, x):
    f = RealtimeFeeder(fake.stream.callback, x)
    f.start()
    return f


def tune(notes, note_s=0.4, gap_s=0.15, lead_s=0.3):
    return np.concatenate([silence(lead_s)] + sum([[voice(midi_to_hz(m), note_s), silence(gap_s)] for m in notes], []))


def test_take_seconds_is_the_analysed_audio_length_not_the_last_event(running):
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = np.concatenate([silence(0.3), voice(220.0, 0.4), silence(1.6)])      # last event ~0.75 s, audio 2.3 s
    f = start_feed(fake, x)
    f.join(timeout=len(x) / SR + 5)
    time.sleep(0.15)
    take = eng.stop_capture()
    assert take.seconds == pytest.approx(2.3, abs=0.15)
    assert eng.snapshot().capture_s == take.seconds


def test_capture_s_advances_during_a_realtime_feed_in_silence(running):
    """capture_s while only silence is sung: the take clock keeps running (a timer in the UI)."""
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    f = start_feed(fake, silence(1.5))
    time.sleep(0.5)
    a = eng.snapshot().capture_s
    time.sleep(0.6)
    b = eng.snapshot().capture_s
    f.join(timeout=5)
    say("capture_s silence", f"{a:.2f} -> {b:.2f}")
    assert b > a + 0.3
    eng.stop_capture()


def test_capture_s_does_not_freeze_after_the_first_event(running):
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = np.concatenate([silence(0.2), voice(220.0, 2.2)])                     # one long held note
    f = start_feed(fake, x)
    assert wait_for(lambda: eng.snapshot().note is not None, 2.0)
    time.sleep(0.3)
    a = eng.snapshot().capture_s
    time.sleep(1.0)
    b = eng.snapshot().capture_s
    f.join(timeout=5)
    say("capture_s held", f"{a:.2f} -> {b:.2f}")
    eng.stop_capture()
    assert b > a + 0.5


def test_sample_clock_tracks_wall_time_without_drift(running):
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    notes = [60, 64, 67, 64, 60]
    x = tune(notes, note_s=0.5, gap_s=0.3, lead_s=0.3)
    t0 = time.perf_counter()
    f = start_feed(fake, x)
    f.join(timeout=len(x) / SR + 5)
    wall = time.perf_counter() - t0
    time.sleep(0.15)
    take = eng.stop_capture()
    starts = [n.start for n in take.notes]
    want = [0.3 + i * 0.8 for i in range(5)]
    say("clock", f"wall={wall:.3f} audio={len(x) / SR:.3f} take.seconds={take.seconds:.3f} starts={np.round(starts, 3)}")
    assert [n.note for n in take.notes] == notes
    # sample-accurate: the offset of every onset from the audio is the detector latency (constant), no drift
    drift = np.array(starts) - np.array(want)
    assert drift.max() - drift.min() < 0.02
    assert take.seconds == pytest.approx(len(x) / SR, abs=0.12)


def test_octave_shift_survives_a_resnap_of_an_engine_take(running):
    eng, fake, port = running
    eng.set_octave(-1)
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing and eng.snapshot().octave == -1, 1.0)
    x = tune([57, 62], note_s=0.5)
    start_feed(fake, x).join(timeout=len(x) / SR + 5)
    assert wait_for(lambda: eng.snapshot().capture_notes >= 2, 2.0)
    take = eng.stop_capture()
    assert [n.note for n in take.notes] == [45, 50]
    for key in (KeySettings(0, "Chromatic"), KeySettings(2, "Major"), KeySettings(7, "Major"), KeySettings(0, "Major")):
        assert [n.note for n in take.resnap(key)] == [45, 50]
    assert all_problems(take.to_midifile(KeySettings(0, "Major"))) == []


def test_engine_raw_pitch_already_includes_the_octave_shift(running):
    """DESIGN/doc: CapturedNote.raw is documented as 'before the octave shift' and resnap() infers the shift from
    note-raw, but the tracker reports raw_midi AFTER the shift (tracker.py: raw = hz_to_midi(f0) + offset), so for
    engine takes the inferred shift is always 0 and re-snapping still lands on the right octave by luck of the
    data. The documented contract and the data disagree."""
    eng, fake, port = running
    eng.set_octave(-1)
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing and eng.snapshot().octave == -1, 1.0)
    x = tune([57], note_s=0.5)
    start_feed(fake, x).join(timeout=len(x) / SR + 5)
    assert wait_for(lambda: eng.snapshot().capture_notes >= 1, 2.0)
    take = eng.stop_capture()
    say("raw-shift", f"sung 57, octave -1: note={take.notes[0].note} raw={take.notes[0].raw:.2f}")
    assert take.notes[0].note == 45 and abs(take.notes[0].raw - 45) < 0.3


def test_engine_take_chords_match_the_midi_port_and_export_pairs(running, tmp_path):
    eng, fake, port = running
    eng.set_chords_enabled(True)
    assert wait_for(lambda: eng.chord_player.enabled, 1.0)
    eng.set_key(KeySettings(0, "Major"))
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = tune([60, 64, 67])
    start_feed(fake, x).join(timeout=len(x) / SR + 5)
    assert wait_for(lambda: eng.snapshot().capture_notes >= 3, 2.0)
    time.sleep(0.1)
    take = eng.stop_capture()
    assert take.chord_player is not None and take.chord_player is not eng.chord_player
    sent = sorted((m.note) for m in port.messages if m.type == "note_on" and m.channel == 1 and m.velocity > 0)
    mid = take.to_midifile(ORIGINAL)
    assert all_problems(mid) == []
    got = sorted(n for _, _, n, c in pairs(track(mid, "Chords")))
    assert got == sent and sent
    # re-snapped to the key it was played in the chords are the same notes and times
    assert pairs(track(take.to_midifile(KeySettings(0, "Major")), "Chords")) == pairs(track(mid, "Chords"))
    p = tmp_path / "e.mid"
    take.save(p)
    assert all_problems(mido.MidiFile(str(p))) == []


def test_engine_stopped_mid_note_with_chords_releases_the_chord_in_the_take(running):
    eng, fake, port = running
    eng.set_chords_enabled(True)
    assert wait_for(lambda: eng.chord_player.enabled, 1.0)
    eng.set_key(KeySettings(0, "Major"))
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = np.concatenate([silence(0.2), voice(midi_to_hz(60), 0.8)])
    start_feed(fake, x).join(timeout=len(x) / SR + 5)
    assert wait_for(lambda: eng.snapshot().note is not None, 1.0)
    eng.stop()                                       # audio stops while the singer holds the note
    take = eng.last_take
    assert take is not None and not eng.snapshot().capturing
    assert all_problems(take.to_midifile(ORIGINAL)) == []
    assert all_problems(take.to_midifile(KeySettings(0, "Major"))) == []


def test_stop_capture_while_holding_a_note_with_chords_leaves_no_hanging_chord(running):
    eng, fake, port = running
    eng.set_chords_enabled(True)
    assert wait_for(lambda: eng.chord_player.enabled, 1.0)
    eng.set_key(KeySettings(0, "Major"))
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = np.concatenate([silence(0.2), voice(midi_to_hz(60), 0.8)])
    f = start_feed(fake, x)
    assert wait_for(lambda: eng.snapshot().note is not None, 1.0)
    time.sleep(0.2)
    take = eng.stop_capture()                         # recording stops, the singer keeps holding
    f.join(timeout=5)
    mid = take.to_midifile(ORIGINAL)
    say("stop_capture-hold", f"{all_problems(mid)}")
    assert all_problems(mid) == []


def test_take_started_while_a_note_is_already_sounding(running):
    """The held note is invisible to the take (only its NOTE_OFF arrives); the next note is recorded."""
    eng, fake, port = running
    x = np.concatenate([silence(0.2), voice(midi_to_hz(57), 0.8), silence(0.3), voice(midi_to_hz(62), 0.4), silence(0.2)])
    f = start_feed(fake, x)
    assert wait_for(lambda: eng.snapshot().note is not None, 1.5)
    eng.start_capture()
    f.join(timeout=len(x) / SR + 5)
    assert wait_for(lambda: eng.snapshot().capture_notes >= 1, 1.0)
    take = eng.stop_capture()
    assert [n.note for n in take.notes] == [62]
    assert all_problems(take.to_midifile()) == []


def test_capture_full_ends_the_live_take_by_itself(running, monkeypatch):
    eng, fake, port = running
    monkeypatch.setattr(capmod, "MAX_SECONDS", 1.0)
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = tune([60, 62, 64, 65])
    f = start_feed(fake, x)
    assert wait_for(lambda: eng.snapshot().capture_full, 4.0)
    st = eng.snapshot()
    assert not st.capturing and st.capture_full      # the take ended at the limit, without a click
    f.join(timeout=len(x) / SR + 5)
    assert eng.stop_capture() is None                # nothing left to stop
    take = eng.last_take
    st = eng.snapshot()
    assert take.truncated and st.capture_full and not st.capturing
    assert [n.note for n in take.notes][:1] == [60] and 1 <= len(take.notes) <= 2
    assert all(n.start <= 1.0 + 1e-6 for n in take.notes)
    assert st.capture_notes == len(take.notes)
    assert all_problems(take.to_midifile()) == []


def test_engine_truncated_take_does_not_grow_after_the_limit(running, monkeypatch):
    eng, fake, port = running
    monkeypatch.setattr(capmod, "MAX_SECONDS", 0.6)
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = np.concatenate([silence(0.2), voice(midi_to_hz(60), 1.6), silence(0.4)])
    start_feed(fake, x).join(timeout=len(x) / SR + 5)
    time.sleep(0.1)
    take = eng.stop_capture() or eng.last_take      # the take ended itself at the limit
    say("engine-trunc", f"seconds={take.seconds:.2f} notes={[(n.note, round(n.start, 2), round(n.end, 2)) for n in take.notes]}")
    assert take.truncated
    assert take.seconds <= 0.6 + 0.05
    assert all(n.end <= 0.6 + 0.05 for n in take.notes)


def test_capture_counts_and_state_reset_on_a_second_take(running):
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    x = tune([60, 64])
    start_feed(fake, x).join(timeout=len(x) / SR + 5)
    assert wait_for(lambda: eng.snapshot().capture_notes == 2, 2.0)
    t1 = eng.stop_capture()
    st = eng.snapshot()
    assert (st.capturing, st.capture_notes, st.capture_s) == (False, 2, t1.seconds)
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    st = eng.snapshot()
    assert st.capture_notes == 0 and st.capture_s < 0.2 and not st.capture_full
    assert eng.last_take is t1                         # the previous take stays until the new one finishes
    t2 = eng.stop_capture()
    assert t2 is not t1 and eng.last_take is t2 and t2.notes == []


# ----- concurrency

def test_hammering_start_and_stop_capture_while_audio_runs(running):
    eng, fake, port = running
    errors = []
    takes = []
    x = np.concatenate([tune([60, 62, 64, 65, 67, 69], note_s=0.25, gap_s=0.1)] * 2)
    f = start_feed(fake, x)

    def hammer():
        try:
            for _ in range(50):
                eng.start_capture()
                time.sleep(random.uniform(0, 0.03))
                t = eng.stop_capture()
                if t is not None:
                    takes.append(t)
        except Exception as exc:        # noqa: BLE001
            errors.append(exc)

    th = threading.Thread(target=hammer)
    th.start()
    th.join(timeout=60)
    f.join(timeout=len(x) / SR + 5)
    assert not th.is_alive() and errors == []
    assert wait_for(lambda: not eng.snapshot().capturing, 1.0)
    assert eng._capture is None and takes and eng.last_take is takes[-1]
    for t in takes:
        mid = t.to_midifile(ORIGINAL)
        structure_ok(mid)
        assert all_problems(mid) == []
    assert all(a is not b for a, b in zip(takes, takes[1:]))
    say("hammer", f"{len(takes)} takes, notes per take {[len(t.notes) for t in takes][:12]}...")
    # the live MIDI stream was never disturbed by capturing: every note_on is answered
    assert eng.snapshot().error == ""


def test_back_to_back_takes_during_a_long_phrase_each_hold_only_their_own_notes(running):
    eng, fake, port = running
    notes = [60, 62, 64, 65, 67, 69, 71, 72]
    x = tune(notes, note_s=0.3, gap_s=0.12, lead_s=0.2)
    f = start_feed(fake, x)
    takes = []
    t_end = time.perf_counter() + len(x) / SR - 0.2
    while time.perf_counter() < t_end:
        eng.start_capture()
        time.sleep(0.45)
        takes.append(eng.stop_capture())
    f.join(timeout=5)
    assert len(takes) >= 5 and all(t is not None for t in takes)
    seen = [n.note for t in takes for n in t.notes]
    say("back-to-back", f"{[[n.note for n in t.notes] for t in takes]}")
    assert seen and all(m in notes for m in seen)
    assert seen == sorted(seen)                   # no note is recorded twice or out of order across takes
    for t in takes:
        assert all_problems(t.to_midifile()) == []
        assert all(0 <= n.start <= n.end <= t.seconds + 1e-9 for n in t.notes)


def test_start_and_stop_capture_from_two_threads_at_once(running):
    eng, fake, port = running
    x = tune([60, 64, 67] * 4, note_s=0.2, gap_s=0.1)
    f = start_feed(fake, x)
    errors = []
    stop = threading.Event()

    def starter():
        try:
            while not stop.is_set():
                eng.start_capture()
                time.sleep(0.005)
        except Exception as exc:        # noqa: BLE001
            errors.append(exc)

    def stopper():
        try:
            while not stop.is_set():
                eng.stop_capture()
                time.sleep(0.011)
        except Exception as exc:        # noqa: BLE001
            errors.append(exc)

    ts = [threading.Thread(target=starter), threading.Thread(target=stopper)]
    for t in ts:
        t.start()
    f.join(timeout=len(x) / SR + 5)
    stop.set()
    for t in ts:
        t.join(timeout=10)
    take = eng.stop_capture()
    assert errors == [] and not any(t.is_alive() for t in ts)
    assert eng._capture is None and not eng.snapshot().capturing
    if take is not None:
        assert all_problems(take.to_midifile()) == []


def test_stop_capture_racing_engine_stop(monkeypatch):
    from voxmidi.audio.engine import Engine
    for rep in range(6):
        fake = FakeSD()
        monkeypatch.setattr("voxmidi.audio.engine.sd", lambda fake=fake: fake)
        eng = Engine(midi=MidiOut(RecordingPort(), "rec"))
        eng.start()
        eng.start_capture()
        assert wait_for(lambda: eng.snapshot().capturing, 1.0)
        x = tune([60, 62], note_s=0.4)
        f = start_feed(fake, x)
        assert wait_for(lambda: eng.snapshot().note is not None, 1.5)
        res, errs = [], []

        def a():
            try:
                res.append(eng.stop_capture())
            except Exception as exc:    # noqa: BLE001
                errs.append(exc)

        def b():
            try:
                eng.stop()
            except Exception as exc:    # noqa: BLE001
                errs.append(exc)

        ta, tb = threading.Thread(target=a), threading.Thread(target=b)
        order = (ta, tb) if rep % 2 else (tb, ta)
        for t in order:
            t.start()
            time.sleep(0.002 * rep)
        for t in order:
            t.join(timeout=10)
        f.join(timeout=5)
        assert errs == [] and not ta.is_alive() and not tb.is_alive()
        assert eng._capture is None and not eng.snapshot().capturing and not eng.running
        assert eng.last_take is not None
        assert all_problems(eng.last_take.to_midifile()) == []
        assert res and (res[0] is None or res[0] is eng.last_take)


def test_stop_capture_timeout_returns_the_previous_take_while_the_new_one_keeps_recording(running):
    """When the analysis thread is stuck for more than the 2 s wait, stop_capture() gives up and returns
    `last_take`, which is the PREVIOUS take (or None), not the one the caller asked to stop; the stop is
    still applied later and silently replaces last_take."""
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    first = eng.stop_capture()
    assert first is not None
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    gate = threading.Event()
    eng._call(lambda: gate.wait(5))                  # a stuck command on the analysis thread
    t0 = time.perf_counter()
    got = eng.stop_capture()
    waited = time.perf_counter() - t0
    say("timeout", f"waited {waited:.2f}s, returned previous take: {got is first}")
    assert 1.8 < waited < 3.0
    assert got is first and eng.snapshot().capturing
    gate.set()
    assert wait_for(lambda: not eng.snapshot().capturing, 2.0)
    assert eng.last_take is not first                # the real stop landed afterwards


def test_commands_queued_for_a_dead_thread_do_not_survive_into_the_next_run(monkeypatch):
    """A start_capture() queued just as the analysis thread leaves its loop (the GUI thread saw running=True) is
    never executed, but stays in the command queue and starts a take at the NEXT Start the user never asked for."""
    from voxmidi.audio.engine import Engine
    fake = FakeSD()
    monkeypatch.setattr("voxmidi.audio.engine.sd", lambda: fake)
    eng = Engine(midi=MidiOut(RecordingPort(), "rec"))
    eng.start()
    real_process = eng._analyzer.process
    fired = []

    def process(buf):
        if not fired:
            fired.append(1)
            eng.start_capture()          # running is still True: queues apply for the thread...
            eng._stop.set()              # ...which is on its way out
        return real_process(buf)

    eng._analyzer.process = process
    fake.stream.callback(np.zeros((128, 1), np.float32), 128, TIME_INFO, STATUS_OK)
    assert wait_for(lambda: not eng._thread.is_alive(), 3.0)
    eng.stop()
    assert eng._capture is None and eng._cmds.qsize() == 0   # stop() ran what the thread never reached
    eng.start()
    try:
        time.sleep(0.4)
        say("stale-cmd", f"capturing after a fresh Start: {eng.snapshot().capturing}")
        assert not eng.snapshot().capturing
    finally:
        eng.stop()
