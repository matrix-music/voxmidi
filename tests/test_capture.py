"""MIDI Capture: recording, .mid export, re-snap to another key."""

import mido
import numpy as np
import pytest

from voxmidi.audio.analyzer import KeySettings
from voxmidi.capture import MAX_EVENTS, ORIGINAL, PPQ, SUGGESTED, Capture
from voxmidi.chords.player import CHORD_BEND, CHORD_OFF, CHORD_ON, ChordPlayer
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.dsp.tracker import BEND, NOTE_OFF, NOTE_ON
from voxmidi.expression.trackers import CC_EVENT
from voxmidi.midi.output import MidiOut, RecordingPort
from voxmidi.triggers.processor import TRIG_OFF, TRIG_ON

from .synth import SR, silence, voice
from .test_engine import FakeSD, RealtimeFeeder, wait_for


def sing_note(cap, t0, t1, note, raw, vel=100, hop=0.01):
    cap.record(t0, [(NOTE_ON, note, vel)])
    t = t0
    while t < t1:
        cap.on_hop(raw)
        t += hop
    cap.record(t1, [(NOTE_OFF, note, 0)])


def abs_messages(track):
    t, out = 0, []
    for m in track:
        t += m.time
        if not m.is_meta:
            out.append((t, m))
    return out


def notes_of(track):
    """[(start_tick, end_tick, note, channel)] from note_on/note_off pairs."""
    open_, out = {}, []
    for t, m in abs_messages(track):
        if m.type == "note_on" and m.velocity > 0:
            open_[m.note] = (t, m.channel)
        elif m.type in ("note_off", "note_on"):
            if m.note in open_:
                s, ch = open_.pop(m.note)
                out.append((s, t, m.note, ch))
    return sorted(out)


def track(mid, name):
    for tr in mid.tracks:
        if any(m.is_meta and m.type == "track_name" and m.name == name for m in tr):
            return tr
    return None


# ------------------------------------------------------------------ recording + export

def test_take_exports_one_track_per_part_with_sample_accurate_times():
    cap = Capture(SR, KeySettings(), melody_channel=0, chord_channel=1, trigger_channel=9, t0=10.0)
    sing_note(cap, 10.5, 11.0, 60, 60.1)
    cap.record(10.6, [(BEND, 1000, 0)])
    cap.record(10.5, [(CHORD_ON, 48, 80), (CHORD_ON, 52, 80)])
    cap.record(11.0, [(CHORD_OFF, 48, 0), (CHORD_OFF, 52, 0)])
    cap.record(12.0, [(TRIG_ON, 36, 110)])
    cap.record(12.01, [(TRIG_OFF, 36, 0)])
    cap.record(12.5, [(CC_EVENT, 3 * 128 + 74, 90)])
    take = cap.finish(13.0)
    assert take.seconds == pytest.approx(3.0)
    mid = take.to_midifile(ORIGINAL, tempo_bpm=120)
    assert mid.type == 1 and mid.ticks_per_beat == PPQ
    names = [next(m.name for m in tr if m.type == "track_name") for tr in mid.tracks]
    assert names == ["VoxMIDI capture", "Melody", "Chords", "Triggers", "Expression"]
    tpsec = PPQ * 2  # 120 BPM
    assert notes_of(track(mid, "Melody")) == [(round(0.5 * tpsec), round(1.0 * tpsec), 60, 0)]
    assert notes_of(track(mid, "Chords")) == [(480, 960, 48, 1), (480, 960, 52, 1)]
    assert notes_of(track(mid, "Triggers")) == [(1920, 1920 + 96, 36, 9)]  # fixed 0.1 s hits
    bends = [(t, m.pitch) for t, m in abs_messages(track(mid, "Melody")) if m.type == "pitchwheel"]
    assert bends == [(round(0.6 * tpsec), 1000)]
    cc = [(t, m.channel, m.control, m.value) for t, m in abs_messages(track(mid, "Expression"))]
    assert cc == [(2400, 3, 74, 90)]
    tempo = [m for m in mid.tracks[0] if m.type == "set_tempo"][0]
    assert mido.tempo2bpm(tempo.tempo) == pytest.approx(120)


def test_tempo_scales_ticks_and_is_validated(tmp_path):
    cap = Capture(SR, KeySettings())
    sing_note(cap, 1.0, 2.0, 64, 64.0)
    take = cap.finish()
    m90 = take.to_midifile(tempo_bpm=90)
    assert notes_of(track(m90, "Melody"))[0][:2] == (round(1.0 * PPQ * 1.5), round(2.0 * PPQ * 1.5))
    for bad in (0, 10, 1000, float("nan")):
        with pytest.raises(ValueError):
            take.to_midifile(tempo_bpm=bad)
    path = tmp_path / "take.mid"
    take.save(path, tempo_bpm=90)
    back = mido.MidiFile(str(path))
    assert notes_of(track(back, "Melody")) == notes_of(track(m90, "Melody"))
    # the file plays back in real time: its length is the take's last event
    assert back.length == pytest.approx(2.0, abs=0.01)


def test_open_notes_are_closed_at_the_end_and_empty_parts_are_left_out():
    cap = Capture(SR, KeySettings())
    cap.record(0.2, [(NOTE_ON, 67, 90)])
    cap.on_hop(67.0)
    take = cap.finish(1.5)
    mid = take.to_midifile()
    assert [next(m.name for m in tr if m.type == "track_name") for tr in mid.tracks] == ["VoxMIDI capture", "Melody"]
    assert notes_of(track(mid, "Melody")) == [(192, 1440, 67, 0)]


def test_repeated_note_never_cuts_itself_off():
    cap = Capture(SR, KeySettings())
    sing_note(cap, 0.0, 0.5, 60, 60.0)
    sing_note(cap, 0.5, 1.0, 60, 60.0)       # same note straight after: off and on at the same tick
    mid = cap.finish().to_midifile()
    assert notes_of(track(mid, "Melody")) == [(0, 480, 60, 0), (480, 960, 60, 0)]


def test_raw_pitch_ignores_unvoiced_hops():
    cap = Capture(SR, KeySettings())
    cap.record(0.0, [(NOTE_ON, 62, 100)])
    for v in (61.7, None, float("nan"), 61.8, "x", 61.9):
        cap.on_hop(v)
    cap.record(0.3, [(NOTE_OFF, 62, 0)])
    assert cap.finish().notes[0].raw == pytest.approx(61.8)


def test_limits_stop_the_take(monkeypatch):
    import voxmidi.capture as c
    monkeypatch.setattr(c, "MAX_SECONDS", 2.0)
    cap = Capture(SR, KeySettings())
    sing_note(cap, 0.0, 1.0, 60, 60.0)
    cap.record(2.5, [(NOTE_ON, 62, 100)])
    take = cap.finish()
    assert take.truncated and [n.note for n in take.notes] == [60]
    monkeypatch.setattr(c, "MAX_EVENTS", 3)
    cap = Capture(SR, KeySettings())
    for i in range(10):
        cap.record(0.1 * i, [(CC_EVENT, 74, i)])
    assert len(cap.finish().events) == 3 and cap.truncated
    assert MAX_EVENTS >= 1_000_000  # the real limit is generous


# ------------------------------------------------------------------ re-snap

def test_resnap_moves_notes_from_the_sung_pitch_and_keeps_the_octave_shift():
    cap = Capture(SR, KeySettings())                     # recorded chromatic
    sing_note(cap, 0.0, 0.5, 61, 61.2)                  # sung a little sharp of C#
    sing_note(cap, 0.5, 1.0, 49, 61.2)                  # same pitch with the octave shift at -1
    sing_note(cap, 1.0, 1.5, 64, 64.0)                  # already in C major
    take = cap.finish()
    c_major = KeySettings(0, "Major")
    assert [n.note for n in take.resnap(c_major)] == [62, 50, 64]   # 61.2 is nearer D than C
    mid = take.to_midifile(c_major)
    assert [n for _, _, n, _ in notes_of(track(mid, "Melody"))] == [62, 50, 64]
    assert [n for _, _, n, _ in notes_of(track(take.to_midifile(ORIGINAL), "Melody"))] == [61, 49, 64]


def test_suggested_key_comes_from_the_whole_take():
    cap = Capture(SR, KeySettings())
    t = 0.0
    # a D major tune, tonic-heavy
    for n in [62, 66, 69, 62, 64, 66, 67, 69, 71, 73, 74, 62, 69, 62]:
        sing_note(cap, t, t + 0.4, n, float(n))
        t += 0.45
    take = cap.finish()
    s = take.suggest_key()
    assert (s.root, s.scale) == (2, "Major")
    assert take._target_key(SUGGESTED) == KeySettings(2, "Major")


def test_empty_take_exports_and_suggests_nothing():
    take = Capture(SR, KeySettings()).finish()
    assert take.suggest_key() is None
    mid = take.to_midifile(SUGGESTED)     # nothing to re-snap: the original (empty) take
    assert len(mid.tracks) == 1
    with pytest.raises(ValueError):
        take.to_midifile("lydian-ish")


def test_chords_follow_the_resnapped_melody():
    cp = ChordPlayer()
    cp.enabled = True
    cp.set_key(0, "Chromatic")
    cap = Capture(SR, KeySettings(), chord_player=cp)
    sing_note(cap, 0.0, 1.0, 61, 61.2)
    # what the live player sent for C# in chromatic (recorded, used for the original export)
    live = cp.process([(NOTE_ON, 61, 100)])
    cap.record(0.0, live)
    cap.record(1.0, cp.release())
    take = cap.finish(1.0)
    orig = notes_of(track(take.to_midifile(ORIGINAL), "Chords"))
    assert sorted(n for _, _, n, _ in orig) == sorted(e[1] for e in live if e[0] == CHORD_ON)
    key = KeySettings(0, "Major")
    want = ChordPlayer()
    want.enabled = True
    want.set_key(0, "Major")
    expect = sorted(e[1] for e in want.process([(NOTE_ON, 62, 100)]) if e[0] == CHORD_ON)
    got = notes_of(track(take.to_midifile(key), "Chords"))
    assert sorted(n for _, _, n, _ in got) == expect and expect != sorted(n for _, _, n, _ in orig)
    assert all(ch == 1 and s == 0 and e == 960 for s, e, _, ch in got)


def test_chords_off_during_the_take_means_no_chord_track_after_resnap():
    cap = Capture(SR, KeySettings(), chord_player=ChordPlayer())  # enabled is False
    sing_note(cap, 0.0, 0.5, 61, 61.0)
    assert track(cap.finish().to_midifile(KeySettings(0, "Major")), "Chords") is None


def test_live_chord_player_changes_after_start_do_not_leak_into_the_take():
    cp = ChordPlayer()
    cp.enabled = True
    cap = Capture(SR, KeySettings(), chord_player=cp)
    cp.set_key(5, "Minor")                              # the user changes things mid-take
    assert cap.finish().chord_player.key == (0, "Chromatic", None)


# ------------------------------------------------------------------ engine integration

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


def feed(fake, x):
    f = RealtimeFeeder(fake.stream.callback, x)
    f.start()
    f.join(timeout=len(x) / SR + 5)


def test_engine_records_what_it_sends(running, tmp_path):
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    tune = [57, 60, 64]
    x = np.concatenate([silence(0.3)] + sum([[voice(midi_to_hz(m), 0.4), silence(0.15)] for m in tune], []))
    feed(fake, x)
    assert wait_for(lambda: eng.snapshot().capture_notes >= 3, 2.0)
    take = eng.stop_capture()
    assert take is eng.last_take and not eng.snapshot().capturing
    assert [n.note for n in take.notes] == tune
    sent = [m.note for m in port.messages if m.type == "note_on" and m.velocity > 0]
    assert sent == tune                                   # the take is what went out
    for n, m in zip(take.notes, tune):
        assert abs(n.raw - m) < 0.3                       # sung pitch kept for re-snapping
    # times are on the audio clock: notes start ~0.3 s, 0.85 s, 1.4 s into the audio
    starts = [n.start for n in take.notes]
    assert starts[0] == pytest.approx(0.3 + 0.03, abs=0.05)
    assert np.diff(starts) == pytest.approx([0.55, 0.55], abs=0.03)
    take.save(tmp_path / "t.mid")
    assert len(mido.MidiFile(str(tmp_path / "t.mid")).tracks) == 2


def test_stopping_the_engine_keeps_the_take(running):
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    feed(fake, np.concatenate([silence(0.2), voice(220.0, 0.6)]))   # still singing when audio stops
    assert wait_for(lambda: eng.snapshot().note is not None, 1.0)
    eng.stop()
    take = eng.last_take
    assert take is not None and not eng.snapshot().capturing
    assert [n.note for n in take.notes] == [57] and take.notes[0].end > take.notes[0].start


def test_capture_needs_running_audio_and_double_calls_are_harmless():
    from voxmidi.audio.engine import Engine
    eng = Engine()
    with pytest.raises(RuntimeError):
        eng.start_capture()
    assert eng.stop_capture() is None


def test_start_capture_twice_keeps_one_take(running):
    eng, fake, port = running
    eng.start_capture()
    assert wait_for(lambda: eng.snapshot().capturing, 1.0)
    first = eng._capture
    eng.start_capture()
    feed(fake, silence(0.1))
    assert eng._capture is first
    take = eng.stop_capture()
    assert take is not None and take is eng.last_take
    assert eng.stop_capture() is None and eng.last_take is take   # nothing running: no new take
