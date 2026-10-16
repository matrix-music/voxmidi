import numpy as np

from voxmidi.dsp.notes import midi_to_hz
from voxmidi.dsp.scales import note_mask, pitch_class_mask
from voxmidi.dsp.tracker import NOTE_OFF, NOTE_ON, NoteTracker, TrackerParams

CHROMATIC = note_mask(pitch_class_mask(0, "Chromatic"))
LOUD = -20.0


def params(**kw):
    """hop_ms=1 so every *_ms value below is also a frame count (and the
    period-based settle minimum is off, so counts do not depend on pitch)."""
    base = dict(hop_ms=1.0, on_ms=3, on_periods=0.0, on_spread_cents=12, switch_fast_ms=3, switch_fast_cents=50,
                switch_slow_ms=10, hysteresis_cents=20, onset_grace_ms=0, off_ms=3)
    base.update(kw)
    return TrackerParams(**base)


def feed(tr, midis, level=LOUD, ap=0.0):
    events = []
    for m in midis:
        f0 = midi_to_hz(m) if m is not None else 0.0
        events += tr.process(f0, level, ap)
    return events


def balanced(events):
    held = set()
    for kind, note, _ in events:
        if kind == NOTE_ON:
            assert note not in held, "double note-on"
            held.add(note)
        else:
            assert note in held, "note-off without note-on"
            held.remove(note)
    return held


def test_note_on_needs_settled_pitch():
    tr = NoteTracker(CHROMATIC, params(on_ms=3))
    assert feed(tr, [60.0, 60.0]) == []
    # the median filter needs its 3 frames before the settle window counts them all
    ev = feed(tr, [60.0, 60.0])
    assert ev[0][:2] == (NOTE_ON, 60)


def test_scoop_does_not_start_the_note_below():
    """A voice sliding up into C (from 80 cents under) must start on C, not B."""
    tr = NoteTracker(CHROMATIC, params(on_ms=4, on_spread_cents=12))
    scoop = list(np.linspace(59.2, 59.95, 12)) + [60.0] * 10
    ons = [e for e in feed(tr, scoop) if e[0] == NOTE_ON]
    assert [e[1] for e in ons] == [60]


def test_low_notes_settle_over_two_periods():
    # G2 (98 Hz): 2 periods = 20.4 ms -> 21 frames at hop_ms=1, more than on_ms=3
    tr = NoteTracker(CHROMATIC, params(on_ms=3, on_periods=2.0))
    assert feed(tr, [43.0] * 20) == []
    assert feed(tr, [43.0])[0][:2] == (NOTE_ON, 43)


def test_note_off_after_off_ms():
    tr = NoteTracker(CHROMATIC, params(off_ms=3))
    feed(tr, [60.0] * 6)
    assert feed(tr, [None, None]) == []
    assert feed(tr, [None]) == [(NOTE_OFF, 60, 0)]


def test_short_dropout_does_not_retrigger():
    tr = NoteTracker(CHROMATIC, params(off_ms=4))
    ev = feed(tr, [60.0] * 6 + [None, None] + [60.0] * 6)
    assert [e[:2] for e in ev] == [(NOTE_ON, 60)]


def test_vibrato_across_the_boundary_does_not_flicker():
    """C sung 25 cents sharp with +-50 cents vibrato at 5.5 Hz peaks 75 cents
    above C - 25 cents past the C/C# midpoint - for ~40 ms per cycle.
    Vibrato starts after 100 ms, as it does for most singers. (Known limit:
    wide off-centre vibrato from the very first instant can start the note on
    a vibrato peak; the onset grace then corrects it within ~25 ms.)"""
    p = params(hop_ms=2.667, on_ms=12, switch_fast_ms=25, switch_slow_ms=110)
    tr = NoteTracker(CHROMATIC, p)
    t = np.arange(0, 2.0, p.hop_ms / 1000)
    pitch = 60.25 + 0.5 * np.sin(2 * np.pi * 5.5 * t) * (t > 0.1)
    ev = feed(tr, list(pitch))
    assert [e[:2] for e in ev] == [(NOTE_ON, 60)]


def test_deliberate_step_switches_fast():
    tr = NoteTracker(CHROMATIC, params(switch_fast_ms=3))
    feed(tr, [60.0] * 6)
    # 3-frame median: the first 62 frame is still filtered to 60, so 3 + 1 frames
    assert feed(tr, [62.0, 62.0, 62.0]) == []
    ev = feed(tr, [62.0])
    assert [e[:2] for e in ev] == [(NOTE_OFF, 60), (NOTE_ON, 62)]


def test_borderline_excursion_needs_the_slow_time():
    tr = NoteTracker(CHROMATIC, params(switch_slow_ms=10, hysteresis_cents=20))
    feed(tr, [60.0] * 6)
    # 30 cents past the 60/61 midpoint: borderline, not a deliberate move
    assert feed(tr, [60.8] * 10) == []  # 10 frames + 1 for the median filter
    assert [e[:2] for e in feed(tr, [60.8])] == [(NOTE_OFF, 60), (NOTE_ON, 61)]


def test_onset_grace_corrects_quickly():
    tr = NoteTracker(CHROMATIC, params(switch_fast_ms=3, switch_slow_ms=50, onset_grace_ms=20))
    feed(tr, [60.0] * 6)  # started on 60 ...
    ev = feed(tr, [60.8] * 4)  # ... but the voice settles 80 cents up: still early, fixed in 3 ms (+1 median)
    assert [e[:2] for e in ev] == [(NOTE_OFF, 60), (NOTE_ON, 61)]


def test_hysteresis_stops_flicker_at_boundary():
    tr = NoteTracker(CHROMATIC, params())
    feed(tr, [60.0] * 6)
    ev = feed(tr, [60.65, 60.35, 60.62, 60.4, 60.6] * 20)
    assert ev == []


def test_gate_blocks_quiet_input():
    tr = NoteTracker(CHROMATIC, params(gate_db=-40))
    assert feed(tr, [60.0] * 10, level=-45.0) == []
    assert feed(tr, [60.0] * 6, level=-30.0)[0][:2] == (NOTE_ON, 60)


def test_gate_hysteresis():
    tr = NoteTracker(CHROMATIC, params(off_ms=1, gate_db=-40, gate_hysteresis_db=6))
    feed(tr, [60.0] * 6, level=-30.0)
    assert feed(tr, [60.0], level=-43.0) == []  # inside hysteresis: still on
    assert feed(tr, [60.0], level=-47.0) == [(NOTE_OFF, 60, 0)]


def test_key_change_releases_disallowed_note():
    tr = NoteTracker(CHROMATIC, params())
    feed(tr, [61.0] * 6)
    ev = tr.set_allowed(note_mask(pitch_class_mask(0, "Major")))
    assert ev == [(NOTE_OFF, 61, 0)] and tr.active is None


def test_key_change_keeps_allowed_note():
    tr = NoteTracker(CHROMATIC, params())
    feed(tr, [60.0] * 6)
    assert tr.set_allowed(note_mask(pitch_class_mask(0, "Major"))) == [] and tr.active == 60


def test_velocity_tracks_level():
    tr = NoteTracker(CHROMATIC)
    assert tr.velocity(-60.0) == 1 and tr.velocity(0.0) == 127
    assert tr.velocity(-40.0) < tr.velocity(-20.0)


def test_unconfident_frames_hold_but_never_move_the_note():
    tr = NoteTracker(CHROMATIC, params(off_ms=2, confident_ap=0.12))
    assert feed(tr, [60.0] * 6, ap=0.14) == []  # cannot start a note
    assert feed(tr, [60.0] * 6)[0][:2] == (NOTE_ON, 60)
    assert feed(tr, [62.0] * 20, ap=0.14) == []  # glitchy frames elsewhere: ignored...
    assert tr.active == 60  # ...and not counted as dropouts either
    ev = feed(tr, [62.0] * 5)
    assert [e[:2] for e in ev] == [(NOTE_OFF, 60), (NOTE_ON, 62)]


def test_random_walk_never_leaves_stuck_notes():
    rng = np.random.default_rng(7)
    tr = NoteTracker(CHROMATIC, params())
    events = []
    m = 60.0
    for _ in range(20000):
        if rng.random() < 0.05:
            m = rng.uniform(40, 90)
        m += rng.normal(0, 0.03)
        pitch = None if rng.random() < 0.03 else m
        level = rng.uniform(-70, -10)
        f0 = midi_to_hz(pitch) if pitch is not None else 0.0
        events += tr.process(f0, level, float(rng.uniform(0, 0.15)))
        if rng.random() < 0.002:
            events += tr.set_allowed(note_mask(pitch_class_mask(int(rng.integers(12)), "Major")))
    events += tr.release()
    assert balanced(events) == set()
    assert len(events) > 100
