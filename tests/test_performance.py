"""Performance controls: stickiness, octave shift, pitch on/off, pitch bend."""

import numpy as np
import pytest

from voxmidi.audio.analyzer import Analyzer
from voxmidi.dsp.bend import INTELLIBEND, TRUBEND, BendProcessor
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.dsp.tracker import NOTE_OFF, NOTE_ON, STICKINESS_TABLE, TrackerParams, stickiness_values
from voxmidi.midi.output import MidiOut, RecordingPort

from .synth import SR, run_analyzer, sing, silence, voice


def note_ons(events):
    return [e[1] for _, e in events if e[0] == NOTE_ON]


# ------------------------------------------------------------------ stickiness

def test_stickiness_midpoint_is_the_tuned_default():
    p = TrackerParams()
    for name, value in stickiness_values(0.5).items():
        assert getattr(p, name) == pytest.approx(value)


@pytest.mark.parametrize("name", list(STICKINESS_TABLE))
def test_stickiness_moves_each_rule_one_way(name):
    lo, mid, hi = STICKINESS_TABLE[name]
    vals = [stickiness_values(s)[name] for s in np.linspace(0, 1, 11)]
    assert vals[0] == pytest.approx(lo) and vals[5] == pytest.approx(mid) and vals[-1] == pytest.approx(hi)
    assert vals == sorted(vals) or vals == sorted(vals, reverse=True)


def _realistic_extra_notes(stickiness):
    notes = [43, 45, 47, 48, 50, 52, 54, 55, 54, 52, 50, 48, 47, 45, 43]
    extra = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        x = np.concatenate([silence(0.2), sing(notes, vibrato_cents=50, legato=False, seed=seed,
                                               detune_cents=rng.uniform(-25, 25, len(notes))), silence(0.3)])
        an = Analyzer(SR)
        an.set_stickiness(stickiness)
        extra += max(0, len(note_ons(run_analyzer(an, x))) - len(notes))
    return extra


def _onset_ms(stickiness, f0=261.63):
    an = Analyzer(SR)
    an.set_stickiness(stickiness)
    x = np.concatenate([silence(0.2), voice(f0, 0.4), silence(0.2)])
    i = [i for i, e in run_analyzer(an, x) if e[0] == NOTE_ON][0]
    return (i - 0.2 * SR) / SR * 1000


def test_more_stickiness_means_fewer_extra_notes_but_slower_onsets():
    fast, mid, stable = (_realistic_extra_notes(s) for s in (0.0, 0.5, 1.0))
    print(f"extra notes on a wobbly detached scale: fast {fast}, mid {mid}, stable {stable}")
    assert fast >= mid >= stable
    t = [_onset_ms(s) for s in (0.0, 0.5, 1.0)]
    print(f"onset at 262 Hz: {t}")
    assert t[0] < t[1] < t[2]


# ------------------------------------------------------------------ octave / pitch on-off

def test_octave_shift_moves_output_notes():
    x = np.concatenate([silence(0.1), voice(220.0, 0.3), silence(0.1)])
    for octave in (-2, -1, 0, 1):
        an = Analyzer(SR)
        an.set_octave(octave)
        assert note_ons(run_analyzer(an, x)) == [57 + 12 * octave]


def test_changing_octave_releases_the_held_note():
    an = Analyzer(SR)
    run_analyzer(an, np.concatenate([silence(0.1), voice(220.0, 0.2)]))
    assert an.tracker.active == 57
    ev = an.set_octave(-1)
    assert (NOTE_OFF, 57, 0) in ev and an.tracker.active is None
    assert an.set_octave(-1) == []  # same octave again: nothing to release


def test_pitch_off_outputs_nothing_and_releases():
    an = Analyzer(SR)
    run_analyzer(an, np.concatenate([silence(0.1), voice(220.0, 0.2)]))
    ev = an.set_pitch_enabled(False)
    assert (NOTE_OFF, 57, 0) in ev
    assert run_analyzer(an, voice(330.0, 0.3)) == []
    an.set_pitch_enabled(True)
    assert 64 in note_ons(run_analyzer(an, np.concatenate([silence(0.1), voice(329.63, 0.3)])))


# ------------------------------------------------------------------ bend

def _bend_run(mode, f0, rng=2, stickiness=0.5, seconds=0.5):
    an = Analyzer(SR)
    an.set_stickiness(stickiness)
    an.set_bend(True, mode, rng)
    x = np.concatenate([silence(0.1), voice(f0, seconds), silence(0.1)])
    return run_analyzer(an, x, bends=True)


def test_bend_goes_out_before_its_note_on():
    ev = [e for _, e in _bend_run(TRUBEND, midi_to_hz(57.3))]
    first_on = next(k for k, e in enumerate(ev) if e[0] == NOTE_ON)
    assert ev[first_on - 1][0] == "bend"


def _bend_at(events, t):
    """Last bend value sent before time t (s)."""
    vals = [e[1] for i, e in events if e[0] == "bend" and i / SR <= t]
    return vals[-1] if vals else None


def test_trubend_follows_a_sharp_note():
    ev = _bend_run(TRUBEND, midi_to_hz(57.3))
    expected = 30 / 200 * 8191  # +30 cents on a +-2 semitone range
    got = _bend_at(ev, 0.45)
    assert abs(got - expected) < 1.5 / 200 * 8191 + 1, (got, expected)  # within ~1.5 cents


def test_intellibend_anchors_small_deviations():
    ev = [e for _, e in _bend_run(INTELLIBEND, midi_to_hz(57.3))]
    bends = [e[1] for e in ev if e[0] == "bend"]
    assert bends and all(abs(b) < 50 for b in bends), bends  # 30 cents is inside the dead zone: no bend


def test_bend_is_clamped_to_range():
    bp = BendProcessor(hop_ms=2.667)
    bp.configure(True, TRUBEND, 1)
    ev = bp.process(60.0 + 3.0, 60, new_note=True)  # 3 semitones above, range 1
    assert ev == [("bend", 8191, 0)]


def test_intellibend_follows_a_deliberate_bend():
    bp = BendProcessor(hop_ms=2.667)
    bp.configure(True, INTELLIBEND, 2)
    bp.process(60.0, 60, new_note=True)
    for _ in range(40):
        ev = bp.process(60.8, 60, new_note=False)  # 80 cents: beyond dead zone (40) + knee (30)
    assert bp.semitones == pytest.approx(0.8, abs=0.02)


def test_steady_note_sends_little_bend_traffic():
    ev = [e for _, e in _bend_run(TRUBEND, 220.0, seconds=2.0)]
    bends = [e for e in ev if e[0] == "bend"]
    assert len(bends) < 20, len(bends)  # ~750 hops; jitter-free tone should send almost nothing


def test_release_recentres_bend():
    an = Analyzer(SR)
    an.set_bend(True, TRUBEND, 2)
    run_analyzer(an, np.concatenate([silence(0.1), voice(midi_to_hz(57.4), 0.3)]))
    ev = an.release()
    assert ("bend", 0, 0) in ev and (NOTE_OFF, 57, 0) in ev


def test_bend_off_sends_no_bend():
    an = Analyzer(SR)
    an.set_bend(False, TRUBEND, 2)
    x = np.concatenate([silence(0.1), voice(midi_to_hz(57.4), 0.3)])
    assert all(e[0] != "bend" for _, e in run_analyzer(an, x, bends=True))


def test_midiout_resets_bend_on_note_release_and_panic():
    port = RecordingPort()
    m = MidiOut(port, "t")
    m.note_on(0, 60, 100)
    m.pitch_bend(0, 1000)
    m.all_notes_off()
    assert port.messages[-1].type == "pitchwheel" and port.messages[-1].pitch == 0
    port.messages.clear()
    m.panic()
    wheels = {msg.channel for msg in port.messages if msg.type == "pitchwheel" and msg.pitch == 0}
    assert wheels == set(range(16))


def test_single_frame_pitch_jump_does_not_swing_the_bend():
    bp = BendProcessor(hop_ms=2.667)
    bp.configure(True, TRUBEND, 2)
    bp.process(57.3, 57, new_note=True)
    for _ in range(10):
        bp.process(57.3, 57, new_note=False)
    assert bp.process(38.3, 57, new_note=False) == []  # one octave-off frame: ignored
    assert bp.semitones == pytest.approx(0.3, abs=0.02)


def test_a_real_jump_is_followed_after_confirmation():
    bp = BendProcessor(hop_ms=2.667)
    bp.configure(True, TRUBEND, 2)
    bp.process(57.0, 57, new_note=True)
    for _ in range(3):
        bp.process(58.5, 57, new_note=False)
    for _ in range(40):
        bp.process(58.5, 57, new_note=False)
    assert bp.semitones == pytest.approx(1.5, abs=0.05)
