"""Engine features: calibration measurements, input gain, pitch range,
Notes mode, performance settings (profiles), trigger output choice."""

import time

import numpy as np
import pytest

from voxmidi.audio.analyzer import Analyzer, KeySettings
from voxmidi.audio.engine import Engine, recommend_calibration
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.midi.output import MidiOut, RecordingPort

from .synth import SR, silence, voice
from .test_engine import FakeSD, RealtimeFeeder, wait_for


@pytest.fixture
def running(monkeypatch):
    fake = FakeSD()
    monkeypatch.setattr("voxmidi.audio.engine.sd", lambda: fake)
    port = RecordingPort()
    eng = Engine(midi=MidiOut(port, "rec"))
    eng.start()
    yield eng, fake, port
    eng.stop()


def realtime(eng, fake, x):
    """Feed audio at wall-clock speed so time-based measurements see it."""
    f = RealtimeFeeder(fake.stream.callback, x)
    f.start()
    f.join(timeout=len(x) / SR + 5)
    time.sleep(0.05)


# ------------------------------------------------------------------ recommendation maths

def test_recommendation_from_measurements():
    rec = recommend_calibration({"noise": {"floor_db": -62.0, "peak_db": -55.0},
                                 "low": {"hz": 98.0, "level_db": -38.0, "frames": 200},
                                 "high": {"hz": 560.0, "level_db": -30.0, "frames": 150}})
    assert rec["input_gain_db"] == 10.0
    assert rec["gate_db"] == -42.0  # floor -62 + 10 gain + 10 margin
    assert rec["fmin"] == pytest.approx(98 * 0.85, abs=0.1) and rec["fmax"] == pytest.approx(560 * 1.3, abs=0.1)
    assert rec["warnings"] == []


def test_noisy_room_and_quiet_voice_warn():
    rec = recommend_calibration({"noise": {"floor_db": -40.0, "peak_db": -30.0},
                                 "low": {"hz": 110.0, "level_db": -50.0, "frames": 50}})
    assert len(rec["warnings"]) == 2 and rec["gate_db"] == -30.0  # clamped


def test_measurements_without_voice_do_not_set_range():
    rec = recommend_calibration({"low": {"hz": 0.0, "level_db": -120.0, "frames": 0}})
    assert "fmin" not in rec and "input_gain_db" not in rec


# ------------------------------------------------------------------ live measurements

def test_measure_noise_low_high_through_the_engine(running):
    eng, fake, port = running
    eng.start_measure("noise", 1.0)
    realtime(eng, fake, silence(1.4, noise_db=-65))
    assert wait_for(lambda: eng.snapshot().measuring is None, 2.0)
    eng.start_measure("low", 1.0)
    realtime(eng, fake, voice(110.0, 1.4, amp=0.05))
    assert wait_for(lambda: eng.snapshot().measuring is None, 2.0)
    eng.start_measure("high", 1.0)
    realtime(eng, fake, voice(440.0, 1.4, amp=0.05))
    assert wait_for(lambda: eng.snapshot().measuring is None, 2.0)
    m = dict(eng.snapshot().measurements)
    assert m["noise"]["floor_db"] < -55
    assert abs(m["low"]["hz"] - 110) < 5 and abs(m["high"]["hz"] - 440) < 15
    rec = eng.apply_calibration()
    assert wait_for(lambda: eng.snapshot().fmin == pytest.approx(rec["fmin"]), 1.0)  # applied on the analysis thread
    st = eng.snapshot()
    assert st.fmax == pytest.approx(rec["fmax"])
    assert st.input_gain_db == rec["input_gain_db"] > 0  # amp 0.05 is quiet
    assert eng.gate_db == rec["gate_db"]


def test_measure_needs_a_running_engine_and_valid_kind(running):
    with pytest.raises(RuntimeError):
        Engine().start_measure("noise")
    eng, fake, port = running
    with pytest.raises(ValueError):
        eng.start_measure("loud")


# ------------------------------------------------------------------ gain and range

def test_input_gain_lifts_a_quiet_voice_over_the_gate(running):
    eng, fake, port = running
    # a quiet mic in a quiet room: the voice is ~-60 dBFS but well above the noise
    quiet = np.concatenate([silence(0.2, noise_db=-95), voice(220.0, 0.6, amp=0.002, noise_db=-95),
                            silence(0.3, noise_db=-95)])
    realtime(eng, fake, quiet)
    assert not [m for m in port.messages if m.type == "note_on"]
    eng.set_input_gain_db(20.0)
    realtime(eng, fake, quiet)
    assert wait_for(lambda: any(m.type == "note_on" for m in port.messages), 1.0)


def test_pitch_range_validation_and_latency_benefit():
    eng = Engine()
    for bad in ((30, 500), (200, 300), (100, 5000), ("x", 500)):
        with pytest.raises(ValueError):
            eng.set_pitch_range(*bad)
    eng.set_pitch_range(150.0, 1200.0)
    assert (eng.config.fmin, eng.config.fmax) == (150.0, 1200.0)
    # a higher floor shortens the analysis window -> earlier note-on for a 260 Hz note
    from .synth import run_analyzer
    from voxmidi.dsp.tracker import NOTE_ON
    x = np.concatenate([silence(0.2), voice(261.63, 0.3), silence(0.1)])
    t = {}
    for fmin in (70.0, 150.0):
        an = Analyzer(SR, fmin=fmin, fmax=1200.0)
        t[fmin] = [i for i, e in run_analyzer(an, x) if e[0] == NOTE_ON][0]
    assert t[150.0] <= t[70.0]


# ------------------------------------------------------------------ Notes mode

def test_notes_mode_locks_to_the_sung_notes(running):
    eng, fake, port = running
    eng.start_note_collect()
    tune = [64, 62, 60, 62, 64, 64, 64, 62, 62, 62, 64, 67, 67]  # Mary: E D C D E E E D D D E G G
    parts = [silence(0.2)]
    for m in tune:
        parts += [voice(midi_to_hz(m - 12), 0.3), silence(0.08)]
    realtime(eng, fake, np.concatenate(parts))
    assert wait_for(lambda: set(eng.snapshot().note_collect_pcs) >= {0, 2, 4, 7}, 2.0)
    pcs = eng.stop_note_collect()
    assert set(pcs) == {0, 2, 4, 7}
    assert wait_for(lambda: eng.snapshot().key_scale == "Custom", 1.0)
    st = eng.snapshot()
    assert [i for i in range(12) if st.key_custom[i]] == [0, 2, 4, 7] and not st.auto_key


def test_notes_mode_with_nothing_sung_changes_nothing():
    eng = Engine()
    eng.start_note_collect()
    assert eng.stop_note_collect() == () and eng.snapshot().key_scale == "Chromatic"


# ------------------------------------------------------------------ performance settings

def test_performance_settings_round_trip_and_all_or_nothing():
    a = Engine()
    a.set_key(KeySettings(2, "Dorian", None, frozenset({4}), frozenset({62})))
    a.set_octave(-1)
    a.set_stickiness(0.8)
    a.set_bend(True, "trubend", 5)
    a.set_gate_db(-44.0)
    a.set_input_gain_db(6.0)
    a.set_pitch_range(90.0, 900.0)
    a.set_melody_channel(3)
    d = a.performance_settings()
    b = Engine()
    b.load_performance_settings(d)
    assert b.performance_settings() == d
    before = b.performance_settings()
    for bad in ({"fmin": 10}, {"bend": {"mode": "wobble"}}, {"key": {"scale": "Nope"}}, {"octave": "x"},
                {"pitch_enabled": "yes"}, {"key": [1, 2]}):
        with pytest.raises((ValueError, TypeError)):
            b.load_performance_settings({**d, **bad})
        assert b.performance_settings() == before


# ------------------------------------------------------------------ trigger output choice

def test_trigger_output_setting_validates_and_round_trips():
    eng = Engine()
    tid = eng.add_trigger("kick")
    with pytest.raises(ValueError):
        eng.set_trigger(tid, output="speakers")
    with pytest.raises(ValueError):
        eng.set_trigger(tid, sample="tuba")
    eng.set_trigger(tid, output="both", sample="kick")
    info = eng.snapshot().triggers[0]
    assert (info.output, info.sample) == ("both", "kick")
    d = eng.trigger_bank.to_dict()
    e2 = Engine()
    e2.trigger_bank.load_dict(d)
    t = e2.trigger_bank.get(tid)
    assert (t.output, t.sample) == ("both", "kick")


def test_rerunning_setup_keeps_the_gain_relative():
    """Levels are measured AFTER the current gain: with +10 dB already applied and the
    voice now at -24 dBFS, the recommendation must stay at +10, not drop to 0."""
    rec = recommend_calibration({"low": {"hz": 100.0, "level_db": -24.0, "frames": 100},
                                 "noise": {"floor_db": -60.0, "peak_db": -50.0}}, current_gain_db=10.0)
    assert rec["input_gain_db"] == 10.0 and rec["gate_db"] == -50.0


def test_clear_measurements_and_blocksize_validation():
    eng = Engine()
    eng._measured = {"noise": {"floor_db": -60.0, "peak_db": -50.0}}
    eng.clear_measurements()
    assert eng.calibration_recommendation() == {"warnings": []}
    with pytest.raises(ValueError):
        eng.set_blocksize(100)
    eng.set_blocksize(256)
    assert eng.config.blocksize == 256
