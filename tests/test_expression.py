"""Formants, vowel levels, calibration, CC mapping, envelope, MIDI learn."""

import time

import numpy as np
import pytest

from voxmidi.audio.engine import Engine
from voxmidi.expression.formants import FormantTracker
from voxmidi.expression.trackers import (CC_EVENT, VOWELS, CCMapper, ExpressionProcessor, TrackerConfig,
                                         VowelModel)
from voxmidi.midi.output import MidiOut, RecordingPort

from .synth import SR, VOWEL_FORMANTS, silence, vowel


def run(ep, x, voiced=True, level_db=-20.0):
    ev = []
    for i in range(0, len(x) - 127, 128):
        ev += ep.process(x[i:i + 128], voiced, level_db)
    return ev


def mean_levels(ep, x):
    acc = {v: [] for v in VOWELS}
    for i in range(0, len(x) - 127, 128):
        ep.process(x[i:i + 128], True, -20.0)
        if i > 0.3 * SR:
            for v in VOWELS:
                acc[v].append(ep.raw[v])
    return {v: float(np.mean(acc[v])) for v in VOWELS}


# ------------------------------------------------------------------ formants

@pytest.mark.parametrize("v", VOWELS)
@pytest.mark.parametrize("who,f0", [("male", 110), ("male", 170), ("female", 210), ("female", 260)])
def test_formants_within_15_percent(v, who, f0):
    ft = FormantTracker(SR)
    x = vowel(f0, f"{v}/{who}", 0.6, seed=f0)
    est = [e for e in (ft.estimate(x[:k]) for k in range(2400, len(x), 960)) if e]
    assert len(est) > 10
    f1, f2 = np.median([e[0] for e in est]), np.median([e[1] for e in est])
    t1, t2 = VOWEL_FORMANTS[v][who][:2]
    assert abs(f1 - t1) / t1 < 0.15 and abs(f2 - t2) / t2 < 0.15, (f1, f2, t1, t2)


def test_formant_estimate_is_fast_enough():
    ft = FormantTracker(SR)
    x = vowel(150, "aaa/male", 0.1)
    ft.estimate(x)
    t = time.perf_counter()
    for _ in range(200):
        ft.estimate(x)
    us = (time.perf_counter() - t) / 200 * 1e6
    print(f"formant estimate {us:.0f} us (50/s -> {us * 50 / 1e4:.2f}% of a core)")
    assert us < 1000


# ------------------------------------------------------------------ vowels

@pytest.mark.parametrize("v", VOWELS)
@pytest.mark.parametrize("who,f0", [("male", 120), ("female", 240)])
def test_default_model_picks_the_sung_vowel(v, who, f0):
    lv = mean_levels(ExpressionProcessor(SR, 128), vowel(f0, f"{v}/{who}", 0.8, seed=3))
    assert max(lv, key=lv.get) == v and lv[v] > 0.6, lv


def test_calibration_rescues_an_unusual_voice():
    """A voice whose formants sit 25% higher (e.g. a child): defaults confuse it,
    two seconds of each vowel fix it."""
    shifted = {v: tuple(f * 1.25 for f in VOWEL_FORMANTS[v]["female"]) for v in VOWELS}
    before = {v: mean_levels(ExpressionProcessor(SR, 128), vowel(250, shifted[v], 0.8, seed=5)) for v in VOWELS}
    wrong_before = sum(max(lv, key=lv.get) != v or lv[v] < 0.5 for v, lv in before.items())
    model = VowelModel()
    for v in VOWELS:
        ep = ExpressionProcessor(SR, 128, model=model)
        ep.start_capture()
        run(ep, vowel(250, shifted[v], 2.0, seed=7))
        model.calibrate(v, ep.stop_capture())
    after = {v: mean_levels(ExpressionProcessor(SR, 128, model=model), vowel(250, shifted[v], 0.8, seed=9))
             for v in VOWELS}
    print("before", {v: round(lv[v], 2) for v, lv in before.items()}, "after", {v: round(lv[v], 2) for v, lv in after.items()})
    assert wrong_before >= 1
    assert all(max(lv, key=lv.get) == v and lv[v] > 0.7 for v, lv in after.items())


def test_calibration_needs_enough_frames():
    with pytest.raises(ValueError):
        VowelModel().calibrate("aaa", [(700.0, 1100.0)] * 3)


def test_unvoiced_vowel_levels_fall_to_zero():
    ep = ExpressionProcessor(SR, 128)
    run(ep, vowel(130, "aaa/male", 0.5))
    assert ep.mappers["aaa"].value > 0.5
    run(ep, silence(0.5), voiced=False)
    assert ep.mappers["aaa"].value < 0.02


def test_vowel_model_round_trips():
    m = VowelModel()
    m.calibrate("eee", [(300.0 + i, 2400.0 + 5 * i) for i in range(20)])
    m2 = VowelModel()
    m2.load_dict(m.to_dict())
    assert m2.centroids["eee"] == m.centroids["eee"] and m2.centroids["eee"].calibrated


# ------------------------------------------------------------------ CC mapping

def test_mapping_range_invert_and_output_range():
    m = CCMapper(TrackerConfig(enabled=True, in_min=0.2, in_max=0.8, out_min=20, out_max=100, smoothing_ms=0), 2.67)
    assert m.update(0.5, 10) == 60
    assert m.update(1.0, 10) == 100
    assert m.update(0.0, 10) == 20
    m.config.invert = True
    assert m.update(0.0, 10) == 100


def test_smoothing_time_constant():
    m = CCMapper(TrackerConfig(enabled=True, smoothing_ms=30), 2.67)
    for _ in range(int(30 / 2.67)):
        m.update(1.0, 2.67)
    assert 0.55 < m.value < 0.7  # ~63% after one time constant


def test_sends_only_on_change_and_respects_disabled_and_hold():
    m = CCMapper(TrackerConfig(enabled=True, smoothing_ms=0), 2.67)
    assert m.update(0.5, 10) == 64
    assert m.update(0.5, 10) is None  # unchanged
    m.config.enabled = False
    assert m.update(1.0, 10) is None
    m.config.enabled = True
    m.hold_ms = 50
    assert all(m.update(0.0, 10) is None for _ in range(5))  # learn hold
    assert m.update(0.0, 10) == 0


def test_envelope_follows_loudness():
    ep = ExpressionProcessor(SR, 128, {"env": TrackerConfig(enabled=True, cc=11, in_min=-55, in_max=-15, smoothing_ms=0)})
    vals = []
    t = np.arange(int(0.2 * SR)) / SR
    for db in (-60.0, -35.0, -12.0):
        rms_amp = 10 ** (db / 20) * np.sqrt(2)  # sine amplitude with that RMS
        x = (rms_amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        ev = run(ep, x, voiced=False, level_db=db)
        vals.append([e[2] for e in ev if e[0] == CC_EVENT and e[1] % 128 == 11][-1])
    assert vals[0] == 0 and vals[2] == 127 and 0 < vals[1] < 127, vals


def test_envelope_does_not_flood_on_a_held_note():
    """Hysteresis + 25 ms window: a held 130 Hz note used to send ~124 CC/s."""
    ep = ExpressionProcessor(SR, 128, {"env": TrackerConfig(enabled=True, cc=11)})
    run(ep, vowel(130, "aaa/male", 0.5))
    ev = run(ep, vowel(130, "aaa/male", 2.0, vibrato_cents=15, seed=4)[int(0.3 * SR):])
    rate = sum(1 for e in ev if e[0] == CC_EVENT) / 1.7
    print(f"env CC on a held note: {rate:.1f}/s")
    assert rate <= 10


def test_enabled_vowel_tracker_emits_cc_on_its_channel():
    ep = ExpressionProcessor(SR, 128, {"aaa": TrackerConfig(enabled=True, cc=74, channel=3, in_min=0.2, in_max=0.9)})
    ev = run(ep, vowel(130, "aaa/male", 0.6))
    ccs = [e for e in ev if e[0] == CC_EVENT and e[1] == 3 * 128 + 74]
    assert ccs and max(e[2] for e in ccs) > 100
    assert not any(e[1] % 128 in (71, 1) for e in ev if e[0] == CC_EVENT)  # disabled trackers are silent


def test_trackers_are_off_by_default():
    ev = run(ExpressionProcessor(SR, 128), vowel(130, "aaa/male", 0.4))
    assert [e for e in ev if e[0] == CC_EVENT] == []


# ------------------------------------------------------------------ engine API

def test_engine_validates_tracker_settings():
    eng = Engine()
    with pytest.raises(ValueError):
        eng.set_tracker("xyz", cc=3)
    with pytest.raises(ValueError):
        eng.set_tracker("aaa", colour="red")
    for bad in (dict(cc=300), dict(cc=120), dict(in_min="abc"), dict(in_max=None), dict(enabled="false"),
                dict(smoothing_ms=float("nan"))):
        with pytest.raises(ValueError):
            eng.set_tracker("aaa", **bad)
    eng.set_tracker("aaa", cc=119, channel=-4, out_max=999)
    c = eng.tracker_configs["aaa"]
    assert (c.cc, c.channel, c.out_max) == (119, 0, 127)


def test_calibration_needs_a_running_engine():
    with pytest.raises(RuntimeError):
        Engine().calibrate_vowel("aaa")


def test_midi_learn_sweeps_the_trackers_cc():
    port = RecordingPort()
    eng = Engine(midi=MidiOut(port, "rec"))
    eng.set_tracker("ooo", cc=20, channel=2)
    eng.midi_learn("ooo", seconds=0.2)
    t0 = time.time()
    while eng.snapshot().midi_learn is not None and time.time() - t0 < 3:
        time.sleep(0.02)
    vals = [m.value for m in port.messages if m.type == "control_change" and m.control == 20 and m.channel == 2]
    assert vals[0] == 0 and 127 in vals and vals[-1] == 0 and len(vals) > 20


def test_tracker_settings_round_trip():
    a = Engine()
    a.set_tracker("env", enabled=True, cc=7, in_min=-60, invert=True)
    a.vowel_model.calibrate("ooo", [(350.0 + i, 900.0 + i) for i in range(15)])
    b = Engine()
    b.load_tracker_settings(a.tracker_settings())
    assert b.tracker_configs["env"] == a.tracker_configs["env"]
    assert b.vowel_model.centroids["ooo"] == a.vowel_model.centroids["ooo"]


def test_expression_cost_per_hop():
    ep = ExpressionProcessor(SR, 128, {v: TrackerConfig(enabled=True) for v in ("aaa", "ooo", "eee", "env")})
    x = vowel(150, "aaa/male", 2.0)
    run(ep, x[:SR // 2])
    t = time.perf_counter()
    run(ep, x)
    per_hop = (time.perf_counter() - t) / (len(x) // 128) * 1e6
    print(f"expression trackers: {per_hop:.0f} us per hop on average ({per_hop / 2667 * 100:.1f}% of a core)")
    assert per_hop < 200
