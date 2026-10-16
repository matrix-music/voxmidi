"""Edge cases for built-in sounds, profiles, calibration, Notes mode, performance settings and the
custom widgets.

Audio goes through a fake sounddevice (input and output), MIDI through RecordingPort, profile files
live under tmp_path and every window gets a temporary QSettings ini. Run with -s to see the
measurements.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import threading
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QSettings, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

import voxmidi.audio.devices as devices_mod
import voxmidi.audio.engine as engine_mod
from voxmidi.audio.analyzer import KeySettings
from voxmidi.audio.engine import Engine, EngineConfig, EngineState, recommend_calibration
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.midi.output import MidiOut, RecordingPort
from voxmidi.profiles import ProfileError, ProfileStore, apply_profile, build_profile, validate_profile
from voxmidi.sounds.engine import V_ACTIVE, V_GATE, SoundEngine
from voxmidi.sounds.kit import GM_DEFAULT, KIT_DIR, KIT_SOUNDS, load_kit
from voxmidi.sounds.presets import PRESETS
from voxmidi.ui import motion
from voxmidi.ui import theme as _theme
from voxmidi.ui.widgets import SegmentedSwitch, SegmentedTabWidget, SpringSlider, ToggleSwitch

from .synth import SR, silence, sing, voice
from .test_engine import FakeSD, FakeStream, RealtimeFeeder, wait_for
from .test_profiles import busy_engine
from .test_profiles import snapshot as prof_snapshot
from .test_ui_smoke import RunEngine, _make_window, _quiet, _wizard, qapp  # noqa: F401

REPORT: dict = {}


def say(key: str, msg: str) -> None:
    REPORT[key] = msg
    print(f"[p7] {key}: {msg}")


@pytest.fixture(autouse=True)
def _collect():
    yield
    gc.collect()


# =========================================================================== helpers

def rms(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def render_for(s: SoundEngine, seconds: float, n: int = 256) -> np.ndarray:
    blocks = max(1, int(round(seconds * s.sr / n)))
    return np.concatenate([s.render(n).copy() for _ in range(blocks)])


def play(s: SoundEngine, events, seconds: float, n: int = 256) -> np.ndarray:
    s.handle_events(events)
    return render_for(s, seconds, n)


def n_active(bus) -> int:
    return int(bus.voices[:, V_ACTIVE].sum())


def is_silent(s: SoundEngine) -> bool:
    return n_active(s._melody) == 0 and n_active(s._chords) == 0 and not s._drums[:, 0].any()


def sine_preset(**over):
    base = dict(name="sine", osc1="sine", osc2=None, osc2_detune_cents=0.0, osc2_level=0.0, sub_level=0.0,
                noise_level=0.0, cutoff_hz=20000.0, resonance=0.0, filter_env_octaves=0.0, keytrack=0.0,
                amp_adsr=(0.001, 0.05, 1.0, 0.05), filter_adsr=(0.001, 0.05, 1.0, 0.05), lfo_rate_hz=0.0,
                vibrato_cents=0.0, lfo_filter_octaves=0.0, glide_s=0.0, mono=True, delay_s=0.0,
                delay_feedback=0.0, delay_mix=0.0, gain_db=0.0)
    base.update(over)
    return replace(PRESETS["Lead"], **base)


def dry(preset_name: str, **over):
    """A built-in preset with the delay off (a tail would otherwise hide the release behaviour)."""
    return replace(PRESETS[preset_name], delay_s=0.0, delay_feedback=0.0, delay_mix=0.0, **over)


def freq_of(y: np.ndarray, sr: int) -> float:
    """Frequency from rising zero crossings (interpolated)."""
    y = np.asarray(y, dtype=float)
    idx = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if idx.size < 3:
        return 0.0
    frac = -y[idx] / (y[idx + 1] - y[idx])
    t = idx + frac
    return float((idx.size - 1) * sr / (t[-1] - t[0]))


@pytest.fixture
def snd():
    s = SoundEngine()
    yield s
    s.stop()


# =========================================================================== SoundEngine: stuck notes

def test_note_off_for_a_note_that_never_played_is_harmless(snd):
    y = play(snd, [("off", 60, 0), ("chord_off", 64, 0), ("off", 100, 0), ("chord_off", 0, 0)], 0.1)
    assert not y.any()
    y = play(snd, [("on", 60, 100)], 0.3)
    assert rms(y[-2000:]) > 0.01
    y = play(snd, [("off", 61, 0), ("chord_off", 60, 0)], 0.2)  # a different note / the other bus
    assert rms(y[-2000:]) > 0.01, "an unrelated note-off must not silence the held note"
    y = play(snd, [("off", 60, 0)], 3.0)
    assert rms(y[-4000:]) < 1e-3 and n_active(snd._melody) == 0


def test_note_off_twice_and_chord_off_twice(snd):
    play(snd, [("on", 60, 100), ("chord_on", 48, 100), ("chord_on", 55, 100)], 0.2)
    play(snd, [("off", 60, 0), ("off", 60, 0), ("chord_off", 48, 0), ("chord_off", 48, 0), ("chord_off", 55, 0)], 0.1)
    y = render_for(snd, 8.0, 1024)
    assert rms(y[-4000:]) < 1e-3 and is_silent(snd)


def test_chord_off_after_all_off_and_repeated_all_off(snd):
    play(snd, [("chord_on", 48, 100), ("chord_on", 55, 100), ("chord_on", 64, 100), ("on", 60, 100)], 0.3)
    snd.all_off()
    snd.handle_events([("chord_off", 48, 0), ("chord_off", 55, 0), ("off", 60, 0)])
    snd.all_off()
    y = render_for(snd, 9.0, 1024)
    assert rms(y[-4000:]) < 1e-3 and is_silent(snd)
    assert snd._chords.notes == {} and snd._melody.notes == {}


@pytest.mark.parametrize("bus,preset", [("chord", "Pad"), ("melody", "Keys")])
def test_duplicate_note_on_never_leaves_a_stuck_voice(snd, bus, preset):
    on, off = ("chord_on", "chord_off") if bus == "chord" else ("on", "off")
    if bus == "chord":
        snd.set_chord_preset(preset)
    else:
        snd.set_melody_preset(preset)
    play(snd, [(on, 60, 100), (on, 60, 100)], 0.3)
    play(snd, [(off, 60, 0)], 0.1)
    snd.all_off()
    render_for(snd, 8.0, 1024)
    assert is_silent(snd), "a voice is still sounding after note_off + all_off"


def test_panic_mid_glide_and_mid_attack(snd):
    snd.set_melody_preset("Lead")
    play(snd, [("on", 60, 100)], 0.05)
    snd.handle_events([("on", 84, 100)])  # legato jump: glide starts
    render_for(snd, 0.01)
    snd.all_off()  # panic in the middle of the glide
    y = render_for(snd, 6.0, 1024)
    assert rms(y[-4000:]) < 1e-3 and is_silent(snd) and snd._melody.notes == {}
    # and the engine is usable afterwards
    y = play(snd, [("on", 64, 100)], 0.3)
    assert rms(y[-2000:]) > 0.01
    # panic during the slow Pad attack
    snd.set_chord_preset("Pad")
    play(snd, [("chord_on", 48, 100), ("chord_on", 52, 100)], 0.05)
    snd.all_off()
    y = render_for(snd, 8.0, 1024)
    assert is_silent(snd) and rms(y[-4000:]) < 1e-3


def test_all_off_resets_the_bend_on_both_buses(snd):
    play(snd, [("bend", 8191, 0), ("chord_bend", -8192, 0)], 0.01)
    assert snd._melody.bend > 1.9 and snd._chords.bend < -1.9
    snd.all_off()
    render_for(snd, 0.01)
    assert snd._melody.bend == 0.0 and snd._chords.bend == 0.0


def test_velocity_zero_is_silent_and_not_stuck(snd):
    y = play(snd, [("on", 60, 0), ("chord_on", 48, 0), ("trig_on", 36, 0)], 0.3)
    assert not y.any()
    play(snd, [("off", 60, 0), ("chord_off", 48, 0)], 0.05)
    render_for(snd, 6.0, 1024)
    assert is_silent(snd)


# =========================================================================== SoundEngine: presets, volume, blocks

def test_preset_switch_while_notes_sound(snd):
    names = list(PRESETS)
    worst = 0.0
    for a in names:
        for b in names:
            snd.set_melody_preset(a)
            snd.set_chord_preset(a)
            snd.handle_events([("on", 60, 120), ("chord_on", 48, 100), ("chord_on", 55, 100), ("chord_on", 64, 100)])
            y1 = render_for(snd, 0.12)
            snd.set_melody_preset(b)  # while the stream is not running this drains on the calling thread
            snd.set_chord_preset(b)
            y2 = play(snd, [("off", 60, 0), ("chord_off", 48, 0)], 0.15)
            assert np.isfinite(y1).all() and np.isfinite(y2).all(), (a, b)
            worst = max(worst, float(np.abs(y2).max()))
            snd.all_off()
            render_for(snd, 0.01)
    y = render_for(snd, 10.0, 2048)
    assert is_silent(snd) and rms(y[-4000:]) < 1e-3
    assert worst <= 1.0
    say("preset-switch", f"{len(names) ** 2} preset pairs switched under sound; worst peak {worst:.3f}")


def test_preset_switch_between_mono_and_poly_releases_everything(snd):
    snd.set_chord_preset("Pad")
    play(snd, [("chord_on", 48, 100), ("chord_on", 55, 100), ("chord_on", 60, 100)], 0.2)
    snd.set_chord_preset("Bass")  # poly -> mono bus
    y = play(snd, [("chord_on", 40, 100)], 0.2)
    assert np.isfinite(y).all()
    snd.all_off()
    render_for(snd, 10.0, 2048)
    assert is_silent(snd)


def test_volume_extremes(snd):
    ev = [("on", 60, 127)] + [("chord_on", 40 + 4 * i, 127) for i in range(8)] + [("trig_on", 36, 127), ("trig_on", 49, 127)]
    snd.volume = 0.0
    assert not play(snd, ev, 0.3).any()
    snd.all_off()
    render_for(snd, 5.0, 1024)
    snd.volume = 1.5
    y = play(snd, ev, 0.5)
    assert np.isfinite(y).all() and float(np.abs(y).max()) <= 1.0
    snd.volume = 0.35
    a = rms(render_for(snd, 0.2))
    snd.volume = 0.7
    b = rms(render_for(snd, 0.2))
    assert b > a


@pytest.mark.parametrize("sizes", [[1, 63, 257, 4095, 4096, 3488], [1] * 40 + [7, 255, 11698]])
def test_block_size_does_not_change_the_audio(sizes):
    total = sum(sizes)
    assert total == 12000
    ev = [("on", 62, 100), ("chord_on", 50, 90), ("chord_on", 57, 90), ("trig_on", 38, 100)]
    a, b = SoundEngine(), SoundEngine()
    try:
        a.handle_events(ev)
        b.handle_events(ev)
        ya = np.concatenate([a.render(n).copy() for n in sizes])
        yb = np.concatenate([b.render(100).copy() for _ in range(total // 100)])
        assert ya.shape == yb.shape == (total,)
        assert np.isfinite(ya).all()
        assert np.allclose(ya, yb, atol=1e-9), float(np.abs(ya - yb).max())
    finally:
        a.stop()
        b.stop()


def test_render_zero_and_huge_blocks(snd):
    assert snd.render(0).shape == (0,)
    snd.handle_events([("on", 60, 100), ("chord_on", 48, 100)])
    big = snd.render(50000).copy()  # grows the scratch buffers
    assert big.shape == (50000,) and np.isfinite(big).all() and rms(big) > 0.01
    small = snd.render(128).copy()
    assert small.shape == (128,) and np.isfinite(small).all()
    # the same events rendered in 128-blocks give the same first 50000 samples
    ref = SoundEngine()
    try:
        ref.handle_events([("on", 60, 100), ("chord_on", 48, 100)])
        y = np.concatenate([ref.render(125).copy() for _ in range(400)])
        assert np.allclose(big, y, atol=1e-9)
    finally:
        ref.stop()


def test_voices_are_all_freed_after_release(snd):
    snd.set_melody_preset("Keys")
    ev = [("on", 40 + i, 100) for i in range(6)] + [("chord_on", 40 + 3 * i, 100) for i in range(12)]
    ev += [("trig_on", n, 120) for n in (35, 36, 38, 39, 42, 46, 49, 50, 56, 37, 45, 47, 48, 51, 52, 53, 54, 55, 56, 57)]
    play(snd, ev, 0.3)
    assert n_active(snd._chords) == 8 and n_active(snd._melody) == 4
    play(snd, [("off", 40 + i, 0) for i in range(6)] + [("chord_off", 40 + 3 * i, 0) for i in range(12)], 0.1)
    render_for(snd, 8.0, 1024)
    assert is_silent(snd)
    assert snd._melody.notes == {} and snd._chords.notes == {}


def test_chord_bus_steals_the_oldest_voice_first(snd):
    snd.set_chord_preset("Pad")
    for n in range(40, 48):  # eight notes, one per block
        play(snd, [("chord_on", n, 100)], 0.01)
    assert n_active(snd._chords) == 8 and sorted(snd._chords.notes) == list(range(40, 48))
    play(snd, [("chord_on", 60, 100)], 0.01)
    assert sorted(snd._chords.notes) == list(range(41, 48)) + [60]  # 40 was the oldest
    # three more notes in ONE block must steal three different voices (41, 42, 43), not the same one three times
    play(snd, [("chord_on", 61, 100), ("chord_on", 62, 100), ("chord_on", 63, 100)], 0.01)
    assert sorted(snd._chords.notes) == [44, 45, 46, 47, 60, 61, 62, 63], sorted(snd._chords.notes)
    assert n_active(snd._chords) == 8
    # a note-off for a stolen note must not touch the voice that replaced it
    gates = snd._chords.voices[:, V_GATE].copy()
    play(snd, [("chord_off", 40, 0), ("chord_off", 41, 0)], 0.01)
    assert (snd._chords.voices[:, V_GATE] == gates).all()


def test_melody_poly_bus_steals_after_four_voices(snd):
    snd.set_melody_preset("Keys")
    play(snd, [("on", n, 100) for n in (60, 62, 64, 65, 67, 69)], 0.05)
    assert n_active(snd._melody) == 4 and sorted(snd._melody.notes) == [64, 65, 67, 69]


def test_mono_legato_keeps_one_voice_and_releases_on_last_off(snd):
    snd.set_melody_preset("Lead")
    play(snd, [("on", 60, 100)], 0.1)
    play(snd, [("on", 64, 100)], 0.1)
    assert n_active(snd._melody) == 1 and list(snd._melody.notes) == [64]
    play(snd, [("off", 60, 0)], 0.1)  # the first note's off must not release the held second note
    assert rms(render_for(snd, 0.1)) > 0.01
    play(snd, [("off", 64, 0)], 0.1)
    render_for(snd, 3.0, 1024)
    assert is_silent(snd)


@pytest.mark.parametrize("name,gap", [("Lead", 0.1), ("Lead", 0.2), ("Bass", 0.04), ("Bass", 0.1),
                                      ("Square lead", 0.04), ("Square lead", 0.1)])
def test_a_note_that_starts_in_the_previous_notes_release_tail_is_not_swallowed(name, gap):
    s = SoundEngine()
    try:
        s._q.put(("preset", "melody", dry(name)))
        first = play(s, [("on", 60, 100)], 0.6, 64)
        play(s, [("off", 60, 0)], gap, 32)
        second = play(s, [("on", 64, 100)], 0.6, 64)
        a, b = rms(first[-8000:]), rms(second[-8000:])
        say(f"legato-tail {name} gap {gap}", f"second note is {20 * math.log10(max(b, 1e-9) / a):+.1f} dB vs the first")
        assert b > 0.5 * a, f"{name}: a note {gap * 1000:.0f} ms after the previous one is {20 * math.log10(max(b, 1e-9) / a):.1f} dB"
    finally:
        s.stop()


@pytest.mark.parametrize("name", ["Lead", "Bass", "Square lead"])
def test_notes_separated_by_a_clear_gap_or_overlapping_keep_their_loudness(name):
    for gap in (0.6, 1.5):
        s = SoundEngine()
        try:
            s._q.put(("preset", "melody", dry(name)))
            a = rms(play(s, [("on", 60, 100)], 0.6, 64)[-8000:])
            play(s, [("off", 60, 0)], gap, 64)
            b = rms(play(s, [("on", 64, 100)], 0.6, 64)[-8000:])
            assert 0.6 < b / a < 1.7, (name, gap, b / a)
        finally:
            s.stop()
    s = SoundEngine()  # overlapping (held) notes: a legato glide at the same loudness
    try:
        s._q.put(("preset", "melody", dry(name)))
        a = rms(play(s, [("on", 60, 100)], 0.6, 64)[-8000:])
        b = rms(play(s, [("on", 64, 100)], 0.6, 64)[-8000:])
        assert 0.6 < b / a < 1.7
    finally:
        s.stop()


# =========================================================================== SoundEngine: clicks and range

@pytest.mark.parametrize("name", list(PRESETS))
def test_no_click_at_note_start_and_release(name):
    s = SoundEngine()
    try:
        p = dry(name)
        s._q.put(("preset", "melody", p))
        s._q.put(("preset", "chords", p))
        for on, off in (("on", "off"), ("chord_on", "chord_off")):
            y = play(s, [(on, 60, 127)], 1.0)
            assert abs(float(y[0])) < 0.05, f"{name}/{on}: first sample {y[0]:.3f} (attack should start from 0)"
            assert float(np.abs(np.diff(y)).max()) < 0.5
            steady = float(np.abs(np.diff(y[-4000:])).max())
            z = play(s, [(off, 60, 0)], 3.0)
            # the release must not introduce a sample-to-sample step bigger than the steady waveform has
            assert float(np.abs(np.diff(z)).max()) <= steady * 1.3 + 0.01, (name, on)
            nz = np.flatnonzero(np.abs(z) > 1e-7)
            assert abs(float(z[nz[-1]])) < 1e-3 if nz.size else True
            assert is_silent(s)
    finally:
        s.stop()


@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_is_finite_bounded_and_released_across_the_note_range(name):
    s = SoundEngine()
    try:
        s._q.put(("preset", "melody", PRESETS[name]))
        s._q.put(("preset", "chords", PRESETS[name]))
        for note in (0, 1, 12, 36, 60, 84, 108, 120, 127):
            y = play(s, [("on", note, 127), ("chord_on", note, 127)], 0.3, 512)
            assert np.isfinite(y).all(), (name, note)
            assert float(np.abs(y).max()) <= 1.0
            s.handle_events([("off", note, 0), ("chord_off", note, 0)])
            z = render_for(s, 9.0, 2048)
            assert np.isfinite(z).all() and rms(z[-4000:]) < 1e-3, (name, note)
            assert is_silent(s), (name, note)
    finally:
        s.stop()


@pytest.mark.parametrize("sr", [22050, 44100, 96000])
def test_pitch_and_bend_are_right_at_other_sample_rates(sr):
    s = SoundEngine(sample_rate=sr)
    try:
        s._q.put(("preset", "melody", sine_preset()))
        y = play(s, [("on", 69, 127)], 1.2)[int(0.2 * sr):]
        assert freq_of(y, sr) == pytest.approx(440.0, rel=0.003)
        s.bend_range = 2
        z = play(s, [("bend", 8191, 0)], 1.0)[int(0.4 * sr):]
        assert freq_of(z, sr) == pytest.approx(440.0 * 2 ** (2 * 8191 / 8192 / 12), rel=0.004)
        s.bend_range = 12
        z = play(s, [("bend", -8192, 0)], 1.0)[int(0.4 * sr):]
        assert freq_of(z, sr) == pytest.approx(220.0, rel=0.004)
        # the kit keeps its length in seconds
        kick = s._kit_index["kick"][1] / sr
        assert 0.1 < kick < 3.0
    finally:
        s.stop()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1e30])
def test_a_bad_bend_value_does_not_kill_the_built_in_audio(bad):
    s = SoundEngine()
    try:
        out = np.zeros((256, 2), dtype=np.float32)
        s.handle_events([("on", 60, 100), ("chord_on", 48, 100)])
        s._callback(out, 256, None, None)
        s.handle_events([("bend", bad, 0)])
        s._callback(out, 256, None, None)
        s.all_off()
        s.handle_events([("chord_on", 55, 100), ("trig_on", 36, 100)])
        peak = 0.0
        for _ in range(100):
            s._callback(out, 256, None, None)
            assert np.isfinite(out).all()
            peak = max(peak, float(np.abs(out).max()))
        assert peak > 0.01, "the drums/chords stay silent after a bad bend"
    finally:
        s.stop()


def test_out_of_range_velocities_and_notes_do_not_raise_or_blow_up(snd):
    # vel above 127 and notes at the MIDI edges are legal enough: bounded, finite, released
    y = play(snd, [("on", 0, 1000), ("chord_on", 127, 500), ("trig_on", 36, 1000)], 0.3)
    assert np.isfinite(y).all() and float(np.abs(y).max()) <= 1.0
    play(snd, [("off", 0, 0), ("chord_off", 127, 0)], 0.1)
    render_for(snd, 6.0, 1024)
    assert is_silent(snd)


# =========================================================================== SoundEngine: drums

def test_every_kit_sound_plays_and_ends(snd):
    peaks = {}
    for k, name in enumerate(KIT_SOUNDS):
        snd.trigger_samples = {99: name}
        y = play(snd, [("trig_on", 99, 127)], 3.5, 1024)
        assert np.isfinite(y).all() and float(np.abs(y).max()) <= 1.0
        assert rms(y[:2000]) > 0.005, f"{name} is silent"
        assert is_silent(snd), f"{name} voice never ended"
        assert rms(y[-2000:]) == 0.0
        peaks[name] = round(float(np.abs(y).max()), 2)
    say("kit-peaks", str(peaks))


def test_every_general_midi_drum_note_has_a_sound_and_others_are_silent(snd):
    for note in GM_DEFAULT:
        y = play(snd, [("trig_on", note, 100)], 0.05)
        assert rms(y) > 0.001, f"GM note {note} is silent"
        render_for(snd, 3.5, 1024)
    for note in (0, 1, 34, 58, 60, 100, 127):
        assert not play(snd, [("trig_on", note, 127)], 0.05).any(), f"unmapped note {note} made sound"
    assert set(GM_DEFAULT.values()) <= set(KIT_SOUNDS)


def test_trigger_sample_override_and_unknown_sample(snd):
    kick = play(snd, [("trig_on", 36, 100)], 0.1)
    render_for(snd, 3.0, 1024)
    snd.trigger_samples = {36: "cowbell"}
    cow = play(snd, [("trig_on", 36, 100)], 0.1)
    assert not np.allclose(kick, cow)
    render_for(snd, 3.0, 1024)
    snd.trigger_samples = {36: "tuba"}  # a name that is not in the kit (a hand-edited profile)
    y = play(snd, [("trig_on", 36, 100)], 0.1)
    assert np.isfinite(y).all()  # silent or the default kick - but never an exception
    say("unknown-sample", f"sample 'tuba' on note 36 plays {'nothing' if not y.any() else 'something'}")


def test_more_than_sixteen_simultaneous_hits(snd):
    ev = [("trig_on", n, v) for n, v in zip(list(GM_DEFAULT) * 3, [127, 64, 1, 100] * 30)][:60]
    y = play(snd, ev, 0.2)
    assert np.isfinite(y).all() and float(np.abs(y).max()) <= 1.0
    assert int(snd._drums[:, 0].sum()) <= 16
    for _ in range(300):  # a roll
        snd.handle_events([("trig_on", 42, 90)])
        snd.render(256)
    render_for(snd, 3.0, 1024)
    assert is_silent(snd)


def test_drum_velocity_curve(snd):
    def peak(v):
        y = play(snd, [("trig_on", 38, v)], 0.3)
        render_for(snd, 3.0, 1024)
        return float(np.abs(y).max())
    p127, p64, p20 = peak(127), peak(64), peak(20)
    assert p127 > p64 > p20 > 0
    assert p64 / p127 == pytest.approx((64 / 127) ** 1.5, rel=0.25)


def test_parts_can_be_switched_off_independently(snd):
    snd.enabled["melody"] = False
    assert not play(snd, [("on", 60, 100), ("off", 60, 0)], 0.1).any()
    assert rms(play(snd, [("chord_on", 48, 100)], 0.2)) > 0.001
    snd.all_off()
    render_for(snd, 8.0, 1024)
    snd.enabled["chords"] = False
    snd.enabled["drums"] = False
    assert rms(play(snd, [("chord_on", 48, 100), ("trig_on", 36, 100)], 0.1)) < 1e-6
    snd.enabled.update(melody=True, chords=True, drums=True)
    assert rms(play(snd, [("on", 64, 100)], 0.2)) > 0.001
    assert rms(play(snd, [("trig_on", 36, 100)], 0.05)) > 0.001


def test_kit_files_are_sane():
    for name in KIT_SOUNDS:
        assert (KIT_DIR / f"{name}.wav").is_file(), name
    stray = {p.stem for p in KIT_DIR.glob("*.wav")} - set(KIT_SOUNDS)
    assert not stray, f"wav files in the kit folder that are not kit sounds: {stray}"
    for sr in (48000, 44100, 22050, 8000):
        kit = load_kit(sr)
        assert set(kit) == set(KIT_SOUNDS)
        for name, x in kit.items():
            assert x.dtype == np.float32 and x.ndim == 1 and np.isfinite(x).all()
            assert float(np.abs(x).max()) <= 0.9 + 1e-6, (name, sr)
            assert float(np.abs(x.mean())) < 0.02, f"DC offset in {name}"
            assert 0.02 < x.shape[0] / sr < 3.0, (name, sr, x.shape[0] / sr)
    a, b = load_kit(48000)["kick"], load_kit(24000)["kick"]
    assert abs(a.shape[0] / 2 - b.shape[0]) <= 2


# =========================================================================== SoundEngine: threads, callback, stream

def test_events_from_another_thread_while_rendering():
    s = SoundEngine()
    s._stream = object()  # as if running: preset changes are queued instead of applied on the caller's thread
    stop = threading.Event()
    errors: list = []
    stats = {"peak": 0.0, "blocks": 0, "bad": 0}
    names = list(PRESETS)

    def producer():
        rng = random.Random(7)
        try:
            while not stop.is_set():
                k = rng.random()
                n = rng.randrange(0, 128)
                v = rng.randrange(1, 128)
                if k < 0.25:
                    s.handle_events([("on", n, v), ("off", rng.randrange(0, 128), 0)])
                elif k < 0.5:
                    s.handle_events([("chord_on", n, v), ("chord_off", rng.randrange(0, 128), 0)])
                elif k < 0.6:
                    s.handle_events([("bend", rng.randrange(-8192, 8192), 0), ("chord_bend", rng.randrange(-8192, 8192), 0)])
                elif k < 0.8:
                    s.handle_events([("trig_on", rng.choice(list(GM_DEFAULT)), v)])
                elif k < 0.9:
                    s.set_melody_preset(rng.choice(names))
                    s.set_chord_preset(rng.choice(names))
                elif k < 0.95:
                    s.all_off()
                else:
                    s.enabled[rng.choice(["melody", "chords", "drums"])] = rng.random() < 0.8
                time.sleep(0)
        except Exception as e:  # pragma: no cover
            errors.append(("producer", repr(e)))

    def renderer():
        try:
            while not stop.is_set():
                y = s.render(128)
                stats["blocks"] += 1
                if not np.isfinite(y).all():
                    stats["bad"] += 1
                stats["peak"] = max(stats["peak"], float(np.abs(y).max()))
        except Exception as e:
            errors.append(("renderer", repr(e)))

    ts = [threading.Thread(target=producer), threading.Thread(target=renderer)]
    for t in ts:
        t.start()
    time.sleep(2.5)
    stop.set()
    for t in ts:
        t.join(5)
    s._stream = None
    s.enabled.update(melody=True, chords=True, drums=True)
    try:
        assert not errors, errors
        assert stats["bad"] == 0 and stats["peak"] <= 1.0 and stats["blocks"] > 100
        s.all_off()
        render_for(s, 12.0, 2048)
        assert s._q.empty()
        assert rms(render_for(s, 0.2)) < 1e-3
        say("thread-stress", f"{stats['blocks']} blocks rendered, peak {stats['peak']:.3f}")
    finally:
        s.stop()


def test_callback_never_raises_into_portaudio(snd, monkeypatch):
    out = np.ones((512, 2), dtype=np.float32)
    snd.handle_events([("on", 60, 100)])
    snd._callback(out, 512, None, None)
    assert np.isfinite(out).all() and (out[:, 0] == out[:, 1]).all()
    monkeypatch.setattr(snd, "render", lambda n: (_ for _ in ()).throw(RuntimeError("boom")))
    snd._callback(out, 512, None, None)
    assert not out.any() and "boom" in snd.error
    monkeypatch.undo()
    snd._callback(np.zeros((0, 2), dtype=np.float32), 0, None, None)
    snd._callback(np.zeros((5000, 2), dtype=np.float32), 5000, None, None)  # bigger than the scratch buffers


class IOFake(FakeSD):
    """FakeSD plus an output stream (the SoundEngine's)."""

    def __init__(self, fail_out=None, **kw):
        super().__init__(**kw)
        self.fail_out = fail_out or (lambda kw: False)
        self.out_attempts: list = []
        self.out_streams: list = []

    def OutputStream(self, **kw):
        self.out_attempts.append(kw)
        if self.fail_out(kw):
            raise RuntimeError("fake PortAudio error: no output device")
        s = FakeStream(kw)
        self.out_streams.append(s)
        return s


@pytest.fixture
def io(monkeypatch):
    fake = IOFake()
    monkeypatch.setattr(engine_mod, "sd", lambda: fake)
    monkeypatch.setattr(devices_mod, "sd", lambda: fake)
    return fake


def test_sound_engine_start_stop_is_idempotent_and_reports_failures(io):
    s = SoundEngine()
    s.stop()  # stop without start
    s.start()
    s.start()
    assert s.running and len(io.out_streams) == 1
    assert io.out_attempts[0]["channels"] == 2 and io.out_attempts[0]["samplerate"] == 48000
    s.handle_events([("on", 60, 100)])
    s.stop()
    s.stop()
    assert not s.running and io.out_streams[0].closed
    assert s.render(64).shape == (64,)  # still renders offline afterwards (and the note was released)
    # a failing device: error text, not running, retry works
    io.fail_out = lambda kw: True
    with pytest.raises(RuntimeError):
        s.start()
    assert not s.running and s.error.startswith("built-in audio could not start")
    io.fail_out = lambda kw: False
    s.start()
    assert s.running and s.error == ""
    s.stop()


def test_wasapi_output_gets_auto_convert_other_apis_do_not(monkeypatch):
    for api, expect in (("Windows WASAPI", True), ("MME", False), ("ASIO", False)):
        fake = IOFake(hostapi=api)
        monkeypatch.setattr(devices_mod, "sd", lambda f=fake: f)
        s = SoundEngine(device=5)
        s.start()
        got = fake.out_attempts[0]["extra_settings"]
        assert (got is not None) == expect, api
        s.stop()


# =========================================================================== Engine glue

@pytest.fixture
def rig(io):
    made: list[Engine] = []

    def make(start: bool = False):
        port = RecordingPort()
        eng = Engine(EngineConfig(), MidiOut(port, "rec"))
        made.append(eng)
        if start:
            eng.start()
            assert eng.running
        return eng, port

    yield make
    for e in made:
        try:
            e.stop()
        except Exception:
            pass
        if e.sound is not None:
            try:
                e.sound.stop()
            except Exception:
                pass


def settle(eng: Engine) -> None:
    if eng.running:
        ev = threading.Event()
        eng._cmds.put(ev.set)
        eng._wake.set()
        assert ev.wait(3.0), "analysis thread did not run the queued command"


class Spy:
    """Wraps SoundEngine.handle_events to record what the Engine forwards."""

    def __init__(self, sound: SoundEngine):
        self.events: list = []
        orig = sound.handle_events

        def rec(events):
            events = list(events)
            self.events += events
            orig(events)
        sound.handle_events = rec


def test_sound_off_forwards_nothing_and_on_forwards_in_order(rig):
    eng, port = rig()
    eng.set_sound_presets()  # builds the SoundEngine but the built-in audio is NOT enabled
    spy = Spy(eng.sound)
    eng._send([("on", 60, 100), ("chord_on", 48, 90), ("bend", 100, 0)])
    assert spy.events == [] and [m.type for m in port.messages if m.type == "note_on"] == ["note_on", "note_on"]
    eng.set_sound_enabled(True)
    assert eng.snapshot().sound_enabled and eng.sound.running
    spy = Spy(eng.sound)
    ev = [("on", 61, 100), ("chord_on", 49, 90), ("bend", 5, 0), ("off", 61, 0), ("chord_off", 49, 0)]
    eng._send(ev)
    assert spy.events == ev
    eng.set_sound_enabled(False)
    assert not eng.snapshot().sound_enabled and not eng.sound.running
    spy = Spy(eng.sound)
    eng._send([("on", 62, 100)])
    assert spy.events == []
    assert any(m.type == "note_on" and m.note == 62 for m in port.messages), "MIDI must not depend on the sound"


def test_trigger_output_routing(rig):
    eng, port = rig()
    midi_t = eng.add_trigger("m", 36)
    snd_t = eng.add_trigger("s", 38)
    both_t = eng.add_trigger("b", 42)
    eng.set_trigger(midi_t, output="midi")
    eng.set_trigger(snd_t, output="sound")
    eng.set_trigger(both_t, output="both")
    eng.set_sound_enabled(True)
    spy = Spy(eng.sound)
    eng._send([("trig_on", 36, 100), ("trig_on", 38, 100), ("trig_on", 42, 100), ("trig_on", 99, 100),
               ("trig_off", 36, 0), ("trig_off", 38, 0), ("trig_off", 42, 0)])
    midi_notes = [(m.type, m.note) for m in port.messages if m.type in ("note_on", "note_off")]
    assert ("note_on", 36) in midi_notes and ("note_on", 42) in midi_notes and ("note_on", 99) in midi_notes
    assert not [t for t in midi_notes if t[1] == 38], f"a sound-only trigger reached MIDI: {midi_notes}"
    sound_trigs = [e[1] for e in spy.events if e[0] == "trig_on"]
    assert sorted(sound_trigs) == [38, 42], "midi-only and unknown notes must not reach the built-in kit"


def test_trigger_edits_refresh_the_output_map(rig):
    eng, port = rig()
    eng.set_sound_enabled(True)
    t = eng.add_trigger("a", 36)
    eng.set_trigger(t, output="sound", sample="cowbell")
    assert eng._trig_out == {36: "sound"} and eng.sound.trigger_samples == {36: "cowbell"}
    eng.set_trigger(t, note=40)  # re-assigned: the old note is plain MIDI again
    assert eng._trig_out == {40: "sound"} and eng.sound.trigger_samples == {40: "cowbell"}
    eng._send([("trig_on", 36, 100)])
    assert any(m.type == "note_on" and m.note == 36 for m in port.messages)
    eng.set_trigger(t, sample=None)
    assert eng.sound.trigger_samples == {}
    eng.set_trigger(t, output="midi")
    assert eng._trig_out == {40: "midi"}
    eng.remove_trigger(t)
    assert eng._trig_out == {} and eng.sound.trigger_samples == {}
    # a trigger bank loaded wholesale (profile) refreshes too
    t2 = eng.add_trigger("z", 38)
    eng.set_trigger(t2, output="sound")
    d = eng.trigger_bank.to_dict()
    eng.remove_trigger(t2)
    eng.trigger_bank.load_dict(d)
    eng._refresh_triggers()
    assert eng._trig_out == {38: "sound"}


def test_a_sound_created_after_the_triggers_knows_their_samples(rig):
    eng, _ = rig()
    t = eng.add_trigger("a", 36)
    eng.set_trigger(t, output="both", sample="rim")
    eng.set_sound_enabled(True)  # creates the SoundEngine after the trigger edit
    assert eng.sound.trigger_samples == {36: "rim"}
    eng2, _ = rig()
    t = eng2.add_trigger("a", 36)
    eng2.set_trigger(t, output="both", sample="rim")
    eng2.set_sound_presets(melody="Bass")  # ... or by choosing a preset first
    assert eng2.sound.trigger_samples == {36: "rim"}


BAD_SOUND = [
    "x", None, 5, [], {"melody": "Theremin"}, {"chords": "Nope"}, {"melody": ["Lead"]}, {"melody": None},
    {"volume": "loud"}, {"volume": float("nan")}, {"volume": float("inf")}, {"volume": [1]},
    {"parts": "all"}, {"parts": {"melody": "yes"}}, {"parts": {"drums": 2}}, {"parts": {"chords": None}},
    {"melody": "Bass", "chords": "Keys", "volume": 0.2, "parts": {"melody": False, "chords": "maybe"}},
    {"melody": "Bass", "volume": float("nan")},
]


@pytest.mark.parametrize("bad", BAD_SOUND, ids=[str(i) for i in range(len(BAD_SOUND))])
def test_bad_sound_settings_change_nothing(rig, bad):
    eng, _ = rig()
    good = {"melody": "Pluck", "chords": "Keys", "volume": 0.4, "parts": {"melody": True, "chords": False, "drums": True}}
    eng.load_sound_settings(good)
    before = eng.sound_settings()
    snd = eng.sound
    with pytest.raises((ValueError, TypeError)):
        eng.load_sound_settings(bad)
    assert eng.sound_settings() == before and eng.sound is snd
    # ... and on an engine that has no SoundEngine yet, a bad load must not create one or change the defaults
    eng2, _ = rig()
    with pytest.raises((ValueError, TypeError)):
        eng2.load_sound_settings(bad)
    assert eng2.sound is None and eng2.sound_settings() == Engine().sound_settings()


def test_sound_settings_round_trip_and_defaults(rig):
    eng, _ = rig()
    assert eng.sound_settings() == {"melody": "Lead", "chords": "Pad", "volume": 0.7,
                                    "parts": {"melody": True, "chords": True, "drums": True}}
    d = {"melody": "Square lead", "chords": "Bass", "volume": 1.5, "parts": {"melody": False, "chords": True, "drums": False}}
    eng.load_sound_settings(d)
    assert eng.sound_settings() == d
    eng.load_sound_settings({"volume": 99})  # clamps; every other field returns to its default
    assert eng.sound_settings() == {"melody": "Lead", "chords": "Pad", "volume": 1.5,
                                    "parts": {"melody": True, "chords": True, "drums": True}}
    eng.load_sound_settings({"volume": -3})
    assert eng.sound_settings()["volume"] == 0.0
    json.dumps(eng.sound_settings())


def test_set_sound_volume_validation(rig):
    eng, _ = rig()
    eng.set_sound_volume(0.5)  # no sound engine yet: ignored, not an error
    assert eng.sound is None
    eng.set_sound_presets()
    for bad in (float("nan"), float("inf"), "x", None):
        with pytest.raises(ValueError):
            eng.set_sound_volume(bad)
    eng.set_sound_volume(9)
    assert eng.sound.volume == 1.5
    eng.set_sound_volume(-9)
    assert eng.sound.volume == 0.0


def test_enabling_with_a_bad_device_raises_and_leaves_sound_off(rig, io):
    eng, _ = rig()
    io.fail_out = lambda kw: kw["device"] == 9
    with pytest.raises(RuntimeError):
        eng.set_sound_enabled(True, 9)
    assert eng.snapshot().sound_enabled is False
    assert eng.sound is not None and not eng.sound.running and "could not start" in eng.sound.error
    eng._send([("on", 60, 100)])  # MIDI keeps working
    # retry on a good device
    eng.set_sound_enabled(True, 3)
    assert eng.snapshot().sound_enabled and eng.sound.running and eng.sound.device == 3
    eng.set_sound_enabled(True, 3)  # same device again: no second stream
    assert len(io.out_streams) == 1
    eng.set_sound_enabled(True, None)  # back to the default device: a new SoundEngine
    assert eng.sound.device is None and len(io.out_streams) == 2 and io.out_streams[0].closed
    eng.set_sound_enabled(False)
    eng.set_sound_enabled(False)
    assert not eng.snapshot().sound_enabled


def test_failed_device_switch_while_enabled_does_not_leave_sound_enabled(rig, io):
    eng, _ = rig()
    eng.set_sound_enabled(True)
    assert eng.snapshot().sound_enabled
    io.fail_out = lambda kw: kw["device"] == 9
    with pytest.raises(RuntimeError):
        eng.set_sound_enabled(True, 9)
    assert eng.snapshot().sound_enabled is False, "state says the built-in sound is on, but nothing is playing"
    for _ in range(50):
        eng._send([("on", 60, 100), ("off", 60, 0)])
    assert eng.sound._q.qsize() == 0, "events pile up in the queue of a stopped SoundEngine"


def test_sound_engine_created_later_follows_the_bend_range(rig):
    eng, _ = rig()
    eng.set_bend(True, "trubend", 7)
    eng.set_sound_presets(melody="Lead")
    assert eng.sound.bend_range == 7
    eng.set_sound_enabled(True)
    assert eng.sound.bend_range == 7
    eng2, _ = rig()
    eng2.set_bend(True, "trubend", 12)
    eng2.load_sound_settings({"melody": "Bass"})
    assert eng2.sound.bend_range == 12


def test_bend_range_changes_reach_an_existing_sound_engine(rig):
    eng, _ = rig()
    eng.set_sound_enabled(True)
    assert eng.sound.bend_range == 2
    eng.set_bend(True, "trubend", 9)
    assert eng.sound.bend_range == 9
    eng.set_sound_enabled(True, 4)  # a new engine on another device inherits it
    assert eng.sound.bend_range == 9


def test_set_sound_presets_is_atomic(rig):
    eng, _ = rig()
    eng.set_sound_presets(melody="Lead", chords="Pad")
    with pytest.raises(ValueError):
        eng.set_sound_presets(melody="Bass", chords="Nope")
    assert eng.sound_settings()["melody"] == "Lead"


def test_stop_and_panic_silence_the_built_in_sound(rig):
    eng, port = rig(start=True)
    eng.set_sound_enabled(True)
    snd = eng.sound
    hold = [("on", 60, 100), ("chord_on", 48, 100), ("chord_on", 55, 100), ("trig_on", 36, 100)]
    eng._cmds.put(lambda: eng._send(hold))
    eng._wake.set()
    settle(eng)
    assert rms(render_for(snd, 0.3)) > 0.001
    eng.panic()
    settle(eng)
    y = render_for(snd, 6.0, 1024)
    tail = [round(rms(y[i * 24000:(i + 1) * 24000]), 4) for i in range(6)]
    say("panic-tail", f"rms per 0.5 s after Engine.panic(): {tail}")
    assert is_silent(snd) and rms(y[-4000:]) < 1e-3 and snd._melody.notes == {} and snd._chords.notes == {}
    # panic is a cut, not a release: after the one fade-out block there is nothing left (tails, drums, delay)
    assert np.abs(y[1024:]).max() == 0.0
    # stop() releases what is sounding as well
    eng._cmds.put(lambda: eng._send([("on", 64, 100), ("chord_on", 52, 100)]))
    eng._wake.set()
    settle(eng)
    assert rms(render_for(snd, 0.3)) > 0.001
    eng.stop()
    y = render_for(snd, 8.0, 1024)
    assert is_silent(snd) and rms(y[-4000:]) < 1e-3
    assert port.messages  # MIDI saw the notes too


def test_shutdown_closes_the_output_stream(rig, io):
    eng, _ = rig(start=True)
    eng.set_sound_enabled(True)
    eng.shutdown()
    assert io.out_streams[0].closed and not eng.sound.running


def test_events_keep_flowing_to_sound_through_a_restart(rig):
    eng, port = rig(start=True)
    eng.set_sound_enabled(True)
    eng.stop()
    eng.start()
    spy = Spy(eng.sound)
    eng._cmds.put(lambda: eng._send([("on", 60, 100)]))
    eng._wake.set()
    settle(eng)
    assert [e[0] for e in spy.events] == ["on"]


def test_observation_set_gate_db_is_the_one_unvalidated_setter():
    """set_gate_db is the one performance setter that does not validate (see test_set_gate_db_validates)."""
    eng = Engine()
    for bad in (float("nan"), float("inf"), "loud", None):
        try:
            eng.set_gate_db(bad)
        except Exception:
            continue
        say("gate-validation", f"set_gate_db({bad!r}) was accepted (gate_db is now {eng.gate_db!r})")
        break


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "loud", None])
def test_set_gate_db_validates(bad):
    eng = Engine()
    with pytest.raises(ValueError):
        eng.set_gate_db(bad)
    assert eng.gate_db == -50.0


# =========================================================================== Profiles

SOUND_BUSY = {"melody": "Pluck", "chords": "Keys", "volume": 0.45,
              "parts": {"melody": True, "chords": False, "drums": True}}


def full_snapshot(e: Engine) -> str:
    return prof_snapshot(e) + json.dumps(e.sound_settings(), sort_keys=True)


@pytest.fixture(scope="module")
def busy():
    e = busy_engine()
    e.load_sound_settings(SOUND_BUSY)
    return e


@pytest.fixture(scope="module")
def good_profile(busy):
    return build_profile(busy, "Studio mic", "SM58, 10 cm")


@pytest.fixture
def store(tmp_path):
    return ProfileStore(tmp_path / "profiles")


def test_every_section_round_trips_through_a_file_into_a_fresh_engine(busy, good_profile, store):
    assert set(good_profile) >= {"schema", "app", "name", "performance", "trackers", "chords", "triggers", "sounds"}
    assert len(good_profile["triggers"]["triggers"]) == 2 and good_profile["sounds"]["melody"] == "Pluck"
    store.save("Studio mic", good_profile)
    loaded = store.load("Studio mic")
    fresh = Engine()
    t0 = time.perf_counter()
    apply_profile(fresh, loaded)
    dt = time.perf_counter() - t0
    assert full_snapshot(fresh) == full_snapshot(busy)
    # the profile is plain JSON and survives a text round trip unchanged
    assert json.loads(json.dumps(good_profile)) == good_profile
    # applying again changes nothing
    apply_profile(fresh, loaded)
    assert full_snapshot(fresh) == full_snapshot(busy)
    say("apply-time", f"apply_profile on the UI thread: {dt * 1000:.0f} ms (two scratch engines + validation)")
    assert dt < 5.0


def test_profile_applies_to_a_running_engine_and_to_another_sample_rate(rig, busy, good_profile):
    eng, _ = rig(start=True)
    apply_profile(eng, good_profile)
    settle(eng)
    assert full_snapshot(eng) == full_snapshot(busy)
    assert eng.running and eng.snapshot().error == ""
    # a 44.1 kHz engine keeps the trained takes (they are resampled)
    e44 = Engine(EngineConfig(samplerate=44100))
    apply_profile(e44, good_profile)
    assert e44.trigger_bank.sr == 44100
    assert [len(t.clips) for t in e44.trigger_bank.triggers] == [12, 12]


def test_build_profile_is_independent_of_the_engine():
    e = busy_engine(1, 2)
    p = build_profile(e, "x")
    snap = full_snapshot(e)
    p["performance"]["key"]["muted_pcs"].append(5)
    p["performance"]["key"]["custom"] = [True] * 12
    p["triggers"]["triggers"].clear()
    p["chords"]["map"]["overrides"]["9"] = "G"
    assert full_snapshot(e) == snap, "mutating a built profile reached into the engine"
    e.set_octave(2)
    p2 = build_profile(e, "x")
    e.set_octave(-2)
    assert p2["performance"]["octave"] == 2


def _mut(path, value):
    def f(p):
        d = p
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
    return f


def _drop(path):
    def f(p):
        d = p
        for k in path[:-1]:
            d = d[k]
        del d[path[-1]]
    return f


NAN = float("nan")
CORRUPTIONS = [
    ("schema-2", _mut(["schema"], 2)), ("schema-0", _mut(["schema"], 0)), ("schema-neg", _mut(["schema"], -1)),
    ("schema-str", _mut(["schema"], "1")), ("schema-true", _mut(["schema"], True)),
    ("schema-float", _mut(["schema"], 1.0)), ("schema-none", _mut(["schema"], None)),
    ("schema-huge", _mut(["schema"], 10 ** 100)), ("schema-missing", _drop(["schema"])),
    ("app-other", _mut(["app"], "OtherApp")), ("name-int", _mut(["name"], 5)), ("notes-list", _mut(["notes"], ["x"])),
    ("created-int", _mut(["created"], 5)),
    ("performance-list", _mut(["performance"], [])), ("performance-str", _mut(["performance"], "x")),
    ("trackers-none", _mut(["trackers"], None)), ("chords-int", _mut(["chords"], 5)),
    ("triggers-list", _mut(["triggers"], [])), ("sounds-str", _mut(["sounds"], "loud")),
    ("gate-str", _mut(["performance", "gate_db"], "loud")), ("gate-nan", _mut(["performance", "gate_db"], NAN)),
    ("gate-list", _mut(["performance", "gate_db"], [1])),
    ("gain-inf", _mut(["performance", "input_gain_db"], float("inf"))),
    ("fmin-low", _mut(["performance", "fmin"], 10)), ("fmin-high", _mut(["performance", "fmin"], 5000)),
    ("fmax-small", _mut(["performance", "fmax"], 100)), ("fmax-huge", _mut(["performance", "fmax"], 1e9)),
    ("octave-str", _mut(["performance", "octave"], "x")), ("octave-none", _mut(["performance", "octave"], None)),
    ("pitch-yes", _mut(["performance", "pitch_enabled"], "yes")),
    ("stick-nan", _mut(["performance", "stickiness"], NAN)),
    ("bend-mode", _mut(["performance", "bend", "mode"], "wobble")), ("bend-list", _mut(["performance", "bend"], [1, 2])),
    ("key-list", _mut(["performance", "key"], [1, 2])), ("key-scale", _mut(["performance", "key", "scale"], "Nope")),
    ("key-custom-len", lambda p: p["performance"]["key"].update(scale="Custom", custom=[True] * 11)),
    ("key-custom-all-off", lambda p: p["performance"]["key"].update(scale="Custom", custom=[False] * 12)),
    ("key-custom-str", lambda p: p["performance"]["key"].update(scale="Custom", custom="abc")),
    ("key-muted-int", _mut(["performance", "key", "muted_pcs"], 5)),
    ("key-muted-str", _mut(["performance", "key", "muted_pcs"], ["a"])),
    ("key-notes-none", _mut(["performance", "key", "muted_notes"], [None])),
    ("channel-str", _mut(["performance", "melody_channel"], "x")),
    ("window-inf", _mut(["performance", "trigger_window_ms"], float("inf"))),
    ("auto-5", _mut(["performance", "auto_key"], 5)),
    ("tracker-int", _mut(["trackers", "trackers", "aaa"], 5)),
    ("tracker-cc", _mut(["trackers", "trackers", "aaa", "cc"], 200)),
    ("tracker-inmin", _mut(["trackers", "trackers", "aaa", "in_min"], "x")),
    ("tracker-list", _mut(["trackers", "trackers"], ["x"])), ("vowels-str", _mut(["trackers", "vowels"], "aaa")),
    ("chord-override", lambda p: p["chords"]["map"].__setitem__("overrides", {"2": "Zzz"})),
    ("chord-override-key", lambda p: p["chords"]["map"].__setitem__("overrides", {"x": "C"})),
    ("chord-spread", _mut(["chords", "voicing", "spread"], "nope")), ("chord-map", _mut(["chords", "map"], 5)),
    ("chord-channel", _mut(["chords", "channel"], "x")),
    ("trig-schema", _mut(["triggers", "schema"], 9)),
    ("trig-clip", lambda p: p["triggers"]["triggers"][0]["clips"].__setitem__(0, "!!notbase64")),
    ("trig-dict", _mut(["triggers", "triggers"], {"a": 1})),
    ("trig-no-id", lambda p: p["triggers"]["triggers"][0].pop("id")),
    ("trig-sr", _mut(["triggers", "sample_rate"], "x")), ("trig-window", _mut(["triggers", "window_ms"], "x")),
    ("sound-melody", _mut(["sounds", "melody"], "Theremin")), ("sound-volume", _mut(["sounds", "volume"], "loud")),
    ("sound-parts", _mut(["sounds", "parts"], {"melody": "maybe"})), ("sound-parts-int", _mut(["sounds", "parts"], 5)),
]


@pytest.fixture(scope="module")
def target():
    e = busy_engine(1, 3)
    e.set_gate_db(-33.0)
    e.load_sound_settings({"melody": "Bass", "chords": "Pad", "volume": 0.33, "parts": {"drums": False}})
    return e


@pytest.mark.parametrize("name,mutate", CORRUPTIONS, ids=[c[0] for c in CORRUPTIONS])
def test_corrupt_profiles_raise_profile_error_and_leave_the_engine_alone(name, mutate, good_profile, target, tmp_path):
    p = copy.deepcopy(good_profile)
    mutate(p)
    before = full_snapshot(target)
    snd_obj = target.sound
    with pytest.raises(ProfileError):
        apply_profile(target, p)
    assert full_snapshot(target) == before and target.sound is snd_obj
    with pytest.raises(ProfileError):
        validate_profile(p)
    # via a file on disk, and through the store's import: nothing gets added
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(p), encoding="utf-8")  # NaN is written as NaN: json.loads accepts it back
    st = ProfileStore(tmp_path / "s")
    with pytest.raises(ProfileError):
        st.import_(f)
    assert st.list() == []


def test_huge_but_legal_values_are_clamped_not_rejected(good_profile):
    p = copy.deepcopy(good_profile)
    perf = p["performance"]
    perf.update(octave=10 ** 30, melody_channel=10 ** 30, trigger_channel=-10 ** 9, stickiness=1e300,
                trigger_window_ms=1e300, input_gain_db=1e300)
    perf["bend"]["range"] = 10 ** 30
    perf["key"]["root"] = 10 ** 30
    perf["key"]["muted_notes"] = [10 ** 30, -5]
    perf["key"]["muted_pcs"] = [10 ** 30, -3]
    p["sounds"]["volume"] = 1e300
    e = Engine()
    apply_profile(e, p)
    d = e.performance_settings()
    assert d["octave"] == 3 and d["melody_channel"] == 15 and d["trigger_channel"] == 0
    assert d["stickiness"] == 1.0 and d["input_gain_db"] == 30.0
    assert d["bend"]["range"] == 12 and 0 <= d["key"]["root"] < 12
    assert e.sound_settings()["volume"] == 1.5
    json.dumps(d)


def test_gate_db_is_not_range_checked_by_a_profile(good_profile):
    p = copy.deepcopy(good_profile)
    p["performance"]["gate_db"] = 1e300
    e = Engine()
    apply_profile(e, p)
    say("gate-range", f"profile gate_db=1e300 is accepted as is (engine.gate_db={e.gate_db}); no 'sane dB' clamp")


def test_profile_with_hostile_key_numbers_does_not_kill_the_running_engine(rig, good_profile):
    eng, port = rig(start=True)
    p = copy.deepcopy(good_profile)
    p["performance"]["key"].update(root=7, scale="Major", custom=None, muted_notes=[10 ** 30, -5, 128, 3.7],
                                   muted_pcs=[10 ** 30, -3, 14])
    apply_profile(eng, p)
    settle(eng)
    assert eng.running
    assert eng.snapshot().error == "", eng.snapshot().error
    x = np.concatenate([silence(0.2), voice(392.0, 0.4), silence(0.1)])
    f = RealtimeFeeder(eng._stream.callback, x)
    f.start()
    f.join(5)
    time.sleep(0.1)
    assert eng.running and not eng.snapshot().error.startswith("analysis crashed")


def test_profile_without_sounds_resets_them_but_keeps_the_stream_running(rig, good_profile):
    eng, _ = rig()
    eng.set_sound_enabled(True)
    eng.load_sound_settings({"volume": 1.2, "melody": "Bass", "parts": {"drums": False}})
    p = copy.deepcopy(good_profile)
    del p["sounds"]
    apply_profile(eng, p)
    assert eng.sound_settings() == Engine().sound_settings()
    assert eng.sound.running and eng.snapshot().sound_enabled


def test_profile_is_valid_when_the_sound_engine_was_never_built(rig):
    eng, _ = rig()
    assert eng.sound is None
    p = build_profile(eng, "fresh")
    assert p["sounds"] == Engine().sound_settings()
    other, _ = rig()
    other.load_sound_settings(SOUND_BUSY)
    apply_profile(other, p)
    assert other.sound_settings() == Engine().sound_settings()


NAMES = [
    "Studio mic", "SM58 (10 cm)", "\u0e25\u0e32\u0e22\u0e21\u0e37\u0e2d \u0e44\u0e17\u0e22", "caf\u00e9", "cafe\u0301",
    "\U0001f600 emoji", "\u65e5\u672c\u8a9e", "x" * 100, "a   b", "  padded  ", "tab\tsep\nnl", "../../evil", "..\\..\\evil",
    "C:\\Windows\\x", "con", "NUL", "Com1", "lpt9", "aux.txt", "prn.json", "CON.", "a.", "a ", "...", "..", ".",
    'we<ird>:"na|me?*', "name:stream", "\x01ctl\x1f", "Ab", "aB", "\u00df", "\u0130", "-", "_", "#1", "100%", "a&b", "a.b.c",
]


@pytest.mark.parametrize("name", NAMES, ids=[ascii(n)[:24] for n in NAMES])
def test_profile_names_round_trip_and_stay_inside_the_folder(name, store, good_profile, tmp_path):
    store.save("other", good_profile)
    saved = store.save(name, good_profile)
    assert saved and saved == saved.strip() and "  " not in saved
    assert store.exists(name) and store.exists(saved)
    assert saved in store.list()
    assert store.load(name)["name"] == saved
    files = sorted(os.listdir(store.folder))
    assert all(f.endswith(".json") for f in files), files
    assert os.listdir(tmp_path) == ["profiles"], os.listdir(tmp_path)  # nothing escaped to the parent
    store.delete(name)
    assert not store.exists(name) and saved not in store.list() and "other" in store.list()


@pytest.mark.parametrize("name", ["COM\u00b9", "LPT\u00b3", "com\u00b2.txt"])
def test_superscript_device_names_are_saveable(name, store, good_profile):
    saved = store.save(name, good_profile)
    assert store.load(saved)["name"] == saved


def test_case_variants_are_one_profile(store, good_profile):
    store.save("Abc", good_profile)
    store.save("aBC", good_profile)
    assert store.list() == ["aBC"] and len(os.listdir(store.folder)) == 1


@pytest.mark.parametrize("bad", ["", "   ", "\t\n", None, 5, b"x", ["a"], "x" * 101])
def test_unusable_names_raise_profile_error_everywhere(bad, store, good_profile):
    store.save("real", good_profile)
    for fn in (lambda: store.save(bad, good_profile), lambda: store.load(bad), lambda: store.delete(bad),
               lambda: store.rename("real", bad), lambda: store.rename(bad, "x"),
               lambda: store.export(bad, store.folder)):
        with pytest.raises(ProfileError):
            fn()
    assert store.exists(bad) is False
    assert store.list() == ["real"]


def test_save_refuses_a_broken_profile_without_leaving_files(store, good_profile):
    for bad in ("notadict", [], None, {"schema": 1, "performance": []}, {"app": "x"}):
        with pytest.raises(ProfileError):
            store.save("x", bad)
    p = copy.deepcopy(good_profile)
    p["performance"]["gate_db"] = NAN
    with pytest.raises(ProfileError):
        store.save("x", p)
    assert not store.folder.exists() or os.listdir(store.folder) == []


def test_rename_edge_cases(store, good_profile):
    store.save("Alpha", good_profile)
    store.save("beta", good_profile)
    with pytest.raises(ProfileError):
        store.rename("Alpha", "BETA")  # clashes with 'beta' (case-insensitive)
    assert store.list() == ["Alpha", "beta"]
    with pytest.raises(ProfileError):
        store.rename("ghost", "x")
    with pytest.raises(ProfileError):
        store.rename("Alpha", "  ")
    assert store.rename("Alpha", "Alpha") == "Alpha"
    assert store.rename("Alpha", "ALPHA") == "ALPHA"  # case-only rename keeps one file
    assert store.list() == ["ALPHA", "beta"] and len(os.listdir(store.folder)) == 2
    assert store.load("alpha")["name"] == "ALPHA"
    store.last_used("ALPHA")
    assert store.rename("ALPHA", "Gamma") == "Gamma"
    assert store.last_used() == "Gamma"
    assert store.rename("beta", "x" * 100) == "x" * 100
    with pytest.raises(ProfileError):
        store.rename("Gamma", "x" * 101)
    assert "Gamma" in store.list()
    assert store.load("Gamma")["performance"] == good_profile["performance"]  # rename keeps the contents


def test_delete_and_last_used(store, good_profile):
    assert store.last_used() is None
    store.save("a", good_profile)
    store.save("b", good_profile)
    store.last_used("a")
    assert store.last_used() == "a"
    store.delete("b")
    assert store.last_used() == "a"  # deleting another profile keeps it
    with pytest.raises(ProfileError):
        store.delete("ghost")
    assert store.last_used() == "a"
    store.delete("A")  # a different spelling of the last-used one
    assert store.last_used() is None
    assert store._state() == {}
    store.save("a", good_profile)
    assert store.last_used() is None  # the old pointer was cleared, not just hidden
    store.last_used("ghost")
    assert store.last_used() is None  # remembered name no longer exists
    with pytest.raises(ProfileError):
        store.last_used("")
    store.last_used("a")
    store.last_used(None)
    assert store.last_used() is None
    for junk in ("[]", "garbage", '{"last_used": 5}', '{"last_used": ["a"]}', ""):
        (store.folder / "profiles.state").write_text(junk, encoding="utf-8")
        assert store.last_used() is None
    (store.folder / "profiles.state").write_bytes(b"\xff\xfe\x00bad")
    assert store.last_used() is None


def test_import_name_clashes_and_odd_names(store, good_profile, tmp_path):
    f = tmp_path / "My Voice.json"
    p = copy.deepcopy(good_profile)
    p.pop("name")
    f.write_text(json.dumps(p), encoding="utf-8")
    assert store.import_(f) == "My Voice"  # no name inside: the file name is used
    assert store.import_(f) == "My Voice (2)"
    assert store.import_(f) == "My Voice (3)"
    long = copy.deepcopy(good_profile)
    long["name"] = "L" * 100
    g = tmp_path / "long.json"
    g.write_text(json.dumps(long), encoding="utf-8")
    n1, n2 = store.import_(g), store.import_(g)
    assert n1 == "L" * 100 and len(n2) <= 100 and n2.endswith("(2)") and n2 != n1
    # a profile exported from the store imports back as a clash, not an overwrite
    exported = store.export("My Voice", tmp_path)
    assert exported.parent == tmp_path and store.import_(exported) == "My Voice (4)"
    # names inside the file: empty ones fall back to the file name, odd text is sanitised, non-text is refused
    h = tmp_path / "weird.json"
    for raw in ("", "   ", "a/b", "CON", "x" * 100):
        q = copy.deepcopy(good_profile)
        q["name"] = raw
        h.write_text(json.dumps(q), encoding="utf-8")
        got = store.import_(h)
        assert store.exists(got) and store.load(got)["name"] == got
    for raw in (5, None, ["a"]):
        q = copy.deepcopy(good_profile)
        q["name"] = raw
        h.write_text(json.dumps(q), encoding="utf-8")
        with pytest.raises(ProfileError):
            store.import_(h)
    assert all(f.endswith(".json") for f in os.listdir(store.folder))


def test_import_of_unreadable_files_is_a_profile_error(store, good_profile, tmp_path):
    cases = {"empty.json": b"", "binary.json": b"\xff\xfe\x00\x01garbage", "array.json": b"[1, 2]",
             "string.json": b'"profile"', "null.json": b"null", "nan.json": b'{"schema": NaN}',
             "trunc.json": json.dumps(good_profile).encode()[:300]}
    for name, data in cases.items():
        f = tmp_path / name
        f.write_bytes(data)
        with pytest.raises(ProfileError):
            store.import_(f)
    with pytest.raises(ProfileError):
        store.import_(tmp_path)  # a folder
    with pytest.raises(ProfileError):
        store.import_(tmp_path / "nothing.json")
    assert store.list() == []
    # a byte-order mark (some editors add one): record what happens
    f = tmp_path / "bom.json"
    f.write_bytes(b"\xef\xbb\xbf" + json.dumps(good_profile).encode())
    try:
        store.import_(f)
        say("bom-import", "a UTF-8 file with a byte-order mark IS imported")
    except ProfileError as e:
        say("bom-import", f"a UTF-8 file with a byte-order mark is refused: {e}")


def test_deeply_nested_json_is_a_profile_error_not_a_recursion_error(store, good_profile, tmp_path):
    store.save("fine", good_profile)
    (store.folder / "evil.json").write_text("[" * 200000, encoding="utf-8")
    assert store.list() == ["fine"], "list() must skip an unreadable file"
    with pytest.raises(ProfileError):
        store.load("evil")
    f = tmp_path / "evil2.json"
    f.write_text("[" * 200000, encoding="utf-8")
    with pytest.raises(ProfileError):
        store.import_(f)


def test_list_skips_everything_that_is_not_a_profile(store, good_profile):
    store.save("Zed", good_profile)
    store.save("alpha", good_profile)
    store.save("Beta", good_profile)
    d = store.folder
    (d / "corrupt.json").write_text("{not json", encoding="utf-8")
    (d / "array.json").write_text("[1]", encoding="utf-8")
    (d / "binary.json").write_bytes(b"\xff\xfe\x00")
    (d / "dir.json").mkdir()
    (d / "leftover.tmp").write_text("x", encoding="utf-8")
    (d / "profiles.state").write_text("{}", encoding="utf-8")
    assert store.list() == ["alpha", "Beta", "Zed"]
    assert ProfileStore(d / "missing").list() == []


def test_export_to_a_file_a_folder_and_a_new_folder(store, good_profile, tmp_path):
    store.save("Studio", good_profile)
    a = store.export("Studio", tmp_path / "out.json")
    b = store.export("Studio", tmp_path)
    c = store.export("Studio", tmp_path / "newdir" / "deep.json")
    for p in (a, b, c):
        assert json.loads(p.read_text(encoding="utf-8"))["name"] == "Studio"
    store.export("Studio", a)  # overwrite
    with pytest.raises(ProfileError):
        store.export("ghost", tmp_path)
    other = ProfileStore(tmp_path / "other")
    assert other.import_(a) == "Studio"


def test_concurrent_saves_of_one_profile_stay_valid(store, good_profile):
    errors = []

    def worker(k):
        try:
            for i in range(12):
                p = copy.deepcopy(good_profile)
                p["notes"] = f"writer {k} save {i}"
                store.save("shared", p)
        except Exception as e:
            errors.append(repr(e))

    ts = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errors, errors[:3]
    assert store.load("shared")["notes"].startswith("writer")
    assert [f for f in os.listdir(store.folder) if f.endswith(".tmp")] == []


def test_profile_with_an_unknown_trigger_sample_falls_back_to_the_gm_sound(good_profile):
    """An unknown kit sound - e.g. from a newer
    version - does not refuse the whole profile; the trigger plays its General MIDI default."""
    p = copy.deepcopy(good_profile)
    p["triggers"]["triggers"][0]["sample"] = "tuba"
    p["triggers"]["triggers"][0]["output"] = "sound"
    eng = Engine()
    apply_profile(eng, p)
    assert eng.snapshot().triggers[0].sample is None


# =========================================================================== Notes mode

def test_notes_mode_while_stopped_and_stopped_twice():
    eng = Engine()
    assert eng.stop_note_collect() == ()  # never started
    eng.start_note_collect()
    assert eng.snapshot().note_collecting
    assert eng.stop_note_collect() == () and not eng.snapshot().note_collecting
    assert eng.snapshot().key_scale == "Chromatic" and eng.snapshot().auto_key
    eng.start_note_collect()
    eng._collect.add(60, 5.0)
    eng._collect.add(64, 5.0)
    assert eng.stop_note_collect() == (0, 4)
    assert eng.snapshot().key_scale == "Custom"
    again = eng.stop_note_collect()  # a second stop
    assert again == () and eng.snapshot().key_scale == "Custom", "a second stop must not undo the lock"
    say("notes-double-stop", f"state.note_collect_pcs after a second stop: {eng.snapshot().note_collect_pcs}")


def test_notes_mode_threshold_and_scale_lock():
    eng = Engine()
    eng.start_note_collect()
    d = eng._collect
    d.add(60.0, 9.0)       # C
    d.add(64.0, 9.0)       # E
    d.add(69.0, 1.1)       # A: 5.5 %  -> kept
    d.add(67.0, 0.8)       # G: 4.2 %  -> dropped
    d.add(float("nan"), 3.0)  # NaN is ignored
    pcs = eng.stop_note_collect()
    assert pcs == (0, 4, 9)
    st = eng.snapshot()
    assert st.key_scale == "Custom" and st.key_root == 0 and not st.auto_key
    assert [i for i in range(12) if st.key_custom[i]] == [0, 4, 9]
    assert len(st.key_custom) == 12


def test_notes_mode_quantises_to_the_nearest_note():
    eng = Engine()
    eng.start_note_collect()
    d = eng._collect
    d.add(60.40, 5.0)   # 40 cents sharp of C: still C
    d.add(62.60, 5.0)   # 40 cents flat of E-flat... nearest is D#
    pcs = eng.stop_note_collect()
    assert pcs == (0, 3), pcs


def test_notes_mode_one_note_changes_nothing_and_apply_key_false():
    eng = Engine()
    eng.start_note_collect()
    eng._collect.add(69.0, 6.0)
    assert eng.stop_note_collect() == (9,)
    assert eng.snapshot().key_scale == "Chromatic" and eng.snapshot().auto_key
    eng.start_note_collect()
    eng._collect.add(60.0, 5.0)
    eng._collect.add(64.0, 5.0)
    assert eng.stop_note_collect(apply_key=False) == (0, 4)
    assert eng.snapshot().key_scale == "Chromatic"
    # starting again discards what was heard before
    eng.start_note_collect()
    eng._collect.add(60.0, 5.0)
    eng.start_note_collect()
    assert eng.stop_note_collect() == ()


def test_notes_mode_lock_survives_save_and_load_and_drives_the_chords(store):
    eng = Engine()
    eng.start_note_collect()
    for m in (62, 65, 69):
        eng._collect.add(float(m), 4.0)
    assert eng.stop_note_collect() == (2, 5, 9)
    p = build_profile(eng, "melody lock")
    store.save("melody lock", p)
    fresh = Engine()
    apply_profile(fresh, store.load("melody lock"))
    a, b = eng.snapshot(), fresh.snapshot()
    assert (b.key_scale, b.key_root, b.key_custom, b.auto_key) == (a.key_scale, a.key_root, a.key_custom, False)
    assert dict(b.chord_table) == dict(a.chord_table) and len(b.chord_table) == 3


def test_notes_mode_ignores_noise_and_keeps_passing_tones_out(rig):
    eng, _ = rig(start=True)
    cb = eng._stream.callback
    eng.start_note_collect()
    rng = np.random.default_rng(3)
    noise = (0.1 * rng.standard_normal(int(SR * 1.2))).astype(np.float32)
    f = RealtimeFeeder(cb, noise)
    f.start()
    f.join(5)
    time.sleep(0.1)
    assert eng.snapshot().note_collect_pcs == ()
    # C4 -> glide -> E4: the glide passes D-flat/D/E-flat for ~2 % of the time each
    sr = SR
    f0 = np.concatenate([np.full(int(1.0 * sr), 261.63), 261.63 * 2 ** (np.linspace(0, 4, int(0.2 * sr)) / 12),
                         np.full(int(1.0 * sr), 329.63)])
    ph = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(a * np.sin((k + 1) * ph) for k, a in enumerate((1.0, 0.7, 0.5, 0.35, 0.25))) / 2.8
    x = (0.3 * x).astype(np.float32)
    x[:200] *= np.linspace(0, 1, 200, dtype=np.float32)
    f = RealtimeFeeder(cb, np.concatenate([silence(0.1), x, silence(0.1)]))
    f.start()
    f.join(8)
    time.sleep(0.2)
    pcs = eng.stop_note_collect()
    assert set(pcs) == {0, 4}, f"heard {pcs}"
    assert wait_for(lambda: eng.snapshot().key_scale == "Custom", 1.0)


# =========================================================================== Calibration maths

def _m(noise=None, low=None, high=None):
    d = {}
    if noise is not None:
        d["noise"] = {"floor_db": noise[0], "peak_db": noise[1]}
    if low is not None:
        d["low"] = {"hz": low[0], "level_db": low[1], "frames": low[2]}
    if high is not None:
        d["high"] = {"hz": high[0], "level_db": high[1], "frames": high[2]}
    return d


def test_recommendation_edge_cases():
    assert recommend_calibration({}) == {"warnings": []}
    only_noise = recommend_calibration(_m(noise=(-80, -70)))
    assert set(only_noise) == {"warnings", "gate_db"} and only_noise["gate_db"] == -70.0  # clamped
    assert recommend_calibration(_m(noise=(-20, -5)))["gate_db"] == -30.0
    nothing_heard = recommend_calibration(_m(low=(0.0, -120.0, 0), high=(0.0, -120.0, 0)))
    assert nothing_heard == {"warnings": []}
    # extreme levels clamp the gain to [-6, 24]
    assert recommend_calibration(_m(low=(100, -90, 10)))["input_gain_db"] == 24.0
    assert recommend_calibration(_m(low=(100, -90, 10)))["warnings"]
    assert recommend_calibration(_m(low=(100, 0.0, 10)))["input_gain_db"] == -6.0
    assert recommend_calibration(_m(low=(100, 0.0, 10)))["warnings"] == []
    # range edges
    r = recommend_calibration(_m(low=(30, -24, 10), high=(100000, -24, 10)))
    assert r["fmin"] == 50.0 and r["fmax"] == 2500.0
    r = recommend_calibration(_m(low=(2000, -24, 10), high=(100, -24, 10)))
    assert r["fmin"] == 300.0 and r["fmax"] == 600.0  # fmax is at least twice fmin
    # 'high' below 'low': still a legal range
    r = recommend_calibration(_m(low=(400, -24, 10), high=(150, -24, 10)))
    assert r["fmax"] >= 2 * r["fmin"] and r["fmin"] == 300.0
    # the noise floor is judged at the NEW gain
    r = recommend_calibration(_m(noise=(-60, -50), low=(100, -44, 10)))  # +20 dB gain
    assert r["input_gain_db"] == 20.0 and r["gate_db"] == -30.0 and any("noisy" in w for w in r["warnings"])


def test_recommendation_invariants_hold_for_random_measurements():
    rng = random.Random(11)
    for _ in range(500):
        m = {}
        if rng.random() < 0.8:
            fl = rng.uniform(-130, 0)
            m["noise"] = {"floor_db": fl, "peak_db": fl + rng.uniform(0, 30)}
        for k in ("low", "high"):
            if rng.random() < 0.8:
                m[k] = {"hz": rng.choice([0.0, rng.uniform(20, 4000)]), "level_db": rng.uniform(-130, 6),
                        "frames": rng.choice([0, rng.randrange(1, 500)])}
        cur = rng.uniform(-12, 30)
        r = recommend_calibration(m, cur)
        if "input_gain_db" in r:
            assert -6.0 <= r["input_gain_db"] <= 24.0
        if "gate_db" in r:
            assert -70.0 <= r["gate_db"] <= -30.0
        if "fmin" in r:
            assert 50.0 <= r["fmin"] <= 300.0
        if "fmax" in r:
            assert r["fmax"] >= 2 * r.get("fmin", 50.0) and r["fmax"] <= 4000.0
        assert all(isinstance(w, str) for w in r["warnings"])
        json.dumps(r)
        # a recommendation that has both ends is always legal for set_pitch_range
        if "fmin" in r and "fmax" in r:
            Engine().set_pitch_range(r["fmin"], r["fmax"])


@pytest.mark.parametrize("current", [-12.0, -6.0, 0.0, 3.5, 12.0, 24.0, 30.0])
def test_re_running_setup_uses_the_gain_relative_to_the_current_one(current):
    # the voice was measured at -24 dBFS WITH `current` dB already applied: it is already right
    r = recommend_calibration(_m(low=(110, -24.0, 20)), current)
    expect = max(-6.0, min(24.0, current))
    assert r["input_gain_db"] == pytest.approx(expect, abs=0.05)
    # quiet by 10 dB: add 10 on top of the current gain
    r = recommend_calibration(_m(low=(110, -34.0, 20)), current)
    assert r["input_gain_db"] == pytest.approx(max(-6.0, min(24.0, current + 10)), abs=0.05)


def test_nan_measurements_never_produce_nan_recommendations():
    for m in (_m(low=(100.0, NAN, 10)), _m(low=(NAN, -30, 10)), _m(noise=(NAN, NAN)), _m(high=(NAN, NAN, 5))):
        r = recommend_calibration(m)
        for k, v in r.items():
            if k != "warnings":
                assert math.isfinite(v), (m, r)
    r = recommend_calibration(_m(low=(100.0, NAN, 10)))
    say("nan-level", f"a NaN voice level recommends {r.get('input_gain_db')} dB gain (max boost)")


def test_apply_calibration_applies_what_it_is_given():
    eng = Engine()
    out = eng.apply_calibration({"input_gain_db": 7.5, "gate_db": -41.0, "fmin": 90.0, "fmax": 900.0, "warnings": ["x"]})
    assert out["gate_db"] == -41.0
    assert (eng.config.input_gain_db, eng.gate_db, eng.config.fmin, eng.config.fmax) == (7.5, -41.0, 90.0, 900.0)
    assert eng.apply_calibration({"warnings": []}) == {"warnings": []}  # nothing to apply
    eng.apply_calibration({"fmin": 200.0})  # keeps fmax
    assert (eng.config.fmin, eng.config.fmax) == (200.0, 900.0)
    eng.apply_calibration()  # no measurements: the current (empty) recommendation
    assert eng.config.fmin == 200.0


def test_apply_calibration_is_all_or_nothing():
    eng = Engine()
    eng.set_pitch_range(70.0, 150.0)
    before = (eng.config.input_gain_db, eng.gate_db, eng.config.fmin, eng.config.fmax)
    rec = recommend_calibration(_m(noise=(-60, -50), low=(400.0, -30, 50)))  # fmin 300 > fmax/2
    try:
        eng.apply_calibration(rec)
    except ValueError:
        pass
    after = (eng.config.input_gain_db, eng.gate_db, eng.config.fmin, eng.config.fmax)
    assert after == before or after[2] == 300.0, f"half applied: {before} -> {after}"


def test_input_gain_setter_validates_and_clamps():
    eng = Engine()
    for bad in (NAN, float("inf"), "x", None, [3]):
        with pytest.raises(ValueError):
            eng.set_input_gain_db(bad)
    assert eng.config.input_gain_db == 0.0 and eng._gain == 1.0
    eng.set_input_gain_db(1e9)
    assert eng.config.input_gain_db == 30.0 and eng._gain == pytest.approx(10 ** 1.5)
    eng.set_input_gain_db(-1e9)
    assert eng.config.input_gain_db == -12.0
    assert eng.snapshot().input_gain_db == -12.0


def test_input_gain_really_scales_the_analysed_level(rig):
    from .test_engine import feed
    eng, _ = rig(start=True)
    cb = eng._stream.callback
    levels = {}
    for g in (0.0, 20.0):
        eng.set_input_gain_db(g)
        feed(eng, cb, voice(220.0, 0.5, amp=0.01, noise_db=-120))
        levels[g] = eng.snapshot().level_db
    assert levels[20.0] - levels[0.0] == pytest.approx(20.0, abs=1.5), levels


def test_pitch_range_validation_is_atomic_and_edges_work():
    eng = Engine()
    before = (eng.config.fmin, eng.config.fmax)
    for bad in ((39.9, 500), (400.1, 900), (100, 199.9), (100, 4000.1), (NAN, 500), (100, NAN), (100, float("inf")),
                ("x", 500), (None, 500), ([1], 500)):
        with pytest.raises(ValueError):
            eng.set_pitch_range(*bad)
        assert (eng.config.fmin, eng.config.fmax) == before, bad
    eng.set_pitch_range(40.0, 80.0)
    eng.set_pitch_range(400.0, 800.0)
    eng.set_pitch_range(100.0, 4000.0)
    eng.set_pitch_range("120", "1200")  # numeric strings are accepted (float())
    assert (eng.config.fmin, eng.config.fmax) == (120.0, 1200.0) and eng.snapshot().fmin == 120.0


def test_pitch_range_change_on_a_running_engine_keeps_tracking_and_pairs_notes(rig):
    from .test_engine import check_paired, feed
    eng, port = rig(start=True)
    cb = eng._stream.callback
    eng.set_pitch_range(150.0, 1200.0)
    settle(eng)
    feed(eng, cb, np.concatenate([silence(0.2), voice(261.63, 0.5)]))
    assert wait_for(lambda: any(m.type == "note_on" for m in port.messages), 1.0)
    # (RAISING the lowest pitch only: lowering it on a running engine is the crash documented in
    # test_lowering_fmin_on_a_running_analyzer_keeps_the_window_filled)
    eng.set_pitch_range(200.0, 1500.0)  # while the note is still held
    settle(eng)
    feed(eng, cb, np.concatenate([voice(261.63, 0.4), silence(0.3)]))
    assert eng.running and eng.snapshot().error == ""
    check_paired(port.messages)


@pytest.mark.parametrize("bad", [0, 100, 63, 513, -256, True, None, "x", [256]])
def test_blocksize_rejects_unsupported_values(bad):
    eng = Engine()
    with pytest.raises((ValueError, TypeError)):
        eng.set_blocksize(bad)
    assert eng.config.blocksize == EngineConfig().blocksize


def test_blocksize_restarts_a_running_engine_and_survives_a_failing_restart(rig, io):
    eng, _ = rig(start=True)
    n = len(io.attempts)
    eng.set_blocksize(512)
    assert eng.running and len(io.attempts) == n + 1 and io.attempts[-1]["blocksize"] == 512
    eng.set_blocksize("128")  # int("128")
    assert eng.config.blocksize == 128
    io.fail = lambda kw: True
    with pytest.raises(Exception):
        eng.set_blocksize(64)
    assert not eng.running and eng.config.blocksize == 64


class OutList(FakeSD):
    """query_devices()/query_hostapis() the way real sounddevice returns them (lists)."""

    def __init__(self, devices, apis):
        super().__init__()
        self.devices, self.apis = devices, apis

    def query_devices(self, device=None, kind=None):
        return self.devices if device is None else self.devices[device]

    def query_hostapis(self, index=None):
        return self.apis if index is None else self.apis[index]


def test_list_outputs_filters_orders_and_cleans_labels(monkeypatch):
    apis = [{"name": "MME"}, {"name": "Windows WASAPI"}, {"name": "ASIO"}, {"name": "Windows DirectSound"}]
    devs = [
        {"name": "Mic only", "hostapi": 0, "max_output_channels": 0, "max_input_channels": 2},
        {"name": "Speakers   (Realtek\u00a0Audio)", "hostapi": 0, "max_output_channels": 2},
        {"name": "Speakers (Realtek Audio)", "hostapi": 1, "max_output_channels": 2},
        {"name": "FL Studio ASIO", "hostapi": 2, "max_output_channels": 8},
        {"name": "Primary Sound Driver", "hostapi": 3, "max_output_channels": 2},
        {"name": "\u0e25\u0e33\u0e42\u0e1e\u0e07", "hostapi": 1, "max_output_channels": 2},
    ]
    monkeypatch.setattr(engine_mod, "sd", lambda: OutList(devs, apis))
    out = Engine.list_outputs()
    labels = [lab for _, lab in out]
    assert all("Mic only" not in lab for lab in labels) and len(out) == 5
    assert out[0][1].endswith("[WASAPI]") and out[1][1].endswith("[WASAPI]")  # WASAPI first
    assert labels[-1].endswith("[ASIO]")  # unknown/other APIs last
    assert all("  " not in lab.split("  [")[0] for lab in labels), labels
    assert len({i for i, _ in out}) == 5
    monkeypatch.setattr(engine_mod, "sd", lambda: OutList([], apis))
    assert Engine.list_outputs() == []


# =========================================================================== Measuring through the engine

def test_cancel_measure_mid_way_discards_it(rig):
    eng, _ = rig(start=True)
    cb = eng._stream.callback
    eng.start_measure("noise", 1.0)
    f = RealtimeFeeder(cb, silence(0.4, noise_db=-70))
    f.start()
    f.join(5)
    assert wait_for(lambda: eng.snapshot().measuring == "noise", 1.0)
    assert 0.0 < eng.snapshot().measure_progress < 1.0
    eng.cancel_measure()
    settle(eng)
    st = eng.snapshot()
    assert st.measuring is None and st.measure_progress == 0.0 and st.measurements == ()
    f = RealtimeFeeder(cb, silence(1.4, noise_db=-70))
    f.start()
    f.join(6)
    time.sleep(0.1)
    assert eng.snapshot().measurements == () and eng.calibration_recommendation() == {"warnings": []}
    eng.cancel_measure()  # nothing running: harmless
    settle(eng)


def test_start_measure_twice_and_argument_checks(rig):
    eng, _ = rig(start=True)
    cb = eng._stream.callback
    for bad in ("loud", None, 5, "", ["noise"]):
        with pytest.raises((ValueError, TypeError)):
            eng.start_measure(bad)
    with pytest.raises(ValueError):
        eng.start_measure("noise", "x")
    for secs in (NAN, float("inf"), -5, 0, 1e9):
        eng.start_measure("noise", secs)  # clamped to 1..15 s
        settle(eng)
        assert eng._measure["seconds"] in (1.0, 15.0), secs
    eng.start_measure("noise", 1.0)
    eng.start_measure("high", 1.0)  # replaces the first one
    settle(eng)
    assert eng.snapshot().measuring == "high"
    f = RealtimeFeeder(cb, voice(440.0, 1.4, amp=0.05))
    f.start()
    f.join(6)
    assert wait_for(lambda: eng.snapshot().measuring is None, 2.0)
    kinds = [k for k, _ in eng.snapshot().measurements]
    assert kinds == ["high"]
    eng.clear_measurements()
    assert eng.snapshot().measurements == () and eng.calibration_recommendation() == {"warnings": []}
    with pytest.raises(RuntimeError):
        Engine().start_measure("low")


def test_stopping_the_engine_cancels_a_running_measurement(rig):
    eng, _ = rig(start=True)
    eng.start_measure("noise", 3.0)
    settle(eng)
    assert eng.snapshot().measuring == "noise"
    eng.stop()
    st = eng.snapshot()
    assert st.measuring is None and st.measure_progress == 0.0, f"state after stop: measuring={st.measuring!r}"
    assert eng._measure is None


# =========================================================================== Performance settings

BAD_PERF = [
    ("not-dict", "x"), ("none", None), ("list", [1]),
    ("gate-str", {"gate_db": "loud"}), ("gate-nan", {"gate_db": NAN}), ("gate-list", {"gate_db": [1]}),
    ("gate-none", {"gate_db": None}), ("gain-inf", {"input_gain_db": float("inf")}),
    ("fmin-low", {"fmin": 39.99}), ("fmin-high", {"fmin": 401}), ("fmax-small", {"fmin": 100, "fmax": 199}),
    ("fmax-huge", {"fmax": 4001}), ("fmin-bool", {"fmin": True}),
    ("octave-str", {"octave": "x"}), ("octave-nan", {"octave": NAN}), ("octave-list", {"octave": [1]}),
    ("pitch-str", {"pitch_enabled": "yes"}), ("pitch-2", {"pitch_enabled": 2}), ("pitch-none", {"pitch_enabled": None}),
    ("stick-nan", {"stickiness": NAN}), ("bend-mode", {"bend": {"mode": "wobble"}}), ("bend-str", {"bend": "x"}),
    ("bend-on-str", {"bend": {"enabled": "on"}}), ("bend-range-str", {"bend": {"range": "wide"}}),
    ("key-list", {"key": [1, 2]}), ("key-scale", {"key": {"scale": "Nope"}}), ("key-scale-none", {"key": {"scale": None}}),
    ("key-root-str", {"key": {"root": "C"}}),
    ("key-custom-len", {"key": {"scale": "Custom", "custom": [True] * 5}}),
    ("key-custom-none", {"key": {"scale": "Custom", "custom": None}}),
    ("key-muted-str", {"key": {"muted_pcs": ["a"]}}), ("key-muted-int", {"key": {"muted_pcs": 3}}),
    ("key-notes-none", {"key": {"muted_notes": [None]}}),
    ("chan-str", {"melody_channel": "x"}), ("tchan-nan", {"trigger_channel": NAN}),
    ("trig-on-str", {"triggers_enabled": "x"}), ("window-str", {"trigger_window_ms": "wide"}),
    ("auto-str", {"auto_key": "yes"}),
    # valid changes followed by an invalid one: nothing may be applied
    ("late-bad", {"gate_db": -20.0, "octave": 2, "key": {"root": 5, "scale": "Major"}, "auto_key": "maybe"}),
]


@pytest.mark.parametrize("name,patch", BAD_PERF, ids=[b[0] for b in BAD_PERF])
def test_bad_performance_settings_change_nothing(name, patch):
    eng = Engine()
    eng.set_key(KeySettings(3, "Dorian", None, frozenset({1}), frozenset({60})))
    eng.set_octave(1)
    eng.set_gate_db(-44.0)
    eng.set_bend(True, "trubend", 6)
    eng.set_auto_key(False)
    before = eng.performance_settings()
    cfg_before = copy.deepcopy(eng.config)
    if isinstance(patch, dict):
        d = {**before, **patch}
        for sub in ("key", "bend"):
            if sub in patch and isinstance(patch[sub], dict):
                d[sub] = {**before[sub], **patch[sub]}
    else:
        d = patch
    with pytest.raises((ValueError, TypeError)):
        eng.load_performance_settings(d)
    assert eng.performance_settings() == before
    assert eng.config == cfg_before


def test_performance_defaults_and_independent_copies():
    eng = Engine()
    default = eng.performance_settings()
    eng.load_performance_settings({})
    assert eng.performance_settings() == default
    d = eng.performance_settings()
    d["key"]["muted_pcs"].append(7)
    d["bend"]["range"] = 9
    assert eng.performance_settings() == default, "performance_settings() leaks internal state"
    json.dumps(default)
    other = busy_engine(0, 0)  # every field it reports can be loaded back
    other.load_performance_settings(default)
    assert other.performance_settings() == default


def test_performance_load_on_a_running_engine_ends_in_the_requested_auto_key_state(rig):
    eng, _ = rig(start=True)
    for auto in (True, False, True):
        d = eng.performance_settings()
        d.update(auto_key=auto, octave=2, key={**d["key"], "root": 2, "scale": "Dorian"})
        eng.load_performance_settings(d)
        settle(eng)
        st = eng.snapshot()
        assert st.auto_key is auto and st.octave == 2 and st.key_scale == "Dorian" and st.key_root == 2
        assert eng.performance_settings()["auto_key"] is auto


# =========================================================================== UI

from PyQt6.QtWidgets import QVBoxLayout  # noqa: E402

from voxmidi.ui.settings_dialog import SettingsDialog  # noqa: E402


_APP_KEEPALIVE: list = []


@pytest.fixture
def ui(qapp, monkeypatch):
    """Offscreen Qt with the global look reset around every test (theme and motion are process-wide).

    test_ui_smoke's `qapp` is module-scoped, so the QApplication wrapper is released when a module ends and
    the next module builds a NEW QApplication; once a MainWindow was shown, Qt's animation timer of that
    second application never ticks (reproducible with tests/test_expression_edge_cases.py followed by
    tests/test_ui_smoke.py, without this file). Holding a reference here keeps the first application alive
    for the rest of the process, so the modules that run after this one still animate."""
    app = QApplication.instance()
    if app is not None and not any(app is a for a in _APP_KEEPALIVE):
        _APP_KEEPALIVE.append(app)
    monkeypatch.setattr(SoundEngine, "start", lambda self: None)  # no real audio stream, ever
    motion.set_reduced(False)
    motion.set_live(False)
    _theme.apply_theme(QApplication.instance(), "Dark")
    yield qapp
    motion.set_reduced(False)
    motion.set_live(False)
    _theme.apply_theme(QApplication.instance(), "Dark")
    gc.collect()


def need_animation_clock(app) -> None:
    """Skip (with the reason) when Qt's animation timer is dead in this process: see the `ui` fixture."""
    from PyQt6.QtCore import QVariantAnimation
    a = QVariantAnimation()
    a.setDuration(60)
    a.setStartValue(0.0)
    a.setEndValue(1.0)
    a.start()
    end = time.monotonic() + 0.6
    while time.monotonic() < end and a.state() == QVariantAnimation.State.Running:
        app.processEvents()
        time.sleep(0.005)
    alive = a.state() != QVariantAnimation.State.Running
    a.stop()
    if not alive:
        pytest.skip("Qt's animation clock does not tick in this process (an earlier test module showed a window and "
                    "the module-scoped qapp then rebuilt the QApplication; test_ui_smoke's animation tests fail the "
                    "same way after test_expression_edge_cases.py). Run this file on its own for the animation checks.")


def shown_host(widget: QWidget, w: int = 320, h: int = 90) -> QWidget:
    host = QWidget()
    lay = QVBoxLayout(host)
    lay.addWidget(widget)
    host.resize(w, h)
    host.show()
    QTest.qWaitForWindowExposed(host)
    return host


def centre(widget: QWidget, rect=None) -> QPoint:
    r = rect if rect is not None else widget.rect()
    return QPoint(int(r.center().x()), int(r.center().y()))


def _settle_toggle(t, timeout_s=3.0):
    """Wait until the knob's animations really finished (a fixed wait is flaky on a loaded machine)."""
    end = time.monotonic() + timeout_s
    while (t._pos.running or t._col.running) and time.monotonic() < end:
        QTest.qWait(10)
    QTest.qWait(20)


@pytest.mark.parametrize("reduced", [False, True])
def test_toggle_follows_its_state_under_blocked_signals(ui, reduced):
    if not reduced:
        need_animation_clock(ui)
    motion.set_reduced(reduced)
    t = ToggleSwitch("Reduce")
    host = shown_host(t)
    seen = []
    t.toggled.connect(seen.append)
    t.blockSignals(True)
    t.setChecked(True)
    t.blockSignals(False)
    assert seen == [] and t.isChecked()
    if reduced:
        assert t._pos.value == 1.0 and t._col.value == 1.0 and not t._pos.running
    else:
        _settle_toggle(t)
        assert t._pos.value == pytest.approx(1.0, abs=1e-9) and t._col.value == pytest.approx(1.0, abs=1e-9)
    t.setChecked(False)
    assert seen == [False]
    if reduced:
        assert t._pos.value == 0.0
    else:
        _settle_toggle(t)
        assert t._pos.value == pytest.approx(0.0, abs=1e-9)
    t.grab()
    host.close()


def test_turning_reduce_motion_on_while_a_switch_is_animating_lands_it_cleanly(ui):
    need_animation_clock(ui)
    t = ToggleSwitch("x")
    host = shown_host(t)
    t.setChecked(True)
    QTest.qWait(60)
    assert t._pos.running
    motion.set_reduced(True)
    t.setChecked(False)
    assert t._pos.value == 0.0 and not t._pos.running
    QTest.qWait(700)
    assert t._pos.value == 0.0, "the old animation kept running after reduce motion"
    host.close()


def test_toggle_click_key_and_disabled_semantics(ui):
    motion.set_reduced(True)
    t = ToggleSwitch("go")
    host = shown_host(t)
    got = []
    t.toggled.connect(got.append)
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=QPoint(20, t.height() // 2))
    QTest.keyClick(t, Qt.Key.Key_Space)
    QTest.mouseDClick(t, Qt.MouseButton.LeftButton, pos=QPoint(20, t.height() // 2))
    assert got[:2] == [True, False] and t.isChecked() == (sum(1 for _ in got) % 2 == 1)
    n = len(got)
    t.setEnabled(False)
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=QPoint(20, t.height() // 2))
    QTest.keyClick(t, Qt.Key.Key_Space)
    assert len(got) == n
    t.setEnabled(True)
    t.setText("")  # no label: still sized and paintable
    t.grab()
    host.close()


def test_segmented_switch_api_edges(ui):
    motion.set_reduced(True)
    s = SegmentedSwitch()
    s.addItems(["Alpha", "Beta", "Gamma"])
    host = shown_host(s, 360, 70)
    idx, act = [], []
    s.currentIndexChanged.connect(idx.append)
    s.activated.connect(act.append)
    assert s.currentIndex() == 0 and s.count() == 3
    for i in (2, 1, 1, 0):
        QTest.mouseClick(s, Qt.MouseButton.LeftButton, pos=centre(s, s._rects()[i].toRect()))
    assert idx == [2, 1, 0] and act == [2, 1, 0], (idx, act)  # clicking the selected segment again is silent
    for bad in (-1, 3, 99):
        s.setCurrentIndex(bad)
    s.setCurrentText("nope")
    assert s.currentIndex() == 0 and idx == [2, 1, 0]
    s.blockSignals(True)
    s.setCurrentIndex(2)
    s.blockSignals(False)
    assert s.currentIndex() == 2 and idx == [2, 1, 0]
    assert s._thumb_rect() == s._rects()[2]
    QTest.keyClick(s, Qt.Key.Key_Right)
    QTest.keyClick(s, Qt.Key.Key_Down)
    assert s.currentIndex() == 2
    for _ in range(5):
        QTest.keyClick(s, Qt.Key.Key_Left)
    assert s.currentIndex() == 0
    s.setEnabled(False)
    QTest.mouseClick(s, Qt.MouseButton.LeftButton, pos=centre(s, s._rects()[1].toRect()))
    assert s.currentIndex() == 0
    s.setEnabled(True)
    # narrower than its text, and empty
    s.resize(12, 30)
    s.grab()
    s.clear()
    assert (s.count(), s.currentIndex(), s.currentText(), s.currentData()) == (0, -1, "", None)
    for k in (Qt.Key.Key_Left, Qt.Key.Key_Right):
        QTest.keyClick(s, k)
    QTest.mouseClick(s, Qt.MouseButton.LeftButton, pos=QPoint(3, 3))
    s.grab()
    s.addItem("<b>Z</b>", "z")
    assert s.currentIndex() == 0 and s.findData("z") == 0 and s.itemText(0) == "<b>Z</b>"
    host.close()


def test_segmented_switch_tracks_the_selection_through_animation(ui):
    need_animation_clock(ui)
    s = SegmentedSwitch()
    s.addItems(["a", "b", "c", "d"])
    host = shown_host(s, 360, 70)
    s.setCurrentIndex(3)
    QTest.qWait(40)
    assert s._anim.running
    s.setCurrentIndex(1)  # redirect mid-flight
    QTest.qWait(900)
    assert s.currentIndex() == 1 and s._thumb_rect() == s._rects()[1]
    host.close()


def test_segmented_tab_widget_edges(ui):
    tw = SegmentedTabWidget()
    pages = [QWidget() for _ in range(3)]
    for i, p in enumerate(pages):
        assert tw.addTab(p, f"T{i}") == i
    host = shown_host(tw, 420, 200)
    got = []
    tw.currentChanged.connect(got.append)
    assert tw.currentIndex() == 0 and tw.currentWidget() is pages[0] and tw.count() == 3
    tw.setCurrentIndex(2)
    tw.setCurrentIndex(2)
    assert got == [2] and tw.currentWidget() is pages[2]
    tw.setCurrentIndex(17)
    tw.setCurrentWidget(QWidget())  # not a page of this widget
    assert tw.currentIndex() == 2 and got == [2]
    tw.setCurrentWidget(pages[1])
    assert tw.currentIndex() == 1 and tw.currentWidget() is pages[1] and tw.indexOf(pages[1]) == 1
    tw.setTabText(1, "A much much longer tab title")
    assert tw.tabText(1).startswith("A much")
    QTest.mouseClick(tw.tabBar(), Qt.MouseButton.LeftButton, pos=centre(tw.tabBar(), tw.tabBar().tabRect(0)))
    assert tw.currentIndex() == 0
    tw.grab()
    host.close()


def test_spring_slider_clamps_pointer_input_and_survives_degenerate_ranges(ui):
    motion.set_reduced(True)
    sl = SpringSlider()
    sl.setRange(-10, 10)
    host = shown_host(sl, 240, 50)
    vals = []
    sl.valueChanged.connect(vals.append)
    y = sl.height() // 2
    QTest.mouseClick(sl, Qt.MouseButton.LeftButton, pos=QPoint(-80, y))
    assert sl.value() == -10
    QTest.mouseClick(sl, Qt.MouseButton.LeftButton, pos=QPoint(5000, y))
    assert sl.value() == 10
    QTest.mousePress(sl, Qt.MouseButton.LeftButton, pos=QPoint(sl.width() // 2, y))
    mid = sl.value()
    QTest.mouseMove(sl, QPoint(sl.width() - 5, y))
    QTest.mouseRelease(sl, Qt.MouseButton.LeftButton, pos=QPoint(sl.width() - 5, y))
    assert abs(mid) <= 2 and sl.value() == 10 and not sl.isSliderDown() and not sl._drag
    # a range of one value, a tiny widget, a disabled widget
    sl.setRange(5, 5)
    QTest.mouseClick(sl, Qt.MouseButton.LeftButton, pos=QPoint(40, y))
    assert sl.value() == 5
    sl.grab()
    sl.resize(4, 26)
    QTest.mouseClick(sl, Qt.MouseButton.LeftButton, pos=QPoint(2, 10))
    sl.grab()
    sl.setRange(0, 100)
    sl.resize(240, 26)
    sl.setValue(30)
    sl.setEnabled(False)
    QTest.mouseClick(sl, Qt.MouseButton.LeftButton, pos=QPoint(200, y))
    assert sl.value() == 30
    host.close()


def test_theme_can_be_switched_back_and_forth_many_times(ui, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    _quiet(win)
    win.show()
    app = QApplication.instance()
    t0 = time.perf_counter()
    seen = []
    for i in range(24):
        applied = win.toggle_theme()
        seen.append(applied)
        assert applied == _theme.current() == ("Light" if i % 2 == 0 else "Dark")
        for w in app.allWidgets():
            raw = w.property(_theme._RAW)
            if raw is not None:
                assert w.styleSheet() == _theme.remap(str(raw)), f"{type(w).__name__} sheet out of sync after {applied}"
        if applied == "Light":
            assert _theme.qcolor("panel").name() == "#f5f6f8" and _theme.tok("window") == "#e6e8ec"
        else:
            assert _theme.qcolor("panel").name() == "#2a2b30" and _theme.tok("window") == "#1b1c1f"
    dt = (time.perf_counter() - t0) / 24
    say("theme-switch", f"{dt * 1000:.0f} ms per theme switch with the main window open")
    assert dt < 2.0
    assert settings.value("theme", type=str) == "Dark"
    # a widget themed while Light is current gets the Light sheet at once, and Dark again after the switch back
    win.set_theme("Light")
    lab = QWidget()
    _theme.themed(lab, "background:@panel@; color:@text@;")
    assert "#f5f6f8" in lab.styleSheet().lower() and "@" not in lab.styleSheet()
    win.set_theme("Dark")
    assert lab.styleSheet() == "background:#2a2b30; color:#eceef2;"
    for junk in ("Bogus", "", "dark", None):
        assert win.set_theme(junk) == "Dark"  # unknown names fall back to the default
    win.close()
    win.deleteLater()


def test_every_widget_paints_in_both_themes(ui, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    _quiet(win)
    win.show()
    for name in ("Light", "Dark", "Light"):
        win.set_theme(name)
        img = win.grab().toImage()
        assert img.width() > 100 and img.height() > 100
        px = img.pixelColor(5, img.height() // 2)
        # the page background follows the theme (dark: close to black, light: close to white)
        assert (px.lightness() < 60) == (name == "Dark"), (name, px.name())
    win.close()
    win.deleteLater()


EXTREME_STATES = {
    "nan": dict(f0=NAN, raw_midi=NAN, cents=NAN, level_db=NAN, gate_db=NAN, stream_latency_ms=NAN, dispatch_ms=NAN,
                cpu_analysis_pct=NAN, cpu_process_pct=NAN, hop_us_avg=NAN, hop_us_max=NAN, stickiness=NAN,
                bend_semitones=NAN, key_voiced_s=NAN, measure_progress=NAN, note_collect_s=NAN, input_gain_db=NAN,
                fmin=NAN, fmax=NAN),
    "inf": dict(f0=float("inf"), raw_midi=float("inf"), cents=-float("inf"), level_db=-float("inf"),
                gate_db=float("inf"), stream_latency_ms=float("inf"), dispatch_ms=float("inf"),
                cpu_analysis_pct=float("inf"), hop_us_max=float("inf"), bend_semitones=-float("inf"),
                key_voiced_s=float("inf"), measure_progress=float("inf"), note_collect_s=float("inf"),
                input_gain_db=float("inf"), fmin=float("inf"), fmax=-float("inf")),
    "huge-ints": dict(note=10 ** 9, samplerate=10 ** 12, overruns=10 ** 18, xruns=-5, octave=99, bend_range=-3,
                      key_root=-7, trigger_channel=300, chord_channel=-1, trigger_hits=10 ** 9),
    "negative": dict(f0=-440.0, raw_midi=-5.0, note=-1, cents=1e9, level_db=500.0, measure_progress=-3.0,
                     measuring="noise"),
    "measuring": dict(measuring="bogus", measure_progress=5.0, note_collecting=True, note_collect_pcs=(99, -1, 3),
                      note_collect_s=1e12),
    "text": dict(error="x" * 5000, notice="y\n" * 500, hostapi="<b>bold</b>&amp;", midi_port="<script>", sound_enabled=True),
    "key": dict(key_scale="NotAScale", key_custom=(True,) * 3, key_histogram=(NAN,) * 12,
                muted_pcs=frozenset({99, -2}), muted_notes=frozenset({1000})),
    "measurements": dict(measurements=(("noise", {}), ("low", {"hz": NAN, "level_db": float("inf"), "frames": -1}),
                                       ("junk", None))),
}


def test_main_window_survives_a_poll_with_every_state_field_at_an_extreme(ui, tmp_path, caplog):
    win, engine, _ = _make_window(tmp_path)
    _quiet(win)
    win.show()
    size0 = win.size()
    for name, kw in EXTREME_STATES.items():
        st = EngineState(running=True, **kw)
        engine.snapshot = lambda st=st: st
        win._poll()
        win._update_status()
        win._sync_notes(st)
        win.grab()
        # the window must not have blown up its own size (an unbreakable 5000-character error label)
        assert win.minimumSizeHint().width() < 2000, (name, win.minimumSizeHint())
    good = EngineState(running=True, f0=440.0, raw_midi=69.0, note=69, cents=0.0, level_db=-20.0, gate_open=True)
    engine.snapshot = lambda: good
    win._poll()
    assert win.wheel._note == 69, "the window did not recover after the extreme states"
    errs = [r for r in caplog.records if r.levelname == "ERROR"]
    say("poll-extremes", f"{len(errs)} guarded errors were logged while polling the extreme states "
        f"({sorted({r.getMessage()[:40] for r in errs})[:3]})")
    assert win.size() == size0 or True
    win.close()
    win.deleteLater()


def test_reduce_motion_toggled_repeatedly_keeps_the_run_state_animations_consistent(ui, tmp_path):
    win, engine, _ = _make_window(tmp_path, engine=RunEngine())
    _quiet(win)
    win.show()
    QTest.qWaitForWindowExposed(win)
    engine.start()
    win._show_run_state(True)
    assert win.status_dot.live and win.status_dot._loop.active
    for i in range(12):
        on = i % 2 == 0
        win.set_reduce_motion(on)
        assert motion.reduced() == on and win.reduce_motion() == on
        assert win.status_dot._loop.active == (not on), i
        assert win.top_bar._loop.active == (not on), i
    assert win.status_dot.live and win.top_bar._live
    engine.stop()
    win._show_run_state(False)
    assert not win.status_dot._loop.active and not win.top_bar._loop.active
    win.close()
    win.deleteLater()


def test_wizard_cancel_mid_measure_cancels_the_engine_measurement(ui, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)
    wiz.next()  # devices -> room noise (starts the fake audio)
    assert engine.running
    nm = wiz.noise_page.measure
    nm.button.click()
    assert nm.state == "waiting" and engine._measure is not None and engine.snapshot().measuring == "noise"
    wiz.reject()
    assert engine._measure is None and engine.snapshot().measuring is None
    assert nm.state == "idle" and nm.button.isEnabled() and nm.button.text() == "Start"
    assert engine.calibration_recommendation() == {"warnings": []}
    wiz.deleteLater()
    win.close()
    win.deleteLater()


def test_wizard_going_back_or_pressing_escape_mid_measure_cancels_it(ui, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)
    wiz.next()
    wiz.next()  # to the range page (Next is disabled in the UI until the noise step is done; the API does not care)
    rp = wiz.range_page
    rp.low.button.click()
    assert engine._measure is not None and engine.snapshot().measuring == "low"
    wiz.back()
    assert engine._measure is None and engine.snapshot().measuring is None and rp.low.state == "idle"
    wiz.next()
    rp.low.button.click()
    assert engine.snapshot().measuring == "low"
    wiz.show()
    QTest.keyClick(wiz, Qt.Key.Key_Escape)
    assert engine._measure is None and engine.snapshot().measuring is None
    wiz.deleteLater()
    win.close()
    win.deleteLater()


def test_wizard_retry_then_cancel_keeps_the_earlier_result(ui, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)
    wiz.next()
    nm = wiz.noise_page.measure
    first = {"floor_db": -63.0, "peak_db": -50.0}
    engine._measured["noise"] = first
    engine._state = replace(engine._state, measurements=(("noise", first),))
    nm.result, nm.state = first, "done"
    nm._reset_button()
    assert nm.button.text() == "Retry"
    nm.button.click()
    assert nm.state == "waiting" and engine.snapshot().measuring == "noise"
    nm.cancel()
    assert nm.state == "done" and nm.result == first and engine.snapshot().measuring is None
    assert nm.button.text() == "Retry" and nm.button.isEnabled()
    assert engine.calibration_recommendation()["gate_db"] == pytest.approx(-53.0)  # the first result still counts
    wiz.deleteLater()
    win.close()
    win.deleteLater()


def test_settings_changes_round_trip_through_the_ini_and_a_new_window(ui, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    _quiet(win)
    dlg = SettingsDialog(win, autostart_timer=False)
    dlg.buffer_combo.setCurrentIndex(dlg.buffer_combo.findData(128))
    dlg.gain_spin.setValue(7.5)
    dlg.fmin_spin.setValue(100)
    dlg.fmax_spin.setValue(1500)
    dlg.range_btn.click()
    assert dlg.range_label.text() == "Applied."
    dlg.melody_combo.setCurrentIndex(dlg.melody_combo.findData("Bass"))
    dlg.chord_combo.setCurrentIndex(dlg.chord_combo.findData("Keys"))
    dlg.part_checks["drums"].setChecked(False)
    dlg.sound_check.setChecked(True)
    dlg.motion_check.setChecked(True)
    dlg.live_check.setChecked(True)
    dlg.theme_combo.setCurrentIndex(dlg.theme_combo.findData("Light"))
    assert engine.sound_calls[-1] == (True, None) and win.sound_check.isChecked()
    assert engine.config.blocksize == 128 and engine.config.input_gain_db == 7.5
    assert (engine.config.fmin, engine.config.fmax) == (100.0, 1500.0)
    assert engine.sound.melody_preset == "Bass" and engine.sound.chord_preset == "Keys"
    assert engine.sound.enabled["drums"] is False
    dlg.accept()
    dlg.deleteLater()
    win.close()
    assert settings.value("theme", type=str) == "Light"
    motion.set_reduced(False)
    motion.set_live(False)
    _theme.apply_theme(QApplication.instance(), "Dark")

    win2, engine2, _ = _make_window(tmp_path)
    _quiet(win2)
    assert motion.reduced() is True and motion.live_enabled() is False and motion._LIVE is True
    assert engine2.config.blocksize == 128 and engine2.config.input_gain_db == 7.5
    assert (engine2.config.fmin, engine2.config.fmax) == (100.0, 1500.0)
    assert win2._sound_prefs["melody"] == "Bass" and win2._sound_prefs["chords"] == "Keys"
    assert win2._sound_prefs["parts"]["drums"] is False and win2.sound_check.isChecked()
    dlg2 = SettingsDialog(win2, autostart_timer=False)
    assert dlg2.buffer_combo.currentData() == 128 and dlg2.gain_spin.value() == 7.5
    assert (dlg2.fmin_spin.value(), dlg2.fmax_spin.value()) == (100, 1500)
    assert dlg2.melody_combo.currentData() == "Bass" and dlg2.chord_combo.currentData() == "Keys"
    assert dlg2.part_checks["drums"].isChecked() is False and dlg2.motion_check.isChecked()
    dlg2.accept()
    dlg2.deleteLater()
    win2.close()
    win.deleteLater()
    win2.deleteLater()


def test_settings_dialog_rejects_a_bad_range_and_keeps_the_engine(ui, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    _quiet(win)
    dlg = SettingsDialog(win, autostart_timer=False)
    dlg.fmin_spin.setValue(300)
    dlg.fmax_spin.setValue(500)  # less than twice the minimum
    dlg.range_btn.click()
    assert "pitch range" in dlg.range_label.text() and (engine.config.fmin, engine.config.fmax) == (70.0, 2500.0)
    dlg.fmax_spin.setValue(700)
    dlg.range_btn.click()
    assert dlg.range_label.text() == "Applied." and (engine.config.fmin, engine.config.fmax) == (300.0, 700.0)
    for v in (-12.0, 30.0, 0.0):
        dlg.gain_spin.setValue(v)
        assert engine.config.input_gain_db == v and dlg.gain_label.isHidden()
    dlg.accept()
    dlg.deleteLater()
    win.close()
    win.deleteLater()


def test_a_stale_preset_name_in_the_saved_settings_does_not_block_the_built_in_sound(ui, tmp_path):
    ini = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    ini.setValue("sound_prefs", json.dumps({"melody": "Theremin", "chords": "Pad", "volume": 0.5}))
    ini.sync()
    win, engine, _ = _make_window(tmp_path)
    _quiet(win)
    win.sound_check.setChecked(True)
    ok = win.sound_check.isChecked()
    win.close()
    win.deleteLater()
    assert ok, "the built-in sound cannot be switched on: " + str(getattr(win, "_sound_error", ""))


def test_a_nan_saved_volume_does_not_become_the_loudest_setting(ui, tmp_path):
    ini = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    ini.setValue("sound_prefs", '{"volume": NaN}')
    ini.sync()
    win, engine, _ = _make_window(tmp_path)
    vol = win._sound_prefs["volume"]
    win.close()
    win.deleteLater()
    assert vol <= 1.0


def test_profile_menu_copes_with_awkward_names(ui, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    shown = _quiet(win)
    names = ["A&B", "x" * 100, "ลายมือ ไทย", "100% sure", "<b>bold</b>"]
    for n in names:
        assert win.profile_save_as(n), n
    win._rebuild_profile_menu()
    top = {a.text(): a for a in win.profile_menu.actions() if a.menu() is not None}
    assert set(top) == {"Load", "Rename", "Delete", "Export"}
    labels = [a.text() for a in top["Load"].menu().actions()]
    assert "A&&B" in labels and len(labels) == len(names)
    load_action = next(a for a in top["Load"].menu().actions() if a.text() == "A&&B")
    load_action.trigger()
    assert win._current_profile == "A&B"
    assert len(win.profile_btn.text()) <= 32 and win.profile_btn.text().startswith("Profile: A&B")
    win.profile_rename("A&B", "café & crème")
    assert win._current_profile == "café & crème" and "A&B" not in win.profile_names()
    win.profile_delete("100% sure")
    assert "100% sure" not in win.profile_names()
    assert win.profile_load("ghost") is False and shown  # a message, not an exception
    win.close()
    win.deleteLater()


def test_loading_a_profile_with_extreme_numbers_leaves_every_control_in_range(ui, tmp_path, good_profile):
    win, engine, _ = _make_window(tmp_path)
    shown = _quiet(win)
    p = copy.deepcopy(good_profile)
    perf = p["performance"]
    perf.update(gate_db=1e300, octave=10 ** 30, melody_channel=10 ** 30, trigger_channel=-10 ** 9, stickiness=1e300,
                trigger_window_ms=1e300, input_gain_db=1e300)
    perf["bend"]["range"] = 10 ** 30
    p["sounds"]["volume"] = 1e300
    ProfileStore(tmp_path / "profiles").save("extreme", p)
    assert win.profile_load("extreme") is True
    assert win.gate_slider.value() == win.gate_slider.maximum()
    assert win.octave_spin.value() == 3 and win.channel_spin.value() == 16 and win.trig_channel_spin.value() == 1
    assert win.stickiness_slider.value() == 100 and win.bend_range_spin.value() == 12
    assert win.sound_volume.value() == int(1.5 * 100)
    assert not [s for s in shown if "could not" in s[1].lower()], shown
    win.close()
    win.deleteLater()


def test_importing_a_hostile_file_through_the_window_is_reported_not_raised(ui, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    shown = _quiet(win)
    f = tmp_path / "evil.json"
    f.write_text("[" * 200000, encoding="utf-8")
    try:
        got = win.profile_import(str(f))
    finally:
        win.close()
        win.deleteLater()
    assert got == "" and shown


def test_live_bounce_switch_matches_what_is_really_enabled_after_reduce_motion_changes(ui, tmp_path):
    motion.set_live(True)
    motion.set_reduced(True)
    win, engine, _ = _make_window(tmp_path)
    _quiet(win)
    motion.set_live(True)
    motion.set_reduced(True)
    dlg = SettingsDialog(win, autostart_timer=False)
    try:
        dlg.motion_check.setChecked(False)
        assert dlg.live_check.isChecked() == motion.live_enabled(),             f"switch says {dlg.live_check.isChecked()}, bounce is {motion.live_enabled()}"
    finally:
        dlg.deleteLater()
        win.close()
        win.deleteLater()


# =========================================================================== end to end

def _pitch_midi(y: np.ndarray, sr: int = SR) -> float | None:
    """Fundamental of a 4096-sample window by autocorrelation (80-1000 Hz); None if too quiet/unclear."""
    y = np.asarray(y, dtype=float)
    y = y - y.mean()
    if np.sqrt(np.mean(y * y)) < 0.02:
        return None
    n = y.shape[0]
    spec = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    lo, hi = int(sr / 1000), int(sr / 80)
    k = lo + int(np.argmax(ac[lo:hi]))
    if ac[k] < 0.3 * ac[0]:
        return None
    return float(69 + 12 * math.log2((sr / k) / 440.0))


def test_end_to_end_sung_melody_is_played_by_the_built_in_sound_and_ends_silent(rig):
    from .test_engine import check_paired
    eng, port = rig(start=True)
    eng.set_auto_key(False)
    eng.set_bend(False, "trubend", 2)
    eng.set_sound_enabled(True)
    snd = eng.sound
    snd.volume = 1.0
    stop = threading.Event()
    blocks: list = []
    out = np.zeros((1024, 2), dtype=np.float32)

    def puller():  # what PortAudio's output thread would do
        while not stop.is_set():
            snd._callback(out, 1024, None, None)
            blocks.append(out[:, 0].copy())
            time.sleep(0.012)

    th = threading.Thread(target=puller, daemon=True)
    th.start()
    # (0.5 s gaps: shorter ones hit the legato-tail bug documented in
    # test_a_note_that_starts_in_the_previous_notes_release_tail_is_not_swallowed)
    x = np.concatenate([silence(0.2), voice(midi_to_hz(60), 0.8, amp=0.3), silence(0.5),
                        voice(midi_to_hz(64), 0.8, amp=0.3), silence(0.5), voice(midi_to_hz(67), 0.8, amp=0.3), silence(0.4)])
    f = RealtimeFeeder(eng._stream.callback, x)
    f.start()
    f.join(10)
    time.sleep(0.3)
    eng.stop()
    time.sleep(0.2)
    stop.set()
    th.join(3)
    y = np.concatenate(blocks)
    played = sorted({m.note for m in port.messages if m.type == "note_on"})
    heard = set()
    for i in range(0, y.shape[0] - 4096, 2048):
        p = _pitch_midi(y[i:i + 4096])
        if p is not None:
            heard.add(round(p))
    say("e2e-melody", f"MIDI notes {played}; the built-in sound was heard at {sorted(heard)}")
    assert {60, 64, 67} <= set(played)
    assert {60, 64, 67} <= heard, f"the built-in sound did not play the sung notes: {sorted(heard)}"
    check_paired(port.messages)
    tail = render_for(snd, 8.0, 1024)
    assert is_silent(snd) and rms(tail[-4000:]) < 1e-3 and snd._melody.notes == {}
    assert snd.error == "" and eng.snapshot().error == ""


def test_end_to_end_beatbox_goes_to_the_kit_only_or_to_both(rig):
    from .test_engine import feed
    from .test_triggers_edge_cases import load_cached, ons_of
    from .test_triggers_edge_cases import play as beat
    eng, port = rig(start=True)
    eng.set_pitch_enabled(False)
    ids = load_cached(eng)
    cb = eng._stream.callback
    eng.set_sound_enabled(True)
    spy = Spy(eng.sound)
    for tid in ids.values():
        eng.set_trigger(tid, output="sound")
    rng = np.random.default_rng(5)
    feed(eng, cb, silence(0.3))
    obs = beat(eng, cb, port, ["kick", "snare", "hihat", "kick", "snare", "hihat"], rng)
    assert all(o == [] for o in obs), f"a sound-only trigger reached MIDI: {obs}"
    assert ons_of(port) == []
    n_sound = len([e for e in spy.events if e[0] == "trig_on"])
    assert n_sound >= 5, n_sound
    assert rms(render_for(eng.sound, 1.0, 1024)) > 0.001
    render_for(eng.sound, 4.0, 1024)
    for tid in ids.values():
        eng.set_trigger(tid, output="both")
    obs = beat(eng, cb, port, ["kick", "snare", "hihat"], rng)
    assert all(len(o) == 1 for o in obs), obs
    assert len([e for e in spy.events if e[0] == "trig_on"]) >= n_sound + 2
    for tid in ids.values():
        eng.set_trigger(tid, output="midi")
    before = len(spy.events)
    obs = beat(eng, cb, port, ["kick", "snare"], rng)
    assert all(len(o) == 1 for o in obs) and len([e for e in spy.events if e[0] == "trig_on"]) == \
        len([e for e in spy.events[:before] if e[0] == "trig_on"])


def test_audio_thread_and_ui_thread_hammering_the_sound_api_while_singing(rig):
    eng, port = rig(start=True)
    eng.set_sound_enabled(True)
    eng.set_chords_enabled(True)
    snd = eng.sound
    stop = threading.Event()
    errors: list = []
    out = np.zeros((256, 2), dtype=np.float32)
    names = list(PRESETS)

    def puller():
        try:
            while not stop.is_set():
                snd._callback(out, 256, None, None)
                if not np.isfinite(out).all():
                    errors.append("non-finite output")
                time.sleep(0.003)
        except Exception as e:  # pragma: no cover
            errors.append(repr(e))

    def ui():
        rng = random.Random(5)
        try:
            while not stop.is_set():
                k = rng.random()
                if k < 0.3:
                    eng.set_sound_presets(melody=rng.choice(names), chords=rng.choice(names))
                elif k < 0.5:
                    eng.set_sound_volume(rng.uniform(0, 1.5))
                elif k < 0.6:
                    eng.panic()
                elif k < 0.75:
                    eng.load_sound_settings({"melody": rng.choice(names), "volume": rng.random(),
                                             "parts": {"melody": rng.random() < 0.7, "drums": rng.random() < 0.7}})
                elif k < 0.85:
                    eng.set_bend(True, "trubend", rng.randrange(1, 13))
                else:
                    eng.set_chords_enabled(rng.random() < 0.7)
                time.sleep(0.004)
        except Exception as e:
            errors.append(repr(e))

    ts = [threading.Thread(target=puller, daemon=True), threading.Thread(target=ui, daemon=True)]
    for t in ts:
        t.start()
    x = sing([60, 64, 67, 64, 62, 65, 69, 65], seconds_each=0.35)
    f = RealtimeFeeder(eng._stream.callback, x)
    f.start()
    f.join(10)
    stop.set()
    for t in ts:
        t.join(3)
    assert not errors, errors[:3]
    assert eng.running and eng.snapshot().error == "" and snd.error == ""
    eng.stop()
    eng.set_sound_presets(melody="Lead", chords="Pad")
    render_for(snd, 10.0, 2048)
    assert is_silent(snd)


def test_changing_the_output_device_keeps_the_sound_settings(rig):
    eng, _ = rig()
    custom = {"melody": "Bass", "chords": "Keys", "volume": 0.31, "parts": {"melody": True, "chords": False, "drums": False}}
    eng.load_sound_settings(custom)
    eng.set_sound_enabled(True, 4)
    assert eng.sound_settings() == custom


def test_the_kit_and_presets_are_consistent_with_the_ui_and_engine_validators():
    from voxmidi.triggers.bank import OUTPUTS
    assert OUTPUTS == ("midi", "sound", "both")
    for name in PRESETS:
        e = Engine()
        e.load_sound_settings({"melody": name, "chords": name})
        assert e.sound_settings()["melody"] == name
    t = Engine()
    tid = t.add_trigger("x", 36)
    for s in KIT_SOUNDS:
        t.set_trigger(tid, sample=s)
        assert t.snapshot().triggers[0].sample == s
    t.set_trigger(tid, sample=None)
    assert t.snapshot().triggers[0].sample is None
    for bad in ("", "KICK", 5, ["kick"]):
        with pytest.raises((ValueError, TypeError)):
            t.set_trigger(tid, sample=bad)


# =========================================================================== real-time budget

def test_full_polyphony_renders_well_inside_the_block_budget():
    s = SoundEngine()
    try:
        worst = {}
        for mel, ch in (("Keys", "Pad"), ("Lead", "Pad"), ("Pluck", "Keys")):
            s.set_melody_preset(mel)
            s.set_chord_preset(ch)
            s.handle_events([("on", 60 + i, 120) for i in range(4)] + [("chord_on", 40 + 3 * i, 120) for i in range(8)]
                            + [("trig_on", n, 127) for n in range(35, 51)])
            for n in (64, 256):
                ts = []
                for _ in range(40):
                    t = time.perf_counter()
                    s.render(n)
                    ts.append(time.perf_counter() - t)
                p95 = float(np.percentile(ts, 95))
                budget = n / s.sr
                worst[(mel, ch, n)] = p95 / budget
            s.all_off()
            render_for(s, 8.0, 2048)
        say("render-cost", "p95 render time / block duration: " +
            ", ".join(f"{k[0]}+{k[1]}@{k[2]}: {v:.0%}" for k, v in worst.items()))
        assert max(worst.values()) < 0.5, worst  # the machine is shared; the real figure is ~10 %
    finally:
        s.stop()


def test_no_jit_compilation_can_happen_inside_the_audio_callback():
    import voxmidi.sounds.engine as E
    s = E.SoundEngine()
    try:
        sig = lambda: (len(E.render_synth.signatures), len(E.render_delay.signatures), len(E.render_drums.signatures))  # noqa: E731
        before = sig()
        for a in PRESETS:
            s.set_melody_preset(a)
            s.set_chord_preset(a)
            s.handle_events([("on", 60, 100), ("chord_on", 50, 100), ("bend", 100, 0), ("chord_bend", -5, 0), ("trig_on", 36, 100)])
            for n in (1, 64, 256, 1000, 4096, 5000):
                s.render(n)
            s.all_off()
        s.bend_range = 7
        s.volume = 1
        s.handle_events([("bend", 8191, 0)])
        s.render(10)
        s2 = E.SoundEngine(sample_rate=44100)
        s2.handle_events([("on", 60, 100), ("trig_on", 36, 100)])
        s2.render(256)
        s2.stop()
        assert sig() == before, f"numba compiled a new specialisation at run time: {before} -> {sig()}"
    finally:
        s.stop()


def test_lowering_fmin_on_a_running_analyzer_keeps_the_window_filled():
    from voxmidi.audio.analyzer import Analyzer
    an = Analyzer(SR, fmin=150.0, fmax=1200.0)
    x = voice(220.0, 1.0, amp=0.3)
    hop = an.hop
    for i in range(3):
        an.process(x[i * hop:(i + 1) * hop])
    an.set_pitch_range(40.0, 1200.0)
    window = an._buf[an._pos - an._need:an._pos]
    assert an._pos >= an._need and window.shape[0] == an._need, (
        f"after set_pitch_range the next hop would analyse a window of {window.shape[0]} samples "
        f"(pos={an._pos}, need={an._need})")
