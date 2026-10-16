"""Built-in sound engine (offline renders; no audio device)."""

import time

import numpy as np
import pytest

from voxmidi.audio.engine import Engine
from voxmidi.midi.output import MidiOut, RecordingPort
from voxmidi.sounds.engine import V_ACTIVE, V_AMP, SoundEngine
from voxmidi.sounds.presets import PRESETS, render_note

SR = 48000


def render(se, seconds):
    return np.concatenate([se.render(256) for _ in range(int(seconds * SR) // 256)])


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def f0(x):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 17))
    f = np.fft.rfftfreq(1 << 17, 1 / SR)
    m = (f > 50) & (f < 2000)
    return f[m][np.argmax(X[m])]


@pytest.mark.parametrize("name", list(PRESETS))
def test_engine_matches_the_reference_renderer(name):
    p = PRESETS[name]
    ref = render_note(p, 57, 1.2, velocity=100)
    se = SoundEngine()
    se.volume = 1.0
    if p.mono:
        se.set_melody_preset(name)
        se.handle_events([("on", 57, 100)])
    else:
        se.set_chord_preset(name)
        se.handle_events([("chord_on", 57, 100)])
    out = render(se, 1.2)
    a, b = ref[int(0.5 * SR):int(0.8 * SR)], out[int(0.5 * SR):int(0.8 * SR)]
    assert abs(rms_db(a) - rms_db(b)) < 2.0, (rms_db(a), rms_db(b))
    assert abs(f0(a) - f0(b)) / f0(a) < 0.01


def test_silent_until_played_and_voices_free_after_release():
    se = SoundEngine()
    assert np.abs(render(se, 0.1)).max() == 0.0
    se.handle_events([("chord_on", n, 90) for n in (57, 60, 64)] + [("on", 69, 100)])
    render(se, 0.5)
    se.handle_events([("chord_off", n, 0) for n in (57, 60, 64)] + [("off", 69, 0)])
    render(se, 6.0)
    assert se._chords.voices[:, V_ACTIVE].sum() == 0 and se._melody.voices[:, V_ACTIVE].sum() == 0
    assert rms_db(render(se, 0.5)) < -100  # delay tails die away too


def test_mono_lead_glides_without_retriggering():
    se = SoundEngine()
    se.set_melody_preset("Lead")
    se.handle_events([("on", 60, 100)])
    render(se, 0.4)
    amp_before = se._melody.voices[0, V_AMP]
    se.handle_events([("off", 60, 0), ("on", 64, 100)])  # the tracker's legato switch
    render(se, 0.01)
    assert se._melody.voices[0, V_AMP] > 0.5 * amp_before  # no new attack from zero
    y = render(se, 0.5)
    assert abs(f0(y[int(0.2 * SR):]) - 329.6) < 4


def test_chord_voices_are_stolen_oldest_first():
    se = SoundEngine()
    se.handle_events([("chord_on", n, 90) for n in range(48, 60)])  # 12 notes, 8 voices
    render(se, 0.05)
    assert se._chords.voices[:, V_ACTIVE].sum() == 8
    assert set(se._chords.notes) == set(range(52, 60))


def test_bend_moves_the_pitch():
    se = SoundEngine()
    se.set_melody_preset("Square lead")
    se.bend_range = 2
    se.handle_events([("on", 57, 100), ("bend", 4096, 0)])  # +1 semitone
    y = render(se, 0.6)
    assert abs(f0(y[int(0.2 * SR):]) - 233.1) < 3


def test_drums_follow_gm_and_trigger_sample_overrides():
    se = SoundEngine()
    se.handle_events([("trig_on", 36, 120)])
    kick = render(se, 0.3)
    render(se, 0.5)  # let the 0.6 s kick finish before the next hit
    se.trigger_samples = {36: "cowbell"}
    se.handle_events([("trig_on", 36, 120)])
    bell = render(se, 0.3)
    K = np.abs(np.fft.rfft(kick)); B = np.abs(np.fft.rfft(bell))
    f = np.fft.rfftfreq(len(kick), 1 / SR)
    assert f[np.argmax(K)] < 200 and f[np.argmax(B)] > 400
    se.handle_events([("trig_on", 99, 120)])  # no GM sound: ignored, no error
    render(se, 0.05)


def test_parts_can_be_muted_and_all_off_silences():
    se = SoundEngine()
    se.enabled["chords"] = False
    se.handle_events([("chord_on", 60, 100)])
    assert np.abs(render(se, 0.2)).max() == 0.0
    se.handle_events([("on", 60, 100)])
    render(se, 0.2)
    se.all_off()
    render(se, 3.0)
    assert se._melody.voices[:, V_ACTIVE].sum() == 0


def test_output_never_clips_hard():
    se = SoundEngine()
    se.volume = 1.5
    se.handle_events([("chord_on", n, 127) for n in range(48, 56)] + [("on", 72, 127)])
    for k in (36, 38, 39, 42, 49):
        se.handle_events([("trig_on", k, 127)])
    y = render(se, 1.0)
    assert np.isfinite(y).all() and np.abs(y).max() <= 1.0


def test_worst_case_render_is_well_under_the_block_time():
    se = SoundEngine()
    se.handle_events([("chord_on", n, 90) for n in (48, 52, 55, 60, 64, 67, 72, 76)] + [("on", 69, 100)])
    for k in (36, 38, 42):
        se.handle_events([("trig_on", k, 110)])
    se.render(256)
    t = time.perf_counter()
    for _ in range(300):
        se.render(256)
    us = (time.perf_counter() - t) / 300 * 1e6
    print(f"worst case: {us:.0f} us per 256-sample block ({us / 5333 * 100:.1f}% of real time)")
    assert us < 2500


# ------------------------------------------------------------------ engine integration

class _Recorder:
    def __init__(self):
        self.events = []
        self.trigger_samples = {}
        self.bend_range = 2

    def handle_events(self, ev):
        self.events += list(ev)

    def all_off(self):
        pass

    def stop(self):
        pass


def test_engine_forwards_events_and_honours_trigger_output():
    port = RecordingPort()
    eng = Engine(midi=MidiOut(port, "rec"))
    rec = _Recorder()
    eng.sound = rec
    eng._state = eng._state.__class__(**{**eng._state.__dict__, "sound_enabled": True})
    kick = eng.add_trigger("kick", 36)
    snare = eng.add_trigger("snare", 38)
    hat = eng.add_trigger("hat", 42)
    eng.set_trigger(kick, output="midi")
    eng.set_trigger(snare, output="sound")
    eng.set_trigger(hat, output="both", sample="cowbell")
    eng._send([("trig_on", 36, 100), ("trig_on", 38, 100), ("trig_on", 42, 100), ("on", 60, 90)])
    midi_notes = [m.note for m in port.messages if m.type == "note_on"]
    sound_trigs = [e[1] for e in rec.events if e[0] == "trig_on"]
    assert 36 in midi_notes and 38 not in midi_notes and 42 in midi_notes and 60 in midi_notes
    assert 36 not in sound_trigs and 38 in sound_trigs and 42 in sound_trigs
    assert rec.trigger_samples == {42: "cowbell"}


def test_sound_settings_validate():
    eng = Engine()
    with pytest.raises(ValueError):
        eng.load_sound_settings({"melody": "Theremin"})
    eng.load_sound_settings({"melody": "Bass", "chords": "Keys", "volume": 0.5,
                             "parts": {"melody": True, "chords": False, "drums": True}})
    assert eng.sound_settings() == {"melody": "Bass", "chords": "Keys", "volume": 0.5,
                                    "parts": {"melody": True, "chords": False, "drums": True}}
