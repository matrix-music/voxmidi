"""Edge cases for the performance controls: stickiness, octave, pitch bend, mutes, auto key, the
WDM-KS fallback, no stuck notes or bends, and a long randomised stress run.

Everything goes through the real Engine with a fake sounddevice and RecordingPorts.
Run with -s to see the measurements.
"""

from __future__ import annotations

import random
import statistics
import time

import numpy as np
import pytest

import voxmidi.audio.engine as engine_mod
from voxmidi.audio.analyzer import Analyzer, KeySettings
from voxmidi.audio.devices import InputDevice
from voxmidi.audio.engine import Engine, EngineConfig
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.dsp.scales import SCALES
from voxmidi.dsp.tracker import BEND, NOTE_OFF, NOTE_ON
from voxmidi.midi.output import MidiOut, RecordingPort

from .synth import SR, silence, sing, tone, voice
from .test_engine import (FakeSD, RealtimeFeeder, check_paired, drain, feed,
                          wait_for)

REPORT: dict = {}


# --------------------------------------------------------------------------- fixtures

@pytest.fixture
def install_sd(monkeypatch):
    def _install(cls=FakeSD, **kw):
        fake = cls(**kw)
        monkeypatch.setattr(engine_mod, "sd", lambda: fake)
        return fake
    return _install


@pytest.fixture
def engines():
    made: list[Engine] = []

    def make(config: EngineConfig | None = None):
        port = RecordingPort()
        midi = MidiOut(port, "rec")
        eng = Engine(config or EngineConfig(), midi)
        made.append(eng)
        return eng, port, midi

    yield make
    for e in made:
        try:
            e.stop()
        except Exception:
            pass


def started(eng, fake):
    eng.start()
    assert eng.running
    return fake.stream.callback


# --------------------------------------------------------------------------- helpers

def pitchwheels(messages, channel=None):
    return [m.pitch for m in messages if m.type == "pitchwheel" and (channel is None or m.channel == channel)]


def last_pitchwheel(messages, channel):
    pw = pitchwheels(messages, channel)
    return pw[-1] if pw else 0


def hz_cents(note: int, cents: float) -> float:
    return midi_to_hz(note + cents / 100.0)


def bend_value(cents: float, rng_semi: int) -> float:
    return cents / (rng_semi * 100.0) * 8191.0


# =========================================================================== 1. no stuck notes / bend

def _sound_bent_note(install_sd, engines, channel=0):
    fake = install_sd()
    eng, port, midi = engines(EngineConfig(melody_channel=channel))
    cb = started(eng, fake)
    eng.set_bend(True, "trubend", 2)
    feed(eng, cb, np.concatenate([silence(0.05), voice(hz_cents(57, 30), 0.5)]))
    assert wait_for(lambda: midi.held == frozenset({(channel, 57)}), 1.0), f"note never sounded: {midi.held}"
    assert wait_for(lambda: abs(last_pitchwheel(port.messages, channel)) > 200, 1.0), \
        f"no non-zero bend before the action: {pitchwheels(port.messages)[-5:]}"
    return eng, port, midi, cb


SCENARIOS = {
    "set_octave(+1)": lambda e: e.set_octave(1),
    "set_pitch_enabled(False)": lambda e: e.set_pitch_enabled(False),
    "set_bend(False)": lambda e: e.set_bend(False, "trubend", 2),
    "set_key(C natural minor, excludes A)": lambda e: e.set_key(KeySettings(0, "Natural minor")),
    "set_mutes(pc 9)": lambda e: e.set_mutes(muted_pcs={9}),
    "set_mutes(note 57)": lambda e: e.set_mutes(muted_notes={57}),
    "set_melody_channel(5)": lambda e: e.set_melody_channel(5),
    "set_midi_port(None)": lambda e: e.set_midi_port(None),
    "set_midi_port('fake')": lambda e: e.set_midi_port("fake"),
    "panic": lambda e: e.panic(),
    "stop": lambda e: e.stop(),
    "shutdown": lambda e: e.shutdown(),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_no_stuck_note_or_bend_after(name, install_sd, engines, monkeypatch):
    monkeypatch.setattr(MidiOut, "open", classmethod(lambda cls, n: cls(RecordingPort(), n)))
    eng, port, midi, cb = _sound_bent_note(install_sd, engines)
    SCENARIOS[name](eng)
    if name == "set_bend(False)":
        # turning bend off keeps the note sounding but must recentre the wheel
        assert wait_for(lambda: last_pitchwheel(port.messages, 0) == 0, 2.0),             f"{name}: bend not recentred, tail {pitchwheels(port.messages)[-4:]}"
        assert midi.held == frozenset({(0, 57)})
        eng.stop()
    assert wait_for(lambda: not midi.held, 2.0), f"{name}: note still held {midi.held}"
    time.sleep(0.15)  # trailing messages of the same command batch
    msgs = port.messages
    check_paired(msgs, name)
    assert last_pitchwheel(msgs, 0) == 0, \
        f"{name}: bend left at {last_pitchwheel(msgs, 0)} on channel 0; pitchwheel tail {pitchwheels(msgs)[-4:]}"


def test_no_stuck_bend_when_note_ends_naturally_is_not_required_but_next_note_starts_in_tune(install_sd, engines):
    """Informational: after a natural note-off the bend is NOT recentred (the next
    note-on sends its own bend first). We only require that the next note is fine."""
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_bend(True, "trubend", 2)
    feed(eng, cb, np.concatenate([silence(0.05), voice(hz_cents(57, 30), 0.4), silence(0.3),
                                  voice(midi_to_hz(62), 0.4), silence(0.3)]))
    msgs = port.messages
    check_paired(msgs)
    REPORT["bend_after_natural_note_off"] = last_pitchwheel(msgs, 0)
    on_idx = [i for i, m in enumerate(msgs) if m.type == "note_on"]
    assert len(on_idx) == 2
    # the bend directly before the second note-on belongs to the 2nd (in tune) note
    prev = [m.pitch for m in msgs[:on_idx[1]] if m.type == "pitchwheel"][-1]
    assert abs(prev) < 410, f"2nd note started with bend {prev}"


# =========================================================================== 2. octave

@pytest.mark.parametrize("octave", [-3, -2, -1, 0, 1, 2, 3])
def test_octave_through_engine(octave, install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_octave(octave)
    assert wait_for(lambda: eng.snapshot().octave == octave, 1.0)
    feed(eng, cb, np.concatenate([silence(0.05), voice(220.0, 0.4), silence(0.2)]))
    ons = [m.note for m in port.messages if m.type == "note_on"]
    assert ons == [57 + 12 * octave], ons
    eng.stop()
    check_paired(port.messages)


def test_octave_minus_one_a3_is_45(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_octave(-1)
    feed(eng, cb, np.concatenate([silence(0.05), voice(220.0, 0.4), silence(0.2)]))
    assert [m.note for m in port.messages if m.type == "note_on"] == [45]


def test_octave_clamps(install_sd, engines):
    eng, port, midi = engines()
    for value, want in [(9, 3), (-9, -3), (4, 3), (-4, -3), (3, 3), (-3, -3), (0, 0)]:
        eng.set_octave(value)  # stopped: runs inline
        assert eng.snapshot().octave == want and eng.octave == want, (value, eng.snapshot().octave)
    fake = install_sd()
    cb = started(eng, fake)
    for value, want in [(100, 3), (-100, -3)]:
        eng.set_octave(value)
        assert wait_for(lambda: eng.snapshot().octave == want, 1.0), (value, eng.snapshot().octave)
    eng.stop()


# =========================================================================== 3. pitch bend through the engine

def _bend_run(install_sd, engines, mode, rng, cents, vibrato=0.0, seconds=2.0):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_bend(True, mode, rng)
    assert wait_for(lambda: eng.snapshot().bend_range == rng and eng.snapshot().bend_mode == mode, 1.0)
    feed(eng, cb, np.concatenate([silence(0.05), voice(hz_cents(57, cents), seconds, vibrato_cents=vibrato)]))
    msgs = list(port.messages)  # before stop() recentres
    eng.stop()
    return msgs, port


@pytest.mark.parametrize("rng", [2, 12])
def test_trubend_follows_sharp_note(rng, install_sd, engines):
    msgs, _ = _bend_run(install_sd, engines, "trubend", rng, 30.0)
    pw = pitchwheels(msgs, 0)
    assert pw, "no pitchwheel at all"
    tail = pw[len(pw) // 2:]
    got = statistics.median(tail)
    want = bend_value(30.0, rng)
    tol = 2.0 / (rng * 100.0) * 8191.0 + 1
    print(f"TruBend +30c range {rng}: median pw {got} want {want:.1f} +-{tol:.1f} (n={len(pw)})")
    REPORT[f"trubend_30c_range{rng}"] = (got, round(want, 1))
    assert abs(got - want) <= tol, f"range {rng}: pitchwheel {got}, expected {want:.1f} +-{tol:.1f}"
    # every message on the melody channel (0)
    assert {m.channel for m in msgs if m.type == "pitchwheel"} == {0}


def test_bend_scales_with_range(install_sd, engines):
    a, _ = _bend_run(install_sd, engines, "trubend", 2, 30.0, seconds=0.8)
    b, _ = _bend_run(install_sd, engines, "trubend", 12, 30.0, seconds=0.8)
    va = statistics.median(pitchwheels(a, 0)[-6:])
    vb = statistics.median(pitchwheels(b, 0)[-6:])
    print(f"range2 pw={va}, range12 pw={vb}, ratio={va / vb:.2f} (want 6.0)")
    assert 4.8 <= va / vb <= 7.2


def test_intellibend_ignores_30_cents(install_sd, engines):
    msgs, _ = _bend_run(install_sd, engines, "intellibend", 2, 30.0)
    pw = pitchwheels(msgs, 0)
    print(f"IntelliBend +30c: pitchwheels {pw[:10]} (n={len(pw)})")
    assert pw, "IntelliBend should still send the initial centre value"
    assert all(abs(v) <= 30 for v in pw), f"IntelliBend leaked bend inside the dead zone: {pw}"


def test_intellibend_follows_deliberate_bend(install_sd, engines):
    """A 200-cent slide up inside a note is far past the dead zone -> bend must appear."""
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_bend(True, "intellibend", 2)
    n = int(1.2 * SR)
    t = np.arange(n) / SR
    cents = np.where(t < 0.5, 0.0, np.clip((t - 0.5) / 0.4, 0, 1) * 80.0)  # then glide +80c (< switch point)
    f = midi_to_hz(57) * 2.0 ** (cents / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = (0.25 * sum(a * np.sin(k * ph) for k, a in enumerate((1.0, 0.7, 0.5, 0.35), 1)) / 2.55).astype(np.float32)
    feed(eng, cb, np.concatenate([silence(0.05), x]))
    pw = pitchwheels(port.messages, 0)
    print(f"IntelliBend glide +80c: max pw {max(pw, default=0)}")
    assert max(pw, default=0) > 1000, f"deliberate bend not followed: max {max(pw, default=0)}"
    eng.stop()


def test_pitchwheel_message_rates(install_sd, engines):
    out = {}
    for label, mode, vib in [("trubend steady", "trubend", 0.0), ("trubend vibrato40", "trubend", 40.0),
                             ("intellibend steady", "intellibend", 0.0), ("intellibend vibrato40", "intellibend", 40.0)]:
        msgs, _ = _bend_run(install_sd, engines, mode, 2, 0.0, vibrato=vib, seconds=2.0)
        n = len(pitchwheels(msgs, 0))
        out[label] = n / 2.0
    print("pitchwheel msgs/s over 2 s:", out)
    REPORT["pitchwheel_per_s"] = out
    for label, rate in out.items():
        assert rate < 375.0, f"{label}: {rate}/s is at least one per hop"
    assert out["trubend steady"] < 80, out


# =========================================================================== 4. bend ordering

def _events_by_kind(msgs):
    return [(m.type, getattr(m, "note", None), getattr(m, "pitch", None)) for m in msgs
            if m.type in ("note_on", "note_off", "pitchwheel")]


def test_bend_precedes_noteon_and_belongs_to_new_note(install_sd, engines):
    """Clean detuned detached melody: the bend before each note-on == that note's deviation."""
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_bend(True, "trubend", 2)
    notes = [60, 64, 62, 67, 55, 72, 59, 65]
    dets = [25, -20, 30, -35, 15, -25, 35, 0]
    x = np.concatenate([silence(0.1), sing(notes, 0.45, legato=False, vibrato_cents=0.0, jitter_cents=0.0,
                                           detune_cents=dets, scoop_cents=0.0), silence(0.3)])
    feed(eng, cb, x)
    eng.stop()
    seq = _events_by_kind(port.messages)
    on_seen = 0
    for i, (kind, note, _) in enumerate(seq):
        if kind != "note_on":
            continue
        j = i - 1
        while j >= 0 and seq[j][0] == "pitchwheel":
            j -= 1
        between = [s for s in seq[j + 1:i]]
        assert between, f"note-on #{on_seen} ({note}) has no pitchwheel before it (prev {seq[j]})"
        pw = between[-1][2]
        want = bend_value(dets[on_seen], 2)
        assert abs(pw - want) <= bend_value(14, 2), f"note {note} (#{on_seen}): bend before it {pw}, want {want:.0f}"
        assert abs(pw) < 4096, f"full-scale-ish bend before note-on: {pw}"
        on_seen += 1
    assert on_seen == len(notes), (on_seen, [s for s in seq if s[0] == 'note_on'])


def test_bend_ordering_legato_vibrato(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_bend(True, "trubend", 2)
    notes = [60, 62, 64, 65, 67, 65, 64, 62, 60, 55, 59, 62]
    x = np.concatenate([silence(0.1), sing(notes, 0.5, legato=True, vibrato_cents=40.0, seed=3), silence(0.3)])
    feed(eng, cb, x)
    eng.stop()
    seq = _events_by_kind(port.messages)
    worst = 0
    n_on = 0
    for i, (kind, note, _) in enumerate(seq):
        if kind != "note_on":
            continue
        n_on += 1
        j = i - 1
        while j >= 0 and seq[j][0] == "pitchwheel":
            j -= 1
        pws = [s[2] for s in seq[j + 1:i]]
        if j >= 0 and seq[j][0] == "note_off" and not pws:
            pytest.fail(f"note-on {note} directly after note-off with no bend between")
        if pws:
            worst = max(worst, abs(pws[-1]))
            assert abs(pws[-1]) <= bend_value(80, 2), f"bend {pws[-1]} before note-on {note}"
    print(f"legato vibrato: {n_on} note-ons, worst bend before a note-on {worst}")
    assert n_on >= 8


# =========================================================================== 5. auto key end-to-end

E_MINOR_MELODY = [52, 55, 54, 52, 59, 57, 55, 54, 52, 62, 60, 59, 57, 55, 52, 64, 62, 59, 55, 52, 54, 55, 52, 59, 52]
MINOR_FAMILY = {"Natural minor", "Harmonic minor", "Melodic minor", "Dorian", "Phrygian", "Minor pentatonic", "Blues"}


def test_auto_key_end_to_end(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    assert eng.snapshot().auto_key is True
    lead = 0.2
    melody = np.concatenate([silence(lead), sing(E_MINOR_MELODY, 0.32, legato=False, vibrato_cents=25,
                                                  detune_cents=10.0, seed=5), silence(0.3)])
    feeder = RealtimeFeeder(cb, melody)
    t0 = time.perf_counter()
    feeder.start()
    lock = None
    locked_key = None
    while not feeder.done.is_set():
        s = eng.snapshot()
        if lock is None and s.key_scale != "Chromatic":
            lock = time.perf_counter() - t0 - lead
            locked_key = (s.key_root, s.key_scale, round(s.key_voiced_s, 2))
        time.sleep(0.02)
    feeder.join()
    time.sleep(0.7)
    s = eng.snapshot()
    print(f"auto key lock after {lock if lock is None else round(lock, 2)} s of audio, "
          f"key at lock {locked_key}, final {s.key_root} {s.key_scale}, voiced {s.key_voiced_s:.2f}")
    REPORT["autokey_lock_s"] = None if lock is None else round(lock, 2)
    REPORT["autokey_locked_key"] = locked_key
    REPORT["autokey_final"] = (s.key_root, s.key_scale)
    assert lock is not None, f"auto key never locked; suggestions {s.key_suggestions}, voiced {s.key_voiced_s}"
    assert lock <= 6.5, f"locked only after {lock:.2f} s"
    assert s.key_root == 4 and s.key_scale in MINOR_FAMILY, (s.key_root, s.key_scale)
    assert s.key_suggestions, "no suggestions published"
    assert s.key_voiced_s > 3.0

    # user picks C major: auto key goes off and never touches it again
    eng.set_key(KeySettings(0, "Major"))
    assert wait_for(lambda: eng.snapshot().auto_key is False and eng.snapshot().key_scale == "Major", 2.0)
    again = np.concatenate([silence(0.2), sing(E_MINOR_MELODY[:14], 0.32, legato=False, vibrato_cents=25, seed=6),
                            silence(0.3)])
    f2 = RealtimeFeeder(cb, again)
    f2.start()
    seen = set()
    while not f2.done.is_set():
        s = eng.snapshot()
        seen.add((s.key_root, s.key_scale, s.auto_key))
        time.sleep(0.02)
    f2.join()
    time.sleep(0.7)
    s = eng.snapshot()
    seen.add((s.key_root, s.key_scale, s.auto_key))
    assert seen == {(0, "Major", False)}, seen
    assert s.key_suggestions, "detector should keep suggesting even with auto key off"

    eng.reset_key_detection()
    assert wait_for(lambda: eng.snapshot().key_voiced_s == 0.0 and eng.snapshot().key_suggestions == (), 2.0), \
        (eng.snapshot().key_voiced_s, eng.snapshot().key_suggestions)
    time.sleep(0.7)  # next 0.5 s update must not resurrect old data
    assert eng.snapshot().key_voiced_s == 0.0 and eng.snapshot().key_suggestions == ()
    eng.stop()
    check_paired(port.messages)


def test_auto_key_keeps_mutes(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    started(eng, fake)
    eng.set_mutes(muted_pcs={1}, muted_notes={60})
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset({1}), 1.0)
    s = eng.snapshot()
    assert s.muted_notes == frozenset({60}) and s.auto_key is True


# =========================================================================== 6. mutes

def test_muted_pitch_class_never_output(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_mutes(muted_pcs={9})
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset({9}), 1.0)
    for hz in (220.0, 440.0, 110.0, 880.0):
        feed(eng, cb, np.concatenate([silence(0.1), voice(hz, 0.4), silence(0.2)]))
    ons = [m.note for m in port.messages if m.type == "note_on"]
    print("pc-9 muted, sang A at 110/220/440/880 ->", ons)
    assert len(ons) == 4, ons
    assert all(n % 12 != 9 for n in ons), ons
    eng.stop()


def test_muted_single_note_leaves_other_octaves(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_mutes(muted_notes={57})
    assert wait_for(lambda: eng.snapshot().muted_notes == frozenset({57}), 1.0)
    feed(eng, cb, np.concatenate([silence(0.1), voice(220.0, 0.4), silence(0.2),
                                  voice(440.0, 0.4), silence(0.2)]))
    ons = [m.note for m in port.messages if m.type == "note_on"]
    print("note 57 muted, sang 220 then 440 ->", ons)
    assert len(ons) == 2 and ons[0] != 57 and ons[1] == 69, ons
    eng.stop()


def test_mute_while_sounding_releases_then_unmute_restores(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    feed(eng, cb, np.concatenate([silence(0.05), voice(220.0, 0.4)]))
    assert wait_for(lambda: midi.held == frozenset({(0, 57)}), 1.0)
    eng.set_mutes(muted_pcs={9})
    assert wait_for(lambda: not midi.held, 1.0)
    eng.set_mutes()
    assert wait_for(lambda: eng.snapshot().muted_pcs == frozenset(), 1.0)
    feed(eng, cb, np.concatenate([silence(0.2), voice(220.0, 0.4), silence(0.2)]))
    assert [m.note for m in port.messages if m.type == "note_on"][-1] == 57
    eng.stop()
    check_paired(port.messages)


# =========================================================================== 7. WDM-KS fallback

class TwoApiSD(FakeSD):
    """Device 3 = the mic over WDM-KS, device 7 = the same mic over WASAPI."""
    APIS = ["Windows WASAPI", "Windows WDM-KS"]

    def __init__(self, wdm_fails=True, wasapi_fails=False, **kw):
        super().__init__(**kw)
        self.wdm_fails, self.wasapi_fails = wdm_fails, wasapi_fails

    def query_devices(self, device=None, kind=None):
        self.device_queries.append((device, kind))
        d = 7 if device is None else device
        return {"hostapi": 1 if d == 3 else 0, "max_input_channels": 2, "name": "Mic", "default_samplerate": 48000.0}

    def query_hostapis(self, index=None):
        return {"name": self.APIS[index]}

    def InputStream(self, **kw):
        self.attempts.append(kw)
        if (kw["device"] == 3 and self.wdm_fails) or (kw["device"] == 7 and self.wasapi_fails):
            raise RuntimeError(f"fake PortAudio error: device {kw['device']} unavailable")
        from .test_engine import FakeStream
        s = FakeStream(kw)
        self.streams.append(s)
        return s


@pytest.fixture
def two_api_inputs(monkeypatch):
    devs = [InputDevice(7, "Mic", "Windows WASAPI", 2, 48000.0), InputDevice(3, "Mic", "Windows WDM-KS", 2, 48000.0)]
    monkeypatch.setattr("voxmidi.audio.devices.list_inputs", lambda: list(devs))
    return devs


def test_wdmks_falls_back_to_wasapi_twin(install_sd, engines, two_api_inputs):
    fake = install_sd(TwoApiSD)
    eng, port, midi = engines(EngineConfig(device=3))
    cb = started(eng, fake)
    assert fake.attempts[0]["device"] == 3
    assert fake.attempts[-1]["device"] == 7
    assert {a["device"] for a in fake.attempts} == {3, 7}
    s = eng.snapshot()
    print("fallback notice:", s.notice)
    assert s.running and s.hostapi == "Windows WASAPI"
    assert "WDM-KS" in s.notice and "WASAPI" in s.notice
    # and the fallback stream really drives the engine
    feed(eng, cb, np.concatenate([silence(0.05), voice(220.0, 0.4), silence(0.2)]))
    assert [m.note for m in port.messages if m.type == "note_on"] == [57]
    eng.stop()


def test_wdmks_works_without_notice(install_sd, engines, two_api_inputs):
    fake = install_sd(TwoApiSD, wdm_fails=False)
    eng, port, midi = engines(EngineConfig(device=3))
    started(eng, fake)
    assert eng.snapshot().notice == "" and eng.snapshot().hostapi == "Windows WDM-KS"
    assert {a["device"] for a in fake.attempts} == {3}
    eng.stop()


def test_wdmks_without_twin_raises(install_sd, engines, monkeypatch):
    monkeypatch.setattr("voxmidi.audio.devices.list_inputs",
                        lambda: [InputDevice(3, "Mic", "Windows WDM-KS", 2, 48000.0)])
    fake = install_sd(TwoApiSD)
    eng, port, midi = engines(EngineConfig(device=3))
    with pytest.raises(RuntimeError):
        eng.start()
    assert not eng.running


def test_both_apis_failing_raises_and_stays_stopped(install_sd, engines, two_api_inputs):
    fake = install_sd(TwoApiSD, wasapi_fails=True)
    eng, port, midi = engines(EngineConfig(device=3))
    with pytest.raises(RuntimeError):
        eng.start()
    assert not eng.running and eng.snapshot().running is False


# =========================================================================== 8. stickiness via the engine

def _engine_extra_notes(install_sd, engines, stickiness, seeds=(0, 1)):
    notes = [43, 45, 47, 48, 50, 52, 54, 55, 54, 52, 50, 48, 47, 45, 43]
    extra = 0
    per_seed = []
    for seed in seeds:
        fake = install_sd()
        eng, port, midi = engines()
        cb = started(eng, fake)
        eng.set_stickiness(stickiness)
        assert wait_for(lambda: eng.snapshot().stickiness == stickiness, 1.0)
        rng = np.random.default_rng(seed)
        x = np.concatenate([silence(0.2), sing(notes, vibrato_cents=50, legato=False, seed=seed,
                                               detune_cents=rng.uniform(-25, 25, len(notes))), silence(0.3)])
        feed(eng, cb, x)
        eng.stop()
        check_paired(port.messages, f"stickiness {stickiness}")
        n = len([m for m in port.messages if m.type == "note_on"])
        per_seed.append(n - len(notes))
        extra += max(0, n - len(notes))
    return extra, per_seed


def test_stickiness_through_engine(install_sd, engines):
    fast, fast_ps = _engine_extra_notes(install_sd, engines, 0.0)
    mid, mid_ps = _engine_extra_notes(install_sd, engines, 0.5)
    stable, stable_ps = _engine_extra_notes(install_sd, engines, 1.0)
    print(f"engine extra note-ons over 2 wobbly scales (30 expected): stickiness 0 -> {fast} {fast_ps}, "
          f"0.5 -> {mid} {mid_ps}, 1 -> {stable} {stable_ps}")
    REPORT["extra_notes"] = {"0.0": (fast, fast_ps), "0.5": (mid, mid_ps), "1.0": (stable, stable_ps)}
    assert stable <= fast
    assert stable <= mid <= fast


def test_stickiness_clamped_and_applied_live(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    started(eng, fake)
    for v, want in [(5.0, 1.0), (-3.0, 0.0), (0.25, 0.25)]:
        eng.set_stickiness(v)
        assert wait_for(lambda: eng.snapshot().stickiness == want, 1.0), (v, eng.snapshot().stickiness)
    eng._cmds.put(lambda: None)
    time.sleep(0.1)
    assert eng._analyzer.stickiness == 0.25
    assert eng._analyzer.bend.dead_zone == pytest.approx(30.0)
    eng.stop()


# =========================================================================== 9. long randomised stress

def _random_audio(rng: random.Random, seconds: float) -> np.ndarray:
    parts = [silence(0.2)]
    total = 0.2
    seed = 0
    while total < seconds:
        kind = rng.choice(["sing_legato", "sing_detached", "voice", "silence", "noise", "click", "sweep"])
        seed += 1
        if kind == "sing_legato":
            notes = [rng.randint(40, 80) for _ in range(rng.randint(2, 6))]
            seg = sing(notes, rng.uniform(0.25, 0.6), legato=True, vibrato_cents=rng.uniform(0, 60), seed=seed)
        elif kind == "sing_detached":
            notes = [rng.randint(40, 80) for _ in range(rng.randint(2, 6))]
            seg = sing(notes, rng.uniform(0.2, 0.5), legato=False, vibrato_cents=rng.uniform(0, 60),
                       detune_cents=rng.uniform(-40, 40), seed=seed)
        elif kind == "voice":
            seg = voice(midi_to_hz(rng.uniform(40, 90)), rng.uniform(0.1, 0.8), vibrato_cents=rng.uniform(0, 80), seed=seed)
        elif kind == "silence":
            seg = silence(rng.uniform(0.05, 0.6), seed=seed)
        elif kind == "noise":
            n = int(rng.uniform(0.05, 0.4) * SR)
            seg = (rng.uniform(0.001, 0.2) * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)
        elif kind == "click":
            seg = np.zeros(int(0.1 * SR), dtype=np.float32)
            seg[100:110] = 0.9
        else:  # sweep: glissando through many notes
            n = int(rng.uniform(0.3, 1.0) * SR)
            f = np.geomspace(midi_to_hz(rng.uniform(40, 60)), midi_to_hz(rng.uniform(60, 90)), n)
            if rng.random() < 0.5:
                f = f[::-1]
            seg = (0.25 * np.sin(2 * np.pi * np.cumsum(f) / SR)).astype(np.float32)
        parts.append(seg)
        total += len(seg) / SR
    return np.concatenate(parts)


def _random_command(rng: random.Random, an: Analyzer):
    k = rng.choice(["octave", "stick", "bend", "key", "mutes", "pitch", "release"])
    if k == "octave":
        return k, an.set_octave(rng.randint(-3, 3))
    if k == "stick":
        return k, an.set_stickiness(rng.random()) or []
    if k == "bend":
        return k, an.set_bend(rng.random() < 0.7, rng.choice(["trubend", "intellibend"]), rng.randint(1, 12))
    if k == "key":
        name = rng.choice([s for s in SCALES])
        return k, an.set_key(KeySettings(rng.randint(0, 11), name, None, an.key.muted_pcs, an.key.muted_notes))
    if k == "mutes":
        pcs = frozenset(rng.sample(range(12), rng.randint(0, 5)))
        notes = frozenset(rng.sample(range(30, 100), rng.randint(0, 6)))
        return k, an.set_key(KeySettings(an.key.root, an.key.scale, an.key.custom, pcs, notes))
    if k == "pitch":
        return k, an.set_pitch_enabled(rng.random() < 0.7)
    return k, an.release()


@pytest.mark.parametrize("seed", [1, 2])
def test_random_stress_60s(seed):
    rng = random.Random(seed)
    x = _random_audio(rng, 62.0)
    assert x.shape[0] / SR >= 60.0
    an = Analyzer(SR)
    port = RecordingPort()
    midi = MidiOut(port)
    held: set[int] = set()
    last_bend = 0
    stats = {"note_on": 0, "bend": 0, "cmds": 0}

    def apply(events, ctx):
        nonlocal last_bend
        for kind, a, b in events:
            if kind == NOTE_ON:
                assert not held, f"{ctx}: note-on {a} while {sorted(held)} still held"
                assert 0 <= a <= 127, f"{ctx}: note {a} out of MIDI range"
                held.add(a)
                stats["note_on"] += 1
                midi.note_on(0, a, b)
            elif kind == NOTE_OFF:
                assert a in held, f"{ctx}: note-off {a} not held ({sorted(held)})"
                held.discard(a)
                midi.note_off(0, a)
            elif kind == BEND:
                assert isinstance(a, int) and -8192 <= a <= 8191, f"{ctx}: bend {a} out of range"
                last_bend = a
                stats["bend"] += 1
                midi.pitch_bend(0, a)
            else:
                raise AssertionError(f"unknown event {kind}")

    hop = an.hop
    n_hops = x.shape[0] // hop
    for h in range(n_hops):
        ev = an.process(x[h * hop:(h + 1) * hop])
        apply(ev, f"hop {h}")
        for e in ev:
            if e[0] == NOTE_ON:
                assert an.key.allowed()[e[1]], \
                    f"hop {h}: played disallowed note {e[1]} under {an.key}"
        if rng.random() < 1 / 120:
            name, ev = _random_command(rng, an)
            stats["cmds"] += 1
            apply(ev, f"hop {h} after {name}")
    apply(an.release(), "final release")
    print(f"stress seed {seed}: {n_hops * hop / SR:.1f} s, {stats}")
    REPORT[f"stress_{seed}"] = stats
    assert not held
    assert last_bend == 0, f"bend left at {last_bend} after final release"
    assert an.bend.semitones == 0.0
    assert stats["note_on"] > 20 and stats["cmds"] > 100
    check_paired(port.messages, "stress port stream")
    assert last_pitchwheel(port.messages, 0) == 0
    assert midi.held == frozenset()


def test_report_dump():
    """Not an assertion: prints everything measured in this file (use -s)."""
    print("\nREPORT", REPORT)
