"""Engine integration tests with a fake sounddevice: no real audio device, no real MIDI port.

The real PortAudio callback (`Engine._callback`) is driven from the test thread (or a
feeder thread) with (frames, channels) float32 blocks, the real analysis thread runs,
and MIDI goes to `RecordingPort`s so every message can be inspected.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import voxmidi.audio.engine as engine_mod
from voxmidi.audio.analyzer import KeySettings
from voxmidi.audio.engine import Engine, EngineConfig
from voxmidi.dsp.notes import midi_to_hz
from voxmidi.midi.output import MidiOut, RecordingPort

from .synth import SR, silence, tone, voice

BLOCK = 128
STATUS_OK = SimpleNamespace(input_overflow=False)
TIME_INFO = SimpleNamespace(inputBufferAdcTime=0.0, currentTime=0.0, outputBufferDacTime=0.0)


# --------------------------------------------------------------------------- fakes

class FakeStream:
    def __init__(self, kwargs: dict):
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        self.samplerate = float(kwargs["samplerate"])
        self.latency = 0.010
        self.started = self.stopped = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class FakeSD:
    """Stands in for the `sounddevice` module as returned by voxmidi.audio.devices.sd()."""

    def __init__(self, hostapi="Windows WASAPI", max_in=2, fail=None):
        self.hostapi = hostapi
        self.max_in = max_in
        self.fail = fail or (lambda kw: False)
        self.attempts: list[dict] = []
        self.streams: list[FakeStream] = []
        self.device_queries: list[tuple] = []

    def query_devices(self, device=None, kind=None):
        self.device_queries.append((device, kind))
        return {"hostapi": 0, "max_input_channels": self.max_in, "name": "Fake Mic", "default_samplerate": 48000.0}

    def query_hostapis(self, index=None):
        return {"name": self.hostapi}

    def WasapiSettings(self, **kw):
        return SimpleNamespace(kind="wasapi", **kw)

    def AsioSettings(self, **kw):
        return SimpleNamespace(kind="asio", **kw)

    def InputStream(self, **kw):
        self.attempts.append(kw)
        if self.fail(kw):
            raise RuntimeError("fake PortAudio error: device unavailable")
        s = FakeStream(kw)
        self.streams.append(s)
        return s

    @property
    def stream(self) -> FakeStream:
        return self.streams[-1]


@pytest.fixture
def install_sd(monkeypatch):
    def _install(**kw) -> FakeSD:
        fake = FakeSD(**kw)
        monkeypatch.setattr(engine_mod, "sd", lambda: fake)
        return fake
    return _install


@pytest.fixture
def engines():
    """Collects engines so a failing test never leaves an analysis thread running."""
    made: list[Engine] = []

    def make(config: EngineConfig | None = None) -> tuple[Engine, RecordingPort, MidiOut]:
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


# --------------------------------------------------------------------------- helpers

def wait_for(cond, timeout=1.0, interval=0.002):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if cond():
            return True
        time.sleep(interval)
    return bool(cond())


def blocks(x: np.ndarray, channels: int = 1, ch: int = 0, block: int = BLOCK):
    """Yield (frames, channels) float32 blocks of x placed on channel `ch`."""
    n = (x.shape[0] // block) * block
    for i in range(0, n, block):
        b = np.zeros((block, channels), dtype=np.float32)
        b[:, ch] = x[i:i + block]
        yield b


def feed(eng: Engine, cb, x: np.ndarray, channels=1, ch=0, status=STATUS_OK):
    """Push x through the callback as fast as the analysis thread can consume it.

    Paced so the 1 s ring is never overrun (that would drop audio and make
    the test measure the pacing, not the engine)."""
    ring = eng._ring
    for b in blocks(x, channels, ch):
        deadline = time.perf_counter() + 5.0
        while ring.available() >= 4 * BLOCK and time.perf_counter() < deadline:
            time.sleep(0)
        cb(b, BLOCK, TIME_INFO, status)
    drain(eng)


def drain(eng: Engine, timeout=3.0):
    """Wait until the analysis thread has consumed everything written."""
    ring = eng._ring
    ok = wait_for(lambda: ring.available() < BLOCK, timeout)
    time.sleep(0.01)  # let the last hop's events reach the port
    assert ok, "analysis thread did not drain the ring"


class RealtimeFeeder(threading.Thread):
    """Feeds x through the callback at wall-clock speed from its own thread."""

    def __init__(self, cb, x, channels=1):
        super().__init__(daemon=True)
        self.cb, self.x, self.channels = cb, x, channels
        self.done = threading.Event()

    def run(self):
        t0 = time.perf_counter()
        for k, b in enumerate(blocks(self.x, self.channels)):
            due = t0 + k * BLOCK / SR
            while time.perf_counter() < due:
                time.sleep(0.0005)
            self.cb(b, BLOCK, TIME_INFO, STATUS_OK)
        self.done.set()


def check_paired(messages, label=""):
    """Every note_on answered by a note_off on the same (channel, note); never two sounding."""
    out: dict[tuple[int, int], int] = {}
    for m in messages:
        if m.type == "note_on":
            k = (m.channel, m.note)
            out[k] = out.get(k, 0) + 1
            assert out[k] <= 1, f"{label}: second note_on for sounding {k}"
        elif m.type == "note_off":
            k = (m.channel, m.note)
            assert out.get(k, 0) == 1, f"{label}: note_off without matching note_on for {k}"
            out[k] = 0
    stuck = {k for k, v in out.items() if v}
    assert not stuck, f"{label}: notes left sounding: {sorted(stuck)}"


def note_ons(messages):
    return [(m.channel, m.note) for m in messages if m.type == "note_on"]


def sing(eng, cb, hz=220.0, seconds=0.4, **kw):
    """Feed a note and wait until the engine reports it sounding."""
    feed(eng, cb, np.concatenate([silence(0.05), voice(hz, seconds, **kw)]))
    assert wait_for(lambda: eng.snapshot().note is not None, 1.0), "note never started"


def started(eng, fake):
    eng.start()
    assert eng.running
    return fake.stream.callback


# --------------------------------------------------------------------------- melody

def test_melody_through_callback_gives_ordered_note_ons_on_right_channel(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines(EngineConfig(melody_channel=3))
    cb = started(eng, fake)
    melody = [60, 64, 67, 62, 72, 57]
    parts = [silence(0.1)]
    for m in melody:
        parts += [voice(midi_to_hz(m), 0.30, vibrato_cents=10), silence(0.12)]
    feed(eng, cb, np.concatenate(parts))
    eng.stop()

    ons = note_ons(port.messages)
    assert ons == [(3, m) for m in melody], ons
    # Every message is on channel 3 (no stray channel).
    assert {m.channel for m in port.messages if m.type in ("note_on", "note_off")} == {3}
    offs = [(m.channel, m.note) for m in port.messages if m.type == "note_off"]
    assert sorted(offs) == sorted(ons)
    check_paired(port.messages)
    assert midi.held == frozenset()
    assert not eng.running
    assert eng.snapshot().running is False


def test_stop_while_note_sounding_releases_it(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb)
    assert midi.held == {(0, 57)}
    eng.stop()
    check_paired(port.messages)
    assert midi.held == frozenset()
    assert fake.stream.stopped and fake.stream.closed
    assert eng.snapshot().note is None


def test_second_start_stop_cycle_has_no_leftover_state(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    for _ in range(3):
        cb = started(eng, fake)
        sing(eng, cb, 261.63)
        eng.stop()
        assert not eng.running
        assert midi.held == frozenset()
    check_paired(port.messages)
    assert note_ons(port.messages) == [(0, 60)] * 3


def test_start_when_already_running_is_a_noop(install_sd, engines):
    fake = install_sd()
    eng, _, _ = engines()
    started(eng, fake)
    eng.start()
    assert len(fake.streams) == 1


# --------------------------------------------------------------------------- no stuck notes on live changes

def test_set_key_excluding_sounding_note_releases_it(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb, 220.0)  # A3 = 57
    assert midi.held == {(0, 57)}
    eng.set_key(KeySettings(root=1, scale="Major"))  # C# major has no A
    assert wait_for(lambda: midi.held == frozenset()), "A3 still held after key excluded it"
    assert any(m.type == "note_off" and m.note == 57 for m in port.messages)
    eng.stop()
    check_paired(port.messages)


def test_set_key_containing_sounding_note_keeps_it(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb, 220.0)
    eng.set_key(KeySettings(root=0, scale="Major"))  # A is in C major
    time.sleep(0.1)
    assert midi.held == {(0, 57)}
    eng.stop()
    check_paired(port.messages)


def test_set_melody_channel_releases_note_on_old_channel(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines(EngineConfig(melody_channel=2))
    cb = started(eng, fake)
    sing(eng, cb)
    assert midi.held == {(2, 57)}
    eng.set_melody_channel(9)
    assert wait_for(lambda: midi.held == frozenset()), "note stuck on the old channel"
    assert any(m.type == "note_off" and m.channel == 2 and m.note == 57 for m in port.messages)
    assert eng.config.melody_channel == 9
    # Singing again lands on the new channel only.
    sing(eng, cb, 261.63)
    assert midi.held == {(9, 60)}
    eng.stop()
    check_paired(port.messages)
    assert (9, 60) in note_ons(port.messages)


def test_set_midi_port_none_releases_note_on_old_port(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb)
    assert midi.held == {(0, 57)}
    eng.set_midi_port(None)
    assert wait_for(lambda: eng.midi is not midi), "port never swapped"
    assert any(m.type == "note_off" and m.note == 57 for m in port.messages), "old port never got the note-off"
    check_paired(port.messages)
    assert midi.held == frozenset()
    assert not eng.midi.is_open
    assert eng.snapshot().midi_port == ""
    eng.stop()


def test_set_midi_port_to_new_port_releases_old_and_uses_new(install_sd, engines, monkeypatch):
    new_port = RecordingPort()
    opened = []

    def fake_open(name):
        opened.append(name)
        return MidiOut(new_port, name)

    monkeypatch.setattr(MidiOut, "open", staticmethod(fake_open))
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb)
    eng.set_midi_port("fake loopMIDI")
    assert wait_for(lambda: eng.midi is not midi)
    assert opened == ["fake loopMIDI"]
    check_paired(port.messages, "old port")
    assert eng.snapshot().midi_port == "fake loopMIDI"
    sing(eng, cb, 261.63)
    eng.stop()
    check_paired(new_port.messages, "new port")
    assert note_ons(new_port.messages) == [(0, 60)]
    assert eng.midi.held == frozenset()


def test_set_midi_port_open_failure_is_reported_not_fatal(install_sd, engines, monkeypatch):
    def boom(name):
        raise OSError("no such port")

    monkeypatch.setattr(MidiOut, "open", staticmethod(boom))
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb)
    eng.set_midi_port("missing")
    assert wait_for(lambda: eng.midi is not midi)
    check_paired(port.messages)
    assert "cannot open MIDI port" in eng.snapshot().error
    assert eng.running
    eng.stop()


def test_panic_releases_note_and_sends_cc(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb)
    assert midi.held == {(0, 57)}
    eng.panic()
    assert wait_for(lambda: midi.held == frozenset())
    ccs = {(m.channel, m.control) for m in port.messages if m.type == "control_change"}
    assert ccs == {(c, k) for c in range(16) for k in (120, 123)}
    eng.stop()
    check_paired(port.messages)


def test_shutdown_releases_everything_and_closes_port(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    sing(eng, cb)
    eng.shutdown()
    assert not eng.running
    assert midi.held == frozenset()
    assert not midi.is_open
    check_paired(port.messages)


def test_commands_while_stopped_apply_immediately(install_sd, engines):
    install_sd()
    eng, port, midi = engines()
    eng.set_key(KeySettings(root=2, scale="Major"))
    eng.set_gate_db(-40.0)
    eng.set_melody_channel(5)
    eng.panic()
    assert eng.key.root == 2
    assert eng.snapshot().gate_db == -40.0
    assert eng.config.melody_channel == 5
    assert midi.held == frozenset()


def test_commands_storm_under_live_audio_leaves_no_stuck_notes(install_sd, engines, monkeypatch):
    """Realtime audio on a feeder thread while the GUI thread hammers every command."""
    ports = [RecordingPort()]

    def fake_open(name):
        p = RecordingPort()
        ports.append(p)
        return MidiOut(p, name)

    monkeypatch.setattr(MidiOut, "open", staticmethod(fake_open))
    fake = install_sd()
    eng, port, midi = engines()
    ports[0] = port
    cb = started(eng, fake)

    parts = [silence(0.05)]
    for m in [57, 60, 64, 67, 62, 59, 72, 55, 65, 69, 58, 61]:
        parts += [voice(midi_to_hz(m), 0.28, vibrato_cents=12), silence(0.04)]
    feeder = RealtimeFeeder(cb, np.concatenate(parts))
    feeder.start()

    rng = np.random.default_rng(3)
    keys = [KeySettings(root=r, scale=s) for r in (0, 1, 5) for s in ("Major", "Natural minor", "Chromatic")]
    t_end = time.perf_counter() + 3.6
    n_cmds = 0
    while not feeder.done.is_set() and time.perf_counter() < t_end:
        pick = int(rng.integers(0, 6))
        if pick == 0:
            eng.set_key(keys[int(rng.integers(0, len(keys)))])
        elif pick == 1:
            eng.set_melody_channel(int(rng.integers(0, 16)))
        elif pick == 2:
            eng.set_midi_port(f"fake{n_cmds}")
        elif pick == 3:
            eng.set_midi_port(None)
        elif pick == 4:
            eng.panic()
        else:
            eng.set_gate_db(float(rng.uniform(-60, -40)))
        n_cmds += 1
        time.sleep(float(rng.uniform(0.005, 0.06)))
    feeder.join(timeout=5.0)
    assert feeder.done.is_set()
    eng.stop()
    assert eng.snapshot().error == ""
    for i, p in enumerate(ports):
        check_paired(p.messages, f"port {i}")
    assert eng.midi.held == frozenset()
    print(f"storm: {n_cmds} commands, {sum(len(note_ons(p.messages)) for p in ports)} note-ons across {len(ports)} ports")


# --------------------------------------------------------------------------- start() fallback / failure

def test_exclusive_falls_back_to_shared_with_notice(install_sd, engines):
    fake = install_sd(fail=lambda kw: getattr(kw.get("extra_settings"), "exclusive", False))
    eng, port, midi = engines(EngineConfig(exclusive=True))
    eng.start()
    snap = eng.snapshot()
    assert eng.running
    assert snap.exclusive is False
    assert snap.notice, "no notice about the fallback"
    assert "shared" in snap.notice.lower()
    assert snap.hostapi == "Windows WASAPI"
    # First attempt asked for exclusive, the successful one for shared + auto_convert.
    assert fake.attempts[0]["extra_settings"].exclusive is True
    assert fake.stream.kwargs["extra_settings"].exclusive is False
    assert fake.stream.kwargs["extra_settings"].auto_convert is True
    # And the fallback stream actually works.
    sing(eng, fake.stream.callback)
    eng.stop()
    check_paired(port.messages)


def test_exclusive_granted_has_no_notice(install_sd, engines):
    fake = install_sd()
    eng, _, _ = engines(EngineConfig(exclusive=True))
    eng.start()
    snap = eng.snapshot()
    assert snap.exclusive is True and snap.notice == ""
    assert fake.stream.kwargs["extra_settings"].auto_convert is False
    eng.stop()


def test_all_attempts_failing_raises_and_leaves_engine_stopped(install_sd, engines):
    fake = install_sd(fail=lambda kw: True)
    eng, port, midi = engines(EngineConfig(exclusive=True))
    with pytest.raises(RuntimeError, match="fake PortAudio"):
        eng.start()
    assert eng.running is False
    assert eng.snapshot().running is False
    assert eng._stream is None and eng._thread is None
    assert len(fake.attempts) >= 2  # tried more than once
    eng.stop()  # must be harmless after a failed start
    assert midi.held == frozenset()
    # And it can still start afterwards once the device comes back.
    fake.fail = lambda kw: False
    eng.start()
    assert eng.running
    eng.stop()


def test_samplerate_fallback_and_notice(install_sd, engines):
    fake = install_sd(fail=lambda kw: kw["samplerate"] != 44100)
    eng, port, midi = engines(EngineConfig(samplerate=96000))
    eng.start()
    snap = eng.snapshot()
    assert snap.samplerate == 44100
    assert "44100" in snap.notice
    cb = fake.stream.callback
    feed(eng, cb, np.concatenate([silence(0.05, sr=44100), voice(261.63, 0.4, sr=44100)]))
    eng.stop()
    assert note_ons(port.messages) == [(0, 60)]
    check_paired(port.messages)


def test_asio_path_uses_single_selected_channel(install_sd, engines):
    fake = install_sd(hostapi="ASIO", max_in=4)
    eng, port, midi = engines(EngineConfig(input_channel=2))
    eng.start()
    kw = fake.stream.kwargs
    assert kw["channels"] == 1
    assert kw["extra_settings"].channel_selectors == [2]
    x = np.concatenate([silence(0.05), voice(329.63, 0.4)])
    feed(eng, fake.stream.callback, x, channels=1, ch=0)
    eng.stop()
    assert note_ons(port.messages) == [(0, 64)]


def test_wasapi_input_channel_selects_the_right_column(install_sd, engines):
    fake = install_sd(max_in=2)
    eng, port, midi = engines(EngineConfig(input_channel=1))
    eng.start()
    assert fake.stream.kwargs["channels"] == 2
    # Voice only on channel 1; channel 0 carries a different loud tone that must be ignored.
    x1 = np.concatenate([silence(0.05), voice(329.63, 0.4)])
    ring = eng._ring
    for k in range(x1.shape[0] // BLOCK):
        b = np.zeros((BLOCK, 2), dtype=np.float32)
        b[:, 1] = x1[k * BLOCK:(k + 1) * BLOCK]
        b[:, 0] = 0.4 * np.sin(2 * np.pi * 523.25 * (np.arange(BLOCK) + k * BLOCK) / SR)
        while ring.available() >= 4 * BLOCK:
            time.sleep(0)
        fake.stream.callback(b, BLOCK, TIME_INFO, STATUS_OK)
    drain(eng)
    eng.stop()
    assert note_ons(port.messages) == [(0, 64)]


def test_requested_channel_beyond_device_falls_back_to_channel_zero(install_sd, engines):
    fake = install_sd(max_in=1)
    eng, port, midi = engines(EngineConfig(input_channel=5))
    eng.start()
    assert fake.stream.kwargs["channels"] == 1
    feed(eng, fake.stream.callback, np.concatenate([silence(0.05), voice(329.63, 0.4)]))
    eng.stop()
    assert note_ons(port.messages) == [(0, 64)]


def test_explicit_device_index_is_queried_with_input_kind(install_sd, engines):
    fake = install_sd()
    eng, _, _ = engines(EngineConfig(device=7))
    eng.start()
    assert fake.device_queries[0] == (7, "input")
    assert fake.stream.kwargs["device"] == 7
    eng.stop()


# --------------------------------------------------------------------------- snapshot / gate / xruns

def test_snapshot_fields_update_while_audio_flows(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    s0 = eng.snapshot()
    assert s0.running and s0.samplerate == SR
    assert s0.stream_latency_ms == pytest.approx(10.0)
    assert s0.level_db == -120.0

    seen_note = []
    x = np.concatenate([silence(0.05), voice(261.63, 0.5)])
    # Feed the note in real time while polling the snapshot, like the GUI does.
    feeder = RealtimeFeeder(cb, x)
    t0 = time.perf_counter()
    feeder.start()
    while not feeder.done.is_set():
        s = eng.snapshot()
        if s.note is not None:
            seen_note.append(s)
        time.sleep(0.01)
    feeder.join()
    drain(eng)
    assert seen_note, "snapshot never showed a note while singing"
    s = seen_note[-1]
    assert s.note == 60
    assert s.level_db > -120.0
    assert s.gate_open is True
    assert 255.0 < s.f0 < 268.0
    assert s.raw_midi == pytest.approx(60.0, abs=0.3)
    assert abs(s.cents) < 30.0

    # Periodic stats are published about once a second of wall time.
    assert wait_for(lambda: eng.snapshot().hop_us_avg > 0.0, timeout=max(0.5, 1.6 - (time.perf_counter() - t0)) + 1.0)
    s = eng.snapshot()
    assert s.cpu_analysis_pct >= 0.0
    assert s.hop_us_avg > 0.0 and s.hop_us_max >= s.hop_us_avg
    assert s.overruns == 0
    assert s.dispatch_ms >= 0.0
    eng.stop()
    s = eng.snapshot()
    assert s.running is False and s.note is None and s.gate_open is False and s.level_db == -120.0


def test_xruns_counted_from_status_flag(install_sd, engines):
    fake = install_sd()
    eng, _, _ = engines()
    cb = started(eng, fake)
    flagged = SimpleNamespace(input_overflow=True)
    for _ in range(5):
        cb(np.zeros((BLOCK, 1), np.float32), BLOCK, TIME_INFO, flagged)
    assert eng._xruns == 5
    assert wait_for(lambda: eng.snapshot().xruns == 5, timeout=2.5)
    eng.stop()


def test_quiet_singing_below_gate_produces_no_notes(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    feed(eng, cb, np.concatenate([silence(0.1), voice(220.0, 0.6, amp=0.001), silence(0.1)]))
    eng.stop()
    assert port.messages == []
    assert eng.snapshot().gate_open is False


def test_lowering_gate_lets_quiet_singing_through(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    eng.set_gate_db(-80.0)
    assert wait_for(lambda: eng.snapshot().gate_db == -80.0)
    quiet = tone(220.0, 0.5, harmonics=(1.0, 0.7, 0.5, 0.35), amp=0.001)  # about -68 dBFS, no noise floor
    feed(eng, cb, np.concatenate([silence(0.1, noise_db=-110), quiet, silence(0.1, noise_db=-110)]))
    eng.stop()
    assert note_ons(port.messages) == [(0, 57)]
    check_paired(port.messages)


def test_silence_only_produces_no_midi_messages(install_sd, engines):
    fake = install_sd()
    eng, port, midi = engines()
    cb = started(eng, fake)
    feed(eng, cb, silence(1.0))
    eng.stop()
    assert port.messages == []



def test_invalid_scale_is_rejected_without_killing_the_engine():
    """Regression: an unknown scale name used to raise inside the analysis
    thread and stop analysis until restart."""
    import pytest
    from voxmidi.audio.analyzer import KeySettings
    from voxmidi.audio.engine import Engine
    eng = Engine()
    with pytest.raises(ValueError):
        eng.set_key(KeySettings(root=0, scale="Natural Minor"))
    assert eng.key.scale == "Chromatic"


def test_coreaudio_prefers_native_rate_and_explicit_latency(install_sd, engines):
    fake = install_sd(hostapi="Core Audio")
    original = fake.query_devices
    fake.query_devices = lambda *a, **kw: {**original(*a, **kw), "default_samplerate": 44100.0}
    eng, _, _ = engines(EngineConfig(blocksize=64))
    eng.start()
    assert fake.stream.kwargs["samplerate"] == 44100
    assert fake.stream.kwargs["blocksize"] == 64
    assert fake.stream.kwargs["latency"] == 0.001
    assert fake.stream.kwargs["extra_settings"] is None
    assert eng.snapshot().samplerate == 44100
    assert "lower input latency" in eng.snapshot().notice


def test_coreaudio_low_latency_fallback(install_sd, engines):
    fake = install_sd(hostapi="Core Audio", fail=lambda kw: kw["latency"] != "low")
    eng, _, _ = engines(EngineConfig(blocksize=128))
    eng.start()
    assert fake.attempts[0]["latency"] == 0.001
    assert fake.stream.kwargs["latency"] == "low"
    assert fake.stream.kwargs["blocksize"] == 128


def test_coreaudio_explicit_rate_preference(install_sd, engines):
    fake = install_sd(hostapi="Core Audio")
    eng, _, _ = engines(EngineConfig(samplerate=44100, prefer_native_rate=False))
    eng.start()
    assert fake.stream.kwargs["samplerate"] == 44100
    assert fake.stream.kwargs["latency"] == 0.001


def test_windows_latency_policy_is_unchanged(install_sd, engines):
    fake = install_sd()
    eng, _, _ = engines(EngineConfig(samplerate=48000, blocksize=128))
    eng.start()
    assert fake.stream.kwargs["latency"] == "low"
    assert fake.stream.kwargs["samplerate"] == 48000
    assert fake.stream.kwargs["blocksize"] == 128
