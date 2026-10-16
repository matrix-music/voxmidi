"""Edge cases for the vowel (aaa / ooo / eee) and envelope trackers: CC output, calibration, MIDI learn,
persistence, the Assign tab and the Play-tab meters.

Audio goes through the real Engine with a fake sounddevice and in-memory MIDI ports; windows get a
temporary QSettings ini and trigger folder. Run with -s to see the measurements.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field, replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import voxmidi.audio.engine as engine_mod
from voxmidi.audio.analyzer import Analyzer
from voxmidi.audio.engine import Engine, EngineConfig, EngineState
from voxmidi.expression.formants import FormantTracker, bark
from voxmidi.expression.trackers import (CC_EVENT, DEFAULT_CONFIGS, DEFAULT_FORMANTS, TRACKERS, VOWELS, CCMapper,
                                         ExpressionProcessor, TrackerConfig, VowelModel)
from voxmidi.midi.output import MidiOut, RecordingPort
from voxmidi.triggers.processor import TriggerProcessor

from .synth import SR, VOWEL_FORMANTS, VOICE_HARMONICS, silence, sing, tone, vowel
from .test_engine import (BLOCK, TIME_INFO, STATUS_OK, FakeSD, RealtimeFeeder, blocks, check_paired,  # noqa: F401
                          drain, engines, feed, install_sd, note_ons, wait_for)
from .test_triggers_edge_cases import load_cached, percussion
from .test_ui_smoke import FAKE_INPUTS, _make_window, qapp  # noqa: F401

HOP = 128
HOP_MS = 1000.0 * HOP / SR
REPORT: dict = {}


def say(key: str, msg: str) -> None:
    REPORT[key] = msg
    print(f"[p5] {key}: {msg}")


# =========================================================================== helpers

def trim(x: np.ndarray) -> np.ndarray:
    """Whole hops only: Engine feeding drops a partial trailing block."""
    return np.ascontiguousarray(x[: (x.shape[0] // HOP) * HOP], dtype=np.float32)


_VOWEL_CACHE: dict = {}


def vow(f0, key, secs, amp=0.25, seed=0, vibrato_cents=15.0, sr=SR):
    """Cached, hop-aligned synth vowel. `key` is e.g. 'aaa/male' or an (F1, F2, F3) tuple."""
    k = (f0, key if isinstance(key, str) else tuple(key), secs, amp, seed, vibrato_cents, sr)
    if k not in _VOWEL_CACHE:
        _VOWEL_CACHE[k] = trim(vowel(f0, key, secs, sr=sr, amp=amp, seed=seed, vibrato_cents=vibrato_cents))
    return _VOWEL_CACHE[k]


def scaled(v: str, who: str, factor: float) -> tuple:
    return tuple(f * factor for f in VOWEL_FORMANTS[v][who])


def glide_vowel(f0, f_from, f_to, secs, sr=SR, amp=0.25, seed=0):
    """Same source-filter synth as synth.vowel, but the formants slide linearly f_from -> f_to."""
    rng = np.random.default_rng(seed)
    n = int(round(secs * sr))
    t = np.arange(n) / sr
    inst = f0 * 2.0 ** (15.0 / 1200.0 * np.sin(2 * np.pi * 5.3 * t))
    ph = 2 * np.pi * np.cumsum(inst) / sr
    ramp = np.linspace(0.0, 1.0, n)
    x = np.zeros(n)
    kmax = int((sr / 2 * 0.9) / (f0 * 1.02))
    bws = (80.0, 100.0, 150.0)
    for k in range(1, kmax + 1):
        fk = k * inst
        g = 1.0 / k
        for a, b, B in zip(f_from, f_to, bws):
            F = a + (b - a) * ramp
            g = g * (F * F + (B / 2) ** 2) / np.sqrt((F * F - fk * fk + (B / 2) ** 2) ** 2 + (fk * B) ** 2)
        x += g * np.sin(k * ph)
    x = x / (np.max(np.abs(x)) + 1e-12) * amp
    a = int(0.02 * sr)
    x[:a] *= np.linspace(0, 1, a)
    x += 10 ** (-60 / 20) * rng.standard_normal(n)
    return trim(x.astype(np.float32))


def rms_db(x: np.ndarray) -> float:
    return 20.0 * math.log10(float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) + 1e-12)


def sine200(db: float, secs: float) -> np.ndarray:
    """200 Hz sine whose RMS is exactly `db` dBFS (200 Hz = two whole periods in the 10 ms level window)."""
    amp = math.sqrt(2.0) * 10 ** (db / 20.0)
    return trim(tone(200.0, secs, amp=amp))


class AudioPort(RecordingPort):
    """RecordingPort that also notes WHEN each message was sent: the audio position (the analyzer's
    samples_in at that moment, exact for messages sent from the analysis thread) and wall time."""

    def __init__(self):
        super().__init__()
        self.eng = None
        self.pos: list[int] = []
        self.wall: list[float] = []

    def send(self, msg):
        an = getattr(self.eng, "_analyzer", None)
        self.pos.append(an.samples_in if an is not None else -1)
        self.wall.append(time.perf_counter())
        super().send(msg)


def safe_feed(eng: Engine, cb, x: np.ndarray, limit_s: float = 8.0) -> bool:
    """Like test_engine.feed but never hangs when the analysis thread has died (feed() waits 5 s per block
    then). Returns False if the thread died or the ring never drained."""
    ring = eng._ring
    t_end = time.perf_counter() + limit_s
    for b in blocks(trim(x)):
        while ring.available() >= 4 * BLOCK:
            if not eng._thread.is_alive() or time.perf_counter() > t_end:
                return False
            time.sleep(0)
        cb(b, BLOCK, TIME_INFO, STATUS_OK)
    ok = wait_for(lambda: ring.available() < BLOCK or not eng._thread.is_alive(), 2.0)
    time.sleep(0.02)
    return ok and eng._thread.is_alive()


@dataclass
class Rig:
    eng: Engine
    port: AudioPort
    midi: MidiOut
    cb: object
    fake: object = None

    def feed(self, x):
        feed(self.eng, self.cb, trim(x))

    def feed_rt(self, x, extra_wait=0.5):
        f = RealtimeFeeder(self.cb, trim(x))
        f.start()
        return f

    def now(self) -> int:
        return self.eng._analyzer.samples_in

    def cc(self, ch: int, cc: int, since: int = 0, until: int | None = None):
        """[(audio_seconds, value)] of control_change messages on (ch, cc)."""
        out = []
        for m, p in zip(self.port.messages, self.port.pos):
            if m.type == "control_change" and m.channel == ch and m.control == cc and p >= since \
                    and (until is None or p <= until):
                out.append((p / SR, m.value))
        return out

    def all_cc(self, since=0):
        return [(m, p) for m, p in zip(self.port.messages, self.port.pos) if m.type == "control_change" and p >= since]

    def value_at(self, ch, cc, t, series=None):
        """Last CC value sent on (ch, cc) at or before audio time t (None if none yet)."""
        s = series if series is not None else self.cc(ch, cc)
        last = None
        for ts, v in s:
            if ts <= t + 1e-9:
                last = v
            else:
                break
        return last


@pytest.fixture
def rig(install_sd):
    made: list[Engine] = []

    def make(config=None, trackers=None, start=True) -> Rig:
        fake = install_sd()
        port = AudioPort()
        midi = MidiOut(port, "rec")
        eng = Engine(config or EngineConfig(), midi)
        port.eng = eng
        made.append(eng)
        for name, kw in (trackers or {}).items():
            eng.set_tracker(name, **kw)
        cb = None
        if start:
            eng.start()
            assert eng.running
            cb = fake.stream.callback
        return Rig(eng, port, midi, cb, fake)

    yield make
    for e in made:
        try:
            e.stop()
        except Exception:
            pass


@dataclass
class Seq:
    """Concatenated segments with remembered sample ranges."""
    parts: list = field(default_factory=list)
    spans: dict = field(default_factory=dict)
    n: int = 0

    def add(self, name, x):
        x = trim(x)
        self.parts.append(x)
        self.spans.setdefault(name, []).append((self.n, self.n + x.shape[0]))
        self.n += x.shape[0]
        return self

    def audio(self):
        return np.concatenate(self.parts)

    def span(self, name, k=0):
        a, b = self.spans[name][k]
        return a / SR, b / SR


def seconds_of(n) -> float:
    return n / SR


def argmax(d: dict) -> str:
    return max(d, key=d.get)


def tracker_levels(st: EngineState) -> dict:
    return dict(zip(TRACKERS, st.tracker_levels))


# =========================================================================== 1. engine CC output

SINGERS = [("male", 130.0), ("female", 230.0)]


@pytest.mark.parametrize("who,f0", SINGERS)
def test_vowel_sequence_drives_cc74_on_ch3_and_env_on_ch1(who, f0, rig):
    """aaa -> ooo -> eee -> aaa. aaa tracker = CC74 / ch 3 (index 3 = 'channel 4'), env = CC11 / ch 1."""
    r = rig(trackers={"aaa": dict(enabled=True, cc=74, channel=3), "env": dict(enabled=True, cc=11, channel=1)})
    seq = Seq().add("lead", silence(0.25))
    for v in ("aaa", "ooo", "eee", "aaa"):
        seq.add(v, vow(f0, f"{v}/{who}", 1.2, seed=3))
    seq.add("tail", silence(0.6))
    r.feed(seq.audio())
    st = r.eng.snapshot()
    assert st.error == "", st.error

    a = r.cc(3, 74)
    assert a, "no CC74 on channel 3 at all"
    settled = {}
    for name, k in (("aaa", 0), ("ooo", 0), ("eee", 0), ("aaa", 1)):
        t0, t1 = seq.span(name, k)
        settled[f"{name}{k}"] = r.value_at(3, 74, t1 - 0.05, a)
    say(f"seq74_{who}", f"CC74 at end of each vowel (aaa,ooo,eee,aaa) = {list(settled.values())}; "
                       f"CC74 after trailing silence = {r.value_at(3, 74, seq.span('tail')[1], a)}")
    assert settled["aaa0"] >= 100 and settled["aaa1"] >= 100, settled
    assert settled["ooo0"] <= 30 and settled["eee0"] <= 30, settled

    # the aaa -> ooo transition must be visible as a drop within the ooo segment
    t0, t1 = seq.span("ooo")
    assert min(v for t, v in a if t0 <= t <= t1 + 0.1) <= 30

    # env follows each segment's own loudness (the vowels differ in RMS at equal peak), not the vowel identity
    e = r.cc(1, 11)
    assert e
    got, want = [], []
    for (n, k) in (("aaa", 0), ("ooo", 0), ("eee", 0), ("aaa", 1)):
        t0, t1 = seq.span(n, k)
        got.append(r.value_at(1, 11, t1 - 0.02, e))
        seg = seq.audio()[int((t1 - 0.3) * SR):int(t1 * SR)]
        want.append(round(127 * min(1, max(0, (rms_db(seg) + 55) / 40))))
    say(f"seq11_{who}", f"CC11 at end of each vowel = {got}; expected from measured RMS = {want}")
    assert all(abs(g - w) <= 6 for g, w in zip(got, want)), (got, want)

    # only the two enabled trackers speak
    assert {(m.channel, m.control) for m, _ in r.all_cc()} == {(3, 74), (1, 11)}


def test_disabled_trackers_send_nothing_even_with_a_vowel_playing(rig):
    r = rig()  # defaults: everything off
    r.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 1.0), vow(130, "ooo/male", 1.0), silence(0.3)]))
    assert r.all_cc() == []
    st = r.eng.snapshot()
    # ... but the meters still move (spec: meters show levels; click enables the CC)
    assert any(lv > 0 for lv in st.tracker_levels)
    assert all(not c.enabled for _, c in st.tracker_configs)


def test_each_tracker_alone_only_sends_its_own_cc(rig):
    for name in TRACKERS:
        r = rig(trackers={name: dict(enabled=True, cc=20 + TRACKERS.index(name), channel=5)})
        r.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 0.8), vow(130, "eee/male", 0.8), silence(0.2)]))
        keys = {(m.channel, m.control) for m, _ in r.all_cc()}
        assert keys == {(5, 20 + TRACKERS.index(name))}, (name, keys)
        r.eng.stop()


def test_envelope_follows_loudness_steps(rig):
    """Amplitude steps of a steady vowel: CC11 settles to the mapped value of each step, monotonic."""
    r = rig(trackers={"env": dict(enabled=True, cc=11, channel=0)})  # default -55 .. -15 dBFS
    levels_db = [-50.0, -40.0, -30.0, -20.0, -10.0]
    seq = Seq().add("lead", silence(0.2))
    for db in levels_db:
        seq.add(f"s{db}", sine200(db, 0.5))
    r.feed(seq.audio())
    c = r.cc(0, 11)
    got, want = [], []
    for db in levels_db:
        t0, t1 = seq.span(f"s{db}")
        got.append(r.value_at(0, 11, t1 - 0.02, c))
        want.append(round(127 * min(1, max(0, (db + 55) / 40))))
    say("env_steps", f"dB steps {levels_db} -> CC {got} (expected {want})")
    assert got == sorted(got) and len(set(got)) == len(got)
    assert all(abs(g - w) <= 3 for g, w in zip(got, want)), (got, want)

    # a vowel sung at different amplitudes (not just sine): CC follows the measured RMS
    r2 = rig(trackers={"env": dict(enabled=True, cc=11, channel=0)})
    seq2 = Seq().add("lead", silence(0.2))
    amps = [0.02, 0.06, 0.2, 0.6]
    for a in amps:
        seq2.add(f"a{a}", vow(130, "aaa/male", 0.6, amp=a, seed=2))
    r2.feed(seq2.audio())
    c2 = r2.cc(0, 11)
    vals = [r2.value_at(0, 11, seq2.span(f"a{a}")[1] - 0.02, c2) for a in amps]
    dbs = [rms_db(vow(130, "aaa/male", 0.6, amp=a, seed=2)[SR // 4:]) for a in amps]
    exp = [round(127 * min(1, max(0, (d + 55) / 40))) for d in dbs]
    say("env_vowel_amps", f"vowel peak amps {amps} -> rms dB {[round(d, 1) for d in dbs]} -> CC {vals} (expected ~{exp})")
    assert vals == sorted(vals)
    assert all(abs(g - w) <= 6 for g, w in zip(vals, exp)), (vals, exp)


def test_cc_values_always_0_to_127_and_ints_with_extreme_settings(rig):
    """Extreme mappings and a violent signal: every CC message stays a valid 0..127 integer, nothing crashes."""
    cfgs = {
        "aaa": dict(enabled=True, cc=74, channel=3, in_min=-5.0, in_max=7.0, out_min=127, out_max=0, smoothing_ms=0),
        "ooo": dict(enabled=True, cc=71, channel=15, in_min=0.9, in_max=0.1, out_min=0, out_max=127),
        "eee": dict(enabled=True, cc=1, channel=0, in_min=0.5, in_max=0.5, out_min=3, out_max=3),
        "env": dict(enabled=True, cc=11, channel=1, in_min=-10.0, in_max=-90.0, smoothing_ms=0),
    }
    r = rig(trackers=cfgs)
    rng = np.random.default_rng(5)
    x = np.concatenate([silence(0.2), vow(130, "aaa/male", 0.7), vow(130, "eee/male", 0.7),
                        (0.9 * rng.standard_normal(SR // 2)).astype(np.float32),
                        np.clip(vow(130, "ooo/male", 0.7, amp=6.0), -1, 1), silence(0.3)])
    r.feed(x)
    st = r.eng.snapshot()
    assert st.error == "", st.error
    ccs = r.all_cc()
    assert ccs
    for m, _ in ccs:
        assert isinstance(m.value, int) and 0 <= m.value <= 127 and 0 <= m.control <= 127 and 0 <= m.channel <= 15
    assert all(0.0 <= lv <= 1.0 for lv in st.tracker_levels)
    eee = [m.value for m, _ in ccs if (m.channel, m.control) == (0, 1)]
    assert set(eee) == {3}, set(eee)  # out_min == out_max pins the value


def _rate(series, t0, t1):
    n = sum(1 for t, _ in series if t0 <= t < t1)
    return n / (t1 - t0)


def test_cc_message_rate_steady_vowel_and_glide(rig):
    """Flood check. Messages per second per tracker during a steady vowel and during a formant glide."""
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    f0 = 130.0
    glide = glide_vowel(f0, VOWEL_FORMANTS["aaa"]["male"], VOWEL_FORMANTS["eee"]["male"], 1.5, seed=4)
    glide_back = glide_vowel(f0, VOWEL_FORMANTS["eee"]["male"], VOWEL_FORMANTS["aaa"]["male"], 1.5, seed=4)
    seq = Seq().add("lead", silence(0.3)).add("steady", vow(f0, "aaa/male", 3.0, seed=6)) \
        .add("glide", glide).add("glide2", glide_back).add("tail", silence(0.5))
    r.feed(seq.audio())
    out = {}
    s0, s1 = seq.span("steady")
    g0, g1 = seq.span("glide")
    h0, h1 = seq.span("glide2")
    for i, k in enumerate(TRACKERS):
        s = r.cc(i, 20 + i)
        steady = _rate(s, s0 + 0.8, s1)  # after the attack/settling
        gl = _rate(s, g0, g1)
        gl2 = _rate(s, h0, h1)
        peak_1s = max(sum(1 for t, _ in s if x <= t < x + 1.0) for x in np.arange(0.0, seq.n / SR - 1.0, 0.1))
        out[k] = (steady, gl, gl2, peak_1s)
    say("cc_rate", "msgs/s (steady aaa after settling | aaa->eee glide | eee->aaa glide | worst 1 s window): "
        + "; ".join(f"{k}: {v[0]:.1f} | {v[1]:.1f} | {v[2]:.1f} | {v[3]}" for k, v in out.items()))
    for k, (steady, gl, gl2, peak) in out.items():
        assert steady <= 30.0, f"{k}: {steady:.1f} CC/s on a steady vowel (flood)"
        assert max(gl, gl2) <= 1000.0 / 5.0 + 1, f"{k}: {max(gl, gl2):.1f} CC/s exceeds the 5 ms MIN_GAP limit"
        # even a glide covers at most 128 values per direction: more messages than that = zig-zag
    assert out["aaa"][1] + out["aaa"][2] > 0
    # no message for an unchanged value (send-on-change): consecutive duplicates never occur per (ch, cc)
    for i, k in enumerate(TRACKERS):
        vals = [v for _, v in r.cc(i, 20 + i)]
        dup = sum(1 for a, b in zip(vals, vals[1:]) if a == b)
        assert dup == 0, f"{k}: {dup} duplicate consecutive CC values"


def test_vowel_trackers_work_with_pitch_switched_off(rig):
    """Pitch on/off is a separate Play-tab switch from the vowel meters; turning melody off should not
    silence the vowel/CC trackers."""
    r = rig(trackers={"aaa": dict(enabled=True, cc=74, channel=3)})
    r.eng.set_pitch_enabled(False)
    assert wait_for(lambda: r.eng.snapshot().pitch_enabled is False, 1.0)
    r.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 1.0), silence(0.3)]))
    a = r.cc(3, 74)
    say("pitch_off", f"CC74 messages with pitch OFF while singing aaa: {len(a)} (max {max([v for _, v in a], default=None)})")
    assert a and max(v for _, v in a) >= 100, "vowel tracker is dead while pitch is switched off"
    assert note_ons(r.port.messages) == []


# =========================================================================== 2. calibration

CAL_VOICES = [("x1.2 female", "female", 1.2, 230.0), ("x0.85 male", "male", 0.85, 120.0)]


def _run_calibration(r: Rig, vowel_name: str, audio: np.ndarray, seconds: float = 2.0):
    r.eng.calibrate_vowel(vowel_name, seconds)
    f = RealtimeFeeder(r.cb, trim(audio))
    f.start()
    ok = wait_for(lambda: r.eng.snapshot().calibrating is None and r.eng.snapshot().calibration_message
                  and "Sing" not in r.eng.snapshot().calibration_message, seconds + 3.0)
    f.done.wait(seconds + 5)
    drain(r.eng)
    return ok, r.eng.snapshot()


def _levels_after(r: Rig, audio: np.ndarray) -> dict:
    r.feed(np.concatenate([silence(0.1), audio]))
    return tracker_levels(r.eng.snapshot())


@pytest.mark.parametrize("label,who,factor,f0", CAL_VOICES)
def test_calibration_end_to_end_for_unusual_voice(label, who, factor, f0, rig):
    r = rig()
    voice_of = {v: scaled(v, who, factor) for v in VOWELS}
    before = {}
    for v in VOWELS:
        lv = _levels_after(r, vow(f0, voice_of[v], 0.9, seed=11))
        before[v] = (argmax({k: lv[k] for k in VOWELS}), round(lv[v], 2))
        r.feed(silence(0.4))
    for k, v in enumerate(VOWELS):
        ok, st = _run_calibration(r, v, np.concatenate([silence(0.2), vow(f0, voice_of[v], 2.5, seed=20 + k)]))
        assert ok and st.calibrating is None, st.calibration_message
        assert "calibrated" in st.calibration_message and "not calibrated" not in st.calibration_message, st.calibration_message
        assert v in st.vowels_calibrated, (v, st.vowels_calibrated)
        assert r.eng.snapshot().error == ""
        r.feed(silence(0.3))
    st = r.eng.snapshot()
    assert set(st.vowels_calibrated) == set(VOWELS)
    assert all(r.eng.vowel_model.centroids[v].calibrated for v in VOWELS)
    after = {}
    for v in VOWELS:
        lv = _levels_after(r, vow(f0, voice_of[v], 0.9, seed=31))
        after[v] = (argmax({k: lv[k] for k in VOWELS}), round(lv[v], 2))
        r.feed(silence(0.4))
    say(f"calibration_{label}", f"(winner, own level) before {before} after {after}; last message: {st.calibration_message!r}")
    for v, (win, lvl) in after.items():
        assert win == v and lvl >= 0.7, (v, after)


def test_calibration_listening_state_is_visible_while_it_runs(rig):
    r = rig()
    r.eng.calibrate_vowel("ooo", 1.0)
    assert wait_for(lambda: r.eng.snapshot().calibrating == "ooo", 1.0)
    assert "ooo" in r.eng.snapshot().calibration_message
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.1), vow(130, "ooo/male", 1.6, seed=3)])))
    f.start()
    assert wait_for(lambda: r.eng.snapshot().calibrating is None, 3.0)
    f.done.wait(3)
    assert r.eng.snapshot().vowels_calibrated == ("ooo",)


def test_calibration_of_silence_fails_clearly_and_keeps_old_centroid(rig):
    r = rig()
    ok, st = _run_calibration(r, "aaa", np.concatenate([silence(0.2), vow(130, "aaa/male", 2.5, seed=1)]))
    assert ok and "aaa" in st.vowels_calibrated, st.calibration_message
    old = replace(r.eng.vowel_model.centroids["aaa"])
    ok, st = _run_calibration(r, "aaa", silence(2.6))
    say("cal_silence", f"message={st.calibration_message!r} calibrated={st.vowels_calibrated}")
    assert ok
    assert "not calibrated" in st.calibration_message.lower(), st.calibration_message
    assert r.eng.vowel_model.centroids["aaa"] == old
    assert "aaa" in st.vowels_calibrated  # still the OLD calibration, not wiped
    assert st.calibrating is None
    # and a failed first calibration doesn't mark the vowel calibrated
    ok, st = _run_calibration(r, "ooo", silence(2.6))
    assert "not calibrated" in st.calibration_message.lower()
    assert "ooo" not in st.vowels_calibrated
    assert r.eng.vowel_model.centroids["ooo"] == VowelModel().centroids["ooo"]


def test_calibration_with_noise_or_wrong_input_does_not_crash_or_accept_garbage(rig):
    r = rig()
    rng = np.random.default_rng(1)
    noise = (0.2 * rng.standard_normal(int(2.6 * SR))).astype(np.float32)
    ok, st = _run_calibration(r, "eee", noise)
    say("cal_noise", f"message={st.calibration_message!r} calibrated={st.vowels_calibrated} error={st.error!r}")
    assert ok and st.error == ""
    # whatever the verdict, an accepted centroid must be a finite, sensible one
    c = r.eng.vowel_model.centroids["eee"]
    assert all(math.isfinite(v) for v in (c.b1, c.b2, c.spread)) and c.spread >= 0.6


def test_reset_vowel_restores_default_and_tracks_the_default_again(rig):
    r = rig()
    default = VowelModel().centroids
    voice_of = scaled("ooo", "female", 1.25)
    ok, st = _run_calibration(r, "ooo", np.concatenate([silence(0.2), vow(250, voice_of, 2.5, seed=2)]))
    assert "ooo" in st.vowels_calibrated
    assert r.eng.vowel_model.centroids["ooo"] != default["ooo"]
    r.eng.reset_vowel("ooo")
    assert wait_for(lambda: "ooo" not in r.eng.snapshot().vowels_calibrated, 1.0)
    assert r.eng.vowel_model.centroids["ooo"] == default["ooo"]
    assert all(not c.calibrated for c in r.eng.vowel_model.centroids.values())
    # the running processor really uses it: a default-voice ooo scores high again
    lv = _levels_after(r, vow(130, "ooo/male", 0.9, seed=4))
    assert argmax({k: lv[k] for k in VOWELS}) == "ooo" and lv["ooo"] > 0.6


def test_calibration_survives_stop_start_and_model_is_shared(rig):
    r = rig()
    ok, st = _run_calibration(r, "eee", np.concatenate([silence(0.2), vow(250, scaled("eee", "female", 1.2), 2.5, seed=3)]))
    assert "eee" in st.vowels_calibrated
    c = replace(r.eng.vowel_model.centroids["eee"])
    r.eng.stop()
    assert r.eng.vowel_model.centroids["eee"] == c and "eee" in r.eng.snapshot().vowels_calibrated
    r.eng.start()  # same fake sounddevice (installed by the fixture)
    cb = r.fake.stream.callback
    assert r.eng._expr.model is r.eng.vowel_model
    feed(r.eng, cb, np.concatenate([silence(0.1), vow(250, scaled("eee", "female", 1.2), 0.9, seed=5)]))
    lv = tracker_levels(r.eng.snapshot())
    assert argmax({k: lv[k] for k in VOWELS}) == "eee" and lv["eee"] > 0.7, lv
    r.eng.stop()


def test_calibration_requires_running_engine_and_valid_vowel(rig):
    r = rig(start=False)
    with pytest.raises(RuntimeError):
        r.eng.calibrate_vowel("aaa")
    r2 = rig()
    for bad in ("env", "AAA", "", None, "iii"):
        with pytest.raises(ValueError):
            r2.eng.calibrate_vowel(bad)


def test_stop_during_calibration_does_not_leave_the_state_stuck(rig):
    """Pressing Stop while 'Listening...' - the Calibrate buttons are disabled while state.calibrating is set."""
    r = rig()
    r.eng.calibrate_vowel("aaa", 5.0)
    assert wait_for(lambda: r.eng.snapshot().calibrating == "aaa", 1.0)
    r.eng.stop()
    st = r.eng.snapshot()
    say("cal_stop_midway", f"after stop(): calibrating={st.calibrating!r} message={st.calibration_message!r} running={st.running}")
    assert st.calibrating is None, "state.calibrating stays set after stop(): UI Calibrate buttons stay disabled"


def test_second_calibration_request_while_listening_is_handled(rig):
    r = rig()
    r.eng.calibrate_vowel("aaa", 1.5)
    assert wait_for(lambda: r.eng.snapshot().calibrating == "aaa", 1.0)
    r.eng.calibrate_vowel("ooo", 1.5)
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.1), vow(130, "ooo/male", 2.2, seed=3)])))
    f.start()
    assert wait_for(lambda: r.eng.snapshot().calibrating is None, 4.0)
    f.done.wait(4)
    st = r.eng.snapshot()
    say("cal_double", f"calibrated={st.vowels_calibrated} message={st.calibration_message!r}")
    assert st.error == ""
    assert "aaa" not in st.vowels_calibrated  # the first request was superseded, never half-applied with ooo data


# =========================================================================== 3. mapping options

def env_cc(r: Rig, ch=0, cc=11):
    return r.cc(ch, cc)


def _final(r: Rig, ch, cc, t):
    return r.value_at(ch, cc, t)


@pytest.mark.parametrize("in_min,in_max", [(-60.0, -20.0), (-40.0, -10.0), (-30.0, -25.0)])
def test_input_thresholds_env(in_min, in_max, rig):
    r = rig(trackers={"env": dict(enabled=True, in_min=in_min, in_max=in_max, smoothing_ms=0)})
    dbs = [-70.0, in_min - 5, in_min, (in_min + in_max) / 2, in_max, in_max + 5]
    seq = Seq().add("lead", silence(0.2))
    for i, db in enumerate(dbs):
        seq.add(f"d{i}", sine200(db, 0.4))
    r.feed(seq.audio())
    c = env_cc(r)
    got = [_final(r, 0, 11, seq.span(f"d{i}")[1] - 0.02) for i in range(len(dbs))]
    want = [round(127 * min(1, max(0, (d - in_min) / (in_max - in_min)))) for d in dbs]
    say(f"thresh_{in_min}_{in_max}", f"dB {dbs} -> {got} want {want}")
    assert got[0] == 0 and got[1] == 0, got  # below min -> out_min
    assert got[-1] == 127 and got[-2] >= 126, got  # at/above max -> out_max
    assert all(abs(g - w) <= 4 for g, w in zip(got, want)), (got, want)


def test_input_thresholds_for_a_vowel_tracker(rig):
    """aaa level ~1.0 on a clean aaa. in_max = 2.0 -> about half scale; in_min above the level -> 0."""
    r = rig(trackers={"aaa": dict(enabled=True, cc=74, channel=0, in_min=0.0, in_max=2.0, smoothing_ms=0)})
    r.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 1.0), silence(0.3)]))
    t1 = 0.2 + 1.0
    mid = r.value_at(0, 74, t1 - 0.05)
    assert 50 <= mid <= 75, mid
    r2 = rig(trackers={"aaa": dict(enabled=True, cc=74, channel=0, in_min=1.01, in_max=1.5, smoothing_ms=0)})
    r2.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 1.0), silence(0.3)]))
    assert all(v == 0 for _, v in r2.cc(0, 74))


@pytest.mark.parametrize("out_min,out_max", [(0, 127), (20, 100), (100, 20), (127, 0), (64, 64), (10, 11)])
def test_output_range_including_reversed(out_min, out_max, rig):
    r = rig(trackers={"env": dict(enabled=True, out_min=out_min, out_max=out_max, smoothing_ms=0)})
    lo, hi = sine200(-70.0, 0.4), sine200(-10.0, 0.4)
    seq = Seq().add("lead", silence(0.2)).add("lo", lo).add("hi", hi).add("lo2", lo)
    r.feed(seq.audio())
    got_lo = r.value_at(0, 11, seq.span("lo")[1] - 0.02)
    got_hi = r.value_at(0, 11, seq.span("hi")[1] - 0.02)
    got_lo2 = r.value_at(0, 11, seq.span("lo2")[1] - 0.02)
    say(f"out_{out_min}_{out_max}", f"quiet -> {got_lo}, loud -> {got_hi}, quiet again -> {got_lo2}")
    assert got_lo == out_min and got_lo2 == out_min, (got_lo, got_lo2)
    assert got_hi == out_max, got_hi
    for m, _ in r.all_cc():
        assert min(out_min, out_max) <= m.value <= max(out_min, out_max), m


def test_reversed_output_range_is_monotonic_decreasing_between_steps(rig):
    r = rig(trackers={"env": dict(enabled=True, out_min=100, out_max=20, smoothing_ms=0)})
    dbs = [-60.0, -45.0, -35.0, -25.0, -15.0]
    seq = Seq().add("lead", silence(0.2))
    for i, d in enumerate(dbs):
        seq.add(f"d{i}", sine200(d, 0.35))
    r.feed(seq.audio())
    got = [r.value_at(0, 11, seq.span(f"d{i}")[1] - 0.02) for i in range(len(dbs))]
    assert got == sorted(got, reverse=True) and got[0] == 100 and got[-1] == 20, got


def test_invert(rig):
    r = rig(trackers={"env": dict(enabled=True, invert=True, smoothing_ms=0, in_min=-50, in_max=-10)})
    dbs = [-70.0, -30.0, -5.0]
    seq = Seq().add("lead", silence(0.2))
    for i, d in enumerate(dbs):
        seq.add(f"d{i}", sine200(d, 0.4))
    r.feed(seq.audio())
    got = [r.value_at(0, 11, seq.span(f"d{i}")[1] - 0.02) for i in range(3)]
    assert got[0] == 127 and abs(got[1] - 64) <= 3 and got[2] == 0, got
    # inverted vowel: aaa sung -> low, silence -> high
    r2 = rig(trackers={"aaa": dict(enabled=True, cc=74, invert=True, smoothing_ms=0)})
    r2.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 1.0), silence(0.5)]))
    assert r2.value_at(0, 74, 1.15) == 0
    assert r2.value_at(0, 74, 1.7) == 127


@pytest.mark.parametrize("tau", [0.0, 15.0, 60.0, 150.0, 400.0])
def test_smoothing_time_constant(tau, rig):
    """Step in loudness: time for CC to cover 63.2% of its travel ~ smoothing_ms (+ the 10 ms level window)."""
    r = rig(trackers={"env": dict(enabled=True, smoothing_ms=tau, in_min=-60, in_max=-20, out_min=0, out_max=127)})
    seq = Seq().add("lead", silence(0.5)).add("step", sine200(-20.0, 1.6 if tau > 200 else 1.0))
    r.feed(seq.audio())
    t_step = seq.span("step")[0]
    s = [(t - t_step, v) for t, v in r.cc(0, 11) if t >= t_step]
    final = 127
    t63 = next((t for t, v in s if v >= 0.632 * final), None)
    t95 = next((t for t, v in s if v >= 0.95 * final), None)
    say(f"smooth_{tau:g}", f"t63 = {None if t63 is None else round(t63 * 1000, 1)} ms, t95 = {None if t95 is None else round(t95 * 1000, 1)} ms")
    assert t63 is not None
    expected = tau + 7.0  # level window ~10 ms ramps in, ~ +5 ms
    assert abs(t63 * 1000 - expected) <= max(8.0, 0.2 * tau + 8.0), (t63 * 1000, expected)
    if tau > 0 and t95 is not None:
        assert abs(t95 * 1000 - (3.0 * tau + 7.0)) <= max(15.0, 0.25 * 3 * tau)


def test_per_tracker_channel_and_cc_all_four_distinct(rig):
    cfg = {k: dict(enabled=True, cc=100 + i, channel=2 + 3 * i) for i, k in enumerate(TRACKERS)}
    r = rig(trackers=cfg)
    r.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 0.8), vow(130, "ooo/male", 0.8), vow(130, "eee/male", 0.8), silence(0.3)]))
    keys = {(m.channel, m.control) for m, _ in r.all_cc()}
    assert keys == {(2 + 3 * i, 100 + i) for i in range(4)}, keys
    # each vowel's tracker peaks when ITS vowel is sung
    for i, k in enumerate(TRACKERS[:3]):
        s_ = r.cc(2 + 3 * i, 100 + i)
        t0, t1 = 0.2 + 0.8 * i, 0.2 + 0.8 * (i + 1)
        pk = max((v for t, v in s_ if t0 <= t <= t1 + 0.05), default=0)
        assert pk >= 100, (k, pk)
    other = {k: max((v for t, v in r.cc(2 + 3 * i, 100 + i) if not (0.2 + 0.8 * i - 0.05 <= t <= 0.2 + 0.8 * (i + 1) + 0.15)), default=0)
             for i, k in enumerate(TRACKERS[:3])}
    say("vowel_crosstalk", f"max CC of each vowel tracker while a different vowel is sung = {other}")
    assert all(v <= 40 for v in other.values()), other


def test_changing_cc_or_channel_while_running_moves_the_output(rig):
    """Steady signal: after re-mapping a tracker to a new CC number / channel, the DAW needs the
    current value on the NEW controller (it has never seen one) without waiting for the signal to move."""
    r = rig(trackers={"env": dict(enabled=True, cc=11, channel=0, smoothing_ms=0)})
    sig = sine200(-30.0, 3.0)
    f = RealtimeFeeder(r.cb, sig)
    f.start()
    time.sleep(0.8)
    assert r.cc(0, 11), "no CC11 yet"
    r.eng.set_tracker("env", cc=12, channel=4)
    t_change = time.perf_counter()
    got = wait_for(lambda: bool(r.cc(4, 12)), 1.2)
    f.done.wait(4)
    say("remap_steady", f"new controller (ch5, CC12) received a value within 1.2 s on a steady signal: {got}; "
                       f"values {r.cc(4, 12)[:3]}")
    assert got, "re-mapped tracker never sends its (unchanged) value on the new CC/channel until the input moves"


def test_enable_disable_toggle_roundtrip(rig):
    r = rig()
    x = np.concatenate([silence(0.2), vow(130, "aaa/male", 4.0)])
    f = RealtimeFeeder(r.cb, trim(x))
    f.start()
    time.sleep(0.8)
    assert r.all_cc() == []
    r.eng.set_tracker("aaa", enabled=True, cc=74)
    assert wait_for(lambda: len(r.cc(0, 74)) > 0, 1.0), "enabling mid-vowel never sends the current value"
    n = len(r.cc(0, 74))
    r.eng.set_tracker("aaa", enabled=False)
    time.sleep(0.5)
    n2 = len(r.cc(0, 74))
    time.sleep(0.5)
    assert len(r.cc(0, 74)) == n2, "tracker keeps sending after being disabled"
    f.done.wait(5)


# =========================================================================== 4. MIDI learn

LEARN_STEPS = list(range(0, 128, 8)) + [127] + list(range(120, -1, -8)) + [0]


def _wobble(secs, f0=130.0):
    """aaa <-> eee every 0.25 s: the vowel trackers keep changing (live CCs would interleave if not paused)."""
    a, e = vow(f0, "aaa/male", 0.25, seed=1), vow(f0, "eee/male", 0.25, seed=1)
    return np.concatenate([a, e] * int(secs / 0.5 + 1))


def _loudness_wobble(secs):
    parts = []
    for k in range(int(secs / 0.2) + 1):
        parts.append(sine200(-50.0 if k % 2 else -12.0, 0.2))
    return np.concatenate(parts)


@pytest.mark.parametrize("name,audio_fn", [("aaa", _wobble), ("env", _loudness_wobble)])
def test_midi_learn_sweeps_and_pauses_the_trackers_own_output(name, audio_fn, rig):
    ch, cc = 3, 74 if name == "aaa" else 11
    r = rig(trackers={name: dict(enabled=True, cc=cc, channel=ch, smoothing_ms=5)})
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.2), audio_fn(6.0)])))
    f.start()
    time.sleep(1.0)
    assert len(r.cc(ch, cc)) > 3, "tracker produced nothing before learn"
    i0 = len(r.port.messages)
    p0 = r.now()
    r.eng.midi_learn(name, seconds=1.2)
    assert r.eng.snapshot().midi_learn == name
    assert wait_for(lambda: r.eng.snapshot().midi_learn is None, 3.0)
    t_end = time.perf_counter()
    time.sleep(0.9)  # the 500 ms hold must also have ended
    f.done.wait(8)
    msgs = [(m, w) for m, w in zip(r.port.messages[i0:], r.port.wall[i0:]) if m.type == "control_change" and m.channel == ch and m.control == cc]
    vals = [m.value for m, _ in msgs]
    # find the sweep as the first LEARN_STEPS-long pattern
    first = vals.index(0) if 0 in vals else None
    say(f"learn_{name}", f"{len(vals)} CC msgs from call to +2.1 s; first 40: {vals[:40]}")
    sweep_start = next((k for k in range(len(vals)) if vals[k:k + len(LEARN_STEPS)] == LEARN_STEPS), None)
    assert sweep_start is not None, f"the exact sweep {LEARN_STEPS} does not appear contiguously: {vals}"
    assert sweep_start == 0, f"{sweep_start} live CC value(s) {vals[:sweep_start]} were sent before/while the sweep started"
    assert max(vals[:len(LEARN_STEPS)]) == 127 and vals[len(LEARN_STEPS) - 1] == 0
    assert vals[:len(LEARN_STEPS)] == LEARN_STEPS
    # no live value leaks in during the sweep: sweep messages are contiguous in the port stream
    wall = [w for _, w in msgs[:len(LEARN_STEPS)]]
    live_between = [m.value for m, w in msgs[len(LEARN_STEPS):] if w <= wall[-1] + 0.45]
    assert live_between == [], f"tracker output resumed {live_between} within the 500 ms hold after the sweep"
    assert r.eng.snapshot().error == ""


def test_midi_learn_hits_0_and_127_and_ends_at_0_on_the_trackers_channel(rig):
    r = rig(trackers={"ooo": dict(cc=33, channel=7)})  # NOT enabled: learn must still work
    r.eng.midi_learn("ooo", seconds=0.4)
    assert wait_for(lambda: r.eng.snapshot().midi_learn is None, 3.0)
    cc = [(m.channel, m.control, m.value) for m in r.port.messages if m.type == "control_change"]
    assert cc[0] == (7, 33, 0) and cc[-1] == (7, 33, 0) and (7, 33, 127) in cc
    assert {(a, b) for a, b, _ in cc} == {(7, 33)}
    assert sorted({v for _, _, v in cc}) == sorted(set(LEARN_STEPS))
    vs = [v for _, _, v in cc]
    peak = vs.index(127)
    assert vs[:peak + 1] == sorted(vs[:peak + 1]) and vs[peak:] == sorted(vs[peak:], reverse=True)


def test_midi_learn_state_goes_name_then_none_and_works_with_engine_stopped(rig):
    r = rig(start=False)
    assert not r.eng.running
    r.eng.set_tracker("eee", cc=44, channel=1)
    assert r.eng.snapshot().midi_learn is None
    r.eng.midi_learn("eee", seconds=0.3)
    assert r.eng.snapshot().midi_learn == "eee"
    assert wait_for(lambda: r.eng.snapshot().midi_learn is None, 2.0)
    vals = [m.value for m in r.port.messages if m.type == "control_change" and m.channel == 1 and m.control == 44]
    assert vals == LEARN_STEPS
    with pytest.raises(ValueError):
        r.eng.midi_learn("nope")


def test_after_learn_the_tracker_re_sends_its_current_value(rig):
    """The sweep leaves the DAW's controller at 0. A steady vowel must be re-asserted afterwards,
    otherwise FL Studio sits at 0 until the voice moves."""
    r = rig(trackers={"aaa": dict(enabled=True, cc=74, channel=0)})
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.2), vow(130, "aaa/male", 5.0)])))
    f.start()
    time.sleep(1.2)
    assert r.value_at(0, 74, 1e9) is not None and r.cc(0, 74)[-1][1] >= 120
    r.eng.midi_learn("aaa", seconds=0.5)
    assert wait_for(lambda: r.eng.snapshot().midi_learn is None, 3.0)
    time.sleep(1.5)
    f.done.wait(6)
    vals = [v for _, v in r.cc(0, 74)]
    say("learn_stale", f"last CC74 values after learn on a steady aaa: {vals[-6:]}")
    assert vals[-1] >= 120, f"CC74 left at {vals[-1]} after learn although aaa is still being sung"


def test_midi_learn_failing_port_does_not_leave_learn_stuck(rig):
    class FlakyPort(RecordingPort):
        def __init__(self):
            super().__init__()
            self.n = 0

        def send(self, msg):
            self.n += 1
            if self.n == 5:
                raise OSError("port vanished")
            super().send(msg)

    port = FlakyPort()
    eng = Engine(EngineConfig(), MidiOut(port, "rec"))
    old_hook = threading.excepthook
    threading.excepthook = lambda args: None  # keep pytest output clean; the failure is asserted below
    try:
        eng.midi_learn("aaa", seconds=0.3)
        wait_for(lambda: eng.snapshot().midi_learn is None, 1.5)
    finally:
        threading.excepthook = old_hook
    st = eng.snapshot()
    say("learn_port_error", f"midi_learn after a MIDI send error = {st.midi_learn!r}")
    assert st.midi_learn is None, "a MIDI send error during the sweep leaves state.midi_learn set forever (all Learn buttons stay disabled)"


def test_midi_learn_second_call_during_sweep(rig):
    r = rig(start=False)
    r.eng.set_tracker("aaa", cc=10, channel=0)
    r.eng.set_tracker("ooo", cc=11, channel=0)
    r.eng.midi_learn("aaa", seconds=0.6)
    time.sleep(0.1)
    r.eng.midi_learn("ooo", seconds=0.6)
    assert wait_for(lambda: r.eng.snapshot().midi_learn is None, 3.0)
    time.sleep(0.8)
    a = [m.value for m in r.port.messages if m.type == "control_change" and m.control == 10]
    b = [m.value for m in r.port.messages if m.type == "control_change" and m.control == 11]
    say("learn_overlap", f"two overlapping learns: aaa sweep complete={a == LEARN_STEPS}, ooo sweep complete={b == LEARN_STEPS}, "
                        f"state after first sweep finished while second still running? final={r.eng.snapshot().midi_learn!r}")
    assert a == LEARN_STEPS and b == LEARN_STEPS
    assert r.eng.snapshot().midi_learn is None


def test_midi_learn_state_updates_are_not_lost_under_analysis_thread_contention(rig):
    """state.midi_learn is set from the GUI/sweep threads with the same read-modify-write the analysis
    thread uses ~375 times a second; a lost update leaves it stuck. 40 short learns while audio runs."""
    r = rig(trackers={"aaa": dict(enabled=True, cc=74, channel=0)})
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.1), _wobble(14.0)])))
    f.start()
    time.sleep(0.3)
    stuck = 0
    for k in range(40):
        r.eng.midi_learn("aaa", seconds=0.02)
        if not wait_for(lambda: r.eng.snapshot().midi_learn is None, 1.0, 0.001):
            stuck += 1
            break
        time.sleep(0.03)
    f.done.set()
    say("learn_race", f"stuck learns in 40 tries: {stuck}")
    assert stuck == 0


def test_midi_learn_nonpositive_seconds(rig):
    r = rig(start=False)
    old_hook = threading.excepthook
    threading.excepthook = lambda args: None
    try:
        r.eng.midi_learn("aaa", seconds=-1.0)
        ok = wait_for(lambda: r.eng.snapshot().midi_learn is None, 1.0)
    finally:
        threading.excepthook = old_hook
    say("learn_negative_seconds", f"midi_learn('aaa', seconds=-1) finishes: {ok}")
    assert ok


# =========================================================================== 5. persistence

def _configured_engine() -> Engine:
    e = Engine()
    e.set_tracker("aaa", enabled=True, cc=21, channel=5, in_min=0.1, in_max=0.8, out_min=10, out_max=110, smoothing_ms=77.5)
    e.set_tracker("ooo", cc=22, channel=6, out_min=127, out_max=0, invert=True)
    e.set_tracker("eee", enabled=True, cc=23, channel=15, smoothing_ms=0)
    e.set_tracker("env", enabled=True, cc=24, channel=9, in_min=-70.0, in_max=-3.5)
    e.vowel_model.calibrate("aaa", [(700.0 + i, 1200.0 - 2 * i) for i in range(30)])
    e.vowel_model.calibrate("eee", [(300.0 + i, 2600.0 + 3 * i) for i in range(30)])
    return e


def test_settings_round_trip_including_calibration_and_json(tmp_path):
    a = _configured_engine()
    d = a.tracker_settings()
    text = json.dumps(d)  # what the UI stores in QSettings
    for engine_copy in (d, json.loads(text)):
        b = Engine()
        b.load_tracker_settings(engine_copy)
        for k in TRACKERS:
            assert b.tracker_configs[k] == a.tracker_configs[k], k
        for v in VOWELS:
            assert b.vowel_model.centroids[v] == a.vowel_model.centroids[v], v
        assert set(b.snapshot().vowels_calibrated) == {"aaa", "eee"}
        assert dict(b.snapshot().tracker_configs) == b.tracker_configs
    # second generation is identical (no drift)
    c = Engine()
    c.load_tracker_settings(json.loads(text))
    assert c.tracker_settings() == d


def test_loaded_settings_take_effect_on_a_running_engine(rig):
    src = _configured_engine()
    r = rig()
    r.eng.load_tracker_settings(json.loads(json.dumps(src.tracker_settings())))
    assert wait_for(lambda: dict(r.eng.snapshot().tracker_configs)["eee"].enabled, 1.0)
    assert set(r.eng.snapshot().vowels_calibrated) == {"aaa", "eee"}
    r.feed(np.concatenate([silence(0.2), vow(130, "aaa/male", 0.8), silence(0.2)]))
    keys = {(m.channel, m.control) for m, _ in r.all_cc()}
    assert (5, 21) in keys and (15, 23) in keys and (9, 24) in keys and (6, 22) not in keys, keys


def test_enabled_state_persists(tmp_path):
    a = Engine()
    a.set_tracker("ooo", enabled=True)
    b = Engine()
    b.load_tracker_settings(a.tracker_settings())
    assert b.tracker_configs["ooo"].enabled is True and not b.tracker_configs["aaa"].enabled


def test_load_empty_and_partial_dicts_leave_the_rest_alone():
    e = _configured_engine()
    before = e.tracker_settings()
    e.load_tracker_settings({})
    assert e.tracker_settings() == before
    e.load_tracker_settings({"trackers": {}, "vowels": {}})
    assert e.tracker_settings() == before
    e.load_tracker_settings({"trackers": {"env": {"cc": 99}}})
    assert e.tracker_configs["env"].cc == 99 and e.tracker_configs["env"].channel == 9  # other fields untouched
    assert e.tracker_configs["aaa"] == _configured_engine().tracker_configs["aaa"]
    e.load_tracker_settings({"vowels": {"ooo": [10.0, 11.0, 1.0, True]}})
    assert e.vowel_model.centroids["aaa"].calibrated  # others kept
    assert e.vowel_model.centroids["ooo"].calibrated


def test_unknown_tracker_and_unknown_field_are_ignored_quietly():
    e = Engine()
    before = e.tracker_settings()
    e.load_tracker_settings({"trackers": {"zzz": {"cc": 5}, "aaa": {"colour": "red", "cc": 9}}, "vowels": {"iii": [1, 2, 3, True]}})
    assert e.tracker_configs["aaa"].cc == 9
    assert "iii" not in e.vowel_model.centroids
    after = e.tracker_settings()
    assert {k: v for k, v in after["trackers"].items() if k != "aaa"} == {k: v for k, v in before["trackers"].items() if k != "aaa"}


MALFORMED = [
    ("not a dict", [1, 2]),
    ("None", None),
    ("trackers is a list", {"trackers": [1, 2]}),
    ("tracker value is an int", {"trackers": {"aaa": 5}}),
    ("tracker value is a string", {"trackers": {"aaa": "cc"}}),
    ("cc is text", {"trackers": {"aaa": {"cc": "abc"}}}),
    ("cc is None", {"trackers": {"aaa": {"cc": None}}}),
    ("cc is NaN", {"trackers": {"aaa": {"cc": float("nan")}}}),
    ("smoothing is None", {"trackers": {"aaa": {"smoothing_ms": None}}}),
    ("in_min is text", {"trackers": {"aaa": {"in_min": "x"}}}),
    ("in_max is None", {"trackers": {"aaa": {"in_max": None}}}),
    ("enabled is the string 'false'", {"trackers": {"aaa": {"enabled": "false"}}}),
    ("vowels is a list", {"vowels": [1, 2, 3]}),
    ("vowel entry too short", {"vowels": {"aaa": [1.0, 2.0]}}),
    ("vowel entry is text", {"vowels": {"aaa": "abcd"}}),
    ("vowel entry has text numbers", {"vowels": {"aaa": ["x", 1, 1, True]}}),
    ("vowel entry is None", {"vowels": {"aaa": None}}),
    ("vowel NaN centroid", {"vowels": {"aaa": [float("nan"), float("nan"), 1.0, True]}}),
    ("vowel negative spread", {"vowels": {"aaa": [3.0, 4.0, -5.0, True]}}),
]


@pytest.mark.parametrize("label,payload", MALFORMED, ids=[m[0] for m in MALFORMED])
def test_malformed_settings_report(label, payload):
    """Documents what each malformed input does. The only hard requirement: if it raises, the engine's
    own tracker state must stay valid enough that tracker_settings() still works and is JSON-serialisable."""
    e = _configured_engine()
    before = e.tracker_settings()
    outcome = "accepted silently"
    try:
        e.load_tracker_settings(payload)
    except Exception as exc:
        outcome = f"raises {type(exc).__name__}: {exc}"
    after = e.tracker_settings()
    json.dumps(after)
    changed = after != before
    say(f"malformed[{label}]", f"{outcome}; engine state changed={changed}")
    # whatever happened, states stay inside valid ranges
    for k, c in e.tracker_configs.items():
        assert 0 <= c.cc <= 127 and 0 <= c.channel <= 15 and 0 <= c.out_min <= 127 and 0 <= c.out_max <= 127


def test_partial_application_on_malformed_tracker_in_the_middle():
    """Tracker dict order aaa, ooo(bad), eee: what got applied?"""
    e = Engine()
    payload = {"trackers": {"aaa": {"cc": 41}, "ooo": {"cc": "abc"}, "eee": {"cc": 43}},
               "vowels": {"aaa": [3.0, 4.0, 1.0, True]}}
    err = None
    try:
        e.load_tracker_settings(payload)
    except Exception as exc:
        err = exc
    state = (e.tracker_configs["aaa"].cc, e.tracker_configs["ooo"].cc, e.tracker_configs["eee"].cc,
             e.vowel_model.centroids["aaa"].calibrated)
    say("partial_apply", f"raised {type(err).__name__ if err else None}; aaa.cc={state[0]} ooo.cc={state[1]} eee.cc={state[2]} aaa calibrated={state[3]}")
    # An all-or-nothing load would leave aaa untouched when ooo fails.
    if err is not None:
        assert state[0] == DEFAULT_CONFIGS["aaa"].cc, "load_tracker_settings applied part of a payload it then rejected"


@pytest.mark.parametrize("bad", [dict(in_min="abc"), dict(in_max=None), dict(in_min="0.5")])
def test_non_numeric_input_range_cannot_kill_the_analysis_thread(bad, rig):
    """set_tracker coerces cc/channel/out_*/smoothing but stores in_min/in_max as given. A non-number there
    (e.g. from a corrupted saved-settings string) must not crash the real-time thread when the engine runs."""
    r = rig(start=False)
    try:
        r.eng.set_tracker("env", enabled=True, **bad)
    except (TypeError, ValueError):
        return  # rejected up front: fine
    r.eng.start()
    r.cb = r.fake.stream.callback
    safe_feed(r.eng, r.cb, np.concatenate([silence(0.2), vow(130, "aaa/male", 0.5)]))
    st = r.eng.snapshot()
    say(f"bad_in_range[{bad}]", f"accepted by set_tracker; engine error after 0.7 s of audio: {st.error!r}; analysis thread alive: {r.eng._thread.is_alive()}")
    assert st.error == "" and r.eng._thread.is_alive(), st.error


def test_non_bool_enabled_is_normalised_or_rejected():
    e = Engine()
    try:
        e.set_tracker("aaa", enabled="false")
    except (TypeError, ValueError):
        return
    assert e.tracker_configs["aaa"].enabled is False, f"enabled={e.tracker_configs['aaa'].enabled!r} stored verbatim (truthy string turns the tracker ON)"


def test_nan_and_inf_settings_never_produce_invalid_cc(rig):
    r = rig(start=False)
    for kw in (dict(in_min=float("nan")), dict(in_max=float("inf")), dict(smoothing_ms=float("inf")),
               dict(smoothing_ms=float("nan")), dict(in_min=float("-inf"))):
        e = Engine(EngineConfig(), r.midi)
        try:
            e.set_tracker("env", enabled=True, **kw)
        except Exception:
            continue
        cfg = e.tracker_configs["env"]
        m = CCMapper(cfg, HOP_MS)
        vals = [m.update(db, HOP_MS) for db in np.linspace(-90, 0, 300)]
        for v in vals:
            assert v is None or (isinstance(v, int) and 0 <= v <= 127), (kw, v)


def test_reserved_cc_numbers_are_accepted_report():
    """Channel mode CCs 120-127 are refused
    (a tracker on CC 123 would send all-notes-off continuously); 0/32/64 still
    allowed (the user may really want them)."""
    e = Engine()
    for cc in (0, 32, 64, 119):
        e.set_tracker("aaa", cc=cc)
        assert e.tracker_configs["aaa"].cc == cc
    for cc in (120, 123, 127):
        with pytest.raises(ValueError):
            e.set_tracker("aaa", cc=cc)
    say("reserved_cc", "CC 120-127 refused; 0/32/64 accepted")


def test_reset_vowel_unknown_name_error_type():
    e = Engine()
    with pytest.raises(Exception) as ei:
        e.reset_vowel("env")
    say("reset_unknown", f"reset_vowel('env') raises {type(ei.value).__name__} (calibrate_vowel raises ValueError)")
    assert isinstance(ei.value, ValueError), f"reset_vowel('env') raises {type(ei.value).__name__}, calibrate_vowel/set_tracker/midi_learn raise ValueError"


# =========================================================================== 6. no interference

def _melody_and_hits(seed=3):
    rng = np.random.default_rng(seed)
    notes = [60, 64, 67, 62]
    parts = [silence(0.3)]
    for n in notes:
        hz = 440.0 * 2 ** ((n - 69) / 12)
        parts += [vow(hz, "aaa/female" if n % 2 else "ooo/female", 0.5, seed=n), silence(0.15)]
        parts += [percussion("kick", rng), silence(0.25), percussion("snare", rng), silence(0.25)]
    return trim(np.concatenate(parts)), notes


def _non_cc(port):
    return [(m.type, getattr(m, "channel", None), getattr(m, "note", None), getattr(m, "velocity", None))
            for m in port.messages if m.type != "control_change"]


def test_trackers_do_not_change_notes_or_triggers_and_nothing_sticks(rig):
    audio, notes = _melody_and_hits()

    def run(trackers):
        r = rig(trackers=trackers)
        load_cached(r.eng)
        r.feed(audio)
        r.eng.stop()
        return r

    off = run(None)
    on = run({k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    n_off, n_on = _non_cc(off.port), _non_cc(on.port)
    ons_off = [x for x in n_off if x[0] == "note_on"]
    say("interference", f"note_on count trackers off={len(ons_off)}, on={len([x for x in n_on if x[0] == 'note_on'])}; "
                        f"CC messages with trackers on={len(on.all_cc())}")
    assert len(ons_off) >= len(notes), "baseline produced fewer notes than expected"
    assert n_on == n_off, "pitch/trigger MIDI differs when the expression trackers are on"
    check_paired([m for m in on.port.messages if m.type in ("note_on", "note_off")], "trackers on")
    assert on.midi.held == frozenset()
    trig = [x for x in n_on if x[0] == "note_on" and x[1] == 9]
    assert len(trig) >= 6, trig


def test_panic_and_stop_with_trackers_on_leave_nothing_held(rig):
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.1), vow(220, "aaa/female", 3.0)])))
    f.start()
    assert wait_for(lambda: r.eng.snapshot().note is not None, 2.0)
    assert r.midi.held
    r.eng.panic()
    assert wait_for(lambda: not r.midi.held, 1.0)
    n_panic = len(r.port.messages)
    pan = [m for m in r.port.messages if m.type == "control_change" and m.control in (120, 123)]
    assert len({m.channel for m in pan}) == 16
    f.done.wait(4)
    r.eng.stop()
    assert r.midi.held == frozenset()
    check_paired([m for m in r.port.messages if m.type in ("note_on", "note_off")], "after panic+stop")
    # stop: no further messages after stop returns
    n = len(r.port.messages)
    time.sleep(0.3)
    assert len(r.port.messages) == n


def test_stop_with_trackers_on_in_the_middle_of_a_vowel_leaves_no_note(rig):
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.1), vow(220, "eee/female", 3.0)])))
    f.start()
    assert wait_for(lambda: r.eng.snapshot().note is not None, 2.0)
    r.eng.stop()
    assert r.midi.held == frozenset()
    f.done.set()
    check_paired([m for m in r.port.messages if m.type in ("note_on", "note_off")], "stop mid-vowel")


def test_cc_never_on_trigger_channel_unless_configured_there(rig):
    audio, _ = _melody_and_hits(4)
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})  # ch 0..3
    load_cached(r.eng)
    r.feed(audio)
    assert r.eng.config.trigger_channel == 9
    assert [m for m, _ in r.all_cc() if m.channel == 9] == []
    assert any(m.type == "note_on" and m.channel == 9 for m in r.port.messages)
    # explicit opt-in works
    r2 = rig(trackers={"env": dict(enabled=True, cc=11, channel=9)})
    r2.feed(np.concatenate([silence(0.2), sine200(-20.0, 0.4)]))
    assert any(m.channel == 9 and m.control == 11 for m, _ in r2.all_cc())
    # trigger channel moved: CC stays where it is configured
    r3 = rig(trackers={"env": dict(enabled=True, cc=11, channel=3)})
    r3.eng.set_trigger_channel(3)
    r3.feed(np.concatenate([silence(0.2), sine200(-20.0, 0.4)]))
    assert any(m.channel == 3 and m.control == 11 for m, _ in r3.all_cc())


def test_melody_channel_change_does_not_move_cc(rig):
    r = rig(trackers={"env": dict(enabled=True, cc=11, channel=6)})
    r.eng.set_melody_channel(2)
    r.feed(np.concatenate([silence(0.2), sine200(-20.0, 0.4)]))
    assert {m.channel for m, _ in r.all_cc()} == {6}


def test_vowel_sung_notes_keep_pairing_across_a_sung_phrase_with_trackers_on(rig):
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    x = trim(sing([60, 64, 67, 72, 62, 55], seconds_each=0.5, legato=False))
    r.feed(np.concatenate([silence(0.2), x, silence(0.4)]))
    r.eng.stop()
    msgs = [m for m in r.port.messages if m.type in ("note_on", "note_off")]
    check_paired(msgs, "sung phrase")
    assert [n for _, n in note_ons(msgs)][:6] == [60, 64, 67, 72, 62, 55]


# =========================================================================== 7. UI

def _ui_window(tmp_path):
    win, engine, settings = _make_window(tmp_path)
    return win, engine, settings


def _fake_state(**kw):
    base = dict(running=True, tracker_levels=(0.1, 0.2, 0.3, 0.4), formants=(700.0, 1100.0),
                vowels_calibrated=(), calibrating=None, calibration_message="", midi_learn=None)
    base.update(kw)
    return EngineState(**base)


def test_ui_meters_follow_state_levels_and_formants(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    engine.snapshot = lambda: _fake_state()
    win._poll()
    got = [win.tracker_meters[k].level for k in TRACKERS]
    assert got == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=1e-6)
    cards = [win.assign_tab.cards[k].bar.level for k in TRACKERS]
    assert cards == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=1e-6)
    assert "700" in win.assign_tab.formant_label.text() and "1100" in win.assign_tab.formant_label.text()
    engine.snapshot = lambda: _fake_state(tracker_levels=(1.0, 0.0, 0.5, 2.0), formants=None)
    win._poll()
    assert [win.tracker_meters[k].level for k in TRACKERS] == pytest.approx([1.0, 0.0, 0.5, 1.0])
    assert win.assign_tab.formant_label.text().replace(" ", "") == "F1-F2-"
    engine.snapshot = lambda: _fake_state(tracker_levels=())  # short/empty tuple (stopped) must not crash
    win._poll()
    assert [win.tracker_meters[k].level for k in TRACKERS] == [0.0] * 4
    win.grab()
    win.close()
    win.deleteLater()


def test_ui_clicking_a_meter_toggles_the_tracker_in_the_engine(qapp, tmp_path):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtTest import QTest
    win, engine, _ = _ui_window(tmp_path)
    win.show()
    for name in TRACKERS:
        m = win.tracker_meters[name]
        assert engine.tracker_configs[name].enabled is False and m.enabled is False
        QTest.mouseClick(m, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(m.width() // 2, m.height() // 2))
        assert engine.tracker_configs[name].enabled is True, name
        assert m.enabled and win.assign_tab.cards[name].enabled_check.isChecked()
        assert "ON" in m.toolTip()
        QTest.mouseClick(m, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(m.width() // 2, m.height() // 2))
        assert engine.tracker_configs[name].enabled is False and not m.enabled
        assert not win.assign_tab.cards[name].enabled_check.isChecked()
    # right click does nothing
    m = win.tracker_meters["aaa"]
    QTest.mouseClick(m, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, QPoint(5, 5))
    assert engine.tracker_configs["aaa"].enabled is False
    win.close()
    win.deleteLater()


def test_ui_assign_checkbox_reflects_on_meter(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    card = win.assign_tab.cards["env"]
    card.enabled_check.setChecked(True)
    assert engine.tracker_configs["env"].enabled and win.tracker_meters["env"].enabled
    win.close()
    win.deleteLater()


def test_ui_assign_fields_reach_engine_tracker_configs(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    for name in TRACKERS:
        c = win.assign_tab.cards[name]
        c.cc_spin.setValue(90 + TRACKERS.index(name))
        c.channel_spin.setValue(5 + TRACKERS.index(name))
        c.out_min_spin.setValue(12)
        c.out_max_spin.setValue(99)
        c.smooth_spin.setValue(222)
        c.invert_check.setChecked(True)
        if name == "env":
            c.in_min_spin.setValue(-66)
            c.in_max_spin.setValue(-9)
        else:
            c.in_min_spin.setValue(33)
            c.in_max_spin.setValue(77)
        cfg = engine.tracker_configs[name]
        i = TRACKERS.index(name)
        assert (cfg.cc, cfg.channel, cfg.out_min, cfg.out_max, cfg.smoothing_ms, cfg.invert) == (90 + i, 4 + i, 12, 99, 222.0, True), (name, cfg)
        if name == "env":
            assert (cfg.in_min, cfg.in_max) == (-66.0, -9.0)
        else:
            assert (cfg.in_min, cfg.in_max) == (pytest.approx(0.33), pytest.approx(0.77))
        m = win.tracker_meters[name]
        assert (m.cc, m.channel) == (90 + i, 4 + i) and f"CC{90 + i}" in m.toolTip().replace("CC ", "CC")
        assert f"channel {5 + i}" in m.toolTip()
    # untouched other fields keep their defaults
    assert engine.tracker_configs["aaa"].enabled is False
    win.close()
    win.deleteLater()


def test_ui_default_card_values_match_engine_defaults(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    for name in TRACKERS:
        c = win.assign_tab.cards[name]
        d = DEFAULT_CONFIGS[name]
        e = engine.tracker_configs[name]
        assert e == d
        assert c.cc_spin.value() == d.cc and c.channel_spin.value() == d.channel + 1
        assert c.out_min_spin.value() == d.out_min and c.out_max_spin.value() == d.out_max
        assert c.smooth_spin.value() == round(d.smoothing_ms)
        assert not c.enabled_check.isChecked() and not c.invert_check.isChecked()
    win.close()
    win.deleteLater()


def test_ui_reversed_output_range_and_extremes_are_accepted(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    c = win.assign_tab.cards["aaa"]
    c.out_min_spin.setValue(127)
    c.out_max_spin.setValue(0)
    cfg = engine.tracker_configs["aaa"]
    assert (cfg.out_min, cfg.out_max) == (127, 0)
    c.in_min_spin.setValue(90)
    c.in_max_spin.setValue(10)
    assert (engine.tracker_configs["aaa"].in_min, engine.tracker_configs["aaa"].in_max) == (pytest.approx(0.9), pytest.approx(0.1))
    win.close()
    win.deleteLater()


def test_ui_calibrate_disabled_when_stopped_enabled_when_running(qapp, tmp_path, monkeypatch):
    win, engine, _ = _ui_window(tmp_path)
    engine.snapshot = lambda: _fake_state(running=False)
    win._poll()
    for v in VOWELS:
        assert not win.assign_tab.cards[v].calibrate_btn.isEnabled(), v
        assert "Start" in win.assign_tab.cards[v].calibrate_btn.toolTip()
    assert win.assign_tab.cards["aaa"].reset_btn.isEnabled() is False  # nothing to reset
    assert win.assign_tab.cards["env"].calibrate_btn is None
    # running engine (patched)
    monkeypatch.setattr(Engine, "running", property(lambda self: True))
    if True:
        win._poll()
        for v in VOWELS:
            assert win.assign_tab.cards[v].calibrate_btn.isEnabled(), v
        engine.snapshot = lambda: _fake_state(calibrating="ooo", calibration_message="Sing 'ooo' steadily...")
        win._poll()
        assert win.assign_tab.cards["ooo"].calibrate_btn.text() == "Listening..."
        assert not win.assign_tab.cards["aaa"].calibrate_btn.isEnabled()  # one calibration at a time
        assert "ooo" in win.assign_tab.calib_label.text()
        engine.snapshot = lambda: _fake_state(vowels_calibrated=("eee",), calibration_message="'eee' calibrated from 90 frames.")
        win._poll()
        assert win.assign_tab.cards["eee"].badge.isHidden() is False or win.assign_tab.cards["eee"].badge.isVisibleTo(win.assign_tab)
        assert win.assign_tab.cards["eee"].reset_btn.isEnabled() and not win.assign_tab.cards["aaa"].reset_btn.isEnabled()
        assert "calibrated" in win.assign_tab.calib_label.text()
    win.close()
    win.deleteLater()


def test_ui_calibrate_learn_reset_buttons_call_the_engine(qapp, tmp_path, monkeypatch):
    win, engine, _ = _ui_window(tmp_path)
    calls = []
    engine.calibrate_vowel = lambda v, s=2.0: calls.append(("cal", v))
    engine.midi_learn = lambda n, s=1.2: calls.append(("learn", n))
    engine.reset_vowel = lambda v: calls.append(("reset", v))
    monkeypatch.setattr(Engine, "running", property(lambda self: True))
    engine.snapshot = lambda: _fake_state(vowels_calibrated=VOWELS)
    win._poll()
    for v in VOWELS:
        win.assign_tab.cards[v].calibrate_btn.click()
        win.assign_tab.cards[v].reset_btn.click()
    for k in TRACKERS:
        win.assign_tab.cards[k].learn_btn.click()
    assert calls == [x for v in VOWELS for x in (("cal", v), ("reset", v))] + [("learn", k) for k in TRACKERS], calls
    # no MIDI port selected -> a visible hint (the sweep goes nowhere)
    assert "port" in win.error_label.text().lower()
    win.close()
    win.deleteLater()


def test_ui_calibrate_click_while_stopped_never_raises_into_qt(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    win.assign_tab.cards["aaa"].calibrateClicked.emit("aaa")  # button is disabled, but the signal path must be safe
    assert "Start" in win.error_label.text() or "press" in win.error_label.text().lower()
    win.close()
    win.deleteLater()


def test_ui_learn_button_state_follows_engine(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    engine.snapshot = lambda: _fake_state(midi_learn="ooo")
    win._poll()
    assert win.assign_tab.cards["ooo"].learn_btn.text() == "Sending..."
    for k in TRACKERS:
        assert not win.assign_tab.cards[k].learn_btn.isEnabled()
    engine.snapshot = lambda: _fake_state(midi_learn=None)
    win._poll()
    assert all(win.assign_tab.cards[k].learn_btn.isEnabled() and win.assign_tab.cards[k].learn_btn.text() == "Learn" for k in TRACKERS)
    win.close()
    win.deleteLater()


def test_ui_mirrors_melody_trigger_channel_and_bend_both_ways(qapp, tmp_path):
    win, engine, _ = _ui_window(tmp_path)
    calls = []
    engine.set_melody_channel = lambda c: calls.append(("mel", c))
    engine.set_trigger_channel = lambda c: calls.append(("trig", c))
    engine.set_bend = lambda e, m="intellibend", r=2: calls.append(("bend", e, m, r))
    a = win.assign_tab
    # Play -> Assign
    win.channel_spin.setValue(7)
    assert a.melody_spin.value() == 7 and ("mel", 6) in calls
    win.trig_channel_spin.setValue(12)
    assert a.trigger_spin.value() == 12 and ("trig", 11) in calls
    win.bend_range_spin.setValue(5)
    assert a.bend_range_spin.value() == 5 and calls[-1][-1] == 5
    idx = 1 - win.bend_mode_combo.currentIndex()
    win.bend_mode_combo.setCurrentIndex(idx)
    assert a.bend_mode_combo.currentIndex() == idx
    mode_after = calls[-1][2]
    win.bend_check.setChecked(False)
    assert a.bend_check.isChecked() is False and calls[-1][1] is False
    assert not a.bend_mode_combo.isEnabled() and not a.bend_range_spin.isEnabled()
    # Assign -> Play
    calls.clear()
    a.bend_check.setChecked(True)
    assert win.bend_check.isChecked() and calls[-1][1] is True
    assert win.bend_mode_combo.isEnabled() and a.bend_mode_combo.isEnabled()
    a.bend_range_spin.setValue(9)
    assert win.bend_range_spin.value() == 9 and calls[-1][-1] == 9
    a.bend_mode_combo.setCurrentIndex(1 - a.bend_mode_combo.currentIndex())
    assert win.bend_mode_combo.currentIndex() == a.bend_mode_combo.currentIndex()
    a.melody_spin.setValue(3)
    assert win.channel_spin.value() == 3 and ("mel", 2) in calls
    a.trigger_spin.setValue(1)
    assert win.trig_channel_spin.value() == 1 and ("trig", 0) in calls
    # each change reaches the engine exactly once (no echo loops)
    calls.clear()
    a.melody_spin.setValue(4)
    assert calls == [("mel", 3)], calls
    calls.clear()
    win.trig_channel_spin.setValue(5)
    assert calls == [("trig", 4)], calls
    win.close()
    win.deleteLater()


def test_ui_tracker_settings_persist_across_windows_and_corruption_is_survived(qapp, tmp_path):
    win, engine, settings = _ui_window(tmp_path)
    c = win.assign_tab.cards["aaa"]
    c.enabled_check.setChecked(True)
    c.cc_spin.setValue(55)
    c.channel_spin.setValue(6)
    win.assign_tab.cards["env"].in_min_spin.setValue(-61)
    engine.vowel_model.calibrate("ooo", [(350.0 + i, 900.0 + i) for i in range(20)])
    engine._refresh_trackers()
    win._poll()  # notices the calibration change
    win.close()
    win.deleteLater()
    from PyQt6.QtCore import QSettings
    ini = str(tmp_path / "s.ini")
    s2 = QSettings(ini, QSettings.Format.IniFormat)
    raw = s2.value("tracker_settings", "", type=str)
    saved = json.loads(raw if isinstance(raw, str) else ",".join(raw))
    assert saved["trackers"]["aaa"]["cc"] == 55 and saved["trackers"]["aaa"]["enabled"] is True
    assert saved["vowels"]["ooo"][3] is True
    win2, engine2, _ = _make_window(tmp_path)
    cfg = engine2.tracker_configs["aaa"]
    assert (cfg.enabled, cfg.cc, cfg.channel) == (True, 55, 5)
    assert engine2.tracker_configs["env"].in_min == -61.0
    assert engine2.vowel_model.centroids["ooo"].calibrated
    cd = win2.assign_tab.cards["aaa"]
    assert cd.enabled_check.isChecked() and cd.cc_spin.value() == 55 and cd.channel_spin.value() == 6
    assert win2.tracker_meters["aaa"].enabled and win2.tracker_meters["aaa"].cc == 55
    win2.close()
    win2.deleteLater()
    # corrupted string: defaults, visible message, no exception
    for junk in ("{not json", "[1,2,3]", '{"trackers": {"aaa": {"cc": "abc"}}}', '"just a string"', "null"):
        s3 = QSettings(ini, QSettings.Format.IniFormat)
        s3.setValue("tracker_settings", junk)
        s3.sync()
        win3, engine3, _ = _make_window(tmp_path)
        cfg3 = engine3.tracker_configs["aaa"]
        say(f"ui_corrupt_settings[{junk[:20]}]", f"aaa cfg after restore: enabled={cfg3.enabled} cc={cfg3.cc}; error text={win3.error_label.text()!r}")
        assert 0 <= cfg3.cc <= 127
        win3.close()
        win3.deleteLater()


def test_ui_corrupt_in_range_in_saved_settings_does_not_poison_a_started_engine(qapp, tmp_path, install_sd):
    """End-to-end: a saved-settings string with a non-numeric in_min loads, the user presses Start..."""
    from PyQt6.QtCore import QSettings
    ini = str(tmp_path / "s.ini")
    s3 = QSettings(ini, QSettings.Format.IniFormat)
    s3.setValue("tracker_settings", json.dumps({"trackers": {"env": {"enabled": True, "in_min": "quiet"}}, "vowels": {}}))
    s3.sync()
    try:
        win, engine, _ = _make_window(tmp_path)
    except Exception as exc:
        pytest.fail(f"MainWindow construction raised {type(exc).__name__}: {exc} (a bad saved in_min must not stop the app starting)")
    cfg = engine.tracker_configs["env"]
    fake = install_sd()
    engine.start()
    try:
        safe_feed(engine, fake.stream.callback, np.concatenate([silence(0.2), vow(130, "aaa/male", 0.4)]))
        st = engine.snapshot()
        say("ui_bad_saved_in_min", f"env.in_min={cfg.in_min!r}; engine.error after start+audio: {st.error!r}; thread alive={engine._thread.is_alive()}")
        assert st.error == "" and engine._thread.is_alive()
    finally:
        engine.stop()
        win.close()
        win.deleteLater()


# =========================================================================== 8. performance

def _stats(us):
    a = np.asarray(us)
    return float(np.median(a)), float(np.percentile(a, 99)), float(a.max()), float(a.mean())


def test_expression_processor_cost_per_hop(rig):
    ep = ExpressionProcessor(SR, HOP, {k: TrackerConfig(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    x = np.concatenate([vow(130, "aaa/male", 1.5, seed=1), vow(130, "eee/male", 1.5, seed=1), vow(130, "ooo/male", 1.5, seed=1)])
    for i in range(0, SR // 2, HOP):
        ep.process(x[i:i + HOP], True, -20.0)  # warm up (scipy / numpy first calls)
    us = []
    for i in range(SR // 2, x.shape[0] - HOP, HOP):
        t = time.perf_counter()
        ep.process(x[i:i + HOP], True, -20.0)
        us.append((time.perf_counter() - t) * 1e6)
    med, p99, mx, mean = _stats(us)
    pct = mean / (HOP_MS * 1000) * 100
    say("perf_expression", f"ExpressionProcessor.process per hop: median {med:.0f} us, p99 {p99:.0f} us, max {mx:.0f} us, mean {mean:.0f} us "
                          f"({pct:.1f}% of a core; hop budget {HOP_MS * 1000:.0f} us); n={len(us)}")
    assert p99 < 1500 and mean < 400, (med, p99, mx, mean)
    assert mx < HOP_MS * 1000 * 3  # even a worst hop must not blow several budgets


def _perf_analyzer(expression: bool):
    from .test_triggers_edge_cases import load_cached  # noqa: F401
    from voxmidi.triggers.bank import TriggerBank
    bank = TriggerBank(SR)
    import json as _j
    from .test_triggers_edge_cases import trained_dict
    bank.load_dict(_j.loads(trained_dict()))
    trig = TriggerProcessor(bank, SR)
    ep = ExpressionProcessor(SR, HOP, {k: TrackerConfig(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)}) if expression else None
    an = Analyzer(SR, HOP, triggers=trig, expression=ep)
    an.warm_up()
    return an, ep


def test_whole_analyzer_cost_per_hop_with_expression(rig):
    rng = np.random.default_rng(2)
    parts = [silence(0.2)]
    for n in (57, 62, 66, 69, 64, 60):
        hz = 440.0 * 2 ** ((n - 69) / 12)
        parts += [vow(hz, "aaa/female" if n % 2 else "ooo/female", 0.6, seed=n), silence(0.1), percussion("kick", rng), silence(0.2)]
    phrase = trim(np.concatenate(parts))
    res = {}
    for label, expr in (("pitch+triggers", False), ("pitch+triggers+expression", True)):
        an, _ = _perf_analyzer(expr)
        for i in range(0, SR // 2, HOP):
            an.process(phrase[i:i + HOP])
        us = []
        for i in range(0, phrase.shape[0] - HOP, HOP):
            t = time.perf_counter()
            an.process(phrase[i:i + HOP])
            us.append((time.perf_counter() - t) * 1e6)
        res[label] = _stats(us)
    for label, (med, p99, mx, mean) in res.items():
        say(f"perf_analyzer[{label}]", f"per hop median {med:.0f} us, p99 {p99:.0f} us, max {mx:.0f} us, mean {mean:.0f} us "
                                       f"({mean / (HOP_MS * 1000) * 100:.1f}% of a core)")
    extra = res["pitch+triggers+expression"][3] - res["pitch+triggers"][3]
    say("perf_expression_delta", f"expression adds {extra:.0f} us/hop mean ({extra / (HOP_MS * 1000) * 100:.1f}% of a core)")
    assert res["pitch+triggers+expression"][3] < HOP_MS * 1000 * 0.5, res
    assert res["pitch+triggers+expression"][1] < HOP_MS * 1000, res


def test_realtime_engine_cpu_with_all_trackers_on(rig):
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    f = RealtimeFeeder(r.cb, trim(np.concatenate([silence(0.2), vow(130, "aaa/male", 2.2), vow(130, "eee/male", 2.2)])))
    f.start()
    f.done.wait(8)
    time.sleep(1.2)
    st = r.eng.snapshot()
    say("perf_engine_realtime", f"engine hop avg {st.hop_us_avg:.0f} us max {st.hop_us_max:.0f} us; analysis CPU {st.cpu_analysis_pct:.1f}% of a core; "
                               f"overruns {st.overruns}; error={st.error!r}")
    assert st.error == "" and st.overruns == 0


# =========================================================================== 9. robustness / high pitch

def _run_ep(ep, x, voiced=True, db=-20.0):
    ev = []
    for i in range(0, x.shape[0] - HOP + 1, HOP):
        ev += ep.process(x[i:i + HOP], voiced, db)
    return ev


def _finite_levels(ep):
    for v in ep.levels().values():
        assert math.isfinite(v) and 0.0 <= v <= 1.0, ep.levels()


def test_robustness_noise_clicks_silence_clipping_no_exceptions_through_engine(rig):
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    rng = np.random.default_rng(9)
    clicks = np.zeros(SR, dtype=np.float32)
    clicks[::4800] = 1.0
    clicks[2400::9600] = -1.0
    loud = np.clip(vow(130, "aaa/male", 0.8, amp=40.0), -1.0, 1.0)  # hard-clipped square-ish vowel
    pieces = {
        "silence": silence(0.5),
        "digital silence": np.zeros(SR // 2, np.float32),
        "white noise -30": (0.03 * rng.standard_normal(SR)).astype(np.float32),
        "white noise 0dB": np.clip(rng.standard_normal(SR), -1, 1).astype(np.float32),
        "pink-ish low noise": np.convolve(rng.standard_normal(SR), np.ones(30) / 30, "same").astype(np.float32) * 0.1,
        "clicks": clicks,
        "clipped vowel": loud,
        "DC offset": np.full(SR // 4, 0.5, np.float32),
        "full-scale sine": trim(tone(300.0, 0.4, amp=1.0)),
        "NaN-free denormals": (1e-30 * rng.standard_normal(SR // 4)).astype(np.float32),
    }
    for name, x in pieces.items():
        r.feed(np.concatenate([x, silence(0.3)]))
        st = r.eng.snapshot()
        assert st.error == "" and r.eng._thread.is_alive(), (name, st.error)
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in st.tracker_levels), (name, st.tracker_levels)
    for m, _ in r.all_cc():
        assert 0 <= m.value <= 127
    say("robust_engine", f"{len(pieces)} hostile inputs, {len(r.all_cc())} CC messages total, thread alive, error ''")


def test_clipped_vowel_still_classified_aaa_or_reports_unreadable(rig):
    loud = np.clip(vow(130, "aaa/male", 1.0, amp=40.0), -1.0, 1.0)
    ep = ExpressionProcessor(SR, HOP)
    levels = []
    for i in range(0, loud.shape[0] - HOP, HOP):
        ep.process(loud[i:i + HOP], True, -3.0)
        if i > SR // 3:
            levels.append(dict(ep.raw))
    mean = {v: float(np.mean([l[v] for l in levels])) for v in VOWELS}
    say("clipped_aaa", f"mean raw vowel levels on a hard-clipped aaa: { {k: round(v, 2) for k, v in mean.items()} }")
    _finite_levels(ep)


def test_expression_processor_handles_nan_inf_input_samples():
    ep = ExpressionProcessor(SR, HOP, {k: TrackerConfig(enabled=True) for k in TRACKERS})
    x = vow(130, "aaa/male", 0.5).copy()
    x[1000:1010] = np.nan
    x[3000] = np.inf
    try:
        _run_ep(ep, x)
        _run_ep(ep, vow(130, "aaa/male", 0.5))
    except Exception as exc:
        pytest.fail(f"NaN/inf in the audio raised {type(exc).__name__}: {exc}")
    for mp in ep.mappers.values():
        assert math.isfinite(mp.value), "NaN poisoned a smoother permanently"


def test_level_db_extremes_do_not_break_mapping():
    ep = ExpressionProcessor(SR, HOP, {"env": TrackerConfig(enabled=True, cc=11)})
    for db in (-120.0, 0.0, 12.0, -1e9, 1e9, float("inf"), float("-inf")):
        ev = ep.process(np.zeros(HOP, np.float32), False, db)
        for e in ev:
            assert 0 <= e[2] <= 127
    ep.process(np.zeros(HOP, np.float32), False, float("nan"))
    ev = []
    for _ in range(200):
        ev += ep.process(np.zeros(HOP, np.float32), False, -20.0)
    assert math.isfinite(ep.mappers["env"].value), "a single NaN level_db poisoned the envelope smoother permanently"


HIGH = [(400.0, "female"), (500.0, "female"), (600.0, "female"), (400.0, "male"), (500.0, "male"), (600.0, "male")]


def test_high_pitch_classification_accuracy_report_and_no_exceptions():
    rows = {}
    total = right = 0
    for f0, who in HIGH:
        hit = 0
        outs = []
        for v in VOWELS:
            ep = ExpressionProcessor(SR, HOP)
            x = vow(f0, f"{v}/{who}", 0.7, seed=int(f0))
            lv = []
            for i in range(0, x.shape[0] - HOP, HOP):
                ep.process(x[i:i + HOP], True, -20.0)
                if i > 0.25 * SR:
                    lv.append(dict(ep.raw))
            m = {k: float(np.mean([l[k] for l in lv])) for k in VOWELS}
            _finite_levels(ep)
            win = argmax(m)
            outs.append(f"{v}->{win}({m[v]:.2f})")
            hit += win == v and m[v] > 0.3
            total += 1
            right += win == v and m[v] > 0.3
        rows[f"{who} {f0:.0f} Hz"] = f"{hit}/3 [{', '.join(outs)}]"
    say("high_pitch_accuracy", f"{right}/{total} vowel trials correct (winner is the sung vowel and its level > 0.3) at f0 400-600 Hz; " +
        "; ".join(f"{k}: {v}" for k, v in rows.items()))


def test_low_and_mid_pitch_accuracy_table():
    """Companion table (same method) at the pitches the app is designed for, so the high-pitch numbers have a baseline."""
    rows = {}
    ok = n = 0
    for f0, who in [(100.0, "male"), (130.0, "male"), (165.0, "male"), (200.0, "female"), (230.0, "female"), (260.0, "female"), (300.0, "female")]:
        hit = 0
        for v in VOWELS:
            ep = ExpressionProcessor(SR, HOP)
            x = vow(f0, f"{v}/{who}", 0.7, seed=int(f0))
            lv = []
            for i in range(0, x.shape[0] - HOP, HOP):
                ep.process(x[i:i + HOP], True, -20.0)
                if i > 0.25 * SR:
                    lv.append(dict(ep.raw))
            m = {k: float(np.mean([l[k] for l in lv])) for k in VOWELS}
            good = argmax(m) == v and m[v] > 0.3
            hit += good
            ok += good
            n += 1
        rows[f"{who} {f0:.0f} Hz"] = f"{hit}/3"
    say("pitch_accuracy_table", f"{ok}/{n}; " + "; ".join(f"{k}: {v}" for k, v in rows.items()))
    assert all(v == "3/3" for k, v in rows.items() if k.split()[1] in ("100", "130", "165", "200", "230")), rows


def test_high_pitch_through_analyzer_voicing_and_no_note_regression(rig):
    """f0 400-600 Hz sung vowels through the whole engine: notes still come out, trackers don't crash."""
    r = rig(trackers={k: dict(enabled=True, cc=20 + i, channel=i) for i, k in enumerate(TRACKERS)})
    seq = silence(0.2)
    parts = [seq]
    for f0 in (400.0, 500.0, 600.0):
        for v in VOWELS:
            parts += [vow(f0, f"{v}/female", 0.5, seed=1), silence(0.1)]
    r.feed(np.concatenate(parts))
    st = r.eng.snapshot()
    assert st.error == ""
    assert len(note_ons(r.port.messages)) >= 6
    check_paired([m for m in r.port.messages if m.type in ("note_on", "note_off")], "high pitch")


@pytest.mark.parametrize("sr", [16000, 22050, 32000, 44100, 88200, 96000])
def test_other_sample_rates_classify_vowels(sr):
    ok = {}
    for v in VOWELS:
        ep = ExpressionProcessor(sr, HOP)
        x = trim(vowel(130, f"{v}/male", 0.7, sr=sr, seed=3))
        lv = []
        for i in range(0, x.shape[0] - HOP, HOP):
            ep.process(x[i:i + HOP], True, -20.0)
            if i > 0.25 * sr:
                lv.append(dict(ep.raw))
        m = {k: float(np.mean([l[k] for l in lv])) for k in VOWELS}
        ok[v] = (argmax(m), round(m[v], 2))
    say(f"sr_{sr}", f"{ok}")
    assert all(w == v and l > 0.5 for v, (w, l) in ok.items()), ok


@pytest.mark.parametrize("hop", [64, 128, 256, 512, 1024])
def test_other_hop_sizes_classify_vowels_and_env_rate(hop):
    ok = {}
    for v in VOWELS:
        ep = ExpressionProcessor(SR, hop, {"env": TrackerConfig(enabled=True)})
        x = vow(130, f"{v}/male", 0.7, seed=3)
        lv = []
        for i in range(0, x.shape[0] - hop, hop):
            ep.process(x[i:i + hop], True, -20.0)
            if i > 0.25 * SR:
                lv.append(dict(ep.raw))
        m = {k: float(np.mean([l[k] for l in lv])) for k in VOWELS}
        ok[v] = (argmax(m), round(m[v], 2))
    assert all(w == v and l > 0.5 for v, (w, l) in ok.items()), (hop, ok)


def test_formant_tracker_returns_none_not_garbage_for_degenerate_input():
    ft = FormantTracker(SR)
    n = ft.frame
    assert ft.estimate(np.zeros(n, np.float32)) is None
    assert ft.estimate(np.zeros(n - 1, np.float32)) is None
    rng = np.random.default_rng(0)
    for x in (rng.standard_normal(n), np.full(n, 1e-20), np.sign(np.sin(np.arange(n) * 0.05)) * 1.0, rng.standard_normal(n) * 1e6):
        est = ft.estimate(x.astype(np.float32))
        assert est is None or (200 <= est[0] <= 1300 and est[0] + 200 <= est[1] <= 4000), est


def test_bark_scale_sanity():
    assert bark(100) < bark(500) < bark(2000) < bark(4000)
    assert abs(bark(1000) - 8.5) < 0.6  # ~8.5 Bark at 1 kHz


def test_vowel_levels_are_independent_gaussian_and_in_unit_range():
    m = VowelModel()
    for v, (f1, f2) in DEFAULT_FORMANTS.items():
        lv = m.levels(f1, f2)
        assert lv[v] == pytest.approx(1.0)
        assert all(0.0 <= x <= 1.0 for x in lv.values())
    # at the exact centroid of one vowel the others are well below
    lv = m.levels(*DEFAULT_FORMANTS["aaa"])
    assert lv["ooo"] < 0.5 and lv["eee"] < 0.3
    assert all(math.isfinite(x) for x in m.levels(1e-9, 1e9).values())


def test_zz_print_report():
    for k, v in REPORT.items():
        print("REPORT", k, v)
