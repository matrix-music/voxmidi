"""Real-time engine: audio callback -> ring buffer -> analysis thread -> MIDI.

Threads
  PortAudio callback  copies one channel into the ring buffer, notes the ADC
                      timestamp of the block, wakes the analysis thread.
                      Nothing else - no allocation-heavy work, no locks, no GUI.
  analysis thread     drains the ring hop by hop through the Analyzer and sends
                      MIDI immediately. It is the only thread that touches the
                      Analyzer; settings from the GUI arrive as commands on a
                      queue and run between hops.
  GUI                 polls `snapshot()` (an immutable object swapped by
                      reference) at its own frame rate.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from ..chords.mapping import PRESETS as CHORD_PRESETS, ChordMap, suggest_for_melody
from ..chords.player import CHORD_BEND, CHORD_OFF, CHORD_ON, ChordPlayer
from ..chords.theory import Chord, parse_chord
from ..chords.voicing import Voicing
from ..dsp.autokey import FIRST_VOICED_S as AUTO_KEY_MIN_VOICED_S  # noqa: F401 (read by the UI)
from ..dsp.autokey import AutoKeyPolicy
from ..dsp.keydetect import KeyDetector, KeySuggestion
from ..dsp.notes import hz_to_midi
from ..dsp.tracker import BEND, NOTE_ON
from ..midi.output import MidiOut
from ..expression.trackers import (CC_EVENT, DEFAULT_CONFIGS, MAX_TRACKER_CC, TRACKERS, VOWELS,
                                   ExpressionProcessor, TrackerConfig, VowelModel)
from ..triggers.bank import TriggerBank
from ..triggers.processor import TAKE, TRAIN_DONE, TRIG_OFF, TRIG_ON, TriggerProcessor
from .analyzer import Analyzer, KeySettings
from .devices import sd
from .ringbuffer import RingBuffer

log = logging.getLogger(__name__)

_TIMING_SLOTS = 512  # callback arrival times kept for latency lookups

BEND_MODES = ("intellibend", "trubend")
KEY_UPDATE_S = 0.5  # how often key suggestions refresh (auto key policy: dsp/autokey.py)


@dataclass
class EngineConfig:
    device: int | None = None  # sounddevice index; None = system default
    input_channel: int = 0
    samplerate: int = 48000
    blocksize: int = 64 if sys.platform == "darwin" else 128
    hop: int = 128
    exclusive: bool = False  # WASAPI exclusive mode
    input_gain_db: float = 0.0  # software gain before analysis (calibration sets it)
    fmin: float = 70.0
    fmax: float = 2500.0
    melody_channel: int = 0  # MIDI channel 0-15 (shown to users as 1-16)
    trigger_channel: int = 9  # MIDI channel 10, the General MIDI drum channel
    chord_channel: int = 1  # MIDI channel 2
    prefer_native_rate: bool = True  # CoreAudio only: avoid unnecessary sample-rate conversion


@dataclass(frozen=True)
class EngineState:
    running: bool = False
    f0: float = 0.0
    raw_midi: float | None = None
    note: int | None = None
    cents: float = 0.0
    level_db: float = -120.0
    gate_open: bool = False
    gate_db: float = -50.0
    midi_port: str = ""
    samplerate: int = 0
    stream_latency_ms: float = 0.0  # what PortAudio reports for the input stream
    dispatch_ms: float = 0.0  # last note-on: its hop's newest sample reached Python -> MIDI sent
    cpu_analysis_pct: float = 0.0  # audio callback + analysis work, % of one core (timed, exact)
    cpu_process_pct: float = 0.0  # whole process incl. GUI, % of one core (OS counters, 5 s average)
    hop_us_avg: float = 0.0
    hop_us_max: float = 0.0
    overruns: int = 0
    xruns: int = 0  # PortAudio input overflow flags
    hostapi: str = ""
    exclusive: bool = False  # WASAPI exclusive actually in use (start() may fall back)
    notice: str = ""  # non-fatal: what start() had to change from the request
    capturing: bool = False  # MIDI Capture is recording
    capture_s: float = 0.0  # length of the take so far
    capture_notes: int = 0  # melody notes in it so far
    capture_full: bool = False  # the take hit its length/size limit and stopped recording
    error: str = ""
    # performance settings, as currently applied
    pitch_enabled: bool = True
    octave: int = 0  # -3..+3, added to every output note
    stickiness: float = 0.5  # 0 = fastest note changes, 1 = most stable
    bend_enabled: bool = True
    bend_mode: str = "intellibend"  # or "trubend"
    bend_range: int = 2  # semitones; must match the instrument's pitch-bend range
    bend_semitones: float = 0.0  # bend currently being sent, for the UI
    # Key: what is applied now (auto key may change it), and what detection suggests
    key_root: int = 0
    key_scale: str = "Chromatic"
    muted_pcs: frozenset = frozenset()
    muted_notes: frozenset = frozenset()
    auto_key: bool = True
    key_custom: tuple | None = None  # 12 bools (C..B) when key_scale == "Custom"
    key_histogram: tuple = (0.0,) * 12  # share of sung time per pitch class C..B, from key detection
    key_suggestions: tuple = ()  # tuple[KeySuggestion, ...], best first (up to 5)
    key_voiced_s: float = 0.0  # seconds of singing the detector has heard
    # Triggers
    triggers_enabled: bool = True
    trigger_channel: int = 9
    trigger_window_ms: float = 8.0  # audio after an onset used to classify (= trigger latency before driver)
    triggers: tuple = ()  # tuple[TriggerInfo, ...]
    trigger_warnings: tuple = ()  # ((trigger id a, trigger id b, confusion rate), ...)
    training_id: int | None = None  # trigger currently recording takes
    training_takes: int = 0
    last_hit: tuple | None = None  # (trigger id, velocity, sequence number) - seq changes on every hit
    trigger_hits: int = 0
    trigger_rejected: int = 0  # onsets that matched no trained trigger
    # Vowel / envelope trackers
    tracker_levels: tuple = (0.0, 0.0, 0.0, 0.0)  # smoothed 0..1 for aaa, ooo, eee, env (meters)
    tracker_configs: tuple = ()  # ((name, TrackerConfig), ...) in TRACKERS order
    formants: tuple | None = None  # (F1, F2) Hz of the last voiced frame, or None
    vowels_calibrated: tuple = ()  # names of vowels with a user calibration
    calibrating: str | None = None  # vowel being calibrated right now
    calibration_message: str = ""  # result of the last calibration, for the UI
    midi_learn: str | None = None  # tracker whose CC is being wiggled
    # Chords
    chords_enabled: bool = False
    chord_channel: int = 1
    chord_bend: bool = False
    chord_preset: str = "Triads"
    chord_overrides: tuple = ()  # ((pitch class, chord name or None), ...)
    chord_voicing: Voicing | None = None
    chord_table: tuple = ()  # ((pitch class, chord name or None), ...) for every note of the current key
    current_chord: str | None = None  # name of the chord sounding now
    current_chord_notes: tuple = ()
    # Calibration / Notes mode
    input_gain_db: float = 0.0
    fmin: float = 70.0
    fmax: float = 2500.0
    measuring: str | None = None  # "noise" | "low" | "high" while a measurement runs
    measure_progress: float = 0.0  # 0..1
    measurements: tuple = ()  # ((kind, result dict), ...) of finished measurements
    note_collecting: bool = False
    note_collect_pcs: tuple = ()  # pitch classes heard so far (>= NOTES_SHARE of the time)
    note_collect_s: float = 0.0  # seconds of singing collected
    sound_enabled: bool = False  # built-in audio


def _distinct_note_sets(ranked, n: int) -> list:
    """Best-scoring suggestion per note set, up to n. Modes share notes (D
    Mixolydian = G major = A Dorian...), and listing five spellings of one
    note set offered the user no real choice."""
    from ..dsp.scales import pitch_class_mask
    seen, out = set(), []
    for s in ranked:
        notes = tuple(pitch_class_mask(s.root, s.scale))
        if notes in seen:
            continue
        seen.add(notes)
        out.append(s)
        if len(out) >= n:
            break
    return out


def _strict_bool(v, name: str) -> bool:
    if isinstance(v, (bool, np.bool_)) or v in (0, 1):
        return bool(v)
    raise ValueError(f"{name} must be true/false, not {v!r}")


def _finite(v, name: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, not {v!r}") from None
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite")
    return f


def _validated_tracker(cfg: TrackerConfig) -> TrackerConfig:
    """Clamp and type-check a tracker config. A text in_min used to be stored and
    then killed the analysis thread at the first audio block."""
    cfg.enabled = _strict_bool(cfg.enabled, "enabled")
    cfg.invert = _strict_bool(cfg.invert, "invert")
    cfg.cc = int(_finite(cfg.cc, "cc"))
    if not 0 <= cfg.cc <= MAX_TRACKER_CC:
        raise ValueError(f"cc must be 0-{MAX_TRACKER_CC} (120-127 are channel mode messages "
                         f"such as all-notes-off)")
    cfg.channel = max(0, min(15, int(_finite(cfg.channel, "channel"))))
    cfg.in_min = _finite(cfg.in_min, "in_min")
    cfg.in_max = _finite(cfg.in_max, "in_max")
    cfg.out_min = max(0, min(127, int(_finite(cfg.out_min, "out_min"))))
    cfg.out_max = max(0, min(127, int(_finite(cfg.out_max, "out_max"))))
    cfg.smoothing_ms = max(0.0, min(5000.0, _finite(cfg.smoothing_ms, "smoothing_ms")))
    return cfg


NOTES_SHARE = 0.05  # Notes mode keeps pitch classes sung at least this share of the time
MEASURE_KINDS = ("noise", "low", "high")


def _check_range(fmin, fmax) -> tuple:
    fmin = _finite(fmin, "fmin")
    fmax = _finite(fmax, "fmax")
    if not (40.0 <= fmin <= 400.0) or not (fmax >= 2 * fmin) or fmax > 4000.0:
        raise ValueError("pitch range must have 40 <= fmin <= 400 Hz and 2*fmin <= fmax <= 4000 Hz")
    return fmin, fmax


def recommend_calibration(measurements: dict, current_gain_db: float = 0.0) -> dict:
    """Turn wizard measurements into settings.

    noise: {"floor_db", "peak_db"}            (room noise with the singer quiet)
    low / high: {"hz", "level_db", "frames"}   (lowest / highest comfortable note)
    Returns {"gate_db", "input_gain_db", "fmin", "fmax", "warnings": [...]} with
    only the values the given measurements support.

    Measured levels already include `current_gain_db` (the gain was applied in
    the callback while measuring), so the new gain is relative to it - treating
    it as absolute made a re-run of setup undo the first run's gain.
    """
    out: dict = {"warnings": []}
    gain = current_gain_db
    levels = [m["level_db"] for k, m in measurements.items() if k in ("low", "high") and m.get("frames")]
    if levels:
        # bring a normal sung level to about -24 dBFS; never cut more than 6 dB or add more than 24
        gain = max(-6.0, min(24.0, current_gain_db + (-24.0 - float(np.median(levels)))))
        out["input_gain_db"] = round(gain, 1)
        if gain >= 18.0:
            out["warnings"].append("Your voice arrives very quietly - move closer to the mic or raise its input level in your system settings.")
    if "noise" in measurements:
        floor = measurements["noise"]["floor_db"] + (gain - current_gain_db)  # floor at the NEW gain
        out["gate_db"] = round(max(-70.0, min(-30.0, floor + 10.0)), 1)
        if floor > -50.0:
            out["warnings"].append(f"The room is noisy for this mic (noise floor {floor:.0f} dBFS after gain). "
                                   "A dynamic microphone, or a quieter room, will give cleaner notes.")
    if measurements.get("low", {}).get("frames"):
        out["fmin"] = round(max(50.0, min(300.0, measurements["low"]["hz"] * 0.85)), 1)
    if measurements.get("high", {}).get("frames"):
        fmin = out.get("fmin", 50.0)
        out["fmax"] = round(max(2 * fmin, min(2500.0, measurements["high"]["hz"] * 1.3)), 1)
    return out


class Engine:
    def __init__(self, config: EngineConfig | None = None, midi: MidiOut | None = None):
        self.config = config or EngineConfig()
        self.midi = midi or MidiOut()
        self.key = KeySettings()
        self.gate_db = -50.0
        self.pitch_enabled = True
        self.octave = 0
        self.stickiness = 0.5
        self.bend = (True, "intellibend", 2)
        self.auto_key = True
        from dataclasses import replace as _r
        self.tracker_configs: dict[str, TrackerConfig] = {k: _r(v) for k, v in DEFAULT_CONFIGS.items()}
        self.vowel_model = VowelModel()
        self._expr: ExpressionProcessor | None = None
        self._cal: tuple[str, float] | None = None  # (vowel, perf_counter deadline)
        self.chord_player = ChordPlayer()  # lives across start/stop; the analyzer drives it
        self.sound = None  # built-in sound engine (voxmidi.sounds.engine.SoundEngine), created on demand
        self._trig_out: dict[int, str] = {}
        self._measure: dict | None = None  # running measurement: kind, deadline, frames
        self._measured: dict = {}
        self._collect: KeyDetector | None = None  # Notes mode
        self._capture = None  # voxmidi.capture.Capture while recording
        self.last_take = None  # voxmidi.capture.Take of the last finished recording
        self._gain = 1.0
        self.trigger_bank = TriggerBank(self.config.samplerate)
        self.triggers_enabled = True
        self._trig: TriggerProcessor | None = None
        self._hit_seq = 0
        self._keydet = KeyDetector()
        self._autokey = AutoKeyPolicy(KEY_UPDATE_S)
        self._state = EngineState()
        self._stream = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._cmds: queue.SimpleQueue = queue.SimpleQueue()
        self._analyzer: Analyzer | None = None
        self._ring: RingBuffer | None = None
        self._xruns = 0
        # Callback timing ring: sample count at block end and perf_counter() at arrival.
        # (PortAudio's WASAPI ADC timestamps were tried and are unusable - they
        # land after the MIDI send - so latency is reported as the driver's
        # input buffer plus this measured dispatch time.)
        self._t_end = np.zeros(_TIMING_SLOTS, dtype=np.int64)
        self._t_arr = np.zeros(_TIMING_SLOTS, dtype=np.float64)
        self._t_n = 0
        self._sr = self.config.samplerate
        self._refresh_chords()  # a fresh engine reports its chord table and voicing
        self._refresh_trackers()

    # -- public API (GUI thread) --------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> EngineState:
        return self._state

    def start(self) -> None:
        if self.running:
            return
        cfg = self.config
        s = sd()
        try:
            stream, api, excl, cb_ch, device = self._open_stream(cfg.device)
            fallback_note = ""
        except Exception as exc:
            # WDM-KS is fast but fussy (some drivers refuse it, or another app
            # holds the device): fall back to the same mic on WASAPI shared.
            twin_dev = self._wasapi_twin(cfg.device)
            if twin_dev is None:
                raise
            stream, api, excl, cb_ch, device = self._open_stream(twin_dev)
            fallback_note = (f"WDM-KS needs the mic to itself and could not open it ({exc}); using WASAPI "
                             f"({stream.latency * 1000:.0f} ms input buffer). Close other apps using the mic "
                             f"(FL Studio's audio input, Discord, browser tabs, another VoxMIDI) for the "
                             f"faster driver.")
        self._channel = cb_ch
        sr = int(stream.samplerate)
        self._sr = sr
        notice = fallback_note
        if not notice and api == "Windows WASAPI" and cfg.exclusive and not excl:
            notice = (f"Exclusive mode refused by this device; using shared mode "
                      f"({stream.latency * 1000:.0f} ms input buffer). Try the WDM-KS entry for lower latency.")
        elif not notice and sr != cfg.samplerate:
            if api == "Core Audio" and cfg.prefer_native_rate:
                notice = f"Core Audio is using {sr} Hz for lower input latency."
            else:
                notice = f"Device runs at {sr} Hz instead of {cfg.samplerate} Hz."
        self._finish_start(stream, sr, api, excl, notice)

    def _wasapi_twin(self, device: int | None) -> int | None:
        if device is None:
            return None
        from .devices import list_inputs, twin
        devs = list_inputs()
        me = next((d for d in devs if d.index == device), None)
        if me is None or me.hostapi != "Windows WDM-KS":
            return None
        t = twin(me, "Windows WASAPI", devs)
        return t.index if t else None

    def _open_stream(self, device: int | None):
        """Open the input stream, degrading exclusive -> shared and the sample rate.
        Returns (stream, hostapi, exclusive_used, callback_channel, device)."""
        cfg = self.config
        s = sd()
        dev_info = s.query_devices(device, "input") if device is not None else s.query_devices(kind="input")
        api = s.query_hostapis(dev_info["hostapi"])["name"]
        ch = cfg.input_channel if cfg.input_channel < dev_info["max_input_channels"] else 0

        # Try the requested mode first, then degrade: exclusive -> shared,
        # requested rate -> 48 k -> 44.1 k. Some devices refuse exclusive mode
        # outright (Windows' "allow exclusive control" is off, or another app
        # holds it); the user still gets audio, and a notice says what it cost.
        attempts = []
        rates = list(dict.fromkeys([cfg.samplerate, 48000, 44100]))
        if api == "Core Audio" and cfg.prefer_native_rate:
            native = int(dev_info.get("default_samplerate") or cfg.samplerate)
            rates = list(dict.fromkeys([native, *rates]))
        modes = ([True, False] if cfg.exclusive else [False]) if api == "Windows WASAPI" else [False]
        # PortAudio's CoreAudio "low" preset can select an unexpectedly large
        # host buffer. Request 1 ms without changing global device parameters;
        # the hardware still determines the achievable latency. Fall back to
        # the conventional preset if the explicit request is unsupported.
        latencies = (0.001, "low") if api == "Core Audio" else ("low",)
        for excl in modes:
            for latency in latencies:
                for sr in rates:
                    attempts.append((excl, sr, latency))
        stream, last_exc, used = None, None, None
        for excl, sr, latency in attempts:
            extra, channels, cb_ch = None, ch + 1, ch
            if api == "Windows WASAPI":
                extra = s.WasapiSettings(exclusive=excl, auto_convert=not excl)
            elif api == "ASIO":
                extra, channels, cb_ch = s.AsioSettings(channel_selectors=[ch]), 1, 0
            try:
                stream = s.InputStream(device=device, channels=channels, samplerate=sr,
                                       blocksize=cfg.blocksize, dtype="float32", latency=latency,
                                       extra_settings=extra, callback=self._callback)
                used = (excl, sr, cb_ch)
                break
            except Exception as exc:
                last_exc = exc
        if stream is None:
            raise last_exc
        excl, _sr, cb_ch = used
        return stream, api, excl, cb_ch, device

    def _finish_start(self, stream, sr: int, api: str, excl: bool, notice: str) -> None:
        cfg = self.config
        self._ring = RingBuffer(sr)  # one second
        self._t_n = 0
        self._xruns = 0
        self._cb_busy = 0.0
        if sr != self.trigger_bank.sr:  # re-analyse trained takes at the stream's rate
            data = self.trigger_bank.to_dict()
            self.trigger_bank.sr = sr
            self.trigger_bank.load_dict(data)
        self._trig = TriggerProcessor(self.trigger_bank, sr, gate_db=self.gate_db)
        self._trig.enabled = self.triggers_enabled
        self._expr = ExpressionProcessor(sr, cfg.hop, self.tracker_configs, self.vowel_model)
        self.chord_player.release()  # nothing from a previous run is still sounding
        self._analyzer = Analyzer(sr, cfg.hop, cfg.fmin, cfg.fmax, self.key, triggers=self._trig,
                                  expression=self._expr, chords=self.chord_player)
        self._analyzer.tracker.p.gate_db = self.gate_db
        self._refresh_triggers()
        self._refresh_trackers()
        self._refresh_chords()
        self._analyzer.set_chords(self.chord_player.enabled, self.chord_player.bend)
        self._analyzer.set_octave(self.octave)
        self._analyzer.set_stickiness(self.stickiness)
        self._analyzer.set_bend(*self.bend)
        self._analyzer.set_pitch_enabled(self.pitch_enabled)
        self._analyzer.warm_up()  # before audio flows: first numba call stalls ~1 s
        self._stream = stream
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="voxmidi-analysis", daemon=True)
        self._thread.start()
        self._stream.start()
        # Keep a MIDI-port error from before start visible; it is still true.
        keep_err = self._state.error if self._state.error.startswith("cannot open MIDI port") else ""
        self._state = replace(self._state, running=True, samplerate=sr, error=keep_err, notice=notice,
                              exclusive=bool(excl), hostapi=api,
                              stream_latency_ms=float(stream.latency) * 1000.0)

    def stop(self) -> None:
        if self.sound is not None:
            self.sound.all_off()
        if self._cal is not None:  # a calibration cannot finish without audio
            self._cal = None
            if self._expr is not None:
                self._expr.stop_capture()
            self._state = replace(self._state, calibrating=None,
                                  calibration_message="Calibration cancelled (audio stopped).")
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        if self._thread is not None:
            self._stop.set()
            self._wake.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        while True:  # commands the thread never reached: apply them now, don't leave them for the next run
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                break
            try:
                cmd()
            except Exception:
                log.exception("queued command failed")
        if self._analyzer is not None:
            self._send(self._analyzer.release())
        if self._capture is not None:  # no audio, no take: keep what was recorded
            self._finish_capture()
        self.midi.all_notes_off()
        self._measure = None  # a measurement cannot finish without audio (the thread is gone now)
        self._state = replace(self._state, running=False, note=None, f0=0.0, raw_midi=None,
                              level_db=-120.0, gate_open=False, measuring=None, measure_progress=0.0)

    def shutdown(self) -> None:
        """App exit: stop audio, release every note, close the port."""
        self.stop()
        self.midi.panic()
        self.midi.close()
        if self.sound is not None:
            self.sound.stop()

    def set_midi_port(self, name: str | None) -> None:
        """Switch MIDI output. Held notes are released on the old port first."""
        def apply():
            if self._analyzer is not None:
                self._send(self._analyzer.release())
            self.midi.close()
            try:
                self.midi = MidiOut.open(name) if name else MidiOut()
                self._state = replace(self._state, midi_port=name or "", error="")
            except Exception as exc:
                self.midi = MidiOut()
                self._state = replace(self._state, midi_port="", error=f"cannot open MIDI port {name!r}: {exc}")
        self._call(apply)

    def set_key(self, key: KeySettings) -> None:
        """A key the user picked. Turns auto key off - the user is now in charge."""
        key.allowed()  # validate here: raises ValueError in the caller, not in the analysis thread
        self.set_auto_key(False)
        self._call(lambda: self._apply_key(key))

    def set_mutes(self, muted_pcs=(), muted_notes=()) -> None:
        """Mute pitch classes (note wheel) and single notes (keyboard). Keeps the key and auto key."""
        pcs = frozenset(int(p) % 12 for p in muted_pcs)
        notes = frozenset(int(n) for n in muted_notes)
        self._call(lambda: self._apply_key(KeySettings(self.key.root, self.key.scale, self.key.custom, pcs, notes)))

    def set_auto_key(self, on: bool) -> None:
        def apply():
            self.auto_key = bool(on)
            self._autokey.reset()
            self._state = replace(self._state, auto_key=self.auto_key)
        self._call(apply)

    def reset_key_detection(self) -> None:
        """Forget what has been sung (start detecting a new song)."""
        def apply():
            self._keydet.reset()
            self._autokey.reset()
            self._state = replace(self._state, key_suggestions=(), key_voiced_s=0.0, key_histogram=(0.0,) * 12)
        self._call(apply)

    def set_pitch_enabled(self, on: bool) -> None:
        def apply():
            self.pitch_enabled = bool(on)
            if self._analyzer is not None:
                self._send(self._analyzer.set_pitch_enabled(self.pitch_enabled))
            self._state = replace(self._state, pitch_enabled=self.pitch_enabled)
        self._call(apply)

    def set_octave(self, octave: int) -> None:
        octave = max(-3, min(3, int(octave)))

        def apply():
            self.octave = octave
            if self._analyzer is not None:
                self._send(self._analyzer.set_octave(octave))
            self._state = replace(self._state, octave=octave)
        self._call(apply)

    def set_stickiness(self, value: float) -> None:
        value = max(0.0, min(1.0, float(value)))

        def apply():
            self.stickiness = value
            if self._analyzer is not None:
                self._analyzer.set_stickiness(value)
            self._state = replace(self._state, stickiness=value)
        self._call(apply)

    def set_bend(self, enabled: bool, mode: str = "intellibend", range_semitones: int = 2) -> None:
        if mode not in BEND_MODES:
            raise ValueError(f"bend mode must be one of {BEND_MODES}")
        rng = max(1, min(12, int(range_semitones)))

        def apply():
            self.bend = (bool(enabled), mode, rng)
            if self.sound is not None:
                self.sound.bend_range = rng
            if self._analyzer is not None:
                self._send(self._analyzer.set_bend(*self.bend))
            self._state = replace(self._state, bend_enabled=bool(enabled), bend_mode=mode, bend_range=rng)
        self._call(apply)

    def set_gate_db(self, db: float) -> None:
        db = max(-120.0, min(0.0, _finite(db, "gate")))
        self.gate_db = db
        def apply():
            if self._analyzer is not None:
                self._analyzer.tracker.p.gate_db = db
            if self._trig is not None:
                self._trig.set_gate_db(db)
            self._state = replace(self._state, gate_db=db)
        self._call(apply)

    def set_melody_channel(self, channel: int) -> None:
        def apply():
            if self._analyzer is not None:
                self._send(self._analyzer.release())
            self.config.melody_channel = channel
        self._call(apply)

    # -- built-in sounds ---------------------------------------------

    def set_sound_enabled(self, on: bool, device: int | None = None) -> None:
        """Built-in audio on/off (independent of MIDI). `device`: output device index
        (None = system default). Raises if the output cannot be opened."""
        try:
            if on:
                if self.sound is None or device != self.sound.device:  # incl. back to the default (None)
                    keep = self.sound_settings() if self.sound is not None else None
                    if self.sound is not None:
                        self.sound.stop()
                    self._new_sound(device, keep)
                self.sound.start()
            elif self.sound is not None:
                self.sound.stop()
        finally:  # also after a failed open: the state never claims audio that is not running
            self._state = replace(self._state, sound_enabled=bool(on) and self.sound is not None
                                  and self.sound.running)

    def _new_sound(self, device: int | None = None, settings: dict | None = None) -> None:
        """Build the built-in sound engine with the current bend range, trigger samples and
        (when moving to another output) the previous presets, volume and parts."""
        from ..sounds.engine import SoundEngine
        snd = SoundEngine(device=device)
        snd.bend_range = self.bend[2]
        if settings is not None:
            snd.set_melody_preset(settings["melody"])
            snd.set_chord_preset(settings["chords"])
            snd.volume = settings["volume"]
            snd.enabled.update(settings["parts"])
        self.sound = snd
        self._refresh_triggers()

    def set_sound_presets(self, melody: str | None = None, chords: str | None = None) -> None:
        from ..sounds.presets import PRESETS
        for name in (melody, chords):  # validate both before changing anything
            if name is not None and name not in PRESETS:
                raise ValueError(f"unknown sound preset {name!r}")
        if self.sound is None:
            self._new_sound()
        if melody is not None:
            self.sound.set_melody_preset(melody)
        if chords is not None:
            self.sound.set_chord_preset(chords)

    def set_sound_volume(self, volume: float) -> None:
        if self.sound is not None:
            self.sound.volume = max(0.0, min(1.5, _finite(volume, "volume")))

    def sound_settings(self) -> dict:
        s = self.sound
        if s is None:
            return {"melody": "Lead", "chords": "Pad", "volume": 0.7,
                    "parts": {"melody": True, "chords": True, "drums": True}}
        return {"melody": s.melody_preset, "chords": s.chord_preset, "volume": s.volume, "parts": dict(s.enabled)}

    def load_sound_settings(self, d: dict) -> None:
        from ..sounds.presets import PRESETS
        if not isinstance(d, dict):
            raise ValueError("sound settings must be a dict")
        mel, ch = d.get("melody", "Lead"), d.get("chords", "Pad")
        if mel not in PRESETS or ch not in PRESETS:
            raise ValueError("unknown sound preset")
        vol = max(0.0, min(1.5, _finite(d.get("volume", 0.7), "volume")))
        parts = d.get("parts") or {}
        if not isinstance(parts, dict):
            raise ValueError("'parts' must be a dict")
        parts = {k: _strict_bool(parts.get(k, True), k) for k in ("melody", "chords", "drums")}
        self.set_sound_presets(mel, ch)
        self.sound.volume = vol
        self.sound.enabled.update(parts)

    # -- MIDI Capture --------------------------------------------------

    def _clock(self) -> float:
        """Seconds of audio analysed so far: the time base of a take (sample-accurate)."""
        an = self._analyzer
        return an.samples_in / float(self._sr) if an is not None and self._sr else 0.0

    def start_capture(self) -> None:
        """Start recording a take of everything VoxMIDI plays (needs running audio)."""
        if not self.running:
            raise RuntimeError("press Start first - a take is recorded from live audio")
        from ..capture import Capture

        def apply():
            if self._capture is not None or self._thread is None:
                return  # already recording, or the audio stopped before this ran
            cfg = self.config
            self._capture = Capture(self._sr, self.key, cfg.melody_channel, cfg.chord_channel,
                                    cfg.trigger_channel, self.chord_player, t0=self._clock())
            self._state = replace(self._state, capturing=True, capture_s=0.0, capture_notes=0,
                                  capture_full=False)
        self._call(apply)

    def stop_capture(self):
        """Stop recording; returns the Take (also kept as `last_take`), or None if none was running."""
        if self.running:
            done = threading.Event()
            box = []

            def apply():
                box.append(self._finish_capture())
                done.set()
            self._call(apply)
            done.wait(2.0)
            return box[0] if box else self.last_take
        return self._finish_capture()

    def _finish_capture(self):
        cap = self._capture
        if cap is None:
            return None
        self._capture = None
        take = cap.finish(self._clock())
        self.last_take = take
        self._state = replace(self._state, capturing=False, capture_s=take.seconds,
                              capture_notes=len(take.notes), capture_full=take.truncated)
        return take

    # -- calibration, pitch range, Notes mode --------------------------

    def set_input_gain_db(self, db: float) -> None:
        db = max(-12.0, min(30.0, _finite(db, "input gain")))
        self.config.input_gain_db = db
        self._gain = float(10 ** (db / 20.0))  # read by the audio callback (plain float store)
        self._state = replace(self._state, input_gain_db=db)

    def set_pitch_range(self, fmin: float, fmax: float) -> None:
        """Lowest / highest pitch to track (Hz). The analysis window is sized from
        fmin, so a higher fmin also means a faster note-on."""
        fmin, fmax = _check_range(fmin, fmax)
        self.config.fmin, self.config.fmax = fmin, fmax

        def apply():
            if self._analyzer is not None:
                self._send(self._analyzer.release())  # window changes: start notes afresh
                self._analyzer.set_pitch_range(fmin, fmax)
            self._state = replace(self._state, fmin=fmin, fmax=fmax)
        self._call(apply)

    def start_measure(self, kind: str, seconds: float = 3.0) -> None:
        """Wizard step: 'noise' (stay quiet), 'low' (hold your lowest comfortable
        note), 'high' (hold your highest). Result -> state.measurements."""
        if kind not in MEASURE_KINDS:
            raise ValueError(f"measurement must be one of {MEASURE_KINDS}")
        if not self.running:
            raise RuntimeError("press Start first - measuring needs audio")
        seconds = max(1.0, min(15.0, float(seconds)))

        def apply():
            self._measure = {"kind": kind, "t0": time.perf_counter(), "seconds": seconds,
                             "levels": [], "f0": [], "voiced_levels": []}
            self._state = replace(self._state, measuring=kind, measure_progress=0.0)
        self._call(apply)

    def cancel_measure(self) -> None:
        def apply():
            self._measure = None
            self._state = replace(self._state, measuring=None, measure_progress=0.0)
        self._call(apply)

    def calibration_recommendation(self) -> dict:
        return recommend_calibration(dict(self._measured), self.config.input_gain_db)

    def clear_measurements(self) -> None:
        """Forget earlier wizard measurements (start a fresh setup run)."""
        self._measured = {}
        self._state = replace(self._state, measurements=(), measure_progress=0.0)

    def set_blocksize(self, frames: int) -> None:
        """Audio buffer size (64/128/256/512). Restarts a running engine."""
        frames = int(frames)
        if frames not in (64, 128, 256, 512):
            raise ValueError("buffer size must be 64, 128, 256 or 512")
        was = self.running
        if was:
            self.stop()
        self.config.blocksize = frames
        if was:
            self.start()

    @staticmethod
    def list_outputs() -> list:
        """(index, label) of every audio output device, WASAPI first."""
        s = sd()
        apis = s.query_hostapis()
        out = []
        for i, d in enumerate(s.query_devices()):
            if d["max_output_channels"] > 0:
                api = apis[d["hostapi"]]["name"]
                out.append((i, f"{' '.join(d['name'].split())}  [{api.replace('Windows ', '')}]", api))
        rank = {"Windows WASAPI": 0, "Windows DirectSound": 1, "MME": 2}
        out.sort(key=lambda t: (rank.get(t[2], 3), t[1].lower()))
        return [(i, label) for i, label, _ in out]

    def apply_calibration(self, rec: dict | None = None) -> dict:
        """Apply recommend_calibration() output (or the current one). Returns what was applied."""
        rec = rec if rec is not None else self.calibration_recommendation()
        # validate everything first: a bad range must not leave the gain and gate half-applied
        if "input_gain_db" in rec:
            _finite(rec["input_gain_db"], "input gain")
        if "gate_db" in rec:
            _finite(rec["gate_db"], "gate")
        if "fmin" in rec or "fmax" in rec:
            _check_range(rec.get("fmin", self.config.fmin), rec.get("fmax", self.config.fmax))
        if "input_gain_db" in rec:
            self.set_input_gain_db(rec["input_gain_db"])
        if "gate_db" in rec:
            self.set_gate_db(rec["gate_db"])
        if "fmin" in rec or "fmax" in rec:
            self.set_pitch_range(rec.get("fmin", self.config.fmin), rec.get("fmax", self.config.fmax))
        return rec

    def _measure_hop(self, info) -> None:
        m = self._measure
        m["levels"].append(info.level_db)
        if info.f0 > 0 and info.gate_open and info.aperiodicity < 0.12:
            m["f0"].append(info.f0)
            m["voiced_levels"].append(info.level_db)
        elapsed = time.perf_counter() - m["t0"]
        if elapsed >= m["seconds"]:
            kind = m["kind"]
            if kind == "noise":
                lv = np.asarray(m["levels"]) if m["levels"] else np.array([-120.0])
                res = {"floor_db": float(np.percentile(lv, 90)), "peak_db": float(lv.max())}
            else:
                f0 = np.asarray(m["f0"])
                q = 10 if kind == "low" else 90
                res = {"hz": float(np.percentile(f0, q)) if f0.size else 0.0,
                       "level_db": float(np.median(m["voiced_levels"])) if m["voiced_levels"] else -120.0,
                       "frames": int(f0.size)}
            self._measured[kind] = res
            self._measure = None
            self._state = replace(self._state, measuring=None, measure_progress=1.0,
                                  measurements=tuple(sorted(self._measured.items())))
        else:
            self._state = replace(self._state, measure_progress=elapsed / m["seconds"])

    def start_note_collect(self) -> None:
        """Notes mode: listen to the melody; stop_note_collect() locks to its notes."""
        def apply():
            self._collect = KeyDetector(None)
            self._state = replace(self._state, note_collecting=True, note_collect_pcs=(), note_collect_s=0.0)
        self._call(apply)

    def stop_note_collect(self, apply_key: bool = True) -> tuple:
        """Stop listening. With apply_key, lock a Custom scale to the notes sung at
        least NOTES_SHARE of the time (needs >= 2 notes). Returns those pitch classes."""
        det = self._collect
        self._collect = None
        pcs = ()
        if det is not None and det.voiced_seconds > 0:
            h = det.pc_histogram()
            pcs = tuple(int(p) for p in range(12) if h[p] >= NOTES_SHARE)
        self._state = replace(self._state, note_collecting=False, note_collect_pcs=pcs)
        if apply_key and len(pcs) >= 2:
            k = self.key
            self.set_key(KeySettings(pcs[0], "Custom", tuple(p in pcs for p in range(12)), k.muted_pcs, k.muted_notes))
        return pcs

    def performance_settings(self) -> dict:
        """Everything personal that is not triggers / trackers / chords (those have
        their own *_settings()), as plain data for profiles."""
        k = self.key
        b = self.bend
        return {
            "gate_db": self.gate_db, "input_gain_db": self.config.input_gain_db,
            "fmin": self.config.fmin, "fmax": self.config.fmax,
            "pitch_enabled": self.pitch_enabled, "octave": self.octave, "stickiness": self.stickiness,
            "bend": {"enabled": b[0], "mode": b[1], "range": b[2]},
            "melody_channel": self.config.melody_channel,
            "trigger_channel": self.config.trigger_channel,
            "triggers_enabled": self.triggers_enabled,
            "trigger_window_ms": self.trigger_bank.window_ms,
            "key": {"root": k.root, "scale": k.scale, "custom": list(k.custom) if k.custom is not None else None,
                    "muted_pcs": sorted(k.muted_pcs), "muted_notes": sorted(k.muted_notes)},
            "auto_key": self.auto_key,
        }

    def load_performance_settings(self, d: dict) -> None:
        """All or nothing: validated first, then applied. Missing fields keep defaults."""
        if not isinstance(d, dict):
            raise ValueError("performance settings must be a dict")
        gate = _finite(d.get("gate_db", -50.0), "gate_db")
        gain = _finite(d.get("input_gain_db", 0.0), "input_gain_db")
        fmin = _finite(d.get("fmin", 70.0), "fmin")
        fmax = _finite(d.get("fmax", 2500.0), "fmax")
        if not (40.0 <= fmin <= 400.0) or not (fmax >= 2 * fmin) or fmax > 4000.0:
            raise ValueError("invalid pitch range in settings")
        pitch = _strict_bool(d.get("pitch_enabled", True), "pitch_enabled")
        octave = int(_finite(d.get("octave", 0), "octave"))
        stick = _finite(d.get("stickiness", 0.5), "stickiness")
        bd = d.get("bend") or {}
        if not isinstance(bd, dict):
            raise ValueError("'bend' must be a dict")
        b_on = _strict_bool(bd.get("enabled", True), "bend.enabled")
        b_mode = bd.get("mode", "intellibend")
        if b_mode not in BEND_MODES:
            raise ValueError(f"bend mode must be one of {BEND_MODES}")
        b_range = int(_finite(bd.get("range", 2), "bend.range"))
        mel_ch = int(_finite(d.get("melody_channel", 0), "melody_channel"))
        trig_ch = int(_finite(d.get("trigger_channel", 9), "trigger_channel"))
        trig_on = _strict_bool(d.get("triggers_enabled", True), "triggers_enabled")
        window = _finite(d.get("trigger_window_ms", 8.0), "trigger_window_ms")
        kd = d.get("key") or {}
        if not isinstance(kd, dict):
            raise ValueError("'key' must be a dict")
        custom = kd.get("custom")
        key = KeySettings(int(_finite(kd.get("root", 0), "key.root")) % 12, str(kd.get("scale", "Chromatic")),
                          tuple(bool(v) for v in custom) if custom is not None else None,
                          frozenset(int(p) % 12 for p in kd.get("muted_pcs", ())),
                          frozenset(int(n) for n in kd.get("muted_notes", ())))
        key.allowed()  # validates scale / custom
        auto = _strict_bool(d.get("auto_key", True), "auto_key")
        # -- everything is valid: apply
        self.set_gate_db(gate)
        self.set_input_gain_db(gain)
        self.set_pitch_range(fmin, fmax)
        self.set_pitch_enabled(pitch)
        self.set_octave(octave)
        self.set_stickiness(stick)
        self.set_bend(b_on, b_mode, b_range)
        self.set_melody_channel(max(0, min(15, mel_ch)))
        self.set_trigger_channel(trig_ch)
        self.set_triggers_enabled(trig_on)
        self.set_trigger_window_ms(window)
        self.set_key(key)  # turns auto key off ...
        if auto:
            self.set_auto_key(True)  # ... so restore it afterwards

    # -- chords -------------------------------------------------------

    def set_chords_enabled(self, on: bool) -> None:
        def apply():
            if self._analyzer is not None:
                self._send(self._analyzer.set_chords(bool(on), self.chord_player.bend))
            else:
                self._send(self.chord_player.release() if not on else [])
                self.chord_player.enabled = bool(on)
            self._refresh_chords()
        self._call(apply)

    def set_chord_bend(self, on: bool) -> None:
        def apply():
            if self._analyzer is not None:
                self._send(self._analyzer.set_chords(self.chord_player.enabled, bool(on)))
            else:
                self.chord_player.bend = bool(on)
            self._refresh_chords()
        self._call(apply)

    def set_chord_channel(self, channel: int) -> None:
        channel = max(0, min(15, int(channel)))

        def apply():
            self._send(self.chord_player.release())  # offs on the old channel
            self.config.chord_channel = channel
            self._refresh_chords()
        self._call(apply)

    def set_chord_preset(self, name: str) -> None:
        if name not in CHORD_PRESETS:
            raise ValueError(f"preset must be one of {CHORD_PRESETS}")

        def apply():
            self.chord_player.map.preset = name
            self._refresh_chords()
        self._call(apply)

    def set_chord_override(self, pc: int, chord) -> None:
        """Map one sung pitch class to a chord (Chord, chord name like 'Am7' or 'C/E',
        or None for 'no chord on this note')."""
        pc = int(pc) % 12
        if isinstance(chord, str):
            chord = parse_chord(chord)  # ValueError in the caller for bad names
        if chord is not None and not isinstance(chord, Chord):
            raise ValueError("chord must be a Chord, a chord name, or None")

        def apply():
            self.chord_player.map.overrides[pc] = chord
            self._refresh_chords()
        self._call(apply)

    def clear_chord_override(self, pc: int | None = None) -> None:
        """Back to the preset for one pitch class, or for all (pc=None)."""
        def apply():
            if pc is None:
                self.chord_player.map.overrides.clear()
            else:
                self.chord_player.map.overrides.pop(int(pc) % 12, None)
            self._refresh_chords()
        self._call(apply)

    def set_chord_voicing(self, **fields) -> None:
        """follow, shift (-2..2), inversion (0..3), spread ('close'|'open'|'wide'), bass."""
        from dataclasses import fields as dc_fields, replace as _r
        allowed = {f.name for f in dc_fields(Voicing)}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unknown voicing setting(s) {sorted(bad)}")
        v = _r(self.chord_player.voicing, **fields)
        v.follow = _strict_bool(v.follow, "follow")
        v.bass = _strict_bool(v.bass, "bass")
        v.shift = max(-2, min(2, int(_finite(v.shift, "shift"))))
        v.inversion = max(0, min(3, int(_finite(v.inversion, "inversion"))))
        if v.spread not in ("close", "open", "wide"):
            raise ValueError("spread must be 'close', 'open' or 'wide'")

        def apply():
            self.chord_player.voicing = v
            self._refresh_chords()
        self._call(apply)

    def suggest_chords_for_melody(self) -> dict:
        """'Suggest chords for my melody': {pitch class: Chord} for the current key,
        from what auto key detection has heard sung. Does not apply anything."""
        k = self.key
        hist = list(self._state.key_histogram)
        if not any(hist):
            return {}
        return suggest_for_melody(hist, k.root, k.scale, k.custom)

    def apply_chord_suggestion(self, mapping: dict) -> None:
        """Make a suggestion (or any {pc: Chord}) the custom overrides."""
        if not isinstance(mapping, dict):
            raise ValueError("a chord suggestion must be a dict {pitch class: chord}")
        clean = {}
        for pc, c in mapping.items():  # validate everything before applying anything
            if isinstance(c, str):
                c = parse_chord(c)
            elif c is not None and not isinstance(c, Chord):
                raise ValueError(f"chord for {pc!r} must be a Chord, a chord name or None, not {c!r}")
            clean[int(_finite(pc, "pitch class")) % 12] = c

        def apply():
            self.chord_player.map.overrides.update(clean)
            self._refresh_chords()
        self._call(apply)

    def chord_settings(self) -> dict:
        from dataclasses import asdict
        cp = self.chord_player
        return {"enabled": cp.enabled, "bend": cp.bend, "channel": self.config.chord_channel,
                "map": cp.map.to_dict(), "voicing": asdict(cp.voicing)}

    def load_chord_settings(self, d: dict) -> None:
        """All or nothing."""
        if not isinstance(d, dict):
            raise ValueError("chord settings must be a dict")
        md = d.get("map") or {}
        if not isinstance(md, dict):
            raise ValueError("'map' must be a dict")
        if "preset" in md and md["preset"] not in CHORD_PRESETS:
            raise ValueError(f"unknown chord preset {md['preset']!r}")
        new_map = ChordMap.from_dict(md)
        vd = d.get("voicing") or {}
        if not isinstance(vd, dict):
            raise ValueError("'voicing' must be a dict")
        enabled = _strict_bool(d.get("enabled", False), "enabled")
        bend = _strict_bool(d.get("bend", False), "bend")
        channel = max(0, min(15, int(_finite(d.get("channel", 1), "channel"))))
        # A missing voicing means the default one, not "keep whatever was there"
        # (a profile without voicing used to inherit the previous profile's).
        from dataclasses import asdict
        full = asdict(Voicing(shift=-1))
        full.update(vd)
        self.set_chord_voicing(**full)  # validates (raises before anything else)

        def apply():
            self.chord_player.map = new_map
            self._refresh_chords()
        self._call(apply)
        self.set_chord_channel(channel)
        self.set_chord_bend(bend)
        self.set_chords_enabled(enabled)

    def _refresh_chords(self) -> None:
        cp = self.chord_player
        k = self.key
        try:
            table = tuple((pc, c.name() if c else None) for pc, c in cp.map.table(k.root, k.scale, k.custom))
        except Exception:  # never let a display table break the engine
            log.exception("chord table failed")
            table = ()
        self._state = replace(
            self._state, chords_enabled=cp.enabled, chord_channel=self.config.chord_channel,
            chord_bend=cp.bend, chord_preset=cp.map.preset,
            chord_overrides=tuple(sorted((pc, c.name() if c else None) for pc, c in cp.map.overrides.items())),
            chord_voicing=cp.voicing, chord_table=table,
            current_chord=cp.current.name() if cp.current else None, current_chord_notes=tuple(cp.held))

    # -- vowel / envelope trackers ----------------------------------

    def set_tracker(self, name: str, **fields) -> None:
        """Change one tracker's settings: enabled, cc, channel, in_min, in_max,
        out_min, out_max, smoothing_ms, invert."""
        if name not in TRACKERS:
            raise ValueError(f"tracker must be one of {TRACKERS}")
        from dataclasses import fields as dc_fields, replace as _r
        allowed = {f.name for f in dc_fields(TrackerConfig)}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unknown tracker setting(s) {sorted(bad)}")
        cfg = _validated_tracker(_r(self.tracker_configs[name], **fields))
        self.tracker_configs[name] = cfg

        def apply():
            if self._expr is not None:
                self._expr.set_config(name, cfg)
            self._refresh_trackers()
        self._call(apply)

    def tracker_settings(self) -> dict:
        """All tracker settings + vowel calibration, as plain data (for saving)."""
        from dataclasses import asdict
        return {"trackers": {k: asdict(v) for k, v in self.tracker_configs.items()},
                "vowels": self.vowel_model.to_dict()}

    def load_tracker_settings(self, d: dict) -> None:
        """All or nothing: everything is validated before anything is applied."""
        from dataclasses import replace as _r
        if not isinstance(d, dict):
            raise ValueError("tracker settings must be a dict")
        trackers = d.get("trackers") or {}
        if not isinstance(trackers, dict):
            raise ValueError("'trackers' must be a dict")
        new = {}
        for k, v in trackers.items():
            if k in TRACKERS:
                if not isinstance(v, dict):
                    raise ValueError(f"settings for {k!r} must be a dict")
                fields = {f: v[f] for f in v if f in TrackerConfig.__dataclass_fields__}
                new[k] = _validated_tracker(_r(self.tracker_configs[k], **fields))
        model = None
        if d.get("vowels"):
            model = VowelModel()
            model.centroids = dict(self.vowel_model.centroids)
            model.load_dict(d["vowels"])
            for c in model.centroids.values():
                if not all(map(np.isfinite, (c.b1, c.b2, c.spread))):
                    raise ValueError("vowel calibration contains non-finite values")
        for k, cfg in new.items():
            self.set_tracker(k, **{f: getattr(cfg, f) for f in TrackerConfig.__dataclass_fields__})
        if model is not None:
            self.vowel_model.centroids = model.centroids
        self._call(self._refresh_trackers)

    def calibrate_vowel(self, vowel: str, seconds: float = 2.0) -> None:
        """Start listening: sing the vowel steadily for `seconds` while the engine runs.
        The result appears in state.calibration_message / vowels_calibrated."""
        if vowel not in VOWELS:
            raise ValueError(f"vowel must be one of {VOWELS}")
        if not self.running:
            raise RuntimeError("press Start first - calibration needs audio")

        def apply():
            self._expr.start_capture()
            self._cal = (vowel, time.perf_counter() + seconds)
            self._state = replace(self._state, calibrating=vowel,
                                  calibration_message=f"Sing '{vowel}' steadily...")
        self._call(apply)

    def reset_vowel(self, vowel: str) -> None:
        """Back to the default (average adult) centroid for this vowel."""
        if vowel not in VOWELS:
            raise ValueError(f"vowel must be one of {VOWELS}")
        default = VowelModel().centroids[vowel]
        self.vowel_model.centroids[vowel] = default
        self._call(self._refresh_trackers)

    def midi_learn(self, name: str, seconds: float = 1.2) -> None:
        """Wiggle this tracker's CC 0 -> 127 -> 0 so the DAW's MIDI learn picks
        up exactly this controller; the tracker's own output pauses meanwhile."""
        if name not in TRACKERS:
            raise ValueError(f"tracker must be one of {TRACKERS}")
        cfg = self.tracker_configs[name]
        seconds = min(10.0, max(0.1, float(seconds)))
        hold = seconds * 1000.0 + 500.0
        if self._expr is not None:
            self._expr.mappers[name].hold_ms = hold  # plain float store; read by the analysis thread
        self._state = replace(self._state, midi_learn=name)

        def sweep():
            steps = list(range(0, 128, 8)) + [127] + list(range(120, -1, -8)) + [0]
            dt = seconds / len(steps)
            try:
                for v in steps:
                    self.midi.control_change(cfg.channel, cfg.cc, v)
                    time.sleep(dt)
            except Exception as exc:  # e.g. loopMIDI port gone mid-sweep
                log.exception("MIDI learn sweep failed")
                self._state = replace(self._state, error=f"MIDI learn failed: {exc}")
            finally:
                self._state = replace(self._state, midi_learn=None)
        threading.Thread(target=sweep, name="voxmidi-midi-learn", daemon=True).start()

    def _refresh_trackers(self) -> None:
        cal = tuple(v for v, c in self.vowel_model.centroids.items() if c.calibrated)
        self._state = replace(self._state, tracker_configs=tuple((k, self.tracker_configs[k]) for k in TRACKERS),
                              vowels_calibrated=cal)

    def _finish_calibration(self) -> None:
        vowel, _ = self._cal
        self._cal = None
        samples = self._expr.stop_capture()
        try:
            c = self.vowel_model.calibrate(vowel, samples)
            from ..expression.formants import bark  # noqa: F401  (Bark values shown below)
            msg = f"'{vowel}' calibrated from {len(samples)} frames."
        except ValueError as exc:
            msg = f"'{vowel}' not calibrated: {exc}"
        self._state = replace(self._state, calibrating=None, calibration_message=msg)
        self._refresh_trackers()

    # -- triggers ---------------------------------------------------
    # The bank is lock-protected, so edits apply directly from the UI thread.

    def add_trigger(self, name: str | None = None, note: int | None = None) -> int | None:
        tid = self.trigger_bank.add(name, note)
        self._refresh_triggers()
        return tid

    def remove_trigger(self, tid: int) -> None:
        self.trigger_bank.remove(tid)
        self._refresh_triggers()

    def clear_trigger(self, tid: int) -> None:
        self.trigger_bank.clear(tid)
        self._refresh_triggers()

    def set_trigger(self, tid: int, name: str | None = None, note: int | None = None,
                    velocity_mode: str | None = None, output: str | None = None, sample=...) -> None:
        """output: 'midi' | 'sound' (built-in kit only) | 'both'; sample: kit sound name or None."""
        self.trigger_bank.update(tid, name, note, velocity_mode, output, sample)
        self._refresh_triggers()

    def start_training(self, tid: int) -> None:
        """Record up to 12 fresh takes for this trigger (replaces its old ones)."""
        self.trigger_bank.start_training(tid)
        self._refresh_triggers()

    def stop_training(self) -> None:
        self.trigger_bank.stop_training()
        self._refresh_triggers()

    def set_trigger_window_ms(self, ms: float) -> None:
        self.trigger_bank.set_window_ms(ms)
        self._refresh_triggers()

    def set_triggers_enabled(self, on: bool) -> None:
        def apply():
            self.triggers_enabled = bool(on)
            if self._trig is not None:
                self._trig.enabled = self.triggers_enabled
                if not on:
                    self._send(self._trig.release())
            self._state = replace(self._state, triggers_enabled=self.triggers_enabled)
        self._call(apply)

    def set_trigger_channel(self, channel: int) -> None:
        channel = max(0, min(15, int(channel)))

        def apply():
            if self._trig is not None:
                self._send(self._trig.release())
            self.config.trigger_channel = channel
            self._state = replace(self._state, trigger_channel=channel)
        self._call(apply)

    @staticmethod
    def default_trigger_path() -> str:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "VoxMIDI", "triggers.json")

    def save_triggers(self, path: str | None = None) -> str:
        path = path or self.default_trigger_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        self.trigger_bank.save(tmp)
        os.replace(tmp, path)  # never leave a half-written file
        return path

    def load_triggers(self, path: str | None = None) -> bool:
        path = path or self.default_trigger_path()
        if not os.path.exists(path):
            return False
        self.trigger_bank.load(path)
        self._refresh_triggers()
        return True

    def _refresh_triggers(self) -> None:
        b = self.trigger_bank
        with b.lock:
            # which built-in sound each trigger note plays, and which notes skip MIDI
            self._trig_out = {t.note: t.output for t in b.triggers}
            if self.sound is not None:
                self.sound.trigger_samples = {t.note: t.sample for t in b.triggers if t.sample}
            infos = b.infos()
            tid = b.training_id
            t = b.get(tid) if tid is not None else None
            self._state = replace(self._state, triggers=infos, trigger_warnings=tuple(b.warnings),
                                  training_id=tid, training_takes=len(t.clips) if t else 0,
                                  trigger_window_ms=b.window_ms)

    def panic(self) -> None:
        def apply():
            if self._analyzer is not None:
                self._analyzer.release()  # forget it; panic below silences everything
            self.midi.panic()
            if self.sound is not None:
                self.sound.panic()  # built-in audio cut too (tails and drums included)
            self._state = replace(self._state, current_chord=None, current_chord_notes=())  # readout too
        self._call(apply)

    # -- internals -----------------------------------------------------------

    def _call(self, fn) -> None:
        """Run fn on the analysis thread (between hops), or right away when stopped."""
        if self.running:
            self._cmds.put(fn)
            self._wake.set()
        else:
            fn()

    def _apply_key(self, key: KeySettings) -> None:
        """Analysis-thread side of every key change (user, mutes, auto key)."""
        self.key = key
        if self._analyzer is not None:
            self._send(self._analyzer.set_key(key))
        else:
            self.chord_player.set_key(key.root, key.scale, key.custom)
        self._state = replace(self._state, key_root=key.root, key_scale=key.scale,
                              key_custom=tuple(bool(v) for v in key.custom) if key.custom is not None else None,
                              muted_pcs=key.muted_pcs, muted_notes=key.muted_notes)
        self._refresh_chords()  # the chord table depends on the key

    def _update_key_detection(self) -> None:
        """Every KEY_UPDATE_S: refresh suggestions and, in auto mode, let the policy decide."""
        ranked = self._keydet.suggestions(200)  # every candidate, best first
        sugg = tuple(ranked[:60])  # the policy compares raw rivals, modes included (and smaller close sets)
        shown = tuple(_distinct_note_sets(ranked, 5))  # the user sees real alternatives
        self._state = replace(self._state, key_suggestions=shown, key_voiced_s=self._keydet.voiced_seconds,
                              key_histogram=tuple(float(v) for v in self._keydet.pc_histogram()))
        if not self.auto_key:
            return
        current = None if self.key.scale == "Chromatic" else (self.key.root, self.key.scale)
        new = self._autokey.update(sugg, self._keydet.voiced_seconds, current, self._state.key_histogram)
        if new is not None:
            k = self.key
            self._apply_key(KeySettings(new[0], new[1], None, k.muted_pcs, k.muted_notes))

    def _send(self, events) -> bool:
        cap = self._capture
        if cap is not None and events:
            cap.record(self._clock(), events)
        if self.sound is not None and events and self._state.sound_enabled:
            try:
                # built-in audio follows the same events; a trigger set to MIDI only stays silent
                self.sound.handle_events([e for e in events if not (
                    e[0] == TRIG_ON and self._trig_out.get(e[1], "midi") == "midi")])
            except Exception:
                log.exception("built-in sound failed")
        ch = self.config.melody_channel
        tch = self.config.trigger_channel
        chord_changed = False
        for kind, a, b in events:
            if kind == NOTE_ON:
                self.midi.note_on(ch, a, b)
            elif kind == BEND:
                self.midi.pitch_bend(ch, a)
            elif kind == TRIG_ON:
                if self._trig_out.get(a, "midi") != "sound":
                    self.midi.note_on(tch, a, b)
                if self._trig is not None and self._trig.last_hit is not None:
                    self._hit_seq += 1
                    tid, vel, _ = self._trig.last_hit
                    self._state = replace(self._state, last_hit=(tid, vel, self._hit_seq),
                                          trigger_hits=self._trig.hits)
            elif kind == TRIG_OFF:
                self.midi.note_off(tch, a)
            elif kind == CC_EVENT:
                self.midi.control_change(a // 128, a % 128, b)
            elif kind == CHORD_ON:
                self.midi.note_on(self.config.chord_channel, a, b)
                chord_changed = True
            elif kind == CHORD_OFF:
                self.midi.note_off(self.config.chord_channel, a)
                chord_changed = True
            elif kind == CHORD_BEND:
                self.midi.pitch_bend(self.config.chord_channel, a)
            elif kind in (TAKE, TRAIN_DONE):
                self._refresh_triggers()
            else:
                self.midi.note_off(ch, a)
        if chord_changed:
            cp = self.chord_player
            self._state = replace(self._state, current_chord=cp.current.name() if cp.current else None,
                                  current_chord_notes=tuple(cp.held))
        return True

    def _callback(self, indata, frames, time_info, status) -> None:
        t0 = time.perf_counter()
        if status.input_overflow:
            self._xruns += 1
        x = indata[:, self._channel]
        if self._gain != 1.0:
            x = x * self._gain
        self._ring.write(x)
        slot = self._t_n % _TIMING_SLOTS
        self._t_end[slot] = self._ring.write_count
        self._t_arr[slot] = t0
        self._t_n += 1
        self._wake.set()
        self._cb_busy += time.perf_counter() - t0

    def _arrival_of(self, sample_index: int) -> float | None:
        """perf_counter() at which the block holding `sample_index` reached the callback."""
        n = self._t_n
        for k in range(min(n, _TIMING_SLOTS)):
            slot = (n - 1 - k) % _TIMING_SLOTS
            end = self._t_end[slot]
            if k + 1 < min(n, _TIMING_SLOTS):
                prev_end = self._t_end[(n - 2 - k) % _TIMING_SLOTS]
            else:
                prev_end = end - self.config.blocksize
            if prev_end <= sample_index < end:
                return self._t_arr[slot]
        return None

    def _run(self) -> None:
        an, ring = self._analyzer, self._ring
        hop = an.hop
        buf = np.zeros(hop, dtype=np.float32)
        sr = an.sr
        # CPU: Windows thread/process clocks tick in 15.6 ms steps, far coarser
        # than our work per wake-up, so the engine's own share is timed directly.
        t_wall0 = t_proc_wall0 = time.perf_counter()
        t_proc0 = time.process_time()
        busy = 0.0
        cpu_proc = 0.0
        hop_sum = hop_max = 0.0
        hops = 0
        dispatch_ms = 0.0
        hop_s = hop / sr
        t_key = time.perf_counter()
        confident_ap = an.tracker.p.confident_ap
        try:
            while not self._stop.is_set():
                self._wake.wait(0.05)
                self._wake.clear()
                t_busy = time.perf_counter()
                while True:
                    try:
                        cmd = self._cmds.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        cmd()
                    except Exception as exc:  # a bad setting must not stop the audio
                        log.exception("engine command failed")
                        self._state = replace(self._state, error=f"setting rejected: {exc}")
                while True:
                    if not ring.read(hop, buf):
                        break
                    t0 = time.perf_counter()
                    events = an.process(buf)
                    if events:
                        self._send(events)
                        if any(e[0] == NOTE_ON for e in events):
                            arr = self._arrival_of(ring.read_count - 1)
                            if arr is not None:
                                dispatch_ms = (time.perf_counter() - arr) * 1000.0
                    dt = (time.perf_counter() - t0) * 1e6
                    hop_sum += dt
                    hop_max = max(hop_max, dt)
                    hops += 1
                    info = an.info
                    if info.f0 > 0.0 and info.gate_open and info.aperiodicity < confident_ap:
                        self._keydet.add(hz_to_midi(info.f0), hop_s)
                    if self._measure is not None:
                        self._measure_hop(info)
                    cap = self._capture
                    if cap is not None:
                        cap.on_hop(info.raw_midi if info.gate_open and info.aperiodicity < confident_ap
                                   else None)
                        if cap.full:  # hit the length/size limit: the take ends here, by itself
                            self._finish_capture()
                        else:
                            self._state = replace(self._state, capture_s=max(0.0, self._clock() - cap.t0),
                                                  capture_notes=len(cap._notes))
                    coll = self._collect  # stop_note_collect() may clear it from the GUI thread
                    if coll is not None and info.f0 > 0.0 and info.gate_open \
                            and info.aperiodicity < confident_ap:
                        coll.add(hz_to_midi(info.f0), hop_s)
                    if self._expr is not None:
                        lv = self._expr.levels()
                        self._state = replace(self._state, tracker_levels=tuple(lv[k] for k in TRACKERS),
                                              formants=self._expr.f1f2)
                    self._state = replace(self._state, f0=info.f0, raw_midi=info.raw_midi, note=info.note,
                                          cents=info.cents, level_db=info.level_db, gate_open=info.gate_open,
                                          dispatch_ms=dispatch_ms, bend_semitones=info.bend_semitones)
                wall = time.perf_counter()
                if self._cal is not None and wall >= self._cal[1]:
                    self._finish_calibration()
                coll = self._collect
                if coll is not None and wall - t_key >= KEY_UPDATE_S:
                    h = coll.pc_histogram()
                    self._state = replace(self._state, note_collect_s=coll.voiced_seconds,
                                          note_collect_pcs=tuple(p for p in range(12) if h[p] >= NOTES_SHARE))
                if wall - t_key >= KEY_UPDATE_S:
                    t_key = wall
                    self._update_key_detection()
                    wall = time.perf_counter()
                busy += wall - t_busy
                if wall - t_proc_wall0 >= 5.0:
                    proc = time.process_time()
                    cpu_proc = 100.0 * (proc - t_proc0) / (wall - t_proc_wall0)
                    t_proc_wall0, t_proc0 = wall, proc
                if wall - t_wall0 >= 1.0:
                    cb, self._cb_busy = self._cb_busy, 0.0
                    span = wall - t_wall0
                    self._state = replace(
                        self._state,
                        cpu_analysis_pct=100.0 * (busy + cb) / span,
                        cpu_process_pct=cpu_proc,
                        hop_us_avg=hop_sum / hops if hops else 0.0, hop_us_max=hop_max,
                        overruns=ring.overruns, xruns=self._xruns,
                        trigger_rejected=self._trig.rejected if self._trig else 0)
                    t_wall0 = wall
                    busy = 0.0
                    hop_sum = hop_max = 0.0
                    hops = 0
        except Exception as exc:  # never die silently with notes held
            log.exception("analysis thread crashed")
            self._send(an.release())
            self.midi.all_notes_off()
            self._state = replace(self._state, error=f"analysis crashed: {exc!r}")
