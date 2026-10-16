"""Hop-by-hop analysis: samples in, MIDI note events out.

This is everything between the audio callback and the MIDI port, with no
threads or devices, so tests can drive it with synthetic audio and count
samples to measure algorithmic latency exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..dsp.bend import BendProcessor, intellibend_dead_zone
from ..dsp.scales import note_mask, pitch_class_mask
from ..dsp.tracker import NOTE_OFF, NOTE_ON, NoteTracker, TrackerParams
from ..dsp.yin import PitchDetector, rms
from ..chords.player import ChordPlayer
from ..dsp.tracker import BEND
from ..expression.trackers import ExpressionProcessor
from ..triggers.processor import TriggerProcessor

LEVEL_WINDOW_S = 0.010  # RMS window for the gate / level meter
SILENCE_DB = -120.0


@dataclass
class KeySettings:
    root: int = 0
    scale: str = "Chromatic"
    custom: tuple[bool, ...] | None = None
    muted_pcs: frozenset[int] = field(default_factory=frozenset)
    muted_notes: frozenset[int] = field(default_factory=frozenset)

    def allowed(self) -> np.ndarray:
        return note_mask(pitch_class_mask(self.root, self.scale, self.custom),
                         self.muted_pcs, self.muted_notes)


@dataclass
class FrameInfo:
    """What the last hop saw; the engine republishes this to the UI."""
    f0: float = 0.0
    raw_midi: float | None = None
    note: int | None = None
    cents: float = 0.0  # raw pitch minus the sounding note, in cents
    level_db: float = SILENCE_DB
    gate_open: bool = False
    aperiodicity: float = 1.0
    bend_semitones: float = 0.0


class Analyzer:
    def __init__(self, sample_rate: int, hop: int = 128, fmin: float = 70.0, fmax: float = 2500.0,
                 key: KeySettings | None = None, params: TrackerParams | None = None,
                 w_periods: float = 1.5, triggers: TriggerProcessor | None = None,
                 expression: ExpressionProcessor | None = None, chords: ChordPlayer | None = None):
        # w_periods 1.5: YIN integrates 1.5 periods per lag. On a real voice that
        # halves frame-to-frame pitch jitter vs 1 period (p90 22.6 -> 15.7 cents).
        self.sr = sample_rate
        self.hop = hop
        self.detector = PitchDetector(sample_rate, fmin, fmax, w_periods=w_periods)
        self.key = key or KeySettings()
        params = params or TrackerParams()
        params.hop_ms = 1000.0 * hop / sample_rate  # tracker rules are in ms
        self.tracker = NoteTracker(self.key.allowed(), params)
        self.bend = BendProcessor(params.hop_ms)
        self.octave = 0
        self.stickiness = 0.5
        self.pitch_enabled = True
        self.triggers = triggers  # percussive triggers share this hop loop
        self.expression = expression  # vowel / envelope CC trackers
        self.chords = chords  # chord per sung note on its own channel
        self.melody_bend = True  # bend on the melody channel (chords have their own switch)
        if chords is not None:
            chords.set_key(self.key.root, self.key.scale, self.key.custom)
        self.level_n = max(hop, int(LEVEL_WINDOW_S * sample_rate))
        self._need = max(self.detector.history_len, self.level_n)
        self._buf = np.zeros(self._need + 8 * 4096, dtype=np.float32)
        self._pos = self._need  # end of valid data; starts after a zero-filled history
        self.samples_in = 0  # total samples consumed, for latency bookkeeping
        self.info = FrameInfo()

    def warm_up(self) -> None:
        """Run every numba kernel once. The first call loads compiled code from
        disk and stalls ~0.5-1 s; doing it inside the live loop overflows the
        ring buffer and drops the first notes."""
        n = self._need
        t = np.arange(n, dtype=np.float32) / self.sr
        x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        rms(x, self.level_n)
        self.detector.detect(x)

    # -- settings (call from the analysis thread, or offline) ----------------

    def set_key(self, key: KeySettings) -> list[tuple]:
        self.key = key
        if self.chords is not None:
            self.chords.set_key(key.root, key.scale, key.custom)
        return self._output(self._recentre_if_silent(self.tracker.set_allowed(key.allowed())))

    @property
    def tracking(self) -> bool:
        """The note tracker runs when melody OR chords are wanted (chords follow
        the tracked melody even when the melody itself is not sent)."""
        return self.pitch_enabled or (self.chords is not None and self.chords.enabled)

    def _output(self, events: list[tuple]) -> list[tuple]:
        """Melody events -> chord events + the melody events that are switched on."""
        chord_ev = self.chords.process(events) if self.chords is not None else []
        if not self.pitch_enabled:
            events = [e for e in events if e[0] not in (NOTE_ON, NOTE_OFF, BEND)]
        elif not self.melody_bend:
            events = [e for e in events if e[0] != BEND]
        return events + chord_ev

    def set_chords(self, enabled: bool, bend: bool | None = None) -> list[tuple]:
        """Chords on/off and chord bend on/off. Returns events to keep MIDI consistent."""
        if self.chords is None:
            return []
        ev = []
        if not enabled and self.chords.enabled:
            ev += self.chords.release()
        if bend is not None:
            if not bend and self.chords.bend and self.chords._bent:
                ev.append(("chord_bend", 0, 0))
                self.chords._bent = False
            self.chords.bend = bool(bend)
        was_tracking = self.tracking
        self.chords.enabled = bool(enabled)
        self.bend.enabled = self.melody_bend or self.chords.bend
        if was_tracking and not self.tracking:
            ev += self.tracker.release() + self.bend.reset()
        return ev

    def _recentre_if_silent(self, events: list[tuple]) -> list[tuple]:
        """A note ended and nothing replaced it: put the wheel back to centre,
        or the synth's release tail (and the next thing played on the channel)
        is left detuned."""
        if self.tracker.active is None and any(e[0] == NOTE_OFF for e in events):
            events = events + self.bend.reset()
        return events

    def set_pitch_range(self, fmin: float, fmax: float) -> None:
        self.detector.set_range(fmin, fmax)
        self._need = max(self.detector.history_len, self.level_n)
        # process() reads the last _need samples before _pos: a lower fmin (longer window) on a
        # running analyzer must never leave _pos < _need, or the window is empty and numba reads
        # before the buffer (an access violation in the analysis thread).
        if self._buf.shape[0] < self._need + 4096 or self._pos < self._need:
            buf = np.zeros(max(self._buf.shape[0], self._need + 8 * 4096), dtype=np.float32)
            keep = min(self._pos, self._need)
            buf[self._need - keep:self._need] = self._buf[self._pos - keep:self._pos]
            self._buf, self._pos = buf, self._need

    def set_octave(self, octave: int) -> list[tuple]:
        """Shift every output note by whole octaves. Releases the held note so
        nothing is left sounding an octave away."""
        events = self.release() if octave != self.octave else []
        self.octave = int(octave)
        return events

    def set_stickiness(self, s: float) -> None:
        self.stickiness = min(1.0, max(0.0, float(s)))
        self.tracker.p.apply_stickiness(self.stickiness)
        self.bend.dead_zone = intellibend_dead_zone(self.stickiness)

    def set_bend(self, enabled: bool, mode: str, range_semitones: int) -> list[tuple]:
        """Melody bend on/off, mode and range (the range is shared with chord bend)."""
        was = self.melody_bend
        self.melody_bend = bool(enabled)
        chord_bend = self.chords is not None and self.chords.bend
        self.bend.configure(self.melody_bend or chord_bend, mode, range_semitones)
        if not self.melody_bend and was:
            # Melody channel back to centre. Sent directly: _output() drops melody
            # BEND events once melody bend is off, and that swallowed this reset.
            if chord_bend:
                return [(BEND, 0, 0)]  # chords keep bending
            return self.bend.reset()
        return []

    def set_pitch_enabled(self, on: bool) -> list[tuple]:
        """Melody output on/off. With chords on, tracking continues (chords only)."""
        ev = [] if on else self.release()
        self.pitch_enabled = bool(on)
        return ev

    def release(self) -> list[tuple]:
        ev = self.tracker.release() + self.bend.reset()
        if self.chords is not None:
            ev += self.chords.release()
        if self.triggers is not None:
            ev += self.triggers.release()
        return ev

    # -- processing ----------------------------------------------------------

    def process(self, samples: np.ndarray) -> list[tuple]:
        """Feed exactly one hop of mono float32 samples; returns note events."""
        n = samples.shape[0]
        if self._pos + n > self._buf.shape[0]:
            keep = self._need
            self._buf[:keep] = self._buf[self._pos - keep:self._pos]
            self._pos = keep
        self._buf[self._pos:self._pos + n] = samples
        self._pos += n
        self.samples_in += n

        x = self._buf[self._pos - self._need:self._pos]
        level = rms(x, self.level_n)
        level_db = 20.0 * math.log10(level) if level > 1e-6 else SILENCE_DB

        tr = self.tracker
        # Skip YIN entirely while the gate is shut: this is what keeps idle CPU near zero.
        gate_thresh = tr.p.gate_db - (tr.p.gate_hysteresis_db if tr.gate_open else 0.0)
        if level_db > gate_thresh:
            res = self.detector.detect(x)
            f0, ap = res.f0, res.aperiodicity
        else:
            f0, ap = 0.0, 1.0

        if self.tracking:
            events = tr.process(f0, level_db, ap, 12.0 * self.octave)
        else:
            events = []
            tr.raw_midi = None
            tr.update_gate(level_db)  # vowel trackers still need to know if someone is singing
        new_note = any(e[0] == NOTE_ON for e in events)
        # Bend only follows pitch the tracker would trust; a decaying tail or a
        # click gives garbage pitch that would otherwise swing the bend to full range.
        trusted = tr.raw_midi if (tr.raw_midi is not None and ap < tr.p.confident_ap) else None
        bend = self.bend.process(trusted, tr.active, new_note)
        if bend:
            # The new note's bend goes out before its note-on (after the old note-off).
            at = next((k for k, e in enumerate(events) if e[0] == NOTE_ON), len(events))
            events[at:at] = bend
        events = self._output(self._recentre_if_silent(events))
        if self.triggers is not None:
            events += self.triggers.process(samples)
        if self.expression is not None:
            voiced = tr.gate_open and f0 > 0.0 and ap < tr.p.confident_ap
            events += self.expression.process(samples, voiced, level_db)
        info = self.info
        info.f0, info.aperiodicity = f0, ap
        info.raw_midi = tr.raw_midi
        info.note = tr.active
        info.cents = (tr.raw_midi - tr.active) * 100.0 if (tr.active is not None and tr.raw_midi is not None) else 0.0
        info.level_db = level_db
        info.gate_open = tr.gate_open
        info.bend_semitones = self.bend.semitones if (self.bend.enabled and tr.active is not None) else 0.0
        return events
