"""MIDI Capture: record a performance and export it as a .mid file.

The Engine feeds every event it sends (melody notes and bends, chords, triggers,
expression CCs) into a `Capture`, timestamped on the audio sample clock, and the
raw sung pitch of every hop while a melody note sounds. From that a take can be
written as a type-1 MIDI file with one track per part, either exactly as played
("original key") or with the melody re-snapped to another key: the key detector's
suggestion for the take, or any key the user picks.

Re-snapping works from what was *sung*: every melody note keeps the median raw
pitch of its hops and is snapped again to the new key (the live octave shift is
kept). Chords are regenerated for the new key with the live chord settings, so
they follow the moved melody. Pitch-bend values are kept as they are: they are
the expression around the note, and re-adding the sung offset would undo the
re-snap.
"""

from __future__ import annotations

import copy
import math
import threading
from dataclasses import dataclass, field

import mido
import numpy as np

from .audio.analyzer import KeySettings
from .chords.player import CHORD_BEND, CHORD_OFF, CHORD_ON, ChordPlayer
from .dsp.keydetect import KeyDetector, KeySuggestion
from .dsp.tracker import BEND, NOTE_OFF, NOTE_ON
from .expression.trackers import CC_EVENT
from .triggers.processor import TRIG_OFF, TRIG_ON

PPQ = 480
MAX_SECONDS = 60 * 60          # one hour: then the take stops itself
MAX_EVENTS = 2_000_000         # and never more events than this (memory guard)
TRIGGER_NOTE_S = 0.1           # a trigger hit without its own note-off lasts this long in the file

ORIGINAL = "original"
SUGGESTED = "suggested"


@dataclass
class CapturedNote:
    start: float           # seconds from the start of the take
    end: float
    note: int              # the MIDI note that was sent
    velocity: int
    raw: float | None      # median sung pitch as the tracker saw it (fractional MIDI), None if unknown


@dataclass
class Take:
    """A finished recording: plain data, safe to keep and export from the GUI thread."""
    events: list = field(default_factory=list)   # (t, kind, a, b) as sent
    notes: list = field(default_factory=list)    # CapturedNote, melody only
    seconds: float = 0.0
    key: KeySettings = field(default_factory=KeySettings)
    melody_channel: int = 0
    chord_channel: int = 1
    trigger_channel: int = 9
    chord_player: ChordPlayer | None = None      # a copy of the live chord settings (None: chords were off)
    truncated: bool = False                      # hit MAX_SECONDS / MAX_EVENTS

    # -- key ------------------------------------------------------------------------------------

    def suggest_key(self) -> KeySuggestion | None:
        """The key detector's best guess for the whole take (duration-weighted sung pitch)."""
        det = KeyDetector(half_life_s=None)
        for n in self.notes:
            pitch = n.raw if n.raw is not None else float(n.note)
            dur = max(0.0, n.end - n.start)
            if dur > 0:
                det.add(pitch, dur)
        best = det.suggestions(1)
        return best[0] if best else None

    def resnap(self, key: KeySettings) -> list[CapturedNote]:
        """The melody notes snapped to `key` from their sung pitch (the octave shift kept)."""
        allowed = key.allowed()
        out = []
        for n in self.notes:
            if n.raw is None:
                base, shift = float(n.note), 0
            else:
                # the tracker's raw pitch already includes the live octave shift (shift 0); a raw pitch
                # recorded before a shift would show up as whole octaves between note and raw
                base = n.raw
                shift = 12 * int(round((n.note - n.raw) / 12.0))
            snapped = _snap(base, allowed)
            new = n.note if snapped is None else max(0, min(127, snapped + shift))
            out.append(CapturedNote(n.start, n.end, new, n.velocity, n.raw))
        return out

    # -- export ---------------------------------------------------------------------------------

    def to_midifile(self, key=ORIGINAL, tempo_bpm: float = 120.0) -> mido.MidiFile:
        """Type-1 MIDI file: a tempo track, then Melody / Chords / Triggers / Expression (empty
        parts are left out). `key`: ORIGINAL (as played), SUGGESTED, or a KeySettings."""
        tempo_bpm = float(tempo_bpm)
        if not math.isfinite(tempo_bpm) or not 20.0 <= tempo_bpm <= 400.0:
            raise ValueError("tempo must be 20..400 BPM")
        target = self._target_key(key)
        tick = PPQ * tempo_bpm / 60.0                         # ticks per second

        def ticks(t: float) -> int:
            return max(0, int(round(t * tick)))

        mel_ch, ch_ch, tr_ch = self.melody_channel, self.chord_channel, self.trigger_channel
        end_tick = ticks(self.seconds)
        events = sorted(self.events, key=lambda e: e[0])          # stable: same-time order kept
        melody, chords, triggers = _Notes(mel_ch), _Notes(ch_ch), _Notes(tr_ch)
        extra_mel, extra_ch, expr = [], [], []
        hits: dict[int, list] = {}
        for t, kind, a, b in events:
            if kind == BEND:
                extra_mel.append((ticks(t), 2, mido.Message("pitchwheel", channel=mel_ch, pitch=_bend(a))))
            elif kind == CHORD_BEND and target is None:
                extra_ch.append((ticks(t), 2, mido.Message("pitchwheel", channel=ch_ch, pitch=_bend(a))))
            elif kind == CHORD_ON and target is None:
                chords.on(ticks(t), a, b)
            elif kind == CHORD_OFF and target is None:
                chords.off(ticks(t), a)
            elif kind == TRIG_ON:
                hits.setdefault(int(a), []).append((t, b))
            elif kind == CC_EVENT:
                expr.append((ticks(t), 2, mido.Message("control_change", channel=(a // 128) & 15,
                                                       control=a % 128, value=max(0, min(127, int(b))))))
        chords.close_all(end_tick)                                # still sounding when the take ended
        for note, seq in hits.items():
            for i, (t, vel) in enumerate(seq):
                end = t + TRIGGER_NOTE_S
                if i + 1 < len(seq):
                    end = min(end, seq[i + 1][0])                 # a fast re-hit cuts the previous one
                triggers.on(ticks(t), note, vel)
                triggers.off(ticks(end), note)
        notes = self.notes if target is None else self.resnap(target)
        for n in notes:
            melody.on(ticks(n.start), n.note, n.velocity)
            melody.off(ticks(n.end), n.note)
        melody.close_all(end_tick)
        if target is not None and self.chord_player is not None:
            chords = self._regenerate_chords(notes, target, ticks, end_tick)

        mid = mido.MidiFile(type=1, ticks_per_beat=PPQ)
        meta = mido.MidiTrack()
        meta.append(mido.MetaMessage("track_name", name="VoxMIDI capture", time=0))
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))
        meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        meta.append(mido.MetaMessage("end_of_track", time=end_tick))   # the take's full length, silence too
        mid.tracks.append(meta)
        for name, items in (("Melody", melody.items + extra_mel), ("Chords", chords.items + extra_ch),
                            ("Triggers", triggers.items), ("Expression", expr)):
            if items:
                mid.tracks.append(_track(name, items))
        return mid

    def save(self, path, key=ORIGINAL, tempo_bpm: float = 120.0) -> None:
        self.to_midifile(key, tempo_bpm).save(str(path))

    def _target_key(self, key) -> KeySettings | None:
        if key == ORIGINAL or key is None:
            return None
        if key == SUGGESTED:
            s = self.suggest_key()
            return None if s is None else KeySettings(s.root, s.scale)
        if isinstance(key, KeySettings):
            key.allowed()  # validates (raises on a bad scale)
            return key
        raise ValueError("key must be 'original', 'suggested' or a KeySettings")

    def _regenerate_chords(self, notes, key: KeySettings, ticks, end_tick: int) -> "_Notes":
        cp = copy.deepcopy(self.chord_player)
        cp.release()
        cp.enabled = True
        cp.bend = False
        cp.set_key(key.root, key.scale, key.custom)
        seq = sorted([(n.start, 1, (NOTE_ON, n.note, n.velocity)) for n in notes]
                     + [(n.end, 0, (NOTE_OFF, n.note, 0)) for n in notes],
                     key=lambda x: (x[0], x[1]))
        out = _Notes(self.chord_channel)
        for t, _, ev in seq:
            for kind, a, b in cp.process([ev]):
                if kind == CHORD_ON:
                    out.on(ticks(t), a, b)
                elif kind == CHORD_OFF:
                    out.off(ticks(t), a)
        out.close_all(end_tick)
        return out


class Capture:
    """Live recorder, fed by the Engine on its analysis thread. `finish()` returns the Take."""

    def __init__(self, sample_rate: int, key: KeySettings, melody_channel: int = 0, chord_channel: int = 1,
                 trigger_channel: int = 9, chord_player: ChordPlayer | None = None, t0: float = 0.0):
        self.sr = int(sample_rate)
        self.t0 = float(t0)
        self.key = key
        self.channels = (int(melody_channel), int(chord_channel), int(trigger_channel))
        self.chord_player = copy.deepcopy(chord_player) if chord_player is not None and chord_player.enabled \
            else None
        self.events: list = []
        self._open: dict[int, tuple] = {}     # sounding melody note -> (start, velocity, raw pitches)
        self._notes: list[CapturedNote] = []
        self._raw: list | None = None         # raw pitches of the note sounding now
        self._open_trig: dict[int, float] = {}
        self.last_t = 0.0
        self.truncated = False
        self._limit_t: float | None = None    # where a truncated take ends
        self.lock = threading.Lock()

    @property
    def full(self) -> bool:
        return self.truncated

    def record(self, t: float, events) -> None:
        """Events as the Engine sends them; t = seconds on the sample clock."""
        if self.truncated:
            return
        t = max(0.0, t - self.t0)
        with self.lock:
            if t > MAX_SECONDS or len(self.events) >= MAX_EVENTS:
                self.truncated = True
                self._limit_t = min(t, float(MAX_SECONDS))
                return
            self.last_t = max(self.last_t, t)
            for kind, a, b in events:
                if kind == NOTE_ON:
                    if a in self._open:                       # a repeated note-on closes the old one
                        self._close(a, t)
                    self._raw = []
                    self._open[a] = (t, int(b), self._raw)
                elif kind == NOTE_OFF:
                    self._close(a, t)
                elif kind in (BEND, CHORD_ON, CHORD_OFF, CHORD_BEND, TRIG_ON, CC_EVENT):
                    self.events.append((t, kind, a, b))
                elif kind == TRIG_OFF:
                    pass                                      # trigger lengths are fixed in the file

    def on_hop(self, raw_midi) -> None:
        """The raw sung pitch of one analysis hop (None/NaN when unvoiced)."""
        raw = self._raw
        if raw is not None and raw_midi is not None:
            try:
                v = float(raw_midi)
            except (TypeError, ValueError):
                return
            if math.isfinite(v) and len(raw) < 100_000:
                raw.append(v)

    def _close(self, note: int, t: float) -> None:
        item = self._open.pop(note, None)
        if item is None:
            return
        start, vel, raw = item
        med = float(np.median(raw)) if raw else None
        self._notes.append(CapturedNote(start, max(t, start), note, vel, med))
        if raw is self._raw:
            self._raw = None

    def finish(self, t: float | None = None) -> Take:
        with self.lock:
            end = self.last_t if t is None else max(self.last_t, t - self.t0)
            if self._limit_t is not None:
                end = min(end, max(self._limit_t, self.last_t))
            for note in list(self._open):
                self._close(note, end)
            self._raw = None
            notes = sorted(self._notes, key=lambda n: n.start)
            return Take(events=list(self.events), notes=notes, seconds=end, key=self.key,
                        melody_channel=self.channels[0], chord_channel=self.channels[1],
                        trigger_channel=self.channels[2], chord_player=self.chord_player,
                        truncated=self.truncated)


# ---------------------------------------------------------------------------------------- helpers

def _snap(midi: float, allowed: np.ndarray) -> int | None:
    from .dsp.scales import snap
    return snap(midi, allowed)


def _bend(value) -> int:
    return max(-8192, min(8191, int(value)))


def _note_msg(tick: int, channel: int, on: bool, note: int, vel: int):
    note = max(0, min(127, int(note)))
    if on:
        msg = mido.Message("note_on", channel=channel, note=note, velocity=max(1, min(127, int(vel))))
        return (tick, 3, msg)
    return (tick, 1, mido.Message("note_off", channel=channel, note=note, velocity=0))


class _Notes:
    """Note messages for one channel, always well formed: every note-on gets its note-off, an
    off never precedes its on (at least one tick of length), a repeated note closes the one
    still sounding first, and offs without an on (a take started mid-note) are dropped."""

    def __init__(self, channel: int):
        self.channel = channel
        self.items: list = []
        self._open: dict[int, int] = {}            # note -> tick of its note-on

    def on(self, tick: int, note: int, vel: int) -> None:
        note = max(0, min(127, int(note)))
        if note in self._open:
            if self._open[note] == tick:
                return                             # the same note twice at one tick: one note
            self.off(tick, note)
        self.items.append(_note_msg(tick, self.channel, True, note, vel))
        self._open[note] = tick

    def off(self, tick: int, note: int) -> None:
        note = max(0, min(127, int(note)))
        on_tick = self._open.pop(note, None)
        if on_tick is None:
            return
        self.items.append(_note_msg(max(tick, on_tick + 1), self.channel, False, note, 0))

    def close_all(self, tick: int) -> None:
        for note in list(self._open):
            self.off(tick, note)


def _track(name: str, items: list) -> mido.MidiTrack:
    """(absolute tick, order, message) -> a track with delta times. At the same tick: note-offs
    first, then bends/CCs, then note-ons (a repeated note never cuts itself off)."""
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name=name, time=0))
    last = 0
    for tick, _, msg in sorted(items, key=lambda x: (x[0], x[1])):
        tr.append(msg.copy(time=tick - last))
        last = tick
    return tr
