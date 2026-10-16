"""Real-time trigger path: onset -> wait for the window -> train or fire.

Runs on the analysis thread, hop by hop, next to the pitch tracker. For each
onset it waits until `window_ms` of audio after it has arrived (that wait IS
the trigger's algorithmic latency), then either stores a training take or
classifies and emits a note-on, with the matching note-off scheduled
`note_ms` later.

Events (3-tuples, like the pitch events):
  ("trig_on", note, velocity)    ("trig_off", note, 0)
  ("take", trigger_id, n_takes)  ("train_done", trigger_id, n_takes)
"""

from __future__ import annotations

import numpy as np

from .bank import PRE_SAMPLES, TriggerBank
from .onset import OnsetDetector, level_db

TRIG_ON = "trig_on"
TRIG_OFF = "trig_off"
TAKE = "take"
TRAIN_DONE = "train_done"
MIN_TAKE_DB = -45.0  # quieter "takes" are noise, not the sound being trained


class TriggerProcessor:
    def __init__(self, bank: TriggerBank, sample_rate: int, note_ms: float = 60.0,
                 gate_db: float = -50.0):
        self.bank = bank
        self.sr = sample_rate
        self.enabled = True
        self.onsets = OnsetDetector(sample_rate, gate_db=gate_db)
        self.note_len = int(note_ms * sample_rate / 1000)
        cap = bank.clip_samples + 4096
        self._ring = np.zeros(cap, dtype=np.float32)
        self._cap = cap
        self._end = 0  # absolute index one past the newest sample
        self._pending: list[int] = []
        self._offs: list[tuple[int, int]] = []  # (due sample, note)
        self.last_hit: tuple[int, int, int] | None = None  # (trigger id, velocity, onset sample)
        self.hits = 0
        self.rejected = 0

    def set_gate_db(self, db: float) -> None:
        self.onsets.gate_db = db

    def _write(self, x: np.ndarray) -> None:
        n = x.shape[0]
        s = self._end % self._cap
        first = min(n, self._cap - s)
        self._ring[s:s + first] = x[:first]
        if first < n:
            self._ring[:n - first] = x[first:]
        self._end += n

    def _read(self, start: int, n: int) -> np.ndarray:
        idx = (np.arange(start, start + n) % self._cap)
        return self._ring[idx]

    def release(self) -> list[tuple]:
        """Send every pending note-off now (stop, panic, disable)."""
        ev = [(TRIG_OFF, note, 0) for _, note in self._offs]
        self._offs.clear()
        self._pending.clear()
        return ev

    def velocity(self, trig, peak_db: float) -> int:
        if trig.velocity_mode == "fixed":
            return 127
        peaks = list(trig.peaks_db)
        if len(peaks) >= 2:
            lo, hi = min(peaks) - 6.0, max(peaks) + 3.0
        else:
            lo, hi = -50.0, -6.0
        t = (peak_db - lo) / max(hi - lo, 1.0)
        return int(min(127, max(1, round(1 + t * 126))))

    def process(self, x: np.ndarray) -> list[tuple]:
        start = self._end
        self._write(x)
        events: list[tuple] = []
        training = self.bank.training_id is not None
        if self.enabled or training:
            self._pending += self.onsets.process(x, start)
        else:
            self.onsets.process(x, start)  # keep its state current
        win = PRE_SAMPLES + self.bank.window_samples
        clip_n = self.bank.clip_samples
        keep = []
        for o in self._pending:
            need = clip_n if training else win
            if o - PRE_SAMPLES + need > self._end:
                keep.append(o)
                continue
            if o - PRE_SAMPLES < self._end - self._cap:
                continue  # fell out of the ring (cannot happen at normal hop sizes)
            clip = self._read(o - PRE_SAMPLES, need)
            peak = level_db(clip)
            if training:
                if peak < MIN_TAKE_DB:
                    continue
                r = self.bank.add_take(clip, peak)
                if r is not None:
                    tid, n, done = r
                    events.append((TAKE, tid, n))
                    if done:
                        events.append((TRAIN_DONE, tid, n))
                        training = False
                continue
            trig, _rel = self.bank.classify(clip)
            if trig is None:
                self.rejected += 1
                continue
            with self.bank.lock:  # bank.clear() may empty peaks_db from the UI thread
                vel = self.velocity(trig, peak)
                note, tid = trig.note, trig.id
            events.append((TRIG_ON, note, vel))
            # a re-hit of the same note replaces its pending note-off, or the
            # first hit's off would cut the second one short
            self._offs = [(t, n) for t, n in self._offs if n != note]
            self._offs.append((self._end + self.note_len, note))
            self.last_hit = (tid, vel, o)
            self.hits += 1
        self._pending = keep
        if self._offs:
            due = [n for t, n in self._offs if t <= self._end]
            if due:
                self._offs = [(t, n) for t, n in self._offs if t > self._end]
                events += [(TRIG_OFF, n, 0) for n in due]
        return events
