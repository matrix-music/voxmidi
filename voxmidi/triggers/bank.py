"""The trained triggers: definitions, takes, model. Thread-safe.

The UI edits triggers whether or not audio is running, and the analysis
thread reads the model at every onset, so all access goes through one lock
(uncontended in practice: onsets are rare and edits are clicks).

Takes keep their raw audio clip (onset - PRE_SAMPLES .. + CLIP_MS) as well as
their features, so changing the classification window or the feature set can
re-analyse old takes instead of asking the user to record again.
"""

from __future__ import annotations

import base64
import json
import threading
from dataclasses import dataclass, field

import numpy as np

from .classifier import TriggerModel
from .features import FEATURE_VERSION, extract

MAX_TRIGGERS = 8
MAX_TAKES = 12
DEFAULT_NOTES = (36, 38, 42, 46, 49, 51, 39, 45)  # kick, snare, closed hat, open hat, crash, ride, clap, low tom
PRE_SAMPLES = 32
CLIP_MS = 25.0  # stored per take; the classification window may be any length up to this
VELOCITY_MODES = ("dynamic", "fixed")
OUTPUTS = ("midi", "sound", "both")  # MIDI note, built-in sample, or both
SCHEMA = 1


@dataclass
class Trigger:
    id: int
    name: str
    note: int
    velocity_mode: str = "dynamic"
    output: str = "midi"
    sample: str | None = None  # built-in kit sound; None = the GM default for the note
    clips: list = field(default_factory=list)  # float32 arrays
    peaks_db: list = field(default_factory=list)
    feats: list = field(default_factory=list)  # cached features, parallel to clips


@dataclass(frozen=True)
class TriggerInfo:
    """Immutable view for the UI."""
    id: int
    name: str
    note: int
    velocity_mode: str
    takes: int
    output: str = "midi"
    sample: str | None = None


class TriggerBank:
    def __init__(self, sample_rate: int = 48000, window_ms: float = 8.0, reject_factor: float = 3.0):
        self.lock = threading.RLock()
        self.sr = sample_rate
        self.window_ms = window_ms
        self.triggers: list[Trigger] = []
        self.model = TriggerModel(reject_factor=reject_factor)
        self.warnings: list[tuple[int, int, float]] = []
        self.training_id: int | None = None
        self._feat_window = None  # window_ms the cached features were computed with
        self.version = 0  # bumps on every change, so the UI knows to refresh

    # -- queries -------------------------------------------------------------

    def infos(self) -> tuple[TriggerInfo, ...]:
        with self.lock:
            return tuple(TriggerInfo(t.id, t.name, t.note, t.velocity_mode, len(t.clips), t.output, t.sample)
                         for t in self.triggers)

    def get(self, tid: int) -> Trigger | None:
        with self.lock:
            return next((t for t in self.triggers if t.id == tid), None)

    @property
    def window_samples(self) -> int:
        return int(round(self.window_ms * self.sr / 1000.0))

    @property
    def clip_samples(self) -> int:
        return PRE_SAMPLES + int(round(CLIP_MS * self.sr / 1000.0))

    # -- edits ---------------------------------------------------------------

    def add(self, name: str | None = None, note: int | None = None) -> int | None:
        """New trigger with the next default note (36, 38, 42, 46...). None when full."""
        with self.lock:
            if len(self.triggers) >= MAX_TRIGGERS:
                return None
            tid = max((t.id for t in self.triggers), default=0) + 1
            used = {t.note for t in self.triggers}
            if note is None:
                note = next((n for n in DEFAULT_NOTES if n not in used), DEFAULT_NOTES[0])
            self.triggers.append(Trigger(tid, name or f"Trigger {tid}", int(note)))
            self._changed()
            return tid

    def remove(self, tid: int) -> None:
        with self.lock:
            self.triggers = [t for t in self.triggers if t.id != tid]
            if self.training_id == tid:
                self.training_id = None
            self._refit()

    def clear(self, tid: int) -> None:
        with self.lock:
            t = self.get(tid)
            if t:
                t.clips.clear()
                t.peaks_db.clear()
                t.feats.clear()
                self._refit()

    def update(self, tid: int, name: str | None = None, note: int | None = None,
               velocity_mode: str | None = None, output: str | None = None, sample=...) -> None:
        with self.lock:
            t = self.get(tid)
            if t is None:
                return
            if name is not None:
                t.name = str(name)[:40]
            if note is not None:
                t.note = max(0, min(127, int(note)))
            if velocity_mode is not None:
                if velocity_mode not in VELOCITY_MODES:
                    raise ValueError(f"velocity_mode must be one of {VELOCITY_MODES}")
                t.velocity_mode = velocity_mode
            if output is not None:
                if output not in OUTPUTS:
                    raise ValueError(f"output must be one of {OUTPUTS}")
                t.output = output
            if sample is not ...:
                if sample is not None:
                    from ..sounds.kit import KIT_SOUNDS
                    if sample not in KIT_SOUNDS:
                        raise ValueError(f"unknown kit sound {sample!r}")
                t.sample = sample
            self._changed()

    def set_window_ms(self, ms: float) -> None:
        with self.lock:
            self.window_ms = max(3.0, min(CLIP_MS, float(ms)))
            self._refit()

    def start_training(self, tid: int) -> None:
        """Record a fresh set of takes for this trigger (replaces the old ones)."""
        with self.lock:
            t = self.get(tid)
            if t is None:
                return
            t.clips.clear()
            t.peaks_db.clear()
            t.feats.clear()
            self.training_id = tid
            self._refit()

    def stop_training(self) -> None:
        with self.lock:
            self.training_id = None
            self._changed()

    def add_take(self, clip: np.ndarray, peak_db: float) -> tuple[int, int, bool] | None:
        """Called by the processor during training. Returns (trigger id, takes, finished)."""
        with self.lock:
            t = self.get(self.training_id) if self.training_id is not None else None
            if t is None:
                return None
            t.clips.append(np.asarray(clip, dtype=np.float32).copy())
            t.peaks_db.append(float(peak_db))
            t.feats.append(self.features_of(t.clips[-1]))  # only the new take is analysed
            done = len(t.clips) >= MAX_TAKES
            if done:
                self.training_id = None
            self._refit()
            return t.id, len(t.clips), done

    # -- model ---------------------------------------------------------------

    def features_of(self, clip: np.ndarray) -> np.ndarray:
        return extract(clip[: PRE_SAMPLES + self.window_samples], self.sr)

    def _refit(self) -> None:
        """Rebuild the model. Features are cached per take and only recomputed
        when the window changes (or after a load): recomputing all 96 takes
        cost ~19 ms on the analysis thread for every new take."""
        if self._feat_window != self.window_ms:
            for t in self.triggers:
                t.feats = [self.features_of(c) for c in t.clips]
            self._feat_window = self.window_ms
        feats = {}
        for t in self.triggers:
            if len(t.feats) != len(t.clips):
                t.feats = [self.features_of(c) for c in t.clips]
            feats[t.id] = list(t.feats)
        self.model.fit(feats)
        _, warn = self.model.confusion()
        self.warnings = warn
        self._changed()

    def _changed(self) -> None:
        self.version += 1

    def classify(self, clip: np.ndarray):
        """(trigger or None, relative distance). Training takes are never classified.
        The returned Trigger is live data: read it under `self.lock`."""
        with self.lock:
            if not self.model.ready:
                return None, float("inf")
            tid, _, rel = self.model.predict(self.features_of(clip))
            return (self.get(tid) if tid is not None else None), rel

    # -- persistence ---------------------------------------------------------

    def to_dict(self) -> dict:
        with self.lock:
            return {
                "schema": SCHEMA, "feature_version": FEATURE_VERSION, "sample_rate": self.sr,
                "window_ms": self.window_ms,
                "triggers": [{
                    "id": t.id, "name": t.name, "note": t.note, "velocity_mode": t.velocity_mode,
                    "output": t.output, "sample": t.sample,
                    "peaks_db": t.peaks_db,
                    "clips": [base64.b64encode(c.astype(np.float16).tobytes()).decode("ascii") for c in t.clips],
                } for t in self.triggers],
            }

    def load_dict(self, d: dict) -> None:
        with self.lock:
            if d.get("schema") != SCHEMA:
                raise ValueError(f"unknown trigger file schema {d.get('schema')!r}")
            # Parse and validate everything before touching any state: a bad
            # file must leave the bank exactly as it was.
            sr = int(d.get("sample_rate", self.sr))
            window = max(3.0, min(CLIP_MS, float(d.get("window_ms", self.window_ms))))
            out = []
            for td in d.get("triggers", [])[:MAX_TRIGGERS]:
                clips = [np.frombuffer(base64.b64decode(c, validate=True), dtype=np.float16).astype(np.float32)
                         for c in td.get("clips", [])][:MAX_TAKES]
                if sr != self.sr:
                    clips = [_resample(c, sr, self.sr) for c in clips]
                vm = td.get("velocity_mode", "dynamic")
                outp = td.get("output", "midi")
                smp = td.get("sample")
                if smp is not None:
                    from ..sounds.kit import KIT_SOUNDS
                    if smp not in KIT_SOUNDS:
                        smp = None  # unknown kit sound: use the GM default for the note
                out.append(Trigger(int(td["id"]), str(td["name"]), max(0, min(127, int(td["note"]))),
                                   vm if vm in VELOCITY_MODES else "dynamic",
                                   outp if outp in OUTPUTS else "midi",
                                   smp if isinstance(smp, str) else None, clips,
                                   [float(p) for p in td.get("peaks_db", [])][:len(clips)]))
            self.window_ms = window
            self.triggers = out
            self.training_id = None
            self._feat_window = None  # features are always recomputed from the clips
            self._refit()

    def save(self, path: str) -> None:
        data = self.to_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            self.load_dict(json.load(f))


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resampling. Linear interpolation dulled hi-hats enough that a
    44.1 kHz bank rejected 6 of 20 at 48 kHz."""
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(x.astype(np.float64), int(sr_to) // g, int(sr_from) // g).astype(np.float32)
