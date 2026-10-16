"""Vowel (aaa / ooo / eee) and envelope trackers -> MIDI CC.

Vowels: F1/F2 (formants.py) on the Bark scale; each vowel has a centroid and
a spread. Level of a vowel = exp(-0.5 * (distance / spread)^2), so a sound
right on the centroid gives 1, one spread away 0.61, two spreads away 0.14.
Levels are independent (not normalised), so an in-between vowel lights two
meters partly. Without voicing the vowel levels fall to 0.

Defaults are average adult formants (male/female midpoint); calibration
replaces a vowel's centroid and spread with the median and spread of what the
user actually sang, because vowel formants differ a lot between people.

Envelope: RMS of the newest ENV_WINDOW_MS (dBFS), mapped from its input range
to 0..1. 25 ms, not the analyzer's 10 ms gate RMS: 10 ms covers only ~1.3 cycles
of a 130 Hz voice, so it ripples with the waveform and a held note kept
sending ~50 CC/s even with hysteresis.

Every tracker then goes through the same CC mapping: input range -> 0..1,
optional invert, output CC range, one-pole smoothing, and a send only when
the integer CC value changes (at most every MIN_GAP_MS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .formants import FormantTracker, bark

VOWELS = ("aaa", "ooo", "eee")
TRACKERS = VOWELS + ("env",)
CC_EVENT = "cc"
UPDATE_MS = 20.0  # formant estimate rate (50 Hz)
MIN_GAP_MS = 5.0
ENV_WINDOW_MS = 25.0
HYSTERESIS = 0.75  # CC steps the continuous value must move past the last sent value
MAX_TRACKER_CC = 119  # 120-127 are channel mode messages (120 = all sound off, 123 = all notes off)
MIN_SPREAD_BARK = 0.6

# Midpoint of average adult male/female formants (Hillenbrand et al. 1995), Hz.
DEFAULT_FORMANTS = {"aaa": (790.0, 1155.0), "ooo": (335.0, 910.0), "eee": (290.0, 2540.0)}
DEFAULT_SPREAD_BARK = 1.4


@dataclass
class TrackerConfig:
    # Off until the user turns a tracker on: CC 11 / 74 / 1 streaming from the
    # first second would quietly change volume, filters and vibrato in the DAW.
    enabled: bool = False
    cc: int = 1
    channel: int = 0  # 0-15
    in_min: float = 0.0  # vowel: level 0..1; env: dBFS
    in_max: float = 1.0
    out_min: int = 0
    out_max: int = 127
    smoothing_ms: float = 30.0
    invert: bool = False


DEFAULT_CONFIGS = {
    "aaa": TrackerConfig(cc=74, in_min=0.2, in_max=0.9),  # 74: brightness / filter cutoff
    "ooo": TrackerConfig(cc=71, in_min=0.2, in_max=0.9),  # 71: resonance
    "eee": TrackerConfig(cc=1, in_min=0.2, in_max=0.9),  # 1: mod wheel
    "env": TrackerConfig(cc=11, in_min=-55.0, in_max=-15.0, smoothing_ms=15.0),  # 11: expression
}


@dataclass
class VowelCentroid:
    b1: float  # F1 in Bark
    b2: float  # F2 in Bark
    spread: float = DEFAULT_SPREAD_BARK
    calibrated: bool = False


@dataclass
class VowelModel:
    centroids: dict = field(default_factory=lambda: {
        v: VowelCentroid(bark(f1), bark(f2)) for v, (f1, f2) in DEFAULT_FORMANTS.items()})

    def levels(self, f1: float, f2: float) -> dict[str, float]:
        b1, b2 = bark(f1), bark(f2)
        out = {}
        for v, c in self.centroids.items():
            d = math.hypot(b1 - c.b1, b2 - c.b2)
            out[v] = math.exp(-0.5 * (d / c.spread) ** 2)
        return out

    def calibrate(self, vowel: str, samples: list[tuple[float, float]]) -> VowelCentroid:
        """Replace a vowel's centroid with what the user sang. Needs >= 10 frames."""
        if vowel not in self.centroids:
            raise ValueError(f"unknown vowel {vowel!r}")
        if len(samples) < 10:
            raise ValueError(f"only {len(samples)} usable frames - sing the vowel louder or longer")
        b = np.array([(bark(f1), bark(f2)) for f1, f2 in samples])
        med = np.median(b, axis=0)
        d = np.hypot(b[:, 0] - med[0], b[:, 1] - med[1])
        spread = max(MIN_SPREAD_BARK, 1.5 * float(np.median(d)) * 1.4826)
        c = VowelCentroid(float(med[0]), float(med[1]), spread, True)
        self.centroids[vowel] = c
        return c

    def to_dict(self) -> dict:
        return {v: [c.b1, c.b2, c.spread, c.calibrated] for v, c in self.centroids.items()}

    def load_dict(self, d: dict) -> None:
        new = {}
        for v in VOWELS:
            if v in d:
                b1, b2, sp, cal = d[v]
                new[v] = VowelCentroid(float(b1), float(b2), max(MIN_SPREAD_BARK, float(sp)), bool(cal))
            else:
                new[v] = self.centroids[v]
        self.centroids = new


class CCMapper:
    """One tracker's raw value -> smoothed CC value, sent only on change."""

    def __init__(self, config: TrackerConfig, hop_ms: float):
        self.config = config
        self.hop_ms = hop_ms
        self.value = 0.0  # smoothed 0..1 (after invert)
        self.cc_value = None  # last CC value sent
        self._since = 0.0
        self.hold_ms = 0.0  # MIDI learn: output paused while the helper wiggles this CC

    def normalised(self, raw: float) -> float:
        c = self.config
        span = c.in_max - c.in_min
        t = 0.0 if span == 0 else (raw - c.in_min) / span
        t = min(1.0, max(0.0, t))
        return 1.0 - t if c.invert else t

    def resend(self) -> None:
        """Send the current value at the next update (new CC/channel, end of learn)."""
        self.cc_value = None

    def update(self, raw: float, dt_ms: float) -> int | None:
        """Feed a raw tracker value; returns a CC value to send, or None.

        Hysteresis: a steady input whose value sits on a rounding boundary
        (a 10 ms RMS of a periodic voice ripples slightly) flipped 104/105 on
        every other hop - the envelope sent ~124 CC/s on a held note. A new
        value is now only sent once the continuous value is HYSTERESIS steps
        away from the last one sent."""
        c = self.config
        target = self.normalised(raw)
        a = 1.0 if c.smoothing_ms <= 0 else 1.0 - math.exp(-dt_ms / c.smoothing_ms)
        self.value += a * (target - self.value)
        self._since += dt_ms
        if self.hold_ms > 0:
            self.hold_ms = max(0.0, self.hold_ms - dt_ms)
            if self.hold_ms == 0.0:
                self.cc_value = None  # after MIDI learn's sweep the DAW sits at 0: re-assert
            return None
        if not c.enabled:
            return None
        lo, hi = sorted((c.out_min, c.out_max)) if c.out_min <= c.out_max else (c.out_max, c.out_min)
        v = c.out_min + (c.out_max - c.out_min) * self.value
        cc = int(round(v))
        cc = max(0, min(127, max(lo, min(hi, cc))))
        moved = self.cc_value is None or (cc != self.cc_value and abs(v - self.cc_value) >= HYSTERESIS)
        if moved and self._since >= MIN_GAP_MS:
            self.cc_value = cc
            self._since = 0.0
            return cc
        return None


class ExpressionProcessor:
    """Runs on the analysis thread, once per hop, after the pitch tracker."""

    def __init__(self, sample_rate: int, hop: int, configs: dict | None = None,
                 model: VowelModel | None = None):
        self.sr = sample_rate
        self.hop = hop
        self.hop_ms = 1000.0 * hop / sample_rate
        self.formants = FormantTracker(sample_rate)
        self.model = model or VowelModel()
        cfgs = {k: replace(v) for k, v in DEFAULT_CONFIGS.items()}
        if configs:
            cfgs.update({k: replace(v) for k, v in configs.items()})
        self.mappers = {k: CCMapper(cfgs[k], self.hop_ms) for k in TRACKERS}
        self.raw = {k: 0.0 for k in VOWELS}
        self.raw["env"] = -120.0
        self.f1f2: tuple[float, float] | None = None
        self.enabled = True
        self._buf = np.zeros(self.formants.frame + 4 * hop, dtype=np.float32)
        self._since_update = 0.0
        self._capture: list | None = None  # calibration: collects (F1, F2) while not None

    def set_config(self, name: str, config: TrackerConfig) -> None:
        m = self.mappers[name]
        old = m.config
        m.config = replace(config)
        if (old.cc, old.channel, old.enabled) != (config.cc, config.channel, config.enabled):
            m.resend()  # the new controller has never received the current value

    def start_capture(self) -> None:
        self._capture = []

    def stop_capture(self) -> list:
        out, self._capture = self._capture or [], None
        return out

    def process(self, samples: np.ndarray, voiced: bool, level_db: float) -> list[tuple]:
        n = samples.shape[0]
        self._buf[:-n] = self._buf[n:]
        self._buf[-n:] = samples
        self._since_update += self.hop_ms
        if self._since_update >= UPDATE_MS:
            dt = self._since_update
            self._since_update = 0.0
            if voiced:
                est = self.formants.estimate(self._buf)
                self.f1f2 = est
                if est is not None:
                    if self._capture is not None:
                        self._capture.append(est)
                    lv = self.model.levels(*est)
                    for v in VOWELS:
                        self.raw[v] = lv[v]
                # an unreadable frame keeps the previous levels
            else:
                self.f1f2 = None
                for v in VOWELS:
                    self.raw[v] = 0.0
            events = []
            if self.enabled:
                for v in VOWELS:
                    cc = self.mappers[v].update(self.raw[v], dt)
                    if cc is not None:
                        c = self.mappers[v].config
                        events.append((CC_EVENT, c.channel * 128 + c.cc, cc))
        else:
            events = []
        n_env = int(ENV_WINDOW_MS * self.sr / 1000)
        seg = self._buf[-n_env:]
        ms = float(np.dot(seg, seg)) / n_env
        env_db = 10.0 * math.log10(ms) if ms > 1e-12 else -120.0
        if not math.isfinite(env_db):
            env_db = level_db
        self.raw["env"] = env_db
        if self.enabled:
            m = self.mappers["env"]
            cc = m.update(env_db, self.hop_ms)
            if cc is not None:
                events.append((CC_EVENT, m.config.channel * 128 + m.config.cc, cc))
        return events

    def levels(self) -> dict[str, float]:
        """Smoothed 0..1 per tracker, for the meters (independent of enabled)."""
        return {k: self.mappers[k].value for k in TRACKERS}
