"""Real-time built-in sound engine: the same MIDI events, played by a small
synth and an 808-style kit, so the app works with no DAW open.

Threads: the analysis thread calls handle_events() (puts commands on a
queue); the PortAudio OUTPUT callback drains the queue and renders. Only the
callback touches voice state, so there are no locks on the audio path, and
everything per-sample is in numba kernels (one call per bus per block).

Buses
  melody  one SynthPreset (mono presets: one voice with glide; poly: 4 voices)
  chords  one SynthPreset, 8 voices, voice stealing (oldest first)
  drums   up to 16 one-shot sample voices from the kit
Each synth bus has its own feedback delay; the master has a gain and a soft
limiter (tanh), so stacking chords never clips hard.

Synth voice (contract in voxmidi/sounds/__init__.py): osc1 + osc2 (detuned)
+ sub (sine, -1 octave) + noise -> 2-pole TPT state-variable low-pass
(cutoff = base * keytrack * filter env * LFO) -> amp ADSR. Saw and square use
PolyBLEP to keep aliasing down. Pitch: note + bus bend (semitones) + LFO
vibrato, with exponential glide on mono presets.
"""

from __future__ import annotations

import logging
import math
import queue
import threading

import numba
import numpy as np

log = logging.getLogger(__name__)

# voice state columns
V_ACTIVE, V_NOTE, V_FREQ, V_VEL, V_PH1, V_PH2, V_PHS, V_AMP, V_ASTAGE, V_FENV, V_FSTAGE, V_IC1, V_IC2, \
    V_LFO, V_AGE, V_RNG, V_GATE = range(17)
N_VCOLS = 17
# params layout
(P_OSC1, P_OSC2, P_DET, P_O2L, P_SUB, P_NOISE, P_CUT, P_RES, P_FENVOCT, P_KEYTRK,
 P_AA, P_AD, P_AS, P_AR, P_FA, P_FD, P_FS, P_FR, P_LFOR, P_VIB, P_LFOF, P_GLIDE, P_GAIN) = range(23)
N_PARAMS = 23
OSC_CODES = {"saw": 0, "square": 1, "triangle": 2, "sine": 3}


def preset_params(p) -> np.ndarray:
    """SynthPreset -> float64 parameter vector for the kernels."""
    a = np.zeros(N_PARAMS)
    a[P_OSC1] = OSC_CODES.get(p.osc1, 0)
    a[P_OSC2] = OSC_CODES.get(p.osc2, 0) if p.osc2 else -1
    a[P_DET] = 2.0 ** (p.osc2_detune_cents / 1200.0)
    a[P_O2L] = p.osc2_level
    a[P_SUB] = p.sub_level
    a[P_NOISE] = p.noise_level
    a[P_CUT] = p.cutoff_hz
    a[P_RES] = min(0.95, max(0.0, p.resonance))
    a[P_FENVOCT] = p.filter_env_octaves
    a[P_KEYTRK] = p.keytrack
    a[P_AA], a[P_AD], a[P_AS], a[P_AR] = p.amp_adsr
    a[P_FA], a[P_FD], a[P_FS], a[P_FR] = p.filter_adsr
    a[P_LFOR] = p.lfo_rate_hz
    a[P_VIB] = p.vibrato_cents
    a[P_LFOF] = p.lfo_filter_octaves
    a[P_GLIDE] = p.glide_s
    a[P_GAIN] = 10.0 ** (p.gain_db / 20.0)
    return a


@numba.njit(cache=True, fastmath=True, nogil=True)
def _blep(t, dt):
    if t < dt:
        t = t / dt
        return t + t - t * t - 1.0
    if t > 1.0 - dt:
        t = (t - 1.0) / dt
        return t * t + t + t + 1.0
    return 0.0


@numba.njit(cache=True, fastmath=True, nogil=True)
def _osc(kind, ph, dt):
    if kind == 0:  # saw
        return 2.0 * ph - 1.0 - _blep(ph, dt)
    if kind == 1:  # square
        v = 1.0 if ph < 0.5 else -1.0
        v += _blep(ph, dt)
        t2 = ph + 0.5
        if t2 >= 1.0:
            t2 -= 1.0
        v -= _blep(t2, dt)
        return v
    if kind == 2:  # triangle (naive is fine: harmonics fall off fast)
        return 4.0 * abs(ph - 0.5) - 1.0
    return math.sin(2.0 * math.pi * ph)


@numba.njit(cache=True, fastmath=True, nogil=True)
def _env_step(level, stage, gate, a, d, s, r, sr):
    """Linear attack, exponential decay/release. stage: 0 off 1 att 2 dec 3 sus 4 rel."""
    if stage == 1:
        level += 1.0 / max(a * sr, 1.0)
        if level >= 1.0:
            level = 1.0
            stage = 2
    elif stage == 2:
        level = s + (level - s) * math.exp(-1.0 / max(d * sr / 4.6, 1.0))
        if abs(level - s) < 1e-4:
            level = s
            stage = 3
    elif stage == 4:
        level = level * math.exp(-1.0 / max(r * sr / 4.6, 1.0))
        if level < 1e-5:
            level = 0.0
            stage = 0
    return level, stage


@numba.njit(cache=True, nogil=True)
def _release_all(voices):
    """Put every active voice into release (mapped to a note or not)."""
    for v in range(voices.shape[0]):
        if voices[v, V_ACTIVE] != 0.0:
            voices[v, V_GATE] = 0.0
            voices[v, V_ASTAGE] = 4.0
            voices[v, V_FSTAGE] = 4.0


@numba.njit(cache=True, fastmath=True, nogil=True)
def render_synth(out, voices, prm, sr, bend_semi):
    """Add all active voices of one bus into `out` (float64, mono)."""
    n = out.shape[0]
    two_pi = 2.0 * math.pi
    for v in range(voices.shape[0]):
        if voices[v, V_ACTIVE] == 0.0:
            continue
        glide_coef = 0.0
        if prm[P_GLIDE] > 0.0:
            glide_coef = math.exp(-1.0 / (prm[P_GLIDE] * sr / 4.6))
        target = 440.0 * 2.0 ** ((voices[v, V_NOTE] - 69.0 + bend_semi) / 12.0)
        for i in range(n):
            # pitch: glide towards target, LFO vibrato
            f = voices[v, V_FREQ]
            f = target + (f - target) * glide_coef
            voices[v, V_FREQ] = f
            lfo = math.sin(voices[v, V_LFO])
            voices[v, V_LFO] += two_pi * prm[P_LFOR] / sr
            if voices[v, V_LFO] > two_pi:
                voices[v, V_LFO] -= two_pi
            fv = f * 2.0 ** (prm[P_VIB] * lfo / 1200.0)
            dt1 = fv / sr
            dt2 = dt1 * prm[P_DET]
            # oscillators
            ph1 = voices[v, V_PH1]
            ph2 = voices[v, V_PH2]
            phs = voices[v, V_PHS]
            x = _osc(int(prm[P_OSC1]), ph1, dt1)
            if prm[P_OSC2] >= 0.0:
                x += prm[P_O2L] * _osc(int(prm[P_OSC2]), ph2, dt2)
            if prm[P_SUB] > 0.0:
                x += prm[P_SUB] * math.sin(two_pi * phs)
            if prm[P_NOISE] > 0.0:
                r = voices[v, V_RNG]
                r = (r * 1664525.0 + 1013904223.0) % 4294967296.0
                voices[v, V_RNG] = r
                x += prm[P_NOISE] * 0.5 * (r / 2147483648.0 - 1.0)
            ph1 += dt1
            if ph1 >= 1.0:
                ph1 -= 1.0
            ph2 += dt2
            if ph2 >= 1.0:
                ph2 -= 1.0
            phs += dt1 * 0.5
            if phs >= 1.0:
                phs -= 1.0
            voices[v, V_PH1] = ph1
            voices[v, V_PH2] = ph2
            voices[v, V_PHS] = phs
            # envelopes
            amp, ast = _env_step(voices[v, V_AMP], int(voices[v, V_ASTAGE]), voices[v, V_GATE],
                                 prm[P_AA], prm[P_AD], prm[P_AS], prm[P_AR], sr)
            fenv, fst = _env_step(voices[v, V_FENV], int(voices[v, V_FSTAGE]), voices[v, V_GATE],
                                  prm[P_FA], prm[P_FD], prm[P_FS], prm[P_FR], sr)
            voices[v, V_AMP] = amp
            voices[v, V_ASTAGE] = ast
            voices[v, V_FENV] = fenv
            voices[v, V_FSTAGE] = fst
            # filter: TPT state-variable low-pass
            key = (fv / 261.63) ** prm[P_KEYTRK]
            fc = prm[P_CUT] * key * 2.0 ** (prm[P_FENVOCT] * fenv + prm[P_LFOF] * lfo)
            if fc > 0.45 * sr:
                fc = 0.45 * sr
            if fc < 20.0:
                fc = 20.0
            g = math.tan(math.pi * fc / sr)
            k = 1.0 / (0.7071 + 9.0 * prm[P_RES])  # same resonance -> Q mapping as presets.render_note
            a1 = 1.0 / (1.0 + g * (g + k))
            ic1 = voices[v, V_IC1]
            ic2 = voices[v, V_IC2]
            v3 = x - ic2
            v1 = a1 * ic1 + g * a1 * v3
            v2 = ic2 + g * v1
            voices[v, V_IC1] = 2.0 * v1 - ic1
            voices[v, V_IC2] = 2.0 * v2 - ic2
            out[i] += v2 * amp * voices[v, V_VEL] * prm[P_GAIN]
            if ast == 0:  # envelope finished: free the voice
                voices[v, V_ACTIVE] = 0.0
                break


@numba.njit(cache=True, fastmath=True, nogil=True)
def render_delay(buf, dbuf, widx, dlen, feedback, mix):
    """In-place feedback delay on a bus. Returns the new write index."""
    if dlen <= 0 or mix <= 0.0:
        return widx
    size = dbuf.shape[0]
    for i in range(buf.shape[0]):
        r = widx - dlen
        if r < 0:
            r += size
        d = dbuf[r]
        dbuf[widx] = buf[i] + d * feedback
        buf[i] = buf[i] + d * mix
        widx += 1
        if widx >= size:
            widx = 0
    return widx


@numba.njit(cache=True, fastmath=True, nogil=True)
def render_drums(out, dv, bank):
    """dv rows: active, start offset into bank, length, position, gain."""
    n = out.shape[0]
    for v in range(dv.shape[0]):
        if dv[v, 0] == 0.0:
            continue
        start = int(dv[v, 1])
        length = int(dv[v, 2])
        pos = int(dv[v, 3])
        gain = dv[v, 4]
        m = min(n, length - pos)
        for i in range(m):
            out[i] += bank[start + pos + i] * gain
        pos += m
        dv[v, 3] = pos
        if pos >= length:
            dv[v, 0] = 0.0


class _Bus:
    def __init__(self, n_voices: int, sr: int):
        self.voices = np.zeros((n_voices, N_VCOLS))
        self.params = None
        self.mono = False
        self.bend = 0.0
        self.buf = np.zeros(4096)
        self.dbuf = np.zeros(int(2.0 * sr))
        self.didx = 0
        self.dlen = 0
        self.fb = 0.0
        self.mix = 0.0
        self.notes: dict[int, int] = {}  # sounding note -> voice row (poly)
        self._order = 0  # start counter: V_AGE holds each voice's start number (steal the smallest)

    def set_preset(self, preset, sr: int) -> None:
        self.params = preset_params(preset)
        self.mono = bool(preset.mono)
        self.dlen = int(min(1.95, max(0.0, preset.delay_s)) * sr)
        self.fb = min(0.85, max(0.0, preset.delay_feedback))
        self.mix = min(1.0, max(0.0, preset.delay_mix))

    def note_on(self, note: int, vel: int, seed: int) -> None:
        vs = self.voices
        if self.mono:
            row = 0
            if vs[row, V_ACTIVE] and vs[row, V_AMP] > 1e-3:  # legato: glide, no new attack
                vs[row, V_NOTE] = note
                vs[row, V_GATE] = 1.0
                if vs[row, V_ASTAGE] == 4:
                    # back from a release: the sustain stage never moves its level, so a note that
                    # starts in the previous note's tail would stay at the tail level. Near the
                    # sustain level, settle onto it (decay converges from either side); further
                    # down, attack again from where the tail is (no phase reset, so no click).
                    p = self.params
                    vs[row, V_ASTAGE] = 2 if vs[row, V_AMP] >= 0.5 * p[P_AS] else 1
                    vs[row, V_FSTAGE] = 2 if vs[row, V_FENV] >= 0.5 * p[P_FS] else 1
                vs[row, V_VEL] = (vel / 127.0) ** 0.7
                self.notes = {note: row}
                return
        elif note in self.notes:
            row = self.notes[note]  # the note is already sounding: retrigger its voice, never orphan it
        else:
            free = np.flatnonzero(vs[:, V_ACTIVE] == 0.0)
            # steal the voice that started first (voices started in one block all had
            # "age 0" when age was counted in rendered samples, so the same one was stolen)
            row = int(free[0]) if free.size else int(np.argmin(vs[:, V_AGE]))
        f = 440.0 * 2.0 ** ((note - 69.0) / 12.0)
        vs[row, :] = 0.0
        vs[row, V_ACTIVE] = 1.0
        vs[row, V_NOTE] = note
        vs[row, V_FREQ] = f
        vs[row, V_VEL] = (vel / 127.0) ** 0.7  # same velocity curve as presets.render_note
        vs[row, V_ASTAGE] = 1.0
        vs[row, V_FSTAGE] = 1.0
        vs[row, V_GATE] = 1.0
        vs[row, V_RNG] = float(seed % 4294967296)
        vs[row, V_PH2] = 0.37  # detuned osc starts out of phase: less of a click
        self._order += 1
        vs[row, V_AGE] = self._order
        self.notes = {k: r for k, r in self.notes.items() if r != row}
        self.notes[note] = row

    def note_off(self, note: int) -> None:
        row = self.notes.pop(note, None)
        if row is not None:
            self.voices[row, V_GATE] = 0.0
            self.voices[row, V_ASTAGE] = 4.0
            self.voices[row, V_FSTAGE] = 4.0

    def all_off(self) -> None:
        self.notes = {}
        _release_all(self.voices)  # every active voice, mapped or not (a numba loop: ~1 us)

    def render(self, n: int, sr: int) -> np.ndarray:
        b = self.buf[:n]
        b[:] = 0.0
        if self.params is not None:
            render_synth(b, self.voices, self.params, float(sr), self.bend)
            self.didx = render_delay(b, self.dbuf, self.didx, self.dlen, self.fb, self.mix)
        return b


def _bend_semi(value, bend_range) -> float:
    """MIDI bend (-8192..8191) -> semitones; anything non-finite or out of range is clamped,
    so one bad value can never poison the voices with NaN."""
    try:
        v = float(value) / 8192.0 * float(bend_range)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(-48.0, min(48.0, v))


class SoundEngine:
    """Built-in audio. handle_events() is safe from any thread."""

    def __init__(self, sample_rate: int = 48000, device: int | None = None, blocksize: int = 256):
        self.sr = sample_rate
        self.device = device
        self.blocksize = blocksize
        self.enabled = {"melody": True, "chords": True, "drums": True}
        self.volume = 0.7
        self.bend_range = 2  # semitones, kept in sync with the engine's bend range
        self.melody_preset = None
        self.chord_preset = None
        self.trigger_samples: dict[int, str] = {}  # MIDI note -> kit sound (else GM default)
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._melody = _Bus(4, sample_rate)
        self._chords = _Bus(8, sample_rate)
        self._drums = np.zeros((16, 5))
        self._panic = False
        self._bank = np.zeros(1, dtype=np.float32)
        self._kit_index: dict[str, tuple[int, int]] = {}
        self._mix = np.zeros(4096)
        self._seed = 12345
        self._stream = None
        self.error = ""
        self.cpu_us = 0.0  # last callback render time
        self._presets = {}
        self._load_defaults()
        self._warm()

    # -- setup ----------------------------------------------------------------

    def _load_defaults(self) -> None:
        from .kit import load_kit
        from .presets import CHORD_DEFAULT, MELODY_DEFAULT, PRESETS
        self.set_melody_preset(MELODY_DEFAULT)
        self.set_chord_preset(CHORD_DEFAULT)
        kit = load_kit(self.sr)
        offs, parts, pos = {}, [], 0
        for name, x in kit.items():
            offs[name] = (pos, x.shape[0])
            parts.append(x.astype(np.float32))
            pos += x.shape[0]
        self._bank = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
        self._kit_index = offs
        self._presets = PRESETS

    def _warm(self) -> None:
        """Compile/load every kernel before the first audio callback (numba's
        first call stalls; in a callback that is an audible dropout)."""
        b = np.zeros(64)
        v = np.zeros((1, N_VCOLS))
        v[0, V_ACTIVE] = 1.0
        v[0, V_NOTE] = 60.0
        v[0, V_ASTAGE] = 1.0
        render_synth(b, v, self._melody.params, float(self.sr), 0.0)
        render_delay(b, np.zeros(128), 0, 10, 0.3, 0.2)
        render_drums(b, np.zeros((1, 5)), self._bank)

    def set_melody_preset(self, name: str) -> None:
        from .presets import PRESETS
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}")
        self.melody_preset = name
        self._q.put(("preset", "melody", PRESETS[name]))
        if self._stream is None:
            self._drain()

    def set_chord_preset(self, name: str) -> None:
        from .presets import PRESETS
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}")
        self.chord_preset = name
        self._q.put(("preset", "chords", PRESETS[name]))
        if self._stream is None:
            self._drain()

    # -- stream ---------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None:
            return
        from ..audio.devices import sd
        s = sd()
        try:
            extra = None
            if self.device is not None:
                api = s.query_hostapis(s.query_devices(self.device)["hostapi"])["name"]
                if api == "Windows WASAPI":
                    extra = s.WasapiSettings(auto_convert=True)
            self._stream = s.OutputStream(device=self.device, channels=2, samplerate=self.sr,
                                          blocksize=self.blocksize, dtype="float32", latency="low",
                                          extra_settings=extra, callback=self._callback)
            self._stream.start()
            self.error = ""
        except Exception as exc:
            self._stream = None
            self.error = f"built-in audio could not start: {exc}"
            raise

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self.all_off()
        self._drain()

    # -- events (any thread) -----------------------------------------------------

    def all_off(self) -> None:
        self._q.put(("all_off", 0, 0))

    def panic(self) -> None:
        """Silence now: the next block fades out (no click) and every voice, drum hit and
        delay tail is cleared - unlike all_off(), which lets notes ring out their release."""
        self._q.put(("panic", 0, 0))

    def handle_events(self, events) -> None:
        for e in events:
            self._q.put(e)

    def _drain(self) -> None:
        """Apply queued commands. Called only from the audio callback (or while stopped).
        Only what was queued when the block started: a producer that keeps adding events
        must never keep the audio callback in this loop (later events wait one block)."""
        for _ in range(self._q.qsize()):
            try:
                kind, a, b = self._q.get_nowait()
            except queue.Empty:
                return
            if kind == "preset":
                bus = self._melody if a == "melody" else self._chords
                bus.all_off()
                bus.set_preset(b, self.sr)
            elif kind == "panic":
                self._panic = True
            elif kind == "all_off":
                self._melody.all_off()
                self._chords.all_off()
                self._melody.bend = self._chords.bend = 0.0
            elif kind == "on" and self.enabled["melody"]:
                self._seed += 7919
                self._melody.note_on(a, b, self._seed)
            elif kind == "off":
                self._melody.note_off(a)
            elif kind == "bend":
                self._melody.bend = _bend_semi(a, self.bend_range)
            elif kind == "chord_on" and self.enabled["chords"]:
                self._seed += 104729
                self._chords.note_on(a, b, self._seed)
            elif kind == "chord_off":
                self._chords.note_off(a)
            elif kind == "chord_bend":
                self._chords.bend = _bend_semi(a, self.bend_range)
            elif kind == "trig_on" and self.enabled["drums"]:
                self._drum(a, b)

    def _drum(self, note: int, vel: int) -> None:
        from .kit import GM_DEFAULT
        name = self.trigger_samples.get(note) or GM_DEFAULT.get(note)
        if name is None or name not in self._kit_index:
            return
        start, length = self._kit_index[name]
        free = np.flatnonzero(self._drums[:, 0] == 0.0)
        row = int(free[0]) if free.size else int(np.argmax(self._drums[:, 3]))
        self._drums[row] = (1.0, start, length, 0.0, (vel / 127.0) ** 1.5)

    def render(self, n: int) -> np.ndarray:
        """Render n mono samples (also used offline by tests)."""
        self._drain()
        if n > self._mix.shape[0]:  # an unusually large block: grow once
            self._mix = np.zeros(n)
            self._melody.buf = np.zeros(n)
            self._chords.buf = np.zeros(n)
        mix = self._mix[:n]
        mix[:] = self._melody.render(n, self.sr)
        mix += self._chords.render(n, self.sr)
        render_drums(mix, self._drums, self._bank)
        if self._panic:  # fade this block to zero, then forget everything that was sounding
            self._panic = False
            mix *= np.linspace(1.0, 0.0, n)
            for bus in (self._melody, self._chords):
                bus.voices[:] = 0.0
                bus.notes = {}
                bus.dbuf[:] = 0.0
                bus.bend = 0.0
            self._drums[:] = 0.0
        return np.tanh(mix * self.volume)

    def _callback(self, outdata, frames, time_info, status) -> None:
        import time as _t
        t0 = _t.perf_counter()
        try:
            y = self.render(frames).astype(np.float32)
            outdata[:, 0] = y
            outdata[:, 1] = y
        except Exception as exc:  # never raise into PortAudio: silence instead
            outdata[:] = 0
            self.error = f"built-in audio error: {exc!r}"
        self.cpu_us = (_t.perf_counter() - t0) * 1e6
