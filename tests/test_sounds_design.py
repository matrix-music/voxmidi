"""Sound design: the 808 kit (WAV files + loader) and the synth presets
with their offline reference renderer."""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from voxmidi.sounds import kit, presets
from voxmidi.sounds.kit import GM_DEFAULT, KIT_SOUNDS, load_kit
from voxmidi.sounds.presets import (CHORD_DEFAULT, MELODY_DEFAULT, PRESETS,
                                    SynthPreset, render_note)

KIT_DIR = Path(kit.__file__).resolve().parent / "kit"

# expected duration in seconds (tolerance 10 %)
EXPECTED_LEN = {
    "kick": 0.6, "snare": 0.35, "clap": 0.4, "closed_hat": 0.1, "open_hat": 0.5,
    "low_tom": 0.55, "mid_tom": 0.45, "high_tom": 0.4, "rim": 0.1, "cowbell": 0.4,
    "crash": 1.5,
}


def _read_wav(name: str):
    sr, data = wavfile.read(str(KIT_DIR / f"{name}.wav"))
    return sr, data


def _band_fraction(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    p = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float(p[(f >= lo) & (f < hi)].sum() / p.sum())


# ------------------------------------------------------------------ kit

def test_kit_lists_are_consistent():
    assert len(set(KIT_SOUNDS)) == len(KIT_SOUNDS)
    for required in ("kick", "snare", "clap", "closed_hat", "open_hat", "low_tom", "mid_tom",
                     "high_tom", "rim", "cowbell", "crash"):
        assert required in KIT_SOUNDS
    assert set(EXPECTED_LEN) == set(KIT_SOUNDS)
    assert set(GM_DEFAULT.values()) <= set(KIT_SOUNDS)
    for note in range(35, 58):
        assert note in GM_DEFAULT, note
    expect = {36: "kick", 38: "snare", 39: "clap", 42: "closed_hat", 46: "open_hat",
              45: "low_tom", 47: "mid_tom", 50: "high_tom", 37: "rim", 56: "cowbell", 49: "crash"}
    for note, name in expect.items():
        assert GM_DEFAULT[note] == name


def test_kit_total_size_is_commit_friendly():
    total = sum((KIT_DIR / f"{n}.wav").stat().st_size for n in KIT_SOUNDS)
    assert total < 3_000_000


@pytest.mark.parametrize("name", KIT_SOUNDS)
def test_wav_format_and_levels(name):
    path = KIT_DIR / f"{name}.wav"
    assert path.is_file()
    sr, data = _read_wav(name)
    assert sr == 48000
    assert data.ndim == 1                      # mono
    assert data.dtype == np.int16              # 16-bit
    x = data.astype(np.float64) / 32768.0
    peak = np.max(np.abs(x))
    assert 0.5 <= peak <= 0.9
    assert abs(x.mean()) < 1e-3
    assert np.max(np.abs(x[-int(0.005 * sr):])) < 0.02       # ends quiet (no click)
    assert abs(x[-1]) < 1e-3
    assert len(x) / sr == pytest.approx(EXPECTED_LEN[name], rel=0.1)
    assert np.all(np.isfinite(x))


def test_spectral_character():
    x = {n: _read_wav(n)[1].astype(np.float64) / 32768.0 for n in KIT_SOUNDS}
    sr = 48000
    assert _band_fraction(x["kick"], sr, 0, 200) > 0.8
    for n in ("closed_hat", "open_hat"):
        assert _band_fraction(x[n], sr, 5000, sr / 2) > 0.7
    assert _band_fraction(x["crash"], sr, 5000, sr / 2) > 0.6
    # snare: both a tonal body and a noise band
    assert _band_fraction(x["snare"], sr, 100, 400) > 0.15
    assert _band_fraction(x["snare"], sr, 2000, sr / 2) > 0.3
    # clap is mid/high noise, toms are low, cowbell sits in the mids
    assert _band_fraction(x["clap"], sr, 800, 8000) > 0.7
    assert _band_fraction(x["low_tom"], sr, 0, 300) > 0.85
    assert _band_fraction(x["high_tom"], sr, 0, 500) > 0.85
    assert _band_fraction(x["cowbell"], sr, 400, 4000) > 0.8


def test_tom_pitches_are_ordered_and_hats_differ_in_length():
    sr = 48000
    def centroid(n):
        v = _read_wav(n)[1].astype(np.float64)
        p = np.abs(np.fft.rfft(v)) ** 2
        f = np.fft.rfftfreq(len(v), 1.0 / sr)
        return float((p * f).sum() / p.sum())
    assert centroid("low_tom") < centroid("mid_tom") < centroid("high_tom")

    def sustain(n):                     # time until the envelope falls below 10 %
        v = np.abs(_read_wav(n)[1].astype(np.float64))
        env = np.maximum.accumulate(v[::-1])[::-1]
        return float(np.argmax(env < 0.1 * env.max()) / sr)
    assert sustain("open_hat") > 3 * sustain("closed_hat")


def test_sounds_have_a_fast_onset():
    for n in KIT_SOUNDS:
        x = np.abs(_read_wav(n)[1].astype(np.float64))
        assert np.argmax(x > 0.1 * x.max()) / 48000 < 0.012, n


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_load_kit_shape_and_dtype(rate):
    k = load_kit(rate)
    assert set(k) == set(KIT_SOUNDS)
    for name, arr in k.items():
        assert arr.dtype == np.float32
        assert arr.ndim == 1
        assert len(arr) == pytest.approx(EXPECTED_LEN[name] * rate, rel=0.1)
        assert 0.4 < np.max(np.abs(arr)) <= 0.9
        assert np.all(np.isfinite(arr))
        assert abs(float(arr.mean())) < 2e-3
    # same sounds, so lengths scale with the sample rate
    n48 = len(_read_wav("kick")[1])
    assert abs(len(k["kick"]) - n48 * rate / 48000) <= 1


def test_load_kit_is_cached_and_matches_the_file():
    a, b = load_kit(44100), load_kit(44100)
    assert a["snare"] is b["snare"]
    k48 = load_kit(48000)
    raw = _read_wav("snare")[1].astype(np.float32) / 32768.0
    assert np.allclose(k48["snare"], raw, atol=1e-6)


def test_resampled_kit_keeps_the_pitch():
    sr = 44100
    k = load_kit(sr)["mid_tom"]
    k48 = load_kit(48000)["mid_tom"]

    def peak_freq(x, rate):
        seg = x[int(0.15 * rate):int(0.35 * rate)].astype(np.float64)
        seg = seg * np.hanning(len(seg))
        sp = np.abs(np.fft.rfft(seg, 1 << 16))
        return np.argmax(sp) * rate / (1 << 16)
    assert peak_freq(k, sr) == pytest.approx(peak_freq(k48, 48000), rel=0.02)


def test_generate_kit_is_deterministic_and_regenerates_the_wavs(tmp_path):
    out = tmp_path / "kitgen"
    kit.generate_kit(out)
    for n in KIT_SOUNDS:
        sr, data = wavfile.read(str(out / f"{n}.wav"))
        assert sr == 48000 and data.dtype == np.int16 and data.ndim == 1
        assert np.array_equal(data, _read_wav(n)[1])      # committed files are in sync with the code


# -------------------------------------------------------------- presets

def test_required_presets_and_defaults():
    for name in ("Lead", "Bass", "Pad"):
        assert name in PRESETS
    assert len(PRESETS) >= 5
    assert MELODY_DEFAULT == "Lead" and CHORD_DEFAULT == "Pad"
    assert PRESETS["Lead"].mono and PRESETS["Bass"].mono and not PRESETS["Pad"].mono
    assert PRESETS["Bass"].delay_s == 0.0 or PRESETS["Bass"].delay_mix == 0.0
    assert PRESETS["Pad"].delay_mix > PRESETS["Lead"].delay_mix
    assert PRESETS["Pad"].amp_adsr[0] > 0.3          # slow attack
    assert PRESETS["Bass"].sub_level > 0.3
    assert PRESETS["Bass"].cutoff_hz < PRESETS["Lead"].cutoff_hz


def test_preset_fields_match_the_contract():
    expected = ["name", "osc1", "osc2", "osc2_detune_cents", "osc2_level", "sub_level",
                "noise_level", "cutoff_hz", "resonance", "filter_env_octaves", "keytrack",
                "amp_adsr", "filter_adsr", "lfo_rate_hz", "vibrato_cents", "lfo_filter_octaves",
                "glide_s", "mono", "delay_s", "delay_feedback", "delay_mix", "gain_db"]
    assert [f.name for f in dataclasses.fields(SynthPreset)] == expected
    p = PRESETS["Lead"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.cutoff_hz = 1.0                                # type: ignore[misc]


WAVES = {"saw", "square", "triangle", "sine"}


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_values_in_range(name):
    p = PRESETS[name]
    assert p.name == name
    assert p.osc1 in WAVES
    assert p.osc2 is None or p.osc2 in WAVES
    assert -1200 <= p.osc2_detune_cents <= 1200
    for v in (p.osc2_level, p.sub_level, p.noise_level, p.delay_mix, p.keytrack):
        assert 0.0 <= v <= 1.0
    assert 40.0 <= p.cutoff_hz <= 20000.0
    assert 0.0 <= p.resonance <= 0.9
    assert 0.0 <= p.filter_env_octaves <= 6.0
    for adsr in (p.amp_adsr, p.filter_adsr):
        assert len(adsr) == 4
        a, d, s, r = adsr
        assert a >= 0 and d > 0 and 0.0 <= s <= 1.0 and r > 0
        assert max(a, d, r) <= 5.0
    assert 0.0 <= p.lfo_rate_hz <= 20.0
    assert 0.0 <= p.vibrato_cents <= 100.0
    assert 0.0 <= p.lfo_filter_octaves <= 4.0
    assert 0.0 <= p.glide_s <= 1.0
    assert isinstance(p.mono, bool)
    assert 0.0 <= p.delay_s <= 1.5
    assert 0.0 <= p.delay_feedback <= 0.85
    assert -30.0 <= p.gain_db <= 12.0
    assert p.glide_s == 0.0 or p.mono                    # glide only makes sense in mono presets


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def _seg(x, a, b, sr=48000):
    return x[int(a * sr):int(b * sr)]


@pytest.mark.parametrize("name", list(PRESETS))
def test_render_is_finite_clean_and_in_range(name):
    p = PRESETS[name]
    for note in (36, 48, 60, 72, 84, 96):
        for vel in (1, 64, 127):
            x = render_note(p, note, 2.0, velocity=vel, hold_s=1.2)
            assert x.dtype == np.float32
            assert len(x) == 96000
            assert np.all(np.isfinite(x))
            assert np.max(np.abs(x)) <= 1.0
    x = render_note(p, 60, 2.0, velocity=127, hold_s=1.2)
    assert np.max(np.abs(x)) > 0.05                      # not silent
    assert abs(float(x.mean())) < 0.01 * float(np.max(np.abs(x)))   # no DC


@pytest.mark.parametrize("name", list(PRESETS))
def test_render_length_and_sample_rates(name):
    p = PRESETS[name]
    for sr in (44100, 48000):
        x = render_note(p, 60, 0.5, sample_rate=sr)
        assert len(x) == int(0.5 * sr)
        assert np.max(np.abs(x)) > 0.01


def test_render_is_fast_enough():
    p = PRESETS["Pad"]
    render_note(p, 60, 0.2)
    t = time.perf_counter()
    for name in PRESETS:
        render_note(PRESETS[name], 60, 2.0, hold_s=1.5)
    per = (time.perf_counter() - t) / len(PRESETS)
    assert per < 0.5


def test_render_is_deterministic():
    p = PRESETS["Pad"]
    assert np.array_equal(render_note(p, 60, 1.0), render_note(p, 60, 1.0))


def test_velocity_scales_amplitude():
    p = PRESETS["Keys"]
    soft = _rms(render_note(p, 60, 1.0, velocity=30))
    loud = _rms(render_note(p, 60, 1.0, velocity=120))
    assert loud > 2 * soft


def test_pad_has_a_slow_attack():
    x = render_note(PRESETS["Pad"], 60, 2.0, hold_s=1.8)
    assert _rms(_seg(x, 0.0, 0.05)) * 3 < _rms(_seg(x, 0.3, 0.4))
    assert _rms(_seg(x, 0.3, 0.4)) > 2 * _rms(_seg(x, 0.1, 0.15))


def test_lead_and_square_lead_start_quickly():
    for name in ("Lead", "Square lead", "Bass", "Pluck", "Keys"):
        x = render_note(PRESETS[name], 60, 1.0, hold_s=0.8)
        assert _rms(_seg(x, 0.03, 0.08)) > 0.3 * _rms(_seg(x, 0.1, 0.3)), name


def test_bass_and_pluck_decay():
    for name, floor in (("Bass", 0.9), ("Pluck", 0.5)):
        x = render_note(PRESETS[name], 45 if name == "Bass" else 60, 2.0, hold_s=1.8)
        early = _rms(_seg(x, 0.02, 0.12))
        late = _rms(_seg(x, 0.9, 1.0))
        assert late < floor * early, name
    pl = render_note(PRESETS["Pluck"], 60, 2.0, hold_s=1.8)
    assert _rms(_seg(pl, 1.4, 1.5)) < 0.1 * _rms(_seg(pl, 0.02, 0.12))     # decays to (near) silence


def test_bass_filter_envelope_is_snappy():
    """The bass opens its filter on the attack and closes it again: brightness falls."""
    x = render_note(PRESETS["Bass"], 45, 1.0, hold_s=0.9).astype(np.float64)

    def brightness(seg):
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        f = np.fft.rfftfreq(len(seg), 1.0 / 48000)
        return sp[f > 400].sum() / sp.sum()
    assert brightness(_seg(x, 0.005, 0.085)) > 1.5 * brightness(_seg(x, 0.5, 0.58))


def test_pad_filter_lfo_moves_brightness():
    p = PRESETS["Pad"]
    assert p.lfo_filter_octaves > 0 and p.lfo_rate_hz < 1.0
    x = render_note(dataclasses.replace(p, delay_mix=0.0), 60, 6.0, hold_s=6.0).astype(np.float64)
    win = 4800
    vals = []
    for s in range(int(1.5 * 48000), len(x) - win, win):
        seg = x[s:s + win] * np.hanning(win)
        sp = np.abs(np.fft.rfft(seg)) ** 2
        f = np.fft.rfftfreq(win, 1.0 / 48000)
        vals.append((sp * f).sum() / sp.sum())
    assert max(vals) > 1.15 * min(vals)


@pytest.mark.parametrize("name", list(PRESETS))
def test_release_tail_after_hold(name):
    p = PRESETS[name]
    hold = 0.6
    x = render_note(p, 60, 3.0, hold_s=hold)
    held = render_note(p, 60, 3.0, hold_s=None)
    r = p.amp_adsr[3]
    # while held, identical; afterwards the released note is quieter than the held one
    assert np.allclose(x[:int(hold * 48000)], held[:int(hold * 48000)], atol=1e-5)
    assert _rms(_seg(x, hold + 0.3 * r + 0.6, hold + 0.3 * r + 0.8)) < 0.7 * _rms(_seg(held, hold + 0.3 * r + 0.6, hold + 0.3 * r + 0.8)) \
        or p.amp_adsr[2] < 0.05
    # a real tail: the sound does not stop dead at note-off ...
    just_after = _rms(_seg(x, hold, hold + 0.02))
    if p.amp_adsr[2] > 0.1 and r > 0.1:
        assert just_after > 0.2 * _rms(_seg(x, hold - 0.04, hold - 0.02))
    # ... but dies away: the end of the render is much quieter than the held note
    assert _rms(_seg(x, 2.8, 3.0)) < 0.5 * _rms(_seg(held, 2.8, 3.0)) or p.amp_adsr[2] < 0.05
    # no click at note-off: no sample-to-sample jump bigger than the signal itself allows
    d = np.abs(np.diff(x[int(hold * 48000) - 5:int(hold * 48000) + 200].astype(np.float64)))
    assert d.max() < 0.3


def test_dry_presets_end_in_silence():
    p = PRESETS["Bass"]
    x = render_note(p, 45, 1.5, hold_s=0.4)
    assert np.max(np.abs(_seg(x, 0.4 + 2 * p.amp_adsr[3] + 0.1, 1.5))) < 1e-3


def test_delay_creates_repeats():
    p = dataclasses.replace(PRESETS["Pluck"], amp_adsr=(0.002, 0.05, 0.0, 0.02),
                            filter_adsr=(0.001, 0.05, 0.0, 0.02),
                            delay_s=0.3, delay_feedback=0.5, delay_mix=0.6)
    wet = render_note(p, 60, 1.5, hold_s=0.05)
    dry = render_note(dataclasses.replace(p, delay_mix=0.0), 60, 1.5, hold_s=0.05)
    assert np.max(np.abs(_seg(dry, 0.45, 1.5))) < 1e-3
    first = _rms(_seg(wet, 0.30, 0.40))
    second = _rms(_seg(wet, 0.60, 0.70))
    assert first > 0.05 * _rms(_seg(wet, 0.0, 0.1))
    assert 0.2 < second / first < 0.8                      # feedback 0.5 -> repeats fade by ~half
    # dry part is untouched by the delay
    assert np.allclose(wet[:int(0.29 * 48000)], dry[:int(0.29 * 48000)], atol=1e-6)


def _pitch(x, lo, hi, sr=48000):
    seg = x[int(lo * sr):int(hi * sr)].astype(np.float64)
    seg = seg * np.hanning(len(seg))
    nfft = 1 << 18
    sp = np.abs(np.fft.rfft(seg, nfft))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    return sp, f


@pytest.mark.parametrize("name", list(PRESETS))
@pytest.mark.parametrize("note", [45, 57, 69])
def test_fundamental_matches_the_midi_note(name, note):
    p = PRESETS[name]
    f0 = 440.0 * 2.0 ** ((note - 69) / 12.0)
    x = render_note(dataclasses.replace(p, delay_mix=0.0, vibrato_cents=0.0, lfo_filter_octaves=0.0),
                    note, 2.5, hold_s=2.5)
    a, d = p.amp_adsr[0], p.amp_adsr[1]
    start = min(a + 0.02, 1.0)
    sp, f = _pitch(x, start, start + 0.4)
    band = (f > 0.93 * f0) & (f < 1.07 * f0)
    peak_f = f[band][np.argmax(sp[band])]
    assert peak_f == pytest.approx(f0, rel=0.01)
    # and the note is a clear peak, not buried below something else far away
    assert sp[band].max() > 0.05 * sp.max()


def test_a4_is_440_hz_for_lead():
    p = dataclasses.replace(PRESETS["Lead"], vibrato_cents=0.0, delay_mix=0.0)
    x = render_note(p, 69, 1.5)
    sp, f = _pitch(x, 0.3, 1.2)
    assert f[np.argmax(sp)] == pytest.approx(440.0, rel=0.01)


def test_keytrack_follows_the_note():
    p = dataclasses.replace(PRESETS["Keys"], keytrack=1.0, filter_env_octaves=0.0, delay_mix=0.0,
                            osc2=None, sub_level=0.0, osc1="saw", cutoff_hz=1000.0)
    flat = dataclasses.replace(p, keytrack=0.0)

    def hi_frac(preset, note):
        x = render_note(preset, note, 1.0)[int(0.2 * 48000):int(0.6 * 48000)].astype(np.float64)
        f0 = 440.0 * 2.0 ** ((note - 69) / 12.0)
        sp = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        f = np.fft.rfftfreq(len(x), 1.0 / 48000)
        return sp[f > 5 * f0].sum() / sp.sum()
    # fully keytracked: timbre (relative brightness) stays about the same across octaves
    assert hi_frac(p, 48) == pytest.approx(hi_frac(p, 72), rel=0.6)
    # not tracked: the low note keeps far more harmonics than the high one
    assert hi_frac(flat, 48) > 3 * hi_frac(flat, 84)


def _loudest_window_db(x, win_s=0.3, sr=48000):
    w = int(win_s * sr)
    c = np.cumsum(np.concatenate(([0.0], x.astype(np.float64) ** 2)))
    return 10.0 * np.log10(max(((c[w:] - c[:-w]).max()) / w, 1e-20))


@pytest.mark.parametrize("note", [48, 57, 69])
def test_presets_are_level_matched(note):
    levels = {n: _loudest_window_db(render_note(p, note, 2.0, hold_s=1.2))
              for n, p in PRESETS.items()}
    spread = max(levels.values()) - min(levels.values())
    assert spread <= 4.0, levels
    for v in levels.values():
        assert -26.0 < v < -10.0
