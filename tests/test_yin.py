import numpy as np
import pytest

from voxmidi.dsp.notes import hz_to_midi
from voxmidi.dsp.yin import PitchDetector

from .synth import SR, VOICE_HARMONICS, silence, tone, voice

FREQS = [70.0, 82.41, 98.0, 110.0, 146.83, 196.0, 261.63, 329.63, 440.0, 659.26, 880.0, 1318.5, 2093.0]


def cents_err(f, ref):
    return (hz_to_midi(f) - hz_to_midi(ref)) * 100.0


@pytest.fixture(scope="module")
def det():
    return PitchDetector(SR, fmin=65.0, fmax=2500.0)


@pytest.mark.parametrize("f0", FREQS)
@pytest.mark.parametrize("harm", [(1.0,), VOICE_HARMONICS, (0.3, 1.0, 0.6, 0.3)], ids=["sine", "voice", "weak-fund"])
def test_steady_tone_within_5_cents(det, f0, harm):
    x = tone(f0, det.history_len / SR + 0.01, harmonics=harm)
    r = det.detect(x)
    assert r.f0 > 0, f"unvoiced at {f0} Hz"
    assert abs(cents_err(r.f0, f0)) < 5.0


@pytest.mark.parametrize("f0", [110.0, 220.0, 440.0])
def test_noisy_voice_within_10_cents(det, f0):
    x = voice(f0, 0.1, noise_db=-35.0)  # ~25 dB SNR
    r = det.detect(x)
    assert r.f0 > 0 and abs(cents_err(r.f0, f0)) < 10.0


def test_noise_is_unvoiced(det):
    rng = np.random.default_rng(3)
    x = (0.1 * rng.standard_normal(det.history_len)).astype(np.float32)
    assert det.detect(x).f0 == 0.0


def test_silence_is_unvoiced(det):
    assert det.detect(silence(0.05)).f0 == 0.0


def test_below_range_is_not_reported_as_harmonic(det):
    """A 40 Hz drone (below fmin) must not come back as 80/120 Hz."""
    r = det.detect(tone(40.0, 0.1, harmonics=VOICE_HARMONICS))
    assert r.f0 == 0.0 or abs(cents_err(r.f0, 40.0)) < 50


def test_higher_fmin_shrinks_history():
    d = PitchDetector(SR, fmin=180.0, fmax=2000.0)
    assert d.history_len < PitchDetector(SR, fmin=65.0).history_len
    r = d.detect(tone(220.0, 0.05, harmonics=VOICE_HARMONICS))
    assert abs(cents_err(r.f0, 220.0)) < 5


def test_window_is_two_periods_of_lowest_note(det):
    # spec: analysis window >= 2 periods of the calibrated lowest note
    assert det.history_len >= 2 * SR / det.fmin
