"""Auto key policy on real sung pitch (tests/fixtures/sung_pitch_tracks.npz)."""

import numpy as np

from voxmidi.dsp.autokey import AutoKeyPolicy
from voxmidi.dsp.keydetect import KeyDetector, KeySuggestion

FIX = np.load(__file__.replace("test_autokey.py", "fixtures/sung_pitch_tracks.npz"))


def timeline(take):
    m, dt = FIX[take + "_midi"], float(FIX[take + "_dt"])
    det, pol, cur, t_next, changes = KeyDetector(30.0), AutoKeyPolicy(0.5), None, 0.5, []
    for k, x in enumerate(m):
        det.add(float(x), dt)
        if (k + 1) * dt >= t_next:
            t_next += 0.5
            new = pol.update(det.suggestions(3), det.voiced_seconds, cur)
            if new:
                cur = new
                changes.append((det.voiced_seconds, new))
    return changes


def test_take1_locks_quickly_and_stays():
    ch = timeline("take1")
    assert ch[0][0] < 6.0 and ch[0][1] == (10, "Harmonic minor")
    assert len(ch) == 1


def test_take2_locks_on_d_and_changes_at_most_once():
    ch = timeline("take2")
    assert ch[0][0] < 6.0 and all(k[1][0] == 2 for k in ch)
    assert len(ch) <= 2


def test_no_lock_before_three_seconds_or_without_confidence():
    pol = AutoKeyPolicy(0.5)
    s = [KeySuggestion(0, "Major", 0.8, 0.9)]
    assert all(pol.update(s, 2.0, None) is None for _ in range(10))
    low = [KeySuggestion(0, "Major", 0.8, 0.05)]
    assert all(pol.update(low, 10.0, None) is None for _ in range(10))


def test_change_needs_hold_time_and_margin():
    pol = AutoKeyPolicy(0.5)
    cur = (0, "Major")
    close = [KeySuggestion(9, "Natural minor", 0.71, 0.5), KeySuggestion(0, "Major", 0.70, 0.5)]
    assert all(pol.update(close, 10.0, cur) is None for _ in range(20))  # beats current by < margin
    clear = [KeySuggestion(7, "Major", 0.80, 0.5), KeySuggestion(0, "Major", 0.70, 0.5)]
    out = [pol.update(clear, 10.0, cur) for _ in range(6)]
    assert out[:5] == [None] * 5 and out[5] == (7, "Major")  # 3 s at 0.5 s steps


def test_pitch_class_histogram_sums_to_one_and_peaks_on_the_sung_note():
    det = KeyDetector(None)
    assert not det.pc_histogram().any()
    for _ in range(100):
        det.add(62.1, 0.01)  # D, 10 cents sharp
    for _ in range(50):
        det.add(64.95, 0.01)  # F, 5 cents flat
    h = det.pc_histogram()
    assert abs(h.sum() - 1.0) < 1e-9
    assert abs(h[2] - 2 / 3) < 1e-6 and abs(h[5] - 1 / 3) < 1e-6


def test_engine_custom_scale_round_trips_into_the_state():
    from voxmidi.audio.analyzer import KeySettings
    from voxmidi.audio.engine import Engine
    eng = Engine()
    custom = tuple(i in (0, 3, 7, 10) for i in range(12))
    eng.set_key(KeySettings(root=0, scale="Custom", custom=custom))
    st = eng.snapshot()
    assert st.key_scale == "Custom" and st.key_custom == custom and not st.auto_key
    eng.set_mutes(muted_pcs={3})
    st = eng.snapshot()
    assert st.key_custom == custom and st.muted_pcs == frozenset({3})
    import pytest
    with pytest.raises(ValueError):
        eng.set_key(KeySettings(root=0, scale="Custom", custom=None))


def test_shown_suggestions_are_distinct_note_sets():
    from voxmidi.audio.engine import _distinct_note_sets
    from voxmidi.dsp.scales import pitch_class_mask
    m, dt = FIX["take2_midi"], float(FIX["take2_dt"])
    det = KeyDetector(None)
    for x in m:
        det.add(float(x), dt)
    shown = _distinct_note_sets(det.suggestions(200), 5)
    sets = [tuple(pitch_class_mask(s.root, s.scale)) for s in shown]
    assert len(shown) == 5 and len(set(sets)) == 5
    assert (shown[0].root, shown[0].scale) == (2, "Mixolydian")
    print([(s.root, s.scale, round(s.score, 3)) for s in shown])


def test_simple_tune_locks_when_every_close_key_contains_the_sung_notes():
    """'Mary had a little lamb' in C uses only C D E G: confidence about WHICH
    key stays low, but every close candidate contains those notes."""
    pol = AutoKeyPolicy(0.5)
    hist = np.zeros(12)
    hist[[0, 2, 4, 7]] = [0.28, 0.27, 0.35, 0.10]
    sugg = [KeySuggestion(0, "Major pentatonic", 0.72, 0.10), KeySuggestion(0, "Major", 0.71, 0.10),
            KeySuggestion(4, "Natural minor", 0.70, 0.10), KeySuggestion(9, "Blues", 0.60, 0.10)]
    out = [pol.update(sugg, 10.0, None, hist) for _ in range(2)]
    assert out[-1] == (0, "Major pentatonic")  # smallest set within the margin that holds C D E G
    assert all(pol.update(sugg, 10.0, None, None) is None for _ in range(4))  # without histogram: old rule


def test_no_change_while_current_key_contains_every_sung_note():
    pol = AutoKeyPolicy(0.5)
    hist = np.zeros(12)
    hist[[0, 2, 4, 7]] = 0.25
    better = [KeySuggestion(7, "Major", 0.9, 0.5), KeySuggestion(0, "Major", 0.7, 0.5)]
    assert all(pol.update(better, 10.0, (0, "Major"), hist) is None for _ in range(10))
    hist2 = hist.copy()
    hist2[6] = 0.2  # now F# is sung a lot: C major lacks it
    out = [pol.update(better, 10.0, (0, "Major"), hist2) for _ in range(6)]
    assert out[-1] == (7, "Major")


def test_lock_prefers_the_smallest_close_key_that_holds_every_sung_note():
    """A C-D-E-G hum: E minor scores best, but C major pentatonic (close behind)
    holds every sung note and gives scoops the fewest wrong notes to land on."""
    pol = AutoKeyPolicy(0.5)
    hist = np.zeros(12)
    hist[[0, 2, 4, 7]] = [0.27, 0.25, 0.33, 0.06]
    hist[[1, 3]] = 0.045  # scoop smear below COVER_SHARE
    sugg = [KeySuggestion(4, "Natural minor", 0.74, 0.3), KeySuggestion(0, "Major", 0.73, 0.3),
            KeySuggestion(0, "Major pentatonic", 0.72, 0.3)]
    out = [pol.update(sugg, 10.0, None, hist) for _ in range(2)]
    assert out[-1] == (0, "Major pentatonic")


def test_full_melody_keeps_its_seven_notes():
    pol = AutoKeyPolicy(0.5)
    hist = np.zeros(12)
    hist[[4, 6, 7, 9, 11, 0, 2]] = [0.25, 0.1, 0.15, 0.12, 0.18, 0.1, 0.1]  # E minor, every degree sung
    sugg = [KeySuggestion(4, "Natural minor", 0.9, 0.6), KeySuggestion(4, "Minor pentatonic", 0.85, 0.6)]
    out = [pol.update(sugg, 10.0, None, hist) for _ in range(2)]
    assert out[-1] == (4, "Natural minor")
