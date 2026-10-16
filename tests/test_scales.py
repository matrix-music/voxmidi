import numpy as np
import pytest

from voxmidi.dsp.scales import CUSTOM, SCALE_NAMES, SCALES, note_mask, pitch_class_mask, snap


def test_at_least_15_scales_including_custom():
    assert len(SCALE_NAMES) >= 15 and CUSTOM in SCALE_NAMES


def test_c_major_mask():
    m = pitch_class_mask(0, "Major")
    assert [i for i in range(12) if m[i]] == [0, 2, 4, 5, 7, 9, 11]


def test_root_transposes():
    m = pitch_class_mask(9, "Natural minor")  # A minor == C major notes
    assert np.array_equal(m, pitch_class_mask(0, "Major"))


def test_custom_is_absolute():
    custom = tuple(i in (0, 3, 7) for i in range(12))
    assert np.array_equal(pitch_class_mask(5, CUSTOM, custom), np.array(custom))


@pytest.mark.parametrize("name", list(SCALES))
def test_every_scale_contains_root(name):
    for root in range(12):
        assert pitch_class_mask(root, name)[root]


def test_snap_chromatic_rounds():
    allowed = note_mask(pitch_class_mask(0, "Chromatic"))
    assert snap(60.49, allowed) == 60
    assert snap(60.51, allowed) == 61


def test_snap_to_key():
    allowed = note_mask(pitch_class_mask(0, "Major"))
    assert snap(61.0, allowed) == 60  # C# tie between C and D -> lower
    assert snap(61.2, allowed) == 62
    assert snap(66.4, allowed) == 67  # 0.6 from G, 1.4 from F
    assert snap(65.9, allowed) == 65  # F+90c: F at 0.9 beats G at 1.1
    assert snap(66.6, allowed) == 67


def test_muted_pitch_class_and_note():
    allowed = note_mask(pitch_class_mask(0, "Chromatic"), muted_pcs={1}, muted_notes={64})
    assert snap(61.0, allowed) == 60  # all C# muted: tie -> lower
    assert snap(72.9, allowed) == 72  # C# muted: 72 at 0.9 beats 74 at 1.1
    assert snap(73.1, allowed) == 74
    assert snap(64.0, allowed) in (63, 65)  # only this E muted
    assert snap(76.0, allowed) == 76


def test_snap_nothing_allowed():
    assert snap(60.0, np.zeros(128, dtype=bool)) is None


def test_snap_out_of_midi_range():
    allowed = note_mask(pitch_class_mask(0, "Chromatic"))
    assert snap(-1.0, allowed) is None and snap(130.0, allowed) is None


def test_custom_scale_needs_at_least_one_note_and_accepts_any_sequence():
    with pytest.raises(ValueError):
        pitch_class_mask(0, CUSTOM, (False,) * 12)
    m = pitch_class_mask(0, CUSTOM, np.array([i in (0, 4, 7) for i in range(12)]))
    assert [i for i in range(12) if m[i]] == [0, 4, 7]
