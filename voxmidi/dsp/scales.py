"""Scales, key masks and pitch snapping."""

from __future__ import annotations

import numpy as np

# Semitone offsets from the root.
SCALES: dict[str, tuple[int, ...]] = {
    "Chromatic": tuple(range(12)),
    "Major": (0, 2, 4, 5, 7, 9, 11),
    "Natural minor": (0, 2, 3, 5, 7, 8, 10),
    "Harmonic minor": (0, 2, 3, 5, 7, 8, 11),
    "Melodic minor": (0, 2, 3, 5, 7, 9, 11),
    "Dorian": (0, 2, 3, 5, 7, 9, 10),
    "Phrygian": (0, 1, 3, 5, 7, 8, 10),
    "Lydian": (0, 2, 4, 6, 7, 9, 11),
    "Mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "Locrian": (0, 1, 3, 5, 6, 8, 10),
    "Major pentatonic": (0, 2, 4, 7, 9),
    "Minor pentatonic": (0, 3, 5, 7, 10),
    "Blues": (0, 3, 5, 6, 7, 10),
    "Whole tone": (0, 2, 4, 6, 8, 10),
}
CUSTOM = "Custom"
SCALE_NAMES = (*SCALES.keys(), CUSTOM)


def pitch_class_mask(root: int, scale: str, custom: tuple[bool, ...] | None = None) -> np.ndarray:
    """12 booleans, index = pitch class (0 = C), True where the key allows the note.

    For the custom scale, `custom` is given relative to C (absolute pitch classes),
    not to the root, since the user toggles concrete notes.
    """
    if scale == CUSTOM:
        if custom is None or len(custom) != 12:
            raise ValueError("custom scale needs 12 booleans")
        mask = np.array([bool(v) for v in custom], dtype=bool)
        if not mask.any():
            raise ValueError("custom scale needs at least one note (all off would silence every note)")
        return mask
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}")
    mask = np.zeros(12, dtype=bool)
    for step in SCALES[scale]:
        mask[(root + step) % 12] = True
    return mask


def note_mask(pc_mask: np.ndarray, muted_pcs=(), muted_notes=()) -> np.ndarray:
    """128 booleans: may MIDI note n be output? Combines key, muted pitch
    classes (note wheel) and muted individual notes (keyboard)."""
    allowed = np.array([pc_mask[n % 12] for n in range(128)], dtype=bool)
    for pc in muted_pcs:
        allowed[pc % 12::12] = False
    for n in muted_notes:
        if 0 <= n < 128:
            allowed[n] = False
    return allowed


def snap(midi: float, allowed: np.ndarray) -> int | None:
    """Nearest allowed MIDI note to a fractional pitch, or None if nothing is
    allowed within an octave. Exact ties go to the lower note."""
    if not 0.0 <= midi < 128.0:
        return None
    centre = int(round(midi))
    best, best_dist = None, 99.0
    for k in range(-12, 13):
        n = centre + k
        if 0 <= n < 128 and allowed[n]:
            dist = abs(midi - n)
            if dist < best_dist - 1e-9 or (abs(dist - best_dist) <= 1e-9 and best is not None and n < best):
                best, best_dist = n, dist
    return best
