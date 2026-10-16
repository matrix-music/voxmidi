"""Pitch <-> MIDI conversions and note names."""

from __future__ import annotations

import math

A4_HZ = 440.0
A4_MIDI = 69

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_midi(hz: float) -> float:
    return A4_MIDI + 12.0 * math.log2(hz / A4_HZ)


def midi_to_hz(midi: float) -> float:
    return A4_HZ * 2.0 ** ((midi - A4_MIDI) / 12.0)


def note_name(midi: int) -> str:
    """60 -> 'C4' (scientific pitch notation; FL Studio labels the same key C5)."""
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"
