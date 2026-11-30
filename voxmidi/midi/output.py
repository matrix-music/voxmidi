"""MIDI output with stuck-note bookkeeping.

Windows cannot create virtual MIDI ports from Python, so VoxMIDI writes to a
loopMIDI port that the user creates; FL Studio reads the other end.

Every note-on is recorded until its note-off goes out, so `all_notes_off()`
can release exactly what is held (on stop, key change, profile change, exit)
and `panic()` additionally blasts CC 120/123 on all 16 channels.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Protocol

import mido

PREFERRED_PORT_HINTS = ("voxmidi", "loopmidi")
MAC_VIRTUAL_PORT = "VoxMIDI (Virtual MIDI)"
MAC_SOURCE_NAME = "VoxMIDI"


class _Port(Protocol):
    def send(self, msg: mido.Message) -> None: ...
    def close(self) -> None: ...


def list_ports() -> list[str]:
    try:
        names = list(mido.get_output_names())
        if sys.platform == "darwin":
            names.insert(0, MAC_VIRTUAL_PORT)
        return list(dict.fromkeys(names))
    except Exception:
        return []


def find_virtual_port(names: list[str] | None = None) -> str | None:
    """Best guess at the loopMIDI port: one named 'VoxMIDI' first, then any loopMIDI port."""
    names = list_ports() if names is None else names
    for hint in PREFERRED_PORT_HINTS:
        for n in names:
            if hint in n.lower():
                return n
    return None


class MidiOut:
    def __init__(self, port: _Port | None = None, name: str = ""):
        self._port = port
        self.name = name
        self._lock = threading.Lock()
        self._held: set[tuple[int, int]] = set()  # (channel, note)
        self._bent: set[int] = set()  # channels whose pitch bend is off centre
        self.last_note_on_time = 0.0  # perf_counter() of the latest note-on send

    # -- port management -----------------------------------------------------

    @classmethod
    def open(cls, name: str) -> "MidiOut":
        if sys.platform == "darwin" and name == MAC_VIRTUAL_PORT:
            return cls(mido.open_output(MAC_SOURCE_NAME, virtual=True), name)
        return cls(mido.open_output(name), name)

    @property
    def is_open(self) -> bool:
        return self._port is not None

    def close(self) -> None:
        with self._lock:
            if self._port is None:
                return
            self._release_held_locked()
            try:
                self._port.close()
            finally:
                self._port = None

    # -- messages ------------------------------------------------------------

    def note_on(self, channel: int, note: int, velocity: int) -> None:
        with self._lock:
            if (channel, note) in self._held:
                # Never stack two note-ons on one key; DAWs would leave one hanging.
                self._send(mido.Message("note_off", channel=channel, note=note, velocity=0))
            self._send(mido.Message("note_on", channel=channel, note=note, velocity=velocity))
            self.last_note_on_time = time.perf_counter()
            self._held.add((channel, note))

    def note_off(self, channel: int, note: int) -> None:
        with self._lock:
            if (channel, note) in self._held:
                self._held.discard((channel, note))
                self._send(mido.Message("note_off", channel=channel, note=note, velocity=0))

    def pitch_bend(self, channel: int, value: int) -> None:
        """value -8192..8191, 0 = centre."""
        value = max(-8192, min(8191, int(value)))
        with self._lock:
            self._send(mido.Message("pitchwheel", channel=channel, pitch=value))
            if value:
                self._bent.add(channel)
            else:
                self._bent.discard(channel)

    def control_change(self, channel: int, control: int, value: int) -> None:
        with self._lock:
            self._send(mido.Message("control_change", channel=channel, control=control, value=value))

    def all_notes_off(self) -> None:
        with self._lock:
            self._release_held_locked()

    def panic(self) -> None:
        with self._lock:
            self._release_held_locked()
            for ch in range(16):
                self._send(mido.Message("pitchwheel", channel=ch, pitch=0))
                self._send(mido.Message("control_change", channel=ch, control=120, value=0))
                self._send(mido.Message("control_change", channel=ch, control=123, value=0))

    @property
    def held(self) -> frozenset[tuple[int, int]]:
        with self._lock:
            return frozenset(self._held)

    # -- internals -----------------------------------------------------------

    def _release_held_locked(self) -> None:
        for ch, note in sorted(self._held):
            self._send(mido.Message("note_off", channel=ch, note=note, velocity=0))
        self._held.clear()
        # Leave no channel bent: the next note would start out of tune.
        for ch in sorted(self._bent):
            self._send(mido.Message("pitchwheel", channel=ch, pitch=0))
        self._bent.clear()

    def _send(self, msg: mido.Message) -> None:
        if self._port is not None:
            self._port.send(msg)


class RecordingPort:
    """In-memory port for tests and for running without a MIDI device."""

    def __init__(self):
        self.messages: list[mido.Message] = []

    def send(self, msg: mido.Message) -> None:
        self.messages.append(msg)

    def close(self) -> None:
        pass
