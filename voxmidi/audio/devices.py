"""Audio device discovery.

sounddevice ships a PortAudio build with ASIO, but only loads it when
SD_ENABLE_ASIO is set before the first import - so every module must get
sounddevice through `sd()` here.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

_sd = None


def sd():
    global _sd
    if _sd is None:
        if sys.platform == "win32":
            os.environ.setdefault("SD_ENABLE_ASIO", "1")
        import sounddevice
        _sd = sounddevice
    return _sd


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    hostapi: str  # "Windows WASAPI", "ASIO", "MME", ...
    channels: int
    default_samplerate: float

    @property
    def label(self) -> str:
        return f"{self.name}  [{short_hostapi(self.hostapi)}]"


def short_hostapi(name: str) -> str:
    return {"Windows WASAPI": "WASAPI", "Windows DirectSound": "DirectSound",
            "Windows WDM-KS": "WDM-KS"}.get(name, name)


# Low-latency APIs first. MME/DirectSound add 20-100 ms and are listed last.
_API_RANK = {"Windows WASAPI": 0, "ASIO": 1, "Windows WDM-KS": 2, "Windows DirectSound": 3, "MME": 4}


def list_inputs() -> list[InputDevice]:
    s = sd()
    apis = s.query_hostapis()
    out = []
    for i, d in enumerate(s.query_devices()):
        if d["max_input_channels"] < 1:
            continue
        api = apis[d["hostapi"]]["name"]
        out.append(InputDevice(i, d["name"], api, d["max_input_channels"], d["default_samplerate"]))
    out.sort(key=lambda d: (_API_RANK.get(d.hostapi, 9), d.name.lower()))
    return out


def twin(device: InputDevice, hostapi: str, devices: list[InputDevice] | None = None) -> InputDevice | None:
    """The same physical input under another host API (matched by name)."""
    devices = list_inputs() if devices is None else devices
    name = " ".join(device.name.split())
    for d in devices:
        if d.hostapi == hostapi and " ".join(d.name.split()) == name:
            return d
    return None


def default_input() -> InputDevice | None:
    """The system default microphone, opened through WDM-KS when it exists
    (measured 10 ms input buffer vs 22 ms for WASAPI shared on the same mic),
    else WASAPI. The engine falls back to the WASAPI twin if WDM-KS won't open."""
    s = sd()
    devices = list_inputs()
    for api in s.query_hostapis():
        if api["name"] == "Core Audio":
            for d in devices:
                if d.index == api["default_input_device"]:
                    return d
        if api["name"] == "Windows WASAPI" and api["default_input_device"] >= 0:
            for d in devices:
                if d.index == api["default_input_device"]:
                    return twin(d, "Windows WDM-KS", devices) or d
    wasapi = [d for d in devices if d.hostapi == "Windows WASAPI"]
    return wasapi[0] if wasapi else (devices[0] if devices else None)
