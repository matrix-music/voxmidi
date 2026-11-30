from types import SimpleNamespace

from voxmidi.audio import devices
from voxmidi.midi import output


def test_coreaudio_uses_system_default(monkeypatch):
    fake = SimpleNamespace(
        query_hostapis=lambda: [{"name": "Core Audio", "default_input_device": 1}],
        query_devices=lambda: [
            {"name": "A Mic", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 48000},
            {"name": "Z Default Mic", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 48000},
        ],
    )
    monkeypatch.setattr(devices, "sd", lambda: fake)
    assert devices.default_input().index == 1


def test_virtual_midi_on_mac(monkeypatch):
    monkeypatch.setattr(output, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(output.mido, "get_output_names", lambda: ["External MIDI"])
    calls = []
    port = output.RecordingPort()
    monkeypatch.setattr(output.mido, "open_output", lambda name, **kw: calls.append((name, kw)) or port)
    assert output.list_ports() == [output.MAC_VIRTUAL_PORT, "External MIDI"]
    assert output.find_virtual_port() == output.MAC_VIRTUAL_PORT
    out = output.MidiOut.open(output.MAC_VIRTUAL_PORT)
    out.note_on(0, 60, 100)
    out.close()
    assert calls == [(output.MAC_SOURCE_NAME, {"virtual": True})]
    assert [m.type for m in port.messages] == ["note_on", "note_off"]


def test_windows_midi_unchanged(monkeypatch):
    monkeypatch.setattr(output, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(output.mido, "get_output_names", lambda: ["loopMIDI Port"])
    calls = []
    monkeypatch.setattr(output.mido, "open_output", lambda name, **kw: calls.append((name, kw)) or output.RecordingPort())
    assert output.list_ports() == ["loopMIDI Port"]
    output.MidiOut.open("loopMIDI Port").close()
    assert calls == [("loopMIDI Port", {})]
