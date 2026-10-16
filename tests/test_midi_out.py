from voxmidi.midi.output import MidiOut, RecordingPort, find_virtual_port


def make():
    port = RecordingPort()
    return MidiOut(port, "test"), port


def test_note_on_off_tracked():
    m, port = make()
    m.note_on(0, 60, 100)
    assert m.held == {(0, 60)}
    m.note_off(0, 60)
    assert m.held == frozenset()
    assert [msg.type for msg in port.messages] == ["note_on", "note_off"]


def test_off_without_on_is_not_sent():
    m, port = make()
    m.note_off(0, 60)
    assert port.messages == []


def test_double_on_sends_off_first():
    m, port = make()
    m.note_on(0, 60, 100)
    m.note_on(0, 60, 90)
    assert [msg.type for msg in port.messages] == ["note_on", "note_off", "note_on"]


def test_all_notes_off_releases_everything():
    m, port = make()
    m.note_on(0, 60, 100)
    m.note_on(1, 64, 100)
    m.all_notes_off()
    offs = {(msg.channel, msg.note) for msg in port.messages if msg.type == "note_off"}
    assert offs == {(0, 60), (1, 64)} and m.held == frozenset()


def test_panic_sends_cc_on_all_channels():
    m, port = make()
    m.note_on(3, 50, 100)
    m.panic()
    ccs = {(msg.channel, msg.control) for msg in port.messages if msg.type == "control_change"}
    assert ccs == {(c, cc) for c in range(16) for cc in (120, 123)}
    assert any(msg.type == "note_off" and msg.note == 50 for msg in port.messages)


def test_close_releases_held_notes():
    m, port = make()
    m.note_on(0, 60, 100)
    m.close()
    assert port.messages[-1].type == "note_off" and not m.is_open


def test_find_virtual_port_prefers_voxmidi():
    names = ["Microsoft GS Wavetable Synth 0", "loopMIDI Port 1", "VoxMIDI 2"]
    assert find_virtual_port(names) == "VoxMIDI 2"
    assert find_virtual_port(names[:2]) == "loopMIDI Port 1"
    assert find_virtual_port(names[:1]) is None
